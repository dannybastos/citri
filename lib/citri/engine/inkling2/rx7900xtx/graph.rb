require_relative 'base'
require_relative 'compute'
require_relative 'weights'
require_relative 'model'
require_relative 'kv_layout'

class Citri::Engine::Inkling2::RX7900XTX
  # Inkling-2-Mini decode (one token) and batched prefill (2^n tokens) over
  # Vulkan. The physical layers are split into groups whose weights, KV cache
  # and short-conv state each fit in one storage buffer (< 4 GiB); Ruby
  # carries the hidden states and the saved attention-residual block states
  # between groups.
  class Graph
    SHADERS = %w[
      rmsnorm f32matvec quant_matvec conv mix control_apply router_topk situ
      softcap fill_zero quantize_x quant_matvec_tiled f32matvec_tiled
      attn_prep attn_split attn_combine f32matmul moe_plan moe_gate_up_situ moe_down
      attn_prep_q8 attn_split_q8 attn_prep_had attn_prep_q8_had
      moe_gate_up_situ_wmma moe_down_wmma
      quant_matvec_list quant_matvec_list_wmma quant_matvec_wmma
      rmsnorm_q rmsnorm2 control_gf argmax_rows
    ].freeze
    # Kernels that index cooperative-matrix accumulator fragments by hand and
    # therefore need the device's fragment layout: they are registered with
    # Compute.add_matrix_kernel (wave32) and have a -DRDNA4_ACC build under
    # build/inkling2/rdna4 for gfx12 (matrix_layout 2); gfx11 uses build/inkling2.
    MATRIX_SHADERS = %w[quant_matvec_wmma quant_matvec_list_wmma moe_gate_up_situ_wmma moe_down_wmma].freeze
    QTYPE_IDS = {
      'Q8_0' => 8, 'IQ4_NL' => 20, 'Q2_0' => 42, 'Q4_K' => 12, 'Q5_K' => 13, 'Q6_K' => 14,
      'IQ4_XS' => 23, 'IQ2_XXS' => 16, 'IQ2_XS' => 17, 'IQ2_S' => 22, 'IQ3_XXS' => 18,
      'IQ3_S' => 21, 'IQ1_S' => 19, 'IQ1_M' => 29, 'F16' => 1, 'BF16' => 30
    }.freeze
    EMBED = 2304
    N_HEAD = 24
    N_HEAD_KV = 8
    HEAD_DIM = 128
    N_KV = N_HEAD_KV * HEAD_DIM
    N_CONV = 4
    STATE_STRIDE = 6656
    # Host staging bounce buffer for K/V transfers (session cache), per group
    # with global-attention slots.
    KV_SCRATCH_WORDS = 1 << 20
    RING = 1024
    # Tasks per token row of attn_prep: 24 q clips + 8 k clips + 8 v norms + 24 r clips.
    ATTN_PREP_TASKS = 2 * N_HEAD + 2 * N_HEAD_KV
    # Key splits per head of the decode attention (batched rows use one).
    # 8 measured best at contexts 2k-8k (16 splits read twice the partials in
    # attn_combine for no gain: 2048 keys = 8 blocks of 256).
    ATTN_SPLITS = 8
    # Words per split partial of attn_split: m, l and the head_dim accumulator.
    ATTN_PART_WORDS = 2 + HEAD_DIM
    N_REL = 16
    N_EXPERT = 128
    N_USED = 8
    N_FF = 1152
    INV5 = 1.0 / Math.sqrt(5.0)
    INV9 = 1.0 / 3.0
    EPS_MIX = 1e-6
    ZERO_EXPERT_EPS = 1e-20
    MAX_BATCH = 256
    IQ4_NL_VALUES = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113].freeze
    # 256 entries of [level(low nibble), level(high nibble), 0, 0] bytes (word
    # 8448 of the tables area) followed by 256 words of four Q2_0 codes per
    # byte (word 8704).
    IQ4_PAIR_LUT = (0...256).flat_map { |b|
      [IQ4_NL_VALUES[b & 15] & 0xff, IQ4_NL_VALUES[b >> 4] & 0xff, 0, 0]
    }.pack('C*').freeze
    Q2_0_LUT = (0...256).map { |b|
      (0..3).reduce(0) { |w, k| w | (((b >> (2 * k)) & 3) << (8 * k)) }
    }.pack('L*').freeze

    def self.bits(value)
      [value].pack('e').unpack1('L<')
    end

    # One recorded command schedule of a group. Offsets are arena words.
    # Temporaries are allocated from the shared scratch base (all schedules
    # reuse it; only one runs at a time) and released per layer.
    class Schedule
      attr_reader :ops, :marks, :tap_outputs
      attr_accessor :scratch, :input_ranges, :output_range, :rows, :links, :out_offset, :extra_outputs

      def initialize(base_words)
        @words = @peak = base_words
        @ops = []
        @marks = {}
        @tap_outputs = []
        @scratch = 0
        @input_ranges = []
        @output_range = [0, 0]
        @links = []
        @out_offset = 0
        @rows = 1
        @extra_outputs = []
        @qx_cache = {}
      end

      def qx_cache = @qx_cache

      def alloc(n)
        offset = @words
        @words += n
        @peak = @words if @words > @peak
        offset
      end

      def words = @words
      # The highest word reached, which sizes the arena after temps are released.
      def peak = @peak
      def mark = @words

      def release(mark)
        @words = mark
      end

      def emit(name, params, groups)
        raise ArgumentError, "too many params for #{name}" if params.size > 16
        raise ArgumentError, "invalid workgroup count #{groups} for #{name}" unless groups.is_a?(Integer) && groups.positive?
        row = params.dup
        row.fill(0, row.size...16)
        @ops << [name, row, groups]
      end

      # Device-to-device copy of a tap/state range inside the same arena.
      def copy(dst_words, src_words, bytes, output_bytes)
        @ops << [:copy, [dst_words * 4, src_words * 4, bytes], 0]
        @tap_outputs << [dst_words * 4, output_bytes]
      end
    end

    # A set of physical layers sharing one Vulkan context/arena. Core groups
    # record one schedule per loop pass and row width; other groups only pass 0.
    class Group
      attr_reader :bytes, :modes, :ctx, :kv_scratch, :input_names, :max_rows

      def initialize(model, layers:, initial_blocks:, pass_slots:, capacity:, head: false, max_rows: 1, inputs: nil,
                     alt_output: false, kv_type: KVLayout::F16, hadamard: false, taps: [], slots: 1)
        @model = model
        @slots = slots
        @kv_type = KVLayout.normalize(kv_type)
        @kv_words = KVLayout.words_per_position(@kv_type)
        @hadamard = !!hadamard
        @layers = layers
        @initial_blocks = initial_blocks
        @pass_slots = pass_slots
        @capacity = capacity
        @head = head
        @max_rows = max_rows
        @alt_output = alt_output
        @target_taps = taps.map(&:to_i).uniq.sort
        # Decode schedules copy their inputs on the device like the batched
        # ones (CITRON_NO_LINKS=1 keeps the per-group host path for A/B).
        @decode_links = ENV['CITRON_NO_LINKS'].to_s.empty?
        @words = 0
        # The IQ grids plus the 1 KiB IQ4_NL byte-pair LUT the integer chunk
        # decoders read at word 8448 (see shaders/inkling2/quant_int.glsl).
        @tables = File.binread(File.join(ROOT, 'build/iq-tables.bin')) + IQ4_PAIR_LUT + Q2_0_LUT
        @tables_offset = alloc_words(@tables.bytesize / 4)
        @tensors = {}
        @kv_base = Array.new(@slots) { {} }
        @kv_ring = {}
        @kv_cap = {}
        @conv_base = Array.new(@slots) { {} }
        @state_ranges_all = Array.new(@slots) { [] }
        @verify_ranges_all = Array.new(@slots) { [] }
        @global_kv_all = Array.new(@slots) { {} }
        @links = {}
        @keep_temporaries = !ENV['CITRI_INK_CAPTURE'].to_s.empty?
        @input_names = ((inputs || ([:hidden] + @initial_blocks + (@pass_slots.size > 1 ? %i[bank passout] : []))).flatten + %i[pos tau]).uniq
        allocate_weights
        allocate_fusion_desc
        allocate_state
        allocate_io
        allocate_taps
        @temp_base = @words
        @schedules = {}
        @modes = @pass_slots.size
        @widths = []
        width = 2
        while width <= @max_rows
          @widths << width
          width *= 2
        end
      end

      # Wires an input of the batched schedules to another group's port
      # (:output, or [:input, slot] of its arena) so that it is copied on the
      # device instead of uploaded per batch. Single-token decode schedules
      # always upload their inputs from the host.
      def link(name, source, port)
        @links[name] = [source, port] if @input_names.include?(name)
      end

      def output_offset = @output_offset
      def slot_offset_of(name) = @slot_offset.fetch(name)

      # The output slot of a loop pass: groups whose output is read by the
      # next pass (or by the host, as the decode segments) keep one slot per
      # pass; the rest always write the main slot.
      def output_offset_for(pass)
        @alt_output ? @output_slots.fetch(pass) : @output_offset
      end

      # Decode schedules upload only what is not linked (unless CITRON_NO_LINKS);
      # batched ones only what is not linked, and copy nothing back to the host.
      def host_writes?(name, rows)
        rows == 1 && !@decode_links ? @input_names.include?(name) : (@input_names - @links.keys).include?(name)
      end

      # Builds the schedules and the arena, and creates its context. Recording
      # comes after in upload!, once every group has a context of its own (the
      # batched schedules copy from other groups' arenas).
      def prepare!(gpu_index: nil, parent: nil)
        @gpu_index = gpu_index
        @parent = parent
        # Cooperative-matrix layout (0 none, 1 gfx11, 2 gfx12): the batched
        # schedules pick the WMMA kernels and the shader path for this device.
        @matrix_layout = Compute.probe_matrix_layout(gpu_index)
        @matrix_cores = @matrix_layout != 0
        head_widths = @head ? @widths : @widths
        @slots.times do |state|
          @modes.times do |pass|
            ([1] + head_widths).each do |rows|
              next if @head && rows > 8 && !@target_taps.include?(48)
              s = build_schedule(pass, rows, state)
              @schedules[Compute::Mode.pass(pass, rows, slot: state)] = s
              @words = [@words, s.peak].max
            end
          end
          if @state_ranges_all[state].any?
            reset = Schedule.new(@temp_base)
            @state_ranges_all[state].each do |offset, words|
              reset.emit('fill_zero', [offset, words], (words + 63) / 64)
            end
            @schedules[Compute::Mode.reset(state)] = reset
          end
        end
        @bytes = @words * 4
        @capture_marks = {}
        if ENV['CITRI_INK_CAPTURE'] && !ENV['CITRI_INK_CAPTURE'].empty?
          wanted = ENV['CITRI_INK_CAPTURE'].split(',')
          @schedules.each do |mode, sch|
            sch.marks.each do |name, (off, words)|
              next unless wanted.include?(name)
              next if off == @output_offset && words == output_words(sch.rows)
              @capture_marks[name] = [mode, off, words]
            end
          end
        end
        if @bytes > 0xffffffff
          raise ArgumentError, "group arena #{@bytes} bytes exceeds the 4 GiB storage buffer limit"
        end
        create_context
        load_weights
        zero_state
        self
      end

      # All groups upload their arenas before any schedule is recorded: the
      # batched schedules link to other groups' device buffers.
      def upload!
        Compute.check(Compute.upload(@ctx))
        self
      end

      def record!
        record_schedules
        self
      end

      def write_input(name, data)
        Compute.write(@ctx, @slot_offset.fetch(name), data)
      end

      def write_inputs(values)
        values.each { |name, data| write_input(name, data) if @slot_offset.key?(name) }
      end

      def write_pos(pos_data, tau_data)
        write_input(:pos, pos_data)
        write_input(:tau, tau_data)
      end

      def read_output(rows = 1, pass: 0)
        Compute.read(@ctx, output_offset_for(pass), output_words(rows) * 4)
      end

      def read_argmax(rows)
        Compute.read(@ctx, @argmax_offset, rows * 4).unpack('L<*')
      end

      def read_capture(name)
        _, offset, words = @capture_marks.fetch(name)
        Compute.read(@ctx, offset, words * 4)
      end

      def run(mode)
        raise ArgumentError, "no schedule mode #{mode}" unless @schedules.key?(mode)
        Compute.check(Compute.run_chain([@ctx], 1, mode))
        nil
      end

      def reset_state!(slot: nil)
        states = slot.nil? ? (0...@slots).to_a : [slot]
        states.each do |state|
          mode = Compute::Mode.reset(state)
          run(mode) if @schedules.key?(mode)
        end
      end

      def state_ranges(state = 0) = @state_ranges_all.fetch(state)
      def verify_ranges(state = 0) = @verify_ranges_all.fetch(state)
      def global_kv(state = 0) = @global_kv_all.fetch(state)

      # The state ranges read from the host staging buffer after a STATE_OUT
      # run, one string per range.
      def read_state(state = 0)
        state_ranges(state).map { |offset, words| Compute.read(@ctx, offset, words * 4) }
      end

      # Writes the parts (nil: zeros) into the host staging buffer, for a
      # STATE_IN run.
      def write_state(parts, state = 0)
        state_ranges(state).each_with_index do |(offset, words), i|
          Compute.write(@ctx, offset, parts ? parts.fetch(i) : "\0" * (words * 4))
        end
      end

      def read_verify_state(state = 0)
        verify_ranges(state).map { |offset, words| Compute.read(@ctx, offset, words * 4) }
      end

      def write_verify_state(parts, state = 0)
        verify_ranges(state).each_with_index do |(offset, words), i|
          Compute.write(@ctx, offset, parts ? parts.fetch(i) : "\0" * (words * 4))
        end
      end

      def kv_base(slot, state = 0) = @kv_base.fetch(state).fetch(slot)

      # Profiling: the dispatches of a schedule (in recorded order) and the
      # GPU milliseconds of the last run, when timestamps were recorded
      # (CITRI_PROFILE / CITRI_PROFILE_PROMPT, see §8 of INKLING2.md).
      def op_names(mode) = @schedules.fetch(mode).ops.map(&:first)

      # The GPU milliseconds of the last submitted schedule: its command buffer
      # resets the timestamp pool and writes its dispatches from index 0, so
      # count is the number of dispatches (op_names(mode).size) of that
      # schedule.
      def last_times(count)
        buf = "\0" * (8 * count)
        n = Compute.last_times(@ctx, buf, count)
        n.zero? ? [] : buf.unpack('d*')[0, n]
      end

      def close
        return unless @ctx
        Compute.free(@ctx)
        @ctx = nil
      end

      private

      def alloc_words(n)
        offset = @words
        @words += n
        offset
      end

      def tensor(name)
        @tensors.fetch(name) { raise KeyError, "missing tensor #{name}" }
      end

      def layer_tensor(phys, suffix)
        tensor("blk.#{phys}.#{suffix}")
      end

      def output_words(rows)
        @head ? rows * @model.vocab_size_unpadded : rows * EMBED
      end

      def allocate_weights
        names = if @head
                  %w[output.weight output_norm.weight output_res_query.weight]
                else
                  @layers.flat_map do |phys|
                    prefix = "blk.#{phys}."
                    @model.tensors.keys.select { |n| n.start_with?(prefix) }
                  end
                end
        names.sort.each do |name|
          t = @model.tensors.fetch(name)
          row_bytes = Weights.row_bytes(t.type, t.dims[0])
          bytes = if name == 'output.weight'
                    row_bytes * @model.vocab_size_unpadded
                  else
                    Weights.tensor_bytes(t)
                  end
          info = {
            offset: alloc_words((bytes + 3) / 4), tensor: t, bytes: bytes, type: t.type,
            cols: t.dims[0], rows: name == 'output.weight' ? @model.vocab_size_unpadded : (t.dims[1] || 1),
            row_bytes: row_bytes, expert_stride_bytes: t.dims.size >= 3 ? row_bytes * t.dims[1] : 0
          }
          @tensors[name] = info
        end
      end

      # Attention projections in the original emission order: [key, tensor
      # suffix, input index]. Non-loop SWA layers reuse the attn norm for every
      # projection (inputs = [norm, norm, norm]); the loop passes (swa_loop)
      # and the global layers have three distinct norms (q/k/v), so k and v
      # read inputs[1] and inputs[2] there.
      ATTN_JOBS = {
        swa: [['q', 'attn_q.weight', 0], ['k', 'attn_k.weight', 0], ['v', 'attn_v.weight', 0],
              ['rel', 'attn_rel.weight', 0], ['gate', 'attn_gate.weight', 0], ['sink', 'attn_sink_proj.weight', 0]],
        swa_loop: [['q', 'attn_q.weight', 0], ['k', 'attn_k.weight', 1], ['v', 'attn_v.weight', 2],
                   ['rel', 'attn_rel.weight', 0], ['gate', 'attn_gate.weight', 0],
                   ['sink', 'attn_sink_proj.weight', 0]],
        global: [['q', 'attn_q.weight', 0], ['k', 'attn_k.weight', 1], ['v', 'attn_v.weight', 2],
                 ['rel', 'attn_rel.weight', 0], ['gate', 'attn_gate.weight', 0],
                 ['sink', 'attn_sink_proj.weight', 0], ['dyn_k', 'attn_k_conv_proj.weight', 1],
                 ['dyn_v', 'attn_v_conv_proj.weight', 2]]
      }.freeze

      # Static descriptor tables for the fused projections (quant_matvec_list
      # and, for batched rows with cooperative matrix cores,
      # quant_matvec_list_wmma). Five words per job: [weight, rows, start,
      # qtype, row_bytes], where `start` is the cumulative row index for
      # quant_matvec_list and the cumulative 64-row tile index for the WMMA
      # kernel. Three tables: all jobs (decode and fallback), the integer-type
      # jobs (WMMA) and the scalar/F16/BF16 jobs (the list kernel's scalar
      # path). @fusion*[(phys, kind, input_idx)] = [first entry, job count,
      # total rows or tiles, job keys in table order].
      def allocate_fusion_desc
        words = []
        @fusion = {}
        @fusion_wmma = {}
        @fusion_scalar = {}
        @layers.each do |phys|
          kinds = @model.swa_physical?(phys) ? %i[swa swa_loop] : %i[global]
          kinds.each do |kind|
            ATTN_JOBS.fetch(kind).group_by { |_, _, input_idx| input_idx }.sort.each do |input_idx, list|
              base = words.size / 5
              total = 0
              list.each do |_key, name, _|
                info = layer_tensor(phys, name)
                words.concat([info[:offset], info[:rows], total, QTYPE_IDS.fetch(info[:type]), info[:row_bytes]])
                total += info[:rows]
              end
              @fusion[[phys, kind, input_idx]] = [base, list.size, total]
              ints, scals = list.partition { |_key, name, _| fast_quant?(layer_tensor(phys, name)) }
              wbase = words.size / 5
              wtiles = 0
              ints.each do |_key, name, _|
                info = layer_tensor(phys, name)
                words.concat([info[:offset], info[:rows], wtiles, QTYPE_IDS.fetch(info[:type]), info[:row_bytes]])
                wtiles += (info[:rows] + 63) / 64
              end
              @fusion_wmma[[phys, kind, input_idx]] = [wbase, ints.size, wtiles, ints.map(&:first)]
              sbase = words.size / 5
              stotal = 0
              scals.each do |_key, name, _|
                info = layer_tensor(phys, name)
                words.concat([info[:offset], info[:rows], stotal, QTYPE_IDS.fetch(info[:type]), info[:row_bytes]])
                stotal += info[:rows]
              end
              @fusion_scalar[[phys, kind, input_idx]] = [sbase, scals.size, stotal, scals.map(&:first)]
            end
          end
        end
        @desc = words.pack('L*')
        @desc_offset = alloc_words(words.size)
      end

      def allocate_state
        unless @head
          @pass_slots.flatten.uniq.each do |slot|
            swa = @model.swa_slot?(slot)
            cap = swa ? RING : @capacity
            @kv_ring[slot] = swa ? RING : 0
            @kv_cap[slot] = cap
            # Cada slot residente tem seus próprios rings SWA, short-conv e
            # K/V global (as arenas de cada conversation slot são isoladas).
            @slots.times do |state|
              @kv_base[state][slot] = alloc_words(cap * @kv_words)
              @global_kv_all[state][slot] = @kv_base[state][slot] unless swa
              # The sliding-window K/V is a ring read by position, so its content
              # at a checkpoint travels with the conv state; the global K/V is
              # the prompt cache's K/V, transferred by position. Each slot has
              # KVLayout.words_per_position(@kv_type) words per position.
              @state_ranges_all[state] << [@kv_base[state][slot], cap * @kv_words] if swa
              @conv_base[state][slot] = alloc_words(3 * STATE_STRIDE)
              @state_ranges_all[state] << [@conv_base[state][slot], 3 * STATE_STRIDE]
              @verify_ranges_all[state] << [@conv_base[state][slot], 3 * STATE_STRIDE]
            end
          end
          @kv_scratch = [alloc_words(KV_SCRATCH_WORDS), KV_SCRATCH_WORDS] if @global_kv_all[0].any?
        end
      end

      def allocate_io
        @slot_offset = {}
        @input_sizes = {}
        @input_names.each do |key|
          words = case key
                  when :pos then 1
                  when :tau then @max_rows
                  else EMBED * @max_rows
                  end
          @slot_offset[key] = alloc_words(words)
          @input_sizes[key] = words
        end
        @output_words = @head ? @model.vocab_size_unpadded : EMBED
        @output_rows = @head ? [@max_rows, 8].min : @max_rows
        @output_offset = alloc_words(@output_words * @output_rows)
        @output_slots = [@output_offset]
        (1...@pass_slots.size).each { @output_slots << alloc_words(@output_words * @output_rows) } if @alt_output
        @argmax_offset = alloc_words(8) if @head
        @input_staging_ranges = @input_names.map { |key| [@slot_offset[key] * 4, @input_sizes[key] * 4] }
        @output_staging_ranges = @output_slots.map { |off| [off * 4, @output_words * @output_rows * 4] }
        @output_staging_ranges << [@argmax_offset * 4, 8 * 4] if @head
      end

      # Captured target layer-input visits (DSpark target features) owned by
      # this group: one persistent [max_rows][EMBED] buffer per visited layer.
      def group_visits
        if @head
          [48]
        else
          visits = []
          @pass_slots.each_with_index do |slots, pass|
            @layers.each do |phys|
              visits << self.class.visit_for(@model, phys, pass)
            end
          end
          visits.uniq
        end
      end

      def self.visit_for(model, phys, pass)
        if phys < model.loop_start
          phys
        elsif phys < model.loop_end
          model.loop_start + pass * (model.loop_end - model.loop_start) + (phys - model.loop_start)
        else
          visits_core = model.loop_start + model.loop_count * (model.loop_end - model.loop_start)
          visits_core + (phys - model.loop_end)
        end
      end

      def allocate_taps
        @tap_offsets = {}
        (@target_taps & group_visits).each do |visit|
          @tap_offsets[visit] = alloc_words(@max_rows * EMBED)
        end
      end

      def capture_tap(s, visit, cur, rows)
        return unless @tap_offsets.key?(visit)
        off = @tap_offsets.fetch(visit)
        bytes = rows * EMBED * 4
        s.copy(off, cur, bytes, bytes)
      end

      def build_schedule(pass, rows, state = 0)
        s = Schedule.new(@temp_base)
        s.rows = rows
        linked = rows > 1 || @decode_links
        s.out_offset = linked ? output_offset_for(pass) : @output_offset
        hosts = linked ? @input_names - @links.keys : @input_names
        s.input_ranges = hosts.map do |key|
          width = key == :pos ? 1 : (key == :tau ? rows : rows * EMBED)
          [@slot_offset[key] * 4, width * 4]
        end
        if linked
          @links.each do |name, (source, port)|
            next if pass.zero? && %i[bank passout].include?(name)
            words = name == :pos ? 1 : (name == :tau ? rows : rows * EMBED)
            s.links << [@slot_offset.fetch(name) * 4, source, port, words * 4]
          end
        end
        # Only single-token runs copy their output back to the host staging
        # (logits, loop segments, captures); batched rows stay on the device.
        if @head
          s.output_range = rows <= 8 ? [s.out_offset * 4, output_words(rows) * 4] : nil
          build_head(s, taps_only: rows > 8)
        else
          s.output_range = rows == 1 ? [s.out_offset * 4, output_words(rows) * 4] : nil
          moe_scratch = allocate_moe_scratch(s, rows)
          slots = @pass_slots.fetch(pass)
          blocks = @initial_blocks.map { |key| @slot_offset.fetch(key) }
          cur = @slot_offset[:hidden]
          loop_ctx = pass.positive? ? {bank: @slot_offset[:bank], passout: @slot_offset[:passout]} : nil
          @layers.each_with_index do |phys, i|
            slot = slots.fetch(i)
            last = i == @layers.size - 1
            capture_tap(s, self.class.visit_for(@model, phys, pass), cur, rows)
            cur = build_layer(s, phys, slot, cur, blocks, loop_ctx, last, moe_scratch, state)
          end
        end
        s
      end

      def bits(value) = Graph.bits(value)

      # With quant: true the norm also writes the Q8_0 records of the result
      # (rmsnorm_q.comp) and caches them as the qx of `out`, so the following
      # quantized matvecs skip their quantize_x dispatch.
      def rmsnorm(s, x, n:, rows: 1, weight: 0, eps: nil, out_stride: 0, quant: false)
        out = s.alloc(rows * n)
        eps_bits = eps.nil? ? bits(@model.arch('attention.layer_norm_rms_epsilon')) : eps
        if quant && out_stride.zero?
          blocks = n / 32
          qx = s.alloc(rows * blocks * 10)
          s.emit('rmsnorm_q', [x, out, qx, weight, n, eps_bits, blocks], rows)
          s.qx_cache[out] = qx
        else
          s.emit('rmsnorm', [x, out, weight, n, eps_bits, out_stride], rows)
        end
        out
      end

      # Quantized weight types with an integer-dot chunk decoder in
      # shaders/inkling2/quant_int.glsl (F16/BF16 and IQ1_M stay scalar).
      INT_TYPES = %w[Q8_0 IQ4_NL Q2_0 Q4_K Q5_K Q6_K IQ4_XS IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ1_S].freeze

      def fast_quant?(info)
        INT_TYPES.include?(info[:type]) && ENV['CITRON_SCALAR'].to_s.empty?
      end

      # Quantizes rows token vectors of cols F32 values to Q8_0 records for the
      # integer-dot matvec kernels: [d][8 q8 words][bsum] per 32 columns
      # (out: [rows * blocks * 10] words).
      def quantize_rows(s, x, cols, rows)
        blocks = cols / 32
        out = s.alloc(rows * blocks * 10)
        s.emit('quantize_x', [x, out, blocks, rows], (rows * blocks + 63) / 64)
        out
      end

      # The s.rows vectors of x, cached by offset within a layer, which never
      # rewrites a fresh temporary.
      def quantize_input(s, x, cols, cache: true)
        return s.qx_cache[x] if cache && s.qx_cache.key?(x)
        out = quantize_rows(s, x, cols, s.rows)
        s.qx_cache[x] = out if cache
        out
      end

      # A matrix-vector product of a weight matrix with s.rows token rows: out
      # is [rows * out_rows] (row-major). With rows == 1 it is the decode
      # matvec; Q8_0/IQ4_NL use the integer-dot path with Q8_0 activations,
      # batched rows use F32 activations (qx = 0).
      def matvec(s, info, x, rows: nil, cols: nil)
        rows ||= info[:rows]
        cols ||= info[:cols]
        batch = s.rows
        out = s.alloc(batch * rows)
        case info[:type]
        when 'F32'
          # The tiled kernel is ~7x faster than the full-row one for the
          # 2304x64 loop control matrices (0.23 -> 0.03 ms at batch 16), so
          # only the very large F32 mats keep the full-row path.
          if batch > 1
            if rows <= 4096
              s.emit('f32matvec_tiled', [info[:offset], x, out, rows, cols, batch], rows * ((batch + 15) / 16))
            else
              s.emit('f32matmul', [info[:offset], x, out, rows, cols, batch], (rows + 63) / 64)
            end
          elsif rows <= 4096
            s.emit('f32matvec_tiled', [info[:offset], x, out, rows, cols, 1], rows)
          else
            s.emit('f32matvec', [info[:offset], x, out, rows, cols], (rows + 63) / 64)
          end
        when *QTYPE_IDS.keys
          qx = fast_quant?(info) ? quantize_input(s, x, cols) : 0
          params = [info[:offset], x, out, rows, cols, QTYPE_IDS.fetch(info[:type]),
                    info[:row_bytes], info[:expert_stride_bytes], 0, bits(1.0), 0, 0, 0, @tables_offset, qx, batch]
          # The full-row kernel (one thread per row, for the 201k-row head)
          # is only kept for the scalar fallback: with the integer chunk path
          # the tiled kernel is 4x faster on the head (0.9 vs 17 ms/token).
          if rows <= 4096 || qx != 0
            if batch >= 16 && qx != 0 && @matrix_cores
              # Cooperative-matrix tiles of 64 rows x 32 tokens (flattened
              # grid). Verification widths 2/4/8 stay on the tiled kernel so
              # their arithmetic matches single-token decode bit for bit.
              s.emit('quant_matvec_wmma', params, ((rows + 63) / 64) * ((batch + 31) / 32))
            else
              s.emit('quant_matvec_tiled', params, rows)
            end
          else
            raise ArgumentError, "batch #{batch} with #{rows} quantized rows needs the tiled kernel" if batch > 1
            s.emit('quant_matvec', params.first(15), (rows + 63) / 64)
          end
        else
          raise ArgumentError, "unsupported tensor type #{info[:type]} in #{info[:name]}"
        end
        out
      end

      def emit_expert(s, info, x, out, rows:, k:, ids_off:, scale_off: nil, accum: false, qx: 0)
        params = [info[:offset], x, out, rows, info[:cols], QTYPE_IDS.fetch(info[:type]),
                  info[:row_bytes], info[:expert_stride_bytes], k, bits(1.0), accum ? 1 : 0,
                  ids_off, scale_off || 0, @tables_offset, qx, 1]
        if rows <= 4096
          s.emit('quant_matvec_tiled', params, rows)
        else
          s.emit('quant_matvec', params, (rows + 63) / 64)
        end
      end

      # Mixing of residual/loop blocks: out is [n_queries][s.rows][EMBED].
      def mix(s, states, query_offset, n_queries)
        raise ArgumentError, 'mix takes at most 5 states' if states.size > 5
        rows = s.rows
        offs = states + [0] * (5 - states.size)
        out = s.alloc(n_queries * rows * EMBED)
        s.emit('mix', [offs[0], offs[1], offs[2], offs[3], offs[4], states.size, query_offset,
                       n_queries, out, bits(EPS_MIX), EMBED, rows], rows * n_queries)
        out
      end

      # The loop control of one gate: two RMSNorms (rmsnorm2), the down matvec
      # (64 x 2·EMBED) and the fused gain/forget/apply (control_gf). Three
      # dispatches instead of six when the tensors are F32; the values match the
      # per-matvec path to float32 rounding (~1e-7, see INKLING2.md lesson 19).
      # CITRON_OLD_CONTROL=1 keeps the six-dispatch path for A/B.
      def control(s, cur, msg, phys, ctrl)
        rows = s.rows
        down_info = layer_tensor(phys, "loop_#{ctrl}_ctrl_down.weight")
        gain_info = layer_tensor(phys, "loop_#{ctrl}_ctrl_gain.weight")
        forget_info = layer_tensor(phys, "loop_#{ctrl}_ctrl_forget.weight")
        fused = [down_info, gain_info, forget_info].all? { |i| i[:type] == 'F32' } &&
                ENV['CITRON_OLD_CONTROL'].to_s.empty?
        gate = s.alloc(rows * 2 * EMBED)
        out = s.alloc(rows * EMBED)
        if fused
          s.emit('rmsnorm2', [cur, msg, gate, EMBED, bits(EPS_MIX)], rows)
          down = matvec(s, down_info, gate, rows: 64, cols: 2 * EMBED)
          s.emit('control_gf', [cur, msg, down, gain_info[:offset], forget_info[:offset], out, rows, EMBED],
                 rows * EMBED)
          return out
        end
        s.emit('rmsnorm', [cur, gate, 0, EMBED, bits(EPS_MIX), 2 * EMBED], rows)
        s.emit('rmsnorm', [msg, gate + EMBED, 0, EMBED, bits(EPS_MIX), 2 * EMBED], rows)
        down = matvec(s, down_info, gate, rows: 64, cols: 2 * EMBED)
        gain = matvec(s, gain_info, down, rows: EMBED, cols: 64)
        forget = matvec(s, forget_info, down, rows: EMBED, cols: 64)
        s.emit('control_apply', [cur, msg, gain, forget, out, rows * EMBED], (rows * EMBED + 63) / 64)
        out
      end

      # Causal short-conv of one buffer. The kernel fuses three things that used
      # to be separate dispatches (all bit-identical):
      # - add: offset of the residual buffer summed into the conv result (the
      #   attention and FFN residuals, was add_scaled);
      # - combine: [weights, jobs, n_used] of the MoE output to weight-sum into
      #   `cur` before the conv (was moe_combine);
      # - pair: [info_b, cur_b, dyn_b, out_b] of a second conv over the same
      #   state slot at ch_offset + channels (the attention k/v pair, one
      #   dispatch for both).
      def conv(s, cur, info, slot, ch_offset:, channels:, dyn: 0, n_heads: 0, inv: INV5, out: nil, add: 0,
               combine: nil, pair: nil, state: 0)
        rows = s.rows
        out ||= s.alloc(rows * channels)
        cur_b = out_b = weight_b = dyn_b = 0
        groups = (channels + 63) / 64
        if pair
          raise ArgumentError, 'conv pair cannot combine' if combine
          info_b, cur_b, dyn_b, out_b = pair
          weight_b = info_b[:offset]
          groups = (channels * 2 + 63) / 64
        end
        combw = 0
        if combine
          weights, jobs, n_used = combine
          raise ArgumentError, "combine expects n_used #{N_USED}, got #{n_used}" unless n_used == N_USED
          cur = jobs
          combw = weights
        end
        s.emit('conv', [cur, out, info[:offset], @conv_base.fetch(state).fetch(slot), ch_offset, channels, dyn, n_heads,
                        bits(inv), rows, add, cur_b, weight_b, dyn_b, out_b, combw], groups)
        out
      end

      # The MoE working buffers of a batched schedule, shared by its layers.
      def allocate_moe_scratch(s, rows)
        jobs = rows * N_USED
        {
          order: s.alloc(N_EXPERT * rows),
          counts: s.alloc(N_EXPERT),
          act: s.alloc(jobs * N_FF),
          down: s.alloc(jobs * EMBED)
        }
      end

      # Batched routed MoE: jobs (row * 8 + slot) are grouped by expert, each
      # expert's weights read once per tile of its jobs. Decode (one token) knows
      # the 8 expert ids directly, so the kernels run one workgroup per
      # (output row, job slot) with the ids array in place of the job order
      # (no moe_plan, one dispatch for gate/up and one for down).
      def moe_batch(s, ffn_norm, ids, phys, rows, scratch)
        gate_up_info = layer_tensor(phys, 'ffn_gate_up_exps.weight')
        down_info = layer_tensor(phys, 'ffn_down_exps.weight')
        jobs = rows * N_USED
        beta = bits(@model.arch('activation.situ_beta'))
        lb = bits(@model.arch('activation.situ_linear_beta'))
        qx_norm = fast_quant?(gate_up_info) ? quantize_input(s, ffn_norm, EMBED) : 0
        decode = rows == 1 && qx_norm.positive? && fast_quant?(down_info)
        # Batched rows with the integer path use the cooperative-matrix tiles
        # (64 rows x 32 jobs per workgroup, one workgroup per (row tile,
        # expert)); decode keeps the per-(row, job) chunk kernels.
        wmma = !decode && rows >= 16 && @matrix_cores && qx_norm.positive? && fast_quant?(down_info)
        s.emit('moe_plan', [ids, scratch[:counts], scratch[:order], jobs, rows], N_EXPERT) unless decode
        order = decode ? ids : scratch[:order]
        s.emit(wmma ? 'moe_gate_up_situ_wmma' : 'moe_gate_up_situ',
               [gate_up_info[:offset], ffn_norm, scratch[:act], N_FF, gate_up_info[:cols],
                QTYPE_IDS.fetch(gate_up_info[:type]), gate_up_info[:row_bytes],
                gate_up_info[:expert_stride_bytes], order, scratch[:counts],
                @tables_offset, beta, lb, rows, N_USED, qx_norm],
               decode ? N_FF * N_USED : (wmma ? (N_FF / 64) * N_EXPERT : N_FF))
        qx_act = fast_quant?(down_info) ? quantize_rows(s, scratch[:act], N_FF, jobs) : 0
        s.emit(wmma ? 'moe_down_wmma' : 'moe_down',
               [down_info[:offset], scratch[:act], scratch[:down], EMBED, down_info[:cols],
                QTYPE_IDS.fetch(down_info[:type]), down_info[:row_bytes], down_info[:expert_stride_bytes],
                order, scratch[:counts], @tables_offset, rows, qx_act],
               decode ? (EMBED / 2) * N_USED : (wmma ? (EMBED / 64) * N_EXPERT : EMBED / 2))
      end

      # Emits the attention input projections as fused quant_matvec_list
      # dispatches, one per group of tensors that read the same activation row.
      # The output buffers are allocated in the original projection order so
      # the arena layout does not drift from the per-matvec path.
      def attn_projections(s, phys, swa, loop_ctx, inputs)
        return attn_projections_single(s, phys, swa, loop_ctx, inputs) unless ENV['CITRON_NO_LIST'].to_s.empty?
        kind = swa ? (loop_ctx ? :swa_loop : :swa) : :global
        rows = s.rows
        outs = ATTN_JOBS.fetch(kind).map { |key, name, idx| [key, name, idx, layer_tensor(phys, name)] }
        outs.each { |o| o << s.alloc(rows * o[3][:rows]) }
        out = {}
        wmma = rows >= 16 && @matrix_cores
        outs.group_by { |o| o[2] }.sort.each do |input_idx, list|
          x = inputs[input_idx]
          qx = list.any? { |o| fast_quant?(o[3]) } ? quantize_input(s, x, EMBED) : 0
          if wmma && qx.positive?
            # Integer jobs on the cooperative-matrix list kernel (64 rows x 32
            # tokens per workgroup), the scalar/F16/BF16 jobs on the list
            # kernel's scalar path.
            base, count, tiles, keys = @fusion_wmma.fetch([phys, kind, input_idx])
            if count.positive?
              offs = keys.map { |k| list.find { |o| o[0] == k }[4] }
              params = [x, qx, @tables_offset, @desc_offset, base, count, EMBED, rows] + offs
              s.emit('quant_matvec_list_wmma', params, tiles * ((rows + 31) / 32))
            end
            sbase, scount, stotal, skeys = @fusion_scalar.fetch([phys, kind, input_idx])
            if scount.positive?
              soffs = skeys.map { |k| list.find { |o| o[0] == k }[4] }
              params = [x, qx, @tables_offset, @desc_offset, sbase, scount, EMBED, rows] + soffs
              s.emit('quant_matvec_list', params, stotal)
            end
          else
            base, count, total = @fusion.fetch([phys, kind, input_idx])
            params = [x, qx, @tables_offset, @desc_offset, base, count, EMBED, rows] + list.map { |o| o[4] }
            s.emit('quant_matvec_list', params, total)
          end
          list.each { |o| out[o[0]] = o[4] }
        end
        out
      end

      # Fallback: one matvec dispatch per attention projection (A/B validation
      # with CITRON_NO_LIST=1).
      def attn_projections_single(s, phys, swa, loop_ctx, inputs)
        kind = swa ? (loop_ctx ? :swa_loop : :swa) : :global
        out = {}
        ATTN_JOBS.fetch(kind).each do |key, name, input_idx|
          out[key] = matvec(s, layer_tensor(phys, name), inputs[input_idx])
        end
        out
      end

      # Shaders of the KV layout selected for this graph: the F16 baseline or
      # the Q8_0 variants (same sources compiled with -DKV_Q8_0).
      def attn_prep_shader
        base = @kv_type == KVLayout::Q8_0 ? 'attn_prep_q8' : 'attn_prep'
        @hadamard ? "#{base}_had" : base
      end

      def attn_split_shader
        @kv_type == KVLayout::Q8_0 ? 'attn_split_q8' : 'attn_split'
      end

      def build_layer(s, phys, slot, cur, blocks, loop_ctx, last, moe_scratch, state = 0)
        rows = s.rows
        mark = s.words
        # The layer's output survives to the next layer; its temporaries are
        # released when the layer ends (the next layer reuses their arena).
        out = last ? s.out_offset : s.alloc(rows * EMBED)
        held = s.words
        s.qx_cache.clear
        swa = @model.swa_physical?(phys)
        inp_sa = cur
        if phys.positive?
          query = layer_tensor(phys, 'attn_res_query.weight')
          n_queries = swa ? 1 : 3
          mixed = mix(s, blocks + [cur], query[:offset], n_queries)
          att_in = [0, 1, 2].map { |j| mixed + (swa ? 0 : j) * rows * EMBED }
        else
          att_in = [cur, cur, cur]
        end
        ffn_msg = nil
        if loop_ctx
          query = layer_tensor(phys, 'loop_msg_query.weight')
          messages = mix(s, [loop_ctx[:bank], loop_ctx[:passout]], query[:offset], 4)
          att_in = %w[q k v].each_with_index.map { |ctrl, j| control(s, att_in[j], messages + j * rows * EMBED, phys, ctrl) }
          ffn_msg = messages + 3 * rows * EMBED
        end
        q_quant = fast_quant?(layer_tensor(phys, 'attn_q.weight'))
        if swa
          if loop_ctx
            inputs = att_in.map { |x| rmsnorm(s, x, n: EMBED, rows: rows, weight: layer_tensor(phys, 'attn_norm.weight')[:offset], quant: q_quant) }
          else
            norm = rmsnorm(s, att_in[0], n: EMBED, rows: rows, weight: layer_tensor(phys, 'attn_norm.weight')[:offset], quant: q_quant)
            inputs = [norm, norm, norm]
          end
        else
          inputs = [
            rmsnorm(s, att_in[0], n: EMBED, rows: rows, weight: layer_tensor(phys, 'attn_q_inp_norm.weight')[:offset], quant: q_quant),
            rmsnorm(s, att_in[1], n: EMBED, rows: rows, weight: layer_tensor(phys, 'attn_k_inp_norm.weight')[:offset], quant: fast_quant?(layer_tensor(phys, 'attn_k.weight'))),
            rmsnorm(s, att_in[2], n: EMBED, rows: rows, weight: layer_tensor(phys, 'attn_v_inp_norm.weight')[:offset], quant: fast_quant?(layer_tensor(phys, 'attn_v.weight')))
          ]
        end
        proj = attn_projections(s, phys, swa, loop_ctx, inputs)
        qraw = proj.fetch('q')
        kraw = proj.fetch('k')
        vraw = proj.fetch('v')
        rraw = proj.fetch('rel')
        gate_proj = proj.fetch('gate')
        sinks = proj.fetch('sink')
        dyn_k = proj.fetch('dyn_k', 0)
        dyn_v = proj.fetch('dyn_v', 0)
        inv = swa ? INV5 : INV9
        kconv = s.alloc(rows * N_KV)
        vconv = s.alloc(rows * N_KV)
        conv(s, kraw, layer_tensor(phys, 'attn_k_conv.weight'), slot, ch_offset: 0, channels: N_KV,
             dyn: dyn_k, n_heads: swa ? 0 : N_HEAD_KV, inv: inv, out: kconv,
             pair: [layer_tensor(phys, 'attn_v_conv.weight'), vraw, dyn_v, vconv], state: state)

        tau_off = swa ? 0 : @slot_offset[:tau]
        qk_clip = @model.arch('attention.qk_clip')
        rel_clip = @model.arch('attention.relative_clip')
        kv_base = @kv_base.fetch(state).fetch(slot)
        ring = @kv_ring.fetch(slot)
        cap = @kv_cap.fetch(slot)
        pos = @slot_offset[:pos]
        # attn_prep fuses the three L2 clips, the value RMSNorm and the K/V
        # ring store (the old l2clip x3 + rmsnorm + kv_store dispatches). The
        # shader variant writes F16 or Q8_0 according to @kv_type. It derives
        # the ring size from tau_off (SWA: no tau, ring RING; global: tau and
        # a linear cache), so keep both in sync with @kv_ring.
        raise 'attn_prep expects ring RING iff no tau' if (ring.zero? == tau_off.zero?)
        qclip = s.alloc(rows * N_HEAD * HEAD_DIM)
        kclip = s.alloc(rows * N_HEAD_KV * HEAD_DIM)
        vnorm = s.alloc(rows * N_HEAD_KV * HEAD_DIM)
        rclip = s.alloc(rows * N_HEAD * N_REL)
        s.emit(attn_prep_shader, [qraw, qclip, layer_tensor(phys, 'attn_q_clip.weight')[:offset],
                             kconv, kclip, vconv, vnorm,
                             rraw, rclip, layer_tensor(phys, 'attn_rel_clip.weight')[:offset],
                             kv_base, pos, bits(qk_clip), bits(rel_clip), tau_off,
                             bits(@model.arch('attention.layer_norm_rms_epsilon'))], rows * ATTN_PREP_TASKS)

        if rows == 1
          s.marks["Qcur-#{slot}"] = [qclip, N_HEAD * HEAD_DIM]
          s.marks["Kcur-#{slot}"] = [kclip, N_KV]
          s.marks["Vcur-#{slot}"] = [vnorm, N_KV]
          s.marks["Rcur-#{slot}"] = [rclip, N_REL * N_HEAD]
        end
        # attn_split + attn_combine: the attention output is gated and
        # quantized (the old sigmoid_mul_q dispatch) inside attn_combine, so
        # the attn_output matvec reads the cached activation. Decode spreads
        # the key blocks over ATTN_SPLITS workgroups per head (the single
        # workgroup per head was latency bound at contexts above ~1k keys);
        # batched rows (parallel over the rows) use one split, where the split
        # arithmetic is bit-identical to the pre-split kernel.
        gated = s.alloc(rows * N_HEAD * HEAD_DIM)
        attn_out_info = layer_tensor(phys, 'attn_output.weight')
        qx = 0
        if fast_quant?(attn_out_info)
          qx_blocks = (N_HEAD * HEAD_DIM) / 32
          qx = s.alloc(rows * qx_blocks * 10)
          s.qx_cache[gated] = qx
        end
        n_split = rows == 1 ? ATTN_SPLITS : 1
        partials = s.alloc(rows * N_HEAD * n_split * ATTN_PART_WORDS)
        s.emit(attn_split_shader, [qclip, rclip, layer_tensor(phys, 'attn_rel_bias.weight')[:offset], sinks,
                              kv_base, pos, ring, N_HEAD, N_HEAD_KV, HEAD_DIM, RING, N_REL,
                              n_split, partials], rows * N_HEAD * n_split)
        s.emit('attn_combine', [partials, n_split, N_HEAD, HEAD_DIM, gate_proj, gated, qx], rows * N_HEAD)
        wo = matvec(s, attn_out_info, gated, rows: EMBED)
        # The attention residual is the conv's fused add: the conv writes the
        # final `cur` (residual sum) directly, or the block state is pushed
        # when this layer opens a new residual block.
        boundary = (phys % @model.arch('attn_res.block_size')).zero?
        blocks << inp_sa if boundary
        cur = s.alloc(rows * EMBED)
        conv(s, wo, layer_tensor(phys, 'attn_post_conv.weight'), slot, ch_offset: 2 * N_KV,
             channels: EMBED, inv: INV5, out: cur, add: boundary ? 0 : inp_sa, state: state)
        s.marks["attn_out-#{slot}"] = [cur, EMBED] if rows == 1

        ffn_inp = cur
        s.marks["ffn_inp-#{slot}"] = [ffn_inp, EMBED] if rows == 1
        query = layer_tensor(phys, 'ffn_res_query.weight')
        ffn_mixed = mix(s, blocks + [cur], query[:offset], 1)
        ffn_in = loop_ctx ? control(s, ffn_mixed, ffn_msg, phys, 'ffn') : ffn_mixed
        ffn_norm = rmsnorm(s, ffn_in, n: EMBED, rows: rows, weight: layer_tensor(phys, 'ffn_norm.weight')[:offset],
                           quant: fast_quant?(layer_tensor(phys, 'ffn_gate_up_exps.weight')))

        router = matvec(s, layer_tensor(phys, 'ffn_gate_inp.weight'), ffn_norm, rows: N_EXPERT, cols: EMBED)
        s.marks["ffn_moe_logits-#{slot}"] = [router, N_EXPERT] if rows == 1
        bias_name = "blk.#{phys}.exp_probs_b.bias"
        bias = @tensors.key?(bias_name) ? @tensors[bias_name][:offset] : 0
        ids = s.alloc(rows * N_USED)
        weights = s.alloc(rows * N_USED)
        s.emit('router_topk', [router, bias, ids, weights, N_EXPERT, N_USED,
                               bits(@model.arch('expert_weights_scale')), bits(ZERO_EXPERT_EPS)], rows)
        beta = bits(@model.arch('activation.situ_beta'))
        lb = bits(@model.arch('activation.situ_linear_beta'))
        # The grouped MoE kernel serves decode too: one dispatch for the gate/up
        # projection and one for down instead of 16 per-expert dispatches (the
        # decode path used to emit 8x[gate_up, situ, quantize_x, down] = 32
        # dispatches per layer execution, ~1300 per token). The weighted sum of
        # the 8 expert outputs is fused into the ffn post conv's `cur`
        # (`combine`), so there is no moe_combine dispatch and no intermediate
        # [rows * EMBED] buffer to mark as ffn_moe_out.
        moe_batch(s, ffn_norm, ids, phys, rows, moe_scratch)
        ffn_conv = conv(s, 0, layer_tensor(phys, 'ffn_post_conv.weight'), slot, ch_offset: 2 * N_KV + EMBED,
                        channels: EMBED, inv: INV5, out: out, add: ffn_inp,
                        combine: [weights, moe_scratch[:down], N_USED], state: state)
        s.marks["ffn_out-#{slot}"] = [out, EMBED] if rows == 1
        s.marks["l_out-#{slot}"] = [out, EMBED] if rows == 1
        s.release(held) unless @keep_temporaries
        out
      end

      def build_head(s, taps_only: false)
        rows = s.rows
        states = %i[b0 b6 b12 b18 hidden].map { |key| @slot_offset.fetch(key) }
        query = tensor('output_res_query.weight')
        mixed = mix(s, states, query[:offset], 1)
        normed = rmsnorm(s, mixed, n: EMBED, rows: rows, weight: tensor('output_norm.weight')[:offset],
                         quant: fast_quant?(tensor('output.weight')))
        capture_tap(s, 48, normed, rows)
        return if taps_only
        s.marks['result_norm'] = [normed, EMBED] if rows == 1
        logits = matvec(s, tensor('output.weight'), normed)
        cap = bits(@model.arch('final_logit_softcapping'))
        total = rows * @output_words
        s.emit('softcap', [logits, @output_offset, total, cap], (total + 63) / 64)
        s.marks['result_output'] = [@output_offset, @output_words] if rows == 1
        if rows > 1 && rows <= 8
          s.emit('argmax_rows', [@output_offset, @argmax_offset, @output_words], rows)
          s.extra_outputs << [@argmax_offset * 4, 8 * 4]
        end
      end

      def shader_path(name)
        sub = @matrix_layout == 2 && MATRIX_SHADERS.include?(name) ? 'rdna4/' : ''
        File.join(ROOT, "build/inkling2/#{sub}#{name}.spv")
      end

      def create_context
        binaries = SHADERS.map { |name| File.binread(shader_path(name)) }
        # Timers for per-dispatch GPU timestamps (CITRI_PROFILE=1 for decode,
        # CITRI_PROFILE_PROMPT=1 for every schedule; see §8 of INKLING2.md).
        profiling = ENV['CITRI_PROFILE_PROMPT'].to_s.empty? && ENV['CITRI_PROFILE'].to_s.empty? ? 0 : 1
        @ctx = Compute.create(@bytes, binaries[0], @parent, profiling, 0, 0, 0, @gpu_index)
        @kernels = {SHADERS[0] => 0}
        SHADERS.drop(1).each_with_index do |name, i|
          code = binaries[i + 1]
          if MATRIX_SHADERS.include?(name)
            Compute.check(Compute.add_matrix_kernel(@ctx, code, code.bytesize, 0))
          else
            Compute.check(Compute.add_kernel(@ctx, code, code.bytesize))
          end
          @kernels[name] = i + 1
        end
      end

      def load_weights
        buffer = Compute.mapped(@ctx)
        buffer[@tables_offset * 4, @tables.bytesize] = @tables
        buffer[@desc_offset * 4, @desc.bytesize] = @desc if @desc.bytesize.positive?
        File.open(@model.path, 'rb') do |io|
          @tensors.each_value do |info|
            Weights.copy(io, info[:tensor], buffer, info[:offset] * 4, info[:bytes])
          end
        end
      end

      def zero_state
        buffer = Compute.mapped(@ctx)
        @state_ranges_all.flatten(1).each { |offset, words| buffer[offset * 4, words * 4] = "\0" * (words * 4) }
      end

      def record_schedules
        capture_ranges = @capture_marks.values.map { |_, off, words| [off * 4, words * 4] }.uniq
        # The prompt cache copies the conv state and the K/V through the host
        # staging buffer, so those ranges stay mapped after compact_staging.
        extra = @state_ranges_all.flatten(1).map { |off, words| [off * 4, words * 4] }
        extra << [@kv_scratch[0] * 4, @kv_scratch[1] * 4] if @kv_scratch
        tap_ranges = @tap_offsets.values.map { |off| [off * 4, @max_rows * EMBED * 4] }
        ranges = (@input_staging_ranges + @output_staging_ranges + capture_ranges + extra + tap_ranges).uniq.sort_by(&:first)
        Compute.check(Compute.compact_staging(@ctx, ranges.flatten.pack('Q*'), ranges.size))
        @schedules.each do |mode, s|
          if Compute::Mode.reset?(mode)
            Compute.check(Compute.begin_extra(@ctx, mode))
            s.ops.each do |name, params, groups|
              Compute.record(@ctx, @kernels.fetch(name), params.pack('L16'), groups)
            end
            Compute.check(Compute.finish(@ctx))
          else
            record_schedule(mode, s)
          end
        end
        @slots.times do |state|
          if @state_ranges_all[state].any?
            Compute.record_state_transfers(@ctx, @state_ranges_all[state],
                                           modes: [[Compute::Mode.state_out(slot: state), :output],
                                                   [Compute::Mode.state_in(slot: state), :input]])
          end
          if @verify_ranges_all[state].any?
            Compute.record_state_transfers(@ctx, @verify_ranges_all[state],
                                           modes: [[Compute::Mode.state_out(slot: state, verify: true), :output],
                                                   [Compute::Mode.state_in(slot: state, verify: true), :input]])
          end
        end
      end

      def record_schedule(mode, s)
        # begin_prompt names the schedule to profile when CITRI_PROFILE_PROMPT
        # is set (otherwise it is begin_extra); for decode it only sets the
        # profile mode of the initial command buffer.
        Compute.check(Compute.begin_prompt(@ctx, mode))
        pass = (Compute::Mode.subtype(mode) % Compute::Mode::SLOT_STRIDE) / Compute::Mode::PASS_STRIDE
        s.links.each do |dst, source, port, bytes|
          if port.is_a?(Array) && port[0] == :input
            from = source.slot_offset_of(port[1]) * 4
          else
            delta = port.is_a?(Array) ? port[1] : 0
            from = source.output_offset_for(pass + delta) * 4
          end
          Compute.link(@ctx, source.ctx, dst, from, bytes)
        end
        Compute.inputs(@ctx, s.input_ranges) unless s.input_ranges.empty?
        s.ops.each do |name, params, groups|
          if name == :copy
            Compute.link(@ctx, @ctx, params[0], params[1], params[2])
          else
            Compute.record(@ctx, @kernels.fetch(name), params.pack('L16'), groups)
          end
        end
        Compute.output(@ctx, s.output_range[0], s.output_range[1]) if s.output_range
        s.extra_outputs.each { |off, bytes| Compute.output(@ctx, off, bytes) } if s.extra_outputs
        s.tap_outputs.each { |off, bytes| Compute.output(@ctx, off, bytes) }
        @capture_marks.each_value do |m, off, words|
          Compute.output(@ctx, off * 4, words * 4) if m == mode
        end
        Compute.check(Compute.finish(@ctx))
      end
    end

    attr_reader :model, :capacity, :embedding, :last_segments, :batch, :slots
    # The vision encoder of requests with images (Images): negative token IDs
    # are image tokens whose input rows come from it (see input_hidden_rows).
    attr_accessor :images

    def initialize(model, capacity: 2048, gpu_index: nil, batch: 1, kv_type: KVLayout::F16, hadamard: nil, taps: [], slots: 1)
      raise ArgumentError, "batch must be a power of two up to #{MAX_BATCH}, not #{batch}" unless batch.positive? && batch <= MAX_BATCH && (batch & (batch - 1)).zero?
      unless slots.is_a?(Integer) && slots.between?(1, Compute::Mode::MAX_SLOTS)
        raise ArgumentError, "slots must be an integer in 1...#{Compute::Mode::MAX_SLOTS}, not #{slots.inspect}"
      end
      @model = model
      @slots = slots
      @capacity = capacity
      @batch = batch
      @target_taps = taps.map(&:to_i).uniq.sort
      unless @target_taps.all? { |v| v >= 0 && v <= model.slot_count }
        raise ArgumentError, "taps #{@target_taps.inspect} exceed model visits 0..#{model.slot_count}"
      end
      @kv_type = KVLayout.normalize(kv_type)
      @kv_words = KVLayout.words_per_position(@kv_type)
      # Hadamard nas camadas globais: default ligada no KV Q8_0 (onde doma os
      # outliers) e desligada no F16 para preservar o baseline bit a bit;
      # CITRI_NO_HADAMARD=1 desliga (A/B) e CITRI_HADAMARD=1 liga em F16.
      @hadamard = if hadamard.nil?
                    if ENV['CITRI_NO_HADAMARD'].to_s == '1' then false
                    elsif ENV['CITRI_HADAMARD'].to_s == '1' then true
                    else @kv_type == KVLayout::Q8_0
                    end
                  else
                    !!hadamard
                  end
      @decode_links = ENV['CITRON_NO_LINKS'].to_s.empty?
      # Cooperative-matrix layout of the device (0 none, 1 gfx11, 2 gfx12):
      # decided before the schedules are built, since they choose the kernels.
      @matrix_layout = Compute.probe_matrix_layout(gpu_index)
      @matrix_cores = @matrix_layout != 0
      @embedding = Embedding.new(model)
      @pre_a = Group.new(model, layers: [0, 1, 2, 3, 4], initial_blocks: [], pass_slots: [[0, 1, 2, 3, 4]],
                         capacity: capacity, max_rows: batch, kv_type: @kv_type, hadamard: @hadamard, taps: @target_taps, slots: @slots)
      @pre_b = Group.new(model, layers: [5], initial_blocks: [:b0], pass_slots: [[5]],
                         capacity: capacity, max_rows: batch, kv_type: @kv_type, hadamard: @hadamard, taps: @target_taps, slots: @slots)
      @core_a1 = Group.new(model, layers: [6, 7, 8], initial_blocks: [:b0],
                           pass_slots: [[6, 7, 8], [24, 25, 26], [36, 37, 38]],
                           capacity: capacity, max_rows: batch, kv_type: @kv_type, hadamard: @hadamard, taps: @target_taps, slots: @slots)
      @core_a2 = Group.new(model, layers: [9, 10], initial_blocks: %i[b0 b6],
                           pass_slots: [[9, 10], [27, 28], [39, 40]],
                           capacity: capacity, max_rows: batch, kv_type: @kv_type, hadamard: @hadamard, taps: @target_taps, slots: @slots)
      @core_a3 = Group.new(model, layers: [11], initial_blocks: %i[b0 b6],
                           pass_slots: [[11], [29], [41]],
                           capacity: capacity, max_rows: batch, alt_output: true, kv_type: @kv_type, hadamard: @hadamard, taps: @target_taps, slots: @slots)
      @core_b1 = Group.new(model, layers: [12, 13, 14], initial_blocks: %i[b0 b6],
                           pass_slots: [[12, 13, 14], [30, 31, 32], [42, 43, 44]],
                           capacity: capacity, max_rows: batch, kv_type: @kv_type, hadamard: @hadamard, taps: @target_taps, slots: @slots)
      @core_b2 = Group.new(model, layers: [15, 16], initial_blocks: %i[b0 b6 b12],
                           pass_slots: [[15, 16], [33, 34], [45, 46]],
                           capacity: capacity, max_rows: batch, kv_type: @kv_type, hadamard: @hadamard, taps: @target_taps, slots: @slots)
      @core_b3 = Group.new(model, layers: [17], initial_blocks: %i[b0 b6 b12],
                           pass_slots: [[17], [35], [47]],
                           capacity: capacity, max_rows: batch, alt_output: true, kv_type: @kv_type, hadamard: @hadamard, taps: @target_taps, slots: @slots)
      @suffix1 = Group.new(model, layers: [18, 19], initial_blocks: %i[b0 b6 b12],
                           pass_slots: [[18, 19]], capacity: capacity, max_rows: batch, kv_type: @kv_type, hadamard: @hadamard, taps: @target_taps, slots: @slots)
      @suffix2 = Group.new(model, layers: [20, 21], initial_blocks: %i[b0 b6 b12 b18],
                           pass_slots: [[20, 21]], capacity: capacity, max_rows: batch, kv_type: @kv_type, hadamard: @hadamard, taps: @target_taps, slots: @slots)
      @suffix3 = Group.new(model, layers: [22, 23], initial_blocks: %i[b0 b6 b12 b18],
                           pass_slots: [[22, 23]], capacity: capacity, max_rows: batch, kv_type: @kv_type, hadamard: @hadamard, taps: @target_taps, slots: @slots)
      @head = Group.new(model, layers: [], initial_blocks: [], pass_slots: [[]], capacity: capacity,
                        head: true, max_rows: batch, inputs: %i[hidden b0 b6 b12 b18], kv_type: @kv_type, hadamard: @hadamard, taps: @target_taps, slots: @slots)
      @groups = [@pre_a, @pre_b, @core_a1, @core_a2, @core_a3, @core_b1, @core_b2, @core_b3,
                 @suffix1, @suffix2, @suffix3, @head]
      wire_links
      @pre_a.prepare!(gpu_index: gpu_index)
      @groups[1..].each { |group| group.prepare!(gpu_index: gpu_index, parent: @pre_a.ctx) }
      @groups.each(&:upload!)
      @groups.each(&:record!)
      @last_segments = {}
      @tap_groups = {}
      @groups.each { |g| g.instance_variable_get(:@tap_offsets).each_key { |v| @tap_groups[v] = g } }
      @pending_verify = {}
      # The groups holding prompt-cache state (all but the head) and the global
      # attention slots, in slot order.
      @state_groups = @groups.select { |g| g.state_ranges(0).any? }
      @verify_groups = @groups.select { |g| g.verify_ranges(0).any? }
      @global_kv_slots = @state_groups.flat_map { |g| g.global_kv(0).keys.map { |slot| [g, slot] } }
      @global_kv_slots.sort_by! { |_, slot| slot }
    end

    # Copies inputs between groups on the device, for the decode and for the
    # batched prefill: b0, pos and tau start at the first group's input slots,
    # the residual blocks and loop feedback come from the groups that produce
    # them (the previous loop pass from a group's alternate output slot), and
    # the hidden state chains along (the head closes the decode chain).
    def wire_links
      sources = {
        b0: [@pre_a, [:input, :hidden]],
        b6: [@pre_b, :output],
        b12: [@core_a3, [:output, 0]],
        b18: [@core_b3, [:output, 0]],
        bank: [@core_a3, [:output, -1]],
        passout: [@core_b3, [:output, -1]],
        pos: [@pre_a, [:input, :pos]],
        tau: [@pre_a, [:input, :tau]]
      }
      previous = {
        @pre_b => @pre_a, @core_a1 => @pre_b, @core_a2 => @core_a1, @core_a3 => @core_a2,
        @core_b1 => @core_a3, @core_b2 => @core_b1, @core_b3 => @core_b2,
        @suffix1 => @core_b3, @suffix2 => @suffix1, @suffix3 => @suffix2
      }
      previous.each do |group, prev|
        group.link(:hidden, prev, :output)
        sources.each { |name, (source, port)| group.link(name, source, port) }
      end
      # The suffix runs after the last loop pass (pass 2, the main output).
      @suffix1.link(:hidden, @core_b3, [:output, 2])
      @suffix1.link(:b12, @core_a3, [:output, 2])
      @suffix2.link(:b12, @core_a3, [:output, 2])
      @suffix2.link(:b18, @core_b3, [:output, 2])
      @suffix3.link(:b12, @core_a3, [:output, 2])
      @suffix3.link(:b18, @core_b3, [:output, 2])
      # The head runs only on the decode path (pass 0, after the last pass of
      # the core), so it reads the pass 2 blocks and the suffix's last output.
      @head.link(:hidden, @suffix3, :output)
      @head.link(:b0, @pre_a, [:input, :hidden])
      @head.link(:b6, @pre_b, :output)
      @head.link(:b12, @core_a3, [:output, 2])
      @head.link(:b18, @core_b3, [:output, 2])
      @head.link(:pos, @pre_a, [:input, :pos])
      @head.link(:tau, @pre_a, [:input, :tau])
    end

    def bits(value) = Graph.bits(value)

    # Hidden-input row of one token: text tokens are looked up in the CPU
    # embedding table and normalized (token_embd_norm); negative IDs are image
    # tokens whose rows come from the vision projector already in the residual
    # width (not normalized again, as llama.cpp does for encoded image
    # embeddings: "do not normalize raw embeddings input").
    def input_hidden(token_id)
      return @embedding.lookup(token_id) unless token_id.negative?
      raise ArgumentError, 'image tokens need an image encoder' unless @images
      @images.row(token_id)
    end

    def input_hidden_rows(ids) = ids.map { |id| input_hidden(id) }.join

    def reset_state!(slot: nil)
      @groups.each { |g| g.reset_state!(slot: slot) }
    end

    # Bytes of the state that a checkpoint saves: the sliding-window K/V rings
    # (40 slots × 1024 positions × KVLayout.bytes_per_position; 160 MiB for
    # F16, 90 MiB for Q8_0) and the short-conv history of all 48 slots
    # (3 slices of 6656 channels each).
    def state_bytes = @state_groups.sum { |g| g.state_ranges(0).sum { |_, words| words * 4 } }

    # Copies the state of a resident conversation slot to host staging and
    # reads it back, one string per range.
    def snapshot_state(slot: 0)
      Compute.check(Compute.run_chain(@state_groups.map(&:ctx), @state_groups.size,
                                      Compute::Mode.state_out(slot: slot)))
      @state_groups.flat_map { |g| g.read_state(slot) }
    end

    # Verification rollback only needs the short-conv state: the SWA/global
    # K/V slots written by the verified block are position-indexed and get
    # overwritten by the replay/next tokens before they are read again.
    def snapshot_verify_state(slot: 0)
      Compute.check(Compute.run_chain(@verify_groups.map(&:ctx), @verify_groups.size,
                                      Compute::Mode.state_out(slot: slot, verify: true)))
      @verify_groups.flat_map { |g| g.read_verify_state(slot) }
    end

    def restore_verify_state(parts, slot: 0)
      index = 0
      @verify_groups.each do |group|
        count = group.verify_ranges(slot).size
        group.write_verify_state(parts && parts[index, count], slot)
        index += count
      end
      Compute.check(Compute.run_chain(@verify_groups.map(&:ctx), @verify_groups.size,
                                      Compute::Mode.state_in(slot: slot, verify: true)))
    end

    # Writes the parts (nil: zeros) and copies them to the device.
    def restore_state(parts, slot: 0)
      index = 0
      @state_groups.each do |group|
        count = group.state_ranges(slot).size
        group.write_state(parts && parts[index, count], slot)
        index += count
      end
      Compute.check(Compute.run_chain(@state_groups.map(&:ctx), @state_groups.size,
                                      Compute::Mode.state_in(slot: slot)))
    end

    # Bytes of the global-attention K/V that positions from...n occupy: one
    # KVLayout.bytes_per_position row per token per global slot (8 slots:
    # 32 KiB/token for F16, 18432 B/token for Q8_0).
    def kv_bytes(n) = @global_kv_slots.size * n * @kv_words * 4

    # Copies the global-attention K/V of positions from...n between the device
    # and kv: an array of strings (one per global slot, appended when reading)
    # or a session file, which holds each slot's whole prefix one after the
    # other. with stored_tokens, kv is written to the device.
    def transfer_kv(n, kv, stored_tokens = nil, from: 0, slot: 0)
      return if n <= from
      upload = !stored_tokens.nil?
      file = kv.is_a?(File)
      stride = @kv_words * 4
      count = n - from
      @global_kv_slots.each_with_index do |(group, phys), i|
        base = group.method(:kv_base).arity == 1 ? group.kv_base(phys) : group.kv_base(phys, slot)
        device = (base + from * @kv_words) * 4
        scratch, words = group.kv_scratch
        if file
          Compute.transfer_kv(group.ctx, device, scratch * 4, words * 4, count * stride, kv.fileno,
                              i * n * stride + from * stride, upload)
        elsif upload
          Compute.transfer_kv(group.ctx, device, scratch * 4, words * 4, count * stride, kv.fetch(i), nil, true)
        else
          kv << Compute.transfer_kv(group.ctx, device, scratch * 4, words * 4, count * stride, nil, nil, false)
        end
      end
      nil
    end

    def tau_bits(pos)
      floor = @model.arch('attention.log_scale_floor').to_f
      alpha = @model.arch('attention.log_scale_alpha').to_f
      ratio = (pos + 1).to_f / floor
      ratio = 1.0 if ratio < 1.0
      bits(1.0 + alpha * Math.log(ratio))
    end

    # Writes the inputs a group needs, runs its schedule and reads its output.
    def run_group(group, pass, rows, values, slot: 0)
      group.write_inputs(values)
      group.run(Compute::Mode.pass(pass, rows, slot: slot))
      group.read_output(rows)
    end

    def write_positions(rows, pos)
      pos_data = [pos].pack('L<')
      tau_data = rows.times.map { |r| tau_bits(pos + r) }.pack('L<*')
      @groups.each { |group| group.write_pos(pos_data, tau_data) if group.max_rows >= rows }
    end

    # One token through the whole graph: five submissions (prelude, three loop
    # passes of the core, suffix + head) with every intermediate state copied on
    # the device by the group links. Only the embedding, the positions and the
    # logits cross the host boundary. The loop segments are read from the host
    # staging after the last submission (the loop groups keep one output slot
    # per pass). CITRON_NO_LINKS=1 keeps the per-group host path for A/B.
    def decode_token(token_id, pos, slot: 0)
      raise ArgumentError, "position #{pos} exceeds KV capacity #{@capacity}" if pos >= @capacity && @capacity.positive?
      return decode_token_host(token_id, pos, slot: slot) unless @decode_links
      @pre_a.write_input(:hidden, input_hidden(token_id))
      write_positions(1, pos)
      Compute.check(Compute.run_chain([@pre_a, @pre_b].map(&:ctx), 2, Compute::Mode.pass(0, 1, slot: slot)))
      core = [@core_a1, @core_a2, @core_a3, @core_b1, @core_b2, @core_b3]
      3.times do |pass|
        Compute.check(Compute.run_chain(core.map(&:ctx), core.size, Compute::Mode.pass(pass, 1, slot: slot)))
      end
      tail = [@suffix1, @suffix2, @suffix3, @head]
      Compute.check(Compute.run_chain(tail.map(&:ctx), tail.size, Compute::Mode.pass(0, 1, slot: slot)))
      @last_segments = {
        prelude: @pre_b.read_output, pass0_a: @core_a3.read_output(1, pass: 0),
        pass0_b: @core_b3.read_output(1, pass: 0), pass1_a: @core_a3.read_output(1, pass: 1),
        pass1_b: @core_b3.read_output(1, pass: 1), pass2_a: @core_a3.read_output(1, pass: 2),
        pass2_b: @core_b3.read_output(1, pass: 2), suffix1: @suffix1.read_output,
        suffix2: @suffix2.read_output, final_hidden: @suffix3.read_output
      }
      @head.read_output
    end

    # Host-driven decode (CITRON_NO_LINKS=1): one submission per group, inputs
    # written and outputs read back per group.
    def decode_token_host(token_id, pos, slot: 0)
      hidden = input_hidden(token_id)
      write_positions(1, pos)
      h4 = run_group(@pre_a, 0, 1, hidden: hidden, slot: slot)
      h0 = run_group(@pre_b, 0, 1, hidden: h4, b0: hidden, slot: slot)
      segments = {prelude: h0}

      passes = []
      prev_b12 = nil
      prev_out = nil
      3.times do |pass|
        loop_in = pass.positive? ? {bank: prev_b12, passout: prev_out} : {}
        h8 = run_group(@core_a1, pass, 1, {hidden: h0, b0: hidden}.merge(loop_in), slot: slot)
        h10 = run_group(@core_a2, pass, 1, {hidden: h8, b0: hidden, b6: h0}.merge(loop_in), slot: slot)
        h11 = run_group(@core_a3, pass, 1, {hidden: h10, b0: hidden, b6: h0}.merge(loop_in), slot: slot)
        h14 = run_group(@core_b1, pass, 1, {hidden: h11, b0: hidden, b6: h0}.merge(loop_in), slot: slot)
        h16 = run_group(@core_b2, pass, 1, {hidden: h14, b0: hidden, b6: h0, b12: h11}.merge(loop_in), slot: slot)
        h17 = run_group(@core_b3, pass, 1, {hidden: h16, b0: hidden, b6: h0, b12: h11}.merge(loop_in), slot: slot)
        segments[:"pass#{pass}_a"] = h11
        segments[:"pass#{pass}_b"] = h17
        passes << [h11, h17]
        prev_b12 = h11
        prev_out = h17
      end

      b12_final, b18 = passes.last
      h19 = run_group(@suffix1, 0, 1, hidden: b18, b0: hidden, b6: h0, b12: b12_final, slot: slot)
      h21 = run_group(@suffix2, 0, 1, hidden: h19, b0: hidden, b6: h0, b12: b12_final, b18: b18, slot: slot)
      h23 = run_group(@suffix3, 0, 1, hidden: h21, b0: hidden, b6: h0, b12: b12_final, b18: b18, slot: slot)
      logits = run_group(@head, 0, 1, hidden: h23, b0: hidden, b6: h0, b12: b12_final, b18: b18, slot: slot)
      segments[:suffix1] = h19
      segments[:suffix2] = h21
      segments[:final_hidden] = h23
      @last_segments = segments
      logits
    end

    # Feeds tokens through the graph without their logits, in power-of-two
    # batches up to @batch (single leftover tokens take the decode schedule).
    # Yields [first position, rows] for each batch.
    def prefill(ids, pos, slot: 0)
      raise ArgumentError, "prompt exceeds context" if pos + ids.size > @capacity && @capacity.positive?
      index = 0
      while index < ids.size
        remaining = ids.size - index
        width = remaining < @batch ? remaining : @batch
        width = 1 << (width.bit_length - 1)
        if width == 1
          decode_token(ids[index], pos + index, slot: slot)
        else
          run_batch(ids[index, width], pos + index, width, slot: slot)
        end
        yield(pos + index, width) if block_given?
        index += width
      end
      nil
    end

    # One batched prefill step of a power-of-two width: one submission for the
    # prelude and each chain (the groups' links copy the hidden states, blocks
    # and loop feedback on the device), nothing read back to the host.
    def run_batch(ids, pos, width, slot: 0)
      emb = input_hidden_rows(ids)
      write_positions(width, pos)
      @pre_a.write_input(:hidden, emb)
      core = [@core_a1, @core_a2, @core_a3, @core_b1, @core_b2, @core_b3]
      suffix = [@suffix1, @suffix2, @suffix3]
      suffix << @head if @target_taps.include?(48)
      Compute.check(Compute.run_chain([@pre_a, @pre_b].map(&:ctx), 2, Compute::Mode.pass(0, width, slot: slot)))
      3.times do |pass|
        Compute.check(Compute.run_chain(core.map(&:ctx), core.size, Compute::Mode.pass(pass, width, slot: slot)))
      end
      Compute.check(Compute.run_chain(suffix.map(&:ctx), suffix.size, Compute::Mode.pass(0, width, slot: slot)))
      nil
    end

    # Reads the captured target features of the last run (rows positions) for
    # every requested target_layer_id visit.
    def read_taps(rows = 1)
      @tap_groups.each_with_object({}) do |(visit, group), out|
        off = group.instance_variable_get(:@tap_offsets).fetch(visit)
        out[visit] = Compute.read(group.ctx, off, rows * EMBED * 4)
      end
    end

    def taps_enabled? = !@target_taps.empty?
    def target_taps = @target_taps

    # Verification of a block of 2/4/8 ids in one batched target schedule;
    # returns one F32 logits string per input row (distribution after that
    # input). The pre-verify state is kept so commit_tokens can roll back a
    # rejected suffix.
    def verify_tokens(ids, pos, argmax: false, slot: 0)
      raise 'pending verification' if @pending_verify[slot]
      width = ids.size
      raise ArgumentError, "verification width must be 2, 4 or 8, not #{width}" unless [2, 4, 8].include?(width)
      raise ArgumentError, "verification width #{width} exceeds prefill batch #{@batch}" if width > @batch
      raise ArgumentError, "verification exceeds context" if pos + width > @capacity && @capacity.positive?
      snapshot = snapshot_verify_state(slot: slot)
      rows = run_verify_batch(ids, pos, width, argmax: argmax, slot: slot)
      @pending_verify[slot] = {ids: ids.dup, pos: pos, snapshot: snapshot}
      rows
    end

    def verify_tokens_argmax(ids, pos, slot: 0)
      verify_tokens(ids, pos, argmax: true, slot: slot)
    end

    def commit_tokens(count, slot: 0)
      pending = @pending_verify[slot] || raise(ArgumentError, 'no pending verification')
      unless count.is_a?(Integer) && count.between?(0, pending[:ids].size)
        raise ArgumentError, "invalid accepted count #{count.inspect}"
      end
      if count < pending[:ids].size
        restore_verify_state(pending[:snapshot], slot: slot)
        count.times { |i| decode_token(pending[:ids][i], pending[:pos] + i, slot: slot) }
      end
      @pending_verify.delete(slot)
      count
    end

    def run_verify_batch(ids, pos, width, argmax: false, slot: 0)
      emb = input_hidden_rows(ids)
      write_positions(width, pos)
      @pre_a.write_input(:hidden, emb)
      core = [@core_a1, @core_a2, @core_a3, @core_b1, @core_b2, @core_b3]
      tail = [@suffix1, @suffix2, @suffix3, @head]
      Compute.check(Compute.run_chain([@pre_a, @pre_b].map(&:ctx), 2, Compute::Mode.pass(0, width, slot: slot)))
      3.times do |pass|
        Compute.check(Compute.run_chain(core.map(&:ctx), core.size, Compute::Mode.pass(pass, width, slot: slot)))
      end
      Compute.check(Compute.run_chain(tail.map(&:ctx), tail.size, Compute::Mode.pass(0, width, slot: slot)))
      return @head.read_argmax(width) if argmax
      raw = @head.read_output(width)
      row_bytes = @model.vocab_size_unpadded * 4
      Array.new(width) { |i| raw.byteslice(i * row_bytes, row_bytes) }
    end

    def close
      @groups.each(&:close)
      @embedding&.close
    end
  end
end
