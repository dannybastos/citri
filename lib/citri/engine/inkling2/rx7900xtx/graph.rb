require_relative 'base'
require_relative 'compute'
require_relative 'weights'
require_relative 'model'

class Citri::Engine::Inkling2::RX7900XTX
  # Single-token Inkling-2-Mini decode over Vulkan. The physical layers are
  # split into groups whose weights, KV cache and short-conv state each fit in
  # one storage buffer (< 4 GiB); Ruby carries the hidden state and the saved
  # attention-residual block states between groups.
  class Graph
    SHADERS = %w[
      rmsnorm f32matvec quant_matvec l2clip conv mix control_apply router_topk situ
      kv_store attn_scores attn_softmax attn_values sigmoid_mul add_scaled softcap fill_zero quantize_x quant_matvec_tiled f32matvec_tiled
    ].freeze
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
    N_REL = 16
    N_EXPERT = 128
    N_USED = 8
    N_FF = 1152
    INV5 = 1.0 / Math.sqrt(5.0)
    INV9 = 1.0 / 3.0
    EPS_MIX = 1e-6
    ZERO_EXPERT_EPS = 1e-20

    def self.bits(value)
      [value].pack('e').unpack1('L<')
    end

    # One recorded command schedule of a group. Offsets are arena words.
    class Schedule
      attr_reader :ops, :marks
      attr_accessor :scratch

      def initialize(base_words)
        @words = base_words
        @ops = []
        @marks = {}
        @scratch = 0
        @qx_cache = {}
      end

      def qx_cache = @qx_cache

      def alloc(n)
        offset = @words
        @words += n
        offset
      end

      def words = @words

      def emit(name, params, groups)
        raise ArgumentError, "too many params for #{name}" if params.size > 16
        raise ArgumentError, "invalid workgroup count #{groups} for #{name}" unless groups.is_a?(Integer) && groups.positive?
        row = params.dup
        row.fill(0, row.size...16)
        @ops << [name, row, groups]
      end
    end

    # A set of physical layers sharing one Vulkan context/arena. Core groups
    # record one schedule per loop pass; other groups record only mode 0.
    class Group
      attr_reader :bytes, :modes, :ctx, :state_ranges, :global_kv, :kv_scratch

      def initialize(model, layers:, initial_blocks:, pass_slots:, capacity:, gpu_index: nil, head: false, parent: nil)
        @model = model
        @layers = layers
        @initial_blocks = initial_blocks
        @pass_slots = pass_slots
        @capacity = capacity
        @gpu_index = gpu_index
        @head = head
        @parent = parent
        @words = 0
        @tables = File.binread(File.join(ROOT, 'build/iq-tables.bin'))
        @tables_offset = alloc_words(@tables.bytesize / 4)
        @tensors = {}
        @kv_base = {}
        @kv_ring = {}
        @kv_cap = {}
        @conv_base = {}
        @state_ranges = []
        allocate_weights
        allocate_state
        allocate_io
        @schedules = {}
        @modes = @pass_slots.size
        @modes.times { |mode| @schedules[mode] = build_schedule(mode) }
        if @state_ranges.any?
          reset = Schedule.new(@words)
          @state_ranges.each do |offset, words|
            reset.emit('fill_zero', [offset, words], (words + 63) / 64)
          end
          @schedules[3] = reset
        end
        @bytes = @words * 4
        @capture_marks = {}
        if ENV['CITRI_INK_CAPTURE'] && !ENV['CITRI_INK_CAPTURE'].empty?
          wanted = ENV['CITRI_INK_CAPTURE'].split(',')
          @schedules.each do |mode, sch|
            sch.marks.each do |name, (off, words)|
              next unless wanted.include?(name)
              next if off == @output_offset && words == @output_words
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
        upload_and_record
      end

      def write_input(name, data)
        Compute.write(@ctx, @slot_offset.fetch(name), data)
      end

      def read_output
        Compute.read(@ctx, @output_offset, @output_range[1])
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

      def reset_state!
        run(3) if @schedules.key?(3)
      end

      # The state ranges read from the host staging buffer after a STATE_OUT
      # run, one string per range.
      def read_state
        @state_ranges.map { |offset, words| Compute.read(@ctx, offset, words * 4) }
      end

      # Writes the parts (nil: zeros) into the host staging buffer, for a
      # STATE_IN run.
      def write_state(parts)
        @state_ranges.each_with_index do |(offset, words), i|
          Compute.write(@ctx, offset, parts ? parts.fetch(i) : "\0" * (words * 4))
        end
      end

      def kv_base(slot) = @kv_base.fetch(slot)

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

      def allocate_state
        unless @head
          @global_kv = {}
          @pass_slots.flatten.uniq.each do |slot|
            swa = @model.swa_slot?(slot)
            cap = swa ? RING : @capacity
            @kv_base[slot] = alloc_words(cap * N_KV)
            @kv_ring[slot] = swa ? RING : 0
            @kv_cap[slot] = cap
            @global_kv[slot] = @kv_base[slot] unless swa
            # The sliding-window K/V is a ring read by position, so its content
            # at a checkpoint travels with the conv state; the global K/V is
            # the prompt cache's K/V, transferred by position.
            @state_ranges << [@kv_base[slot], cap * N_KV] if swa
            @conv_base[slot] = alloc_words(3 * STATE_STRIDE)
            @state_ranges << [@conv_base[slot], 3 * STATE_STRIDE]
          end
          max_cap = @kv_cap.values.max || 0
          @scratch_offset = max_cap.positive? ? alloc_words(N_HEAD * max_cap) : 0
          @kv_scratch = [alloc_words(KV_SCRATCH_WORDS), KV_SCRATCH_WORDS] if @global_kv.any?
        end
      end

      def allocate_io
        @slot_offset = {}
        %i[hidden b0 b6 b12 b18 bank passout].each { |key| @slot_offset[key] = alloc_words(EMBED) }
        @slot_offset[:pos] = alloc_words(1)
        @slot_offset[:tau] = alloc_words(1)
        @output_words = @head ? @model.vocab_size_unpadded : EMBED
        @output_offset = alloc_words(@output_words)
        @input_ranges = %i[hidden b0 b6 b12 b18 bank passout].map { |key| [@slot_offset[key] * 4, EMBED * 4] }
        @input_ranges << [@slot_offset[:pos] * 4, 4]
        @input_ranges << [@slot_offset[:tau] * 4, 4]
        @output_range = [@output_offset * 4, @output_words * 4]
      end

      def build_schedule(mode)
        s = Schedule.new(@words)
        s.scratch = @scratch_offset if !@head && @scratch_offset.to_i.positive?
        if @head
          build_head(s)
        else
          slots = @pass_slots.fetch(mode)
          blocks = @initial_blocks.map { |key| @slot_offset.fetch(key) }
          cur = @slot_offset[:hidden]
          loop_ctx = mode.positive? ? {bank: @slot_offset[:bank], passout: @slot_offset[:passout]} : nil
          @layers.each_with_index do |phys, i|
            slot = slots.fetch(i)
            last = i == @layers.size - 1
            cur = build_layer(s, phys, slot, cur, blocks, loop_ctx, last)
          end
        end
        @words = s.words
        s
      end

      def bits(value) = Graph.bits(value)

      def rmsnorm(s, x, n:, rows: 1, weight: 0, eps: nil)
        out = s.alloc(rows * n)
        eps_bits = eps.nil? ? bits(@model.arch('attention.layer_norm_rms_epsilon')) : eps
        s.emit('rmsnorm', [x, out, weight, n, eps_bits], rows)
        out
      end

      def fast_quant?(info)
        %w[Q8_0 IQ4_NL].include?(info[:type])
      end

      # Quantizes an activation vector to Q8_0 blocks for the integer-dot
      # matvec kernels. Cached by offset because a fresh temporary is never
      # rewritten within a schedule.
      def quantize_input(s, x, cols, cache: true)
        return s.qx_cache[x] if cache && s.qx_cache.key?(x)
        blocks = cols / 32
        out = s.alloc(blocks * 9)
        s.emit('quantize_x', [x, out, blocks], (blocks + 63) / 64)
        s.qx_cache[x] = out if cache
        out
      end

      def matvec(s, info, x, rows: nil, cols: nil)
        rows ||= info[:rows]
        cols ||= info[:cols]
        out = s.alloc(rows)
        case info[:type]
        when 'F32'
          params = [info[:offset], x, out, rows, cols]
          if rows <= 512
            s.emit('f32matvec_tiled', params, rows)
          else
            s.emit('f32matvec', params, (rows + 63) / 64)
          end
        when *QTYPE_IDS.keys
          qx = fast_quant?(info) ? quantize_input(s, x, cols) : 0
          params = [info[:offset], x, out, rows, cols, QTYPE_IDS.fetch(info[:type]),
                    info[:row_bytes], info[:expert_stride_bytes], 0, bits(1.0), 0, 0, 0, @tables_offset, qx]
          if rows <= 4096
            s.emit('quant_matvec_tiled', params, rows)
          else
            s.emit('quant_matvec', params, (rows + 63) / 64)
          end
        else
          raise ArgumentError, "unsupported tensor type #{info[:type]} in #{info[:name]}"
        end
        out
      end

      def emit_expert(s, info, x, out, rows:, k:, ids_off:, scale_off: nil, accum: false, qx: 0)
        params = [info[:offset], x, out, rows, info[:cols], QTYPE_IDS.fetch(info[:type]),
                  info[:row_bytes], info[:expert_stride_bytes], k, bits(1.0), accum ? 1 : 0,
                  ids_off, scale_off || 0, @tables_offset, qx]
        if rows <= 4096
          s.emit('quant_matvec_tiled', params, rows)
        else
          s.emit('quant_matvec', params, (rows + 63) / 64)
        end
      end

      def mix(s, states, query_offset, n_queries)
        raise ArgumentError, 'mix takes at most 5 states' if states.size > 5
        offs = states + [0] * (5 - states.size)
        out = s.alloc(n_queries * EMBED)
        s.emit('mix', [offs[0], offs[1], offs[2], offs[3], offs[4], states.size, query_offset,
                       n_queries, out, bits(EPS_MIX), EMBED], n_queries)
        out
      end

      def control(s, cur, msg, phys, ctrl)
        gate = s.alloc(2 * EMBED)
        s.emit('rmsnorm', [cur, gate, 0, EMBED, bits(EPS_MIX)], 1)
        s.emit('rmsnorm', [msg, gate + EMBED, 0, EMBED, bits(EPS_MIX)], 1)
        down = matvec(s, layer_tensor(phys, "loop_#{ctrl}_ctrl_down.weight"), gate, rows: 64, cols: 2 * EMBED)
        gain = matvec(s, layer_tensor(phys, "loop_#{ctrl}_ctrl_gain.weight"), down, rows: EMBED, cols: 64)
        forget = matvec(s, layer_tensor(phys, "loop_#{ctrl}_ctrl_forget.weight"), down, rows: EMBED, cols: 64)
        out = s.alloc(EMBED)
        s.emit('control_apply', [cur, msg, gain, forget, out, EMBED], EMBED / 64)
        out
      end

      def conv(s, cur, info, slot, ch_offset:, channels:, dyn: 0, n_heads: 0, inv: INV5)
        out = s.alloc(channels)
        s.emit('conv', [cur, out, info[:offset], @conv_base.fetch(slot), ch_offset, channels, dyn, n_heads,
                        bits(inv), STATE_STRIDE], (channels + 63) / 64)
        out
      end

      def l2clip(s, x, scale:, n:, rows:, threshold:, tau_off: 0)
        out = s.alloc(rows * n)
        s.emit('l2clip', [x, out, scale, n, bits(threshold), tau_off], rows)
        out
      end

      def add_scaled(s, a, b, n:, sa: 1.0, sb: 1.0, out: nil)
        out ||= s.alloc(n)
        s.emit('add_scaled', [a, b, out, n, bits(sa), bits(sb)], (n + 63) / 64)
        out
      end

      def build_layer(s, phys, slot, cur, blocks, loop_ctx, last)
        swa = @model.swa_physical?(phys)
        inp_sa = cur
        if phys.positive?
          query = layer_tensor(phys, 'attn_res_query.weight')
          n_queries = swa ? 1 : 3
          mixed = mix(s, blocks + [cur], query[:offset], n_queries)
          att_in = [0, 1, 2].map { |j| mixed + (swa ? 0 : j) * EMBED }
        else
          att_in = [cur, cur, cur]
        end
        ffn_msg = nil
        if loop_ctx
          query = layer_tensor(phys, 'loop_msg_query.weight')
          messages = mix(s, [loop_ctx[:bank], loop_ctx[:passout]], query[:offset], 4)
          att_in = %w[q k v].each_with_index.map { |ctrl, j| control(s, att_in[j], messages + j * EMBED, phys, ctrl) }
          ffn_msg = messages + 3 * EMBED
        end
        if swa
          if loop_ctx
            inputs = att_in.map { |x| rmsnorm(s, x, n: EMBED, weight: layer_tensor(phys, 'attn_norm.weight')[:offset]) }
          else
            norm = rmsnorm(s, att_in[0], n: EMBED, weight: layer_tensor(phys, 'attn_norm.weight')[:offset])
            inputs = [norm, norm, norm]
          end
        else
          inputs = [
            rmsnorm(s, att_in[0], n: EMBED, weight: layer_tensor(phys, 'attn_q_inp_norm.weight')[:offset]),
            rmsnorm(s, att_in[1], n: EMBED, weight: layer_tensor(phys, 'attn_k_inp_norm.weight')[:offset]),
            rmsnorm(s, att_in[2], n: EMBED, weight: layer_tensor(phys, 'attn_v_inp_norm.weight')[:offset])
          ]
        end
        qraw = matvec(s, layer_tensor(phys, 'attn_q.weight'), inputs[0])
        kraw = matvec(s, layer_tensor(phys, 'attn_k.weight'), inputs[1])
        vraw = matvec(s, layer_tensor(phys, 'attn_v.weight'), inputs[2])
        rraw = matvec(s, layer_tensor(phys, 'attn_rel.weight'), inputs[0])
        gate_proj = matvec(s, layer_tensor(phys, 'attn_gate.weight'), inputs[0])
        sinks = matvec(s, layer_tensor(phys, 'attn_sink_proj.weight'), inputs[0])
        dyn_k = swa ? 0 : matvec(s, layer_tensor(phys, 'attn_k_conv_proj.weight'), inputs[1])
        dyn_v = swa ? 0 : matvec(s, layer_tensor(phys, 'attn_v_conv_proj.weight'), inputs[2])
        inv = swa ? INV5 : INV9
        kconv = conv(s, kraw, layer_tensor(phys, 'attn_k_conv.weight'), slot, ch_offset: 0, channels: N_KV,
                     dyn: dyn_k, n_heads: swa ? 0 : N_HEAD_KV, inv: inv)
        vconv = conv(s, vraw, layer_tensor(phys, 'attn_v_conv.weight'), slot, ch_offset: N_KV, channels: N_KV,
                     dyn: dyn_v, n_heads: swa ? 0 : N_HEAD_KV, inv: inv)

        tau_off = swa ? 0 : @slot_offset[:tau]
        qk_clip = @model.arch('attention.qk_clip')
        rel_clip = @model.arch('attention.relative_clip')
        qclip = l2clip(s, qraw, scale: layer_tensor(phys, 'attn_q_clip.weight')[:offset], n: HEAD_DIM, rows: N_HEAD,
                       threshold: qk_clip, tau_off: tau_off)
        kclip = l2clip(s, kconv, scale: 0, n: HEAD_DIM, rows: N_HEAD_KV, threshold: qk_clip)
        vnorm = rmsnorm(s, vconv, n: HEAD_DIM, rows: N_HEAD_KV, weight: 0)
        rclip = l2clip(s, rraw, scale: layer_tensor(phys, 'attn_rel_clip.weight')[:offset], n: N_REL, rows: N_HEAD,
                       threshold: rel_clip, tau_off: tau_off)

        s.marks["Qcur-#{slot}"] = [qclip, N_HEAD * HEAD_DIM]
        s.marks["Kcur-#{slot}"] = [kclip, N_KV]
        s.marks["Vcur-#{slot}"] = [vnorm, N_KV]
        s.marks["Rcur-#{slot}"] = [rclip, N_REL * N_HEAD]
        kv_base = @kv_base.fetch(slot)
        ring = @kv_ring.fetch(slot)
        cap = @kv_cap.fetch(slot)
        pos = @slot_offset[:pos]
        s.emit('kv_store', [kv_base, kclip, vnorm, pos, ring, N_KV], (N_KV + 63) / 64)
        s.emit('attn_scores', [qclip, rclip, layer_tensor(phys, 'attn_rel_bias.weight')[:offset], sinks,
                               kv_base, pos, ring, N_HEAD, N_HEAD_KV, HEAD_DIM, RING, N_REL, s.scratch, cap],
               (N_HEAD * cap + 63) / 64)
        s.emit('attn_softmax', [s.scratch, cap, pos, ring], N_HEAD)
        attn_out = s.alloc(N_HEAD * HEAD_DIM)
        s.emit('attn_values', [s.scratch, cap, kv_base, pos, ring, N_HEAD, N_HEAD_KV, HEAD_DIM, attn_out],
               (N_HEAD * HEAD_DIM + 63) / 64)
        gated = s.alloc(N_HEAD * HEAD_DIM)
        s.emit('sigmoid_mul', [attn_out, gate_proj, gated, N_HEAD * HEAD_DIM], (N_HEAD * HEAD_DIM + 63) / 64)
        wo = matvec(s, layer_tensor(phys, 'attn_output.weight'), gated, rows: EMBED)
        attn_conv = conv(s, wo, layer_tensor(phys, 'attn_post_conv.weight'), slot, ch_offset: 2 * N_KV,
                         channels: EMBED, inv: INV5)
        s.marks["attn_out-#{slot}"] = [attn_conv, EMBED]
        if (phys % @model.arch('attn_res.block_size')).zero?
          blocks << inp_sa
          cur = attn_conv
        else
          cur = add_scaled(s, inp_sa, attn_conv, n: EMBED)
        end

        ffn_inp = cur
        s.marks["ffn_inp-#{slot}"] = [ffn_inp, EMBED]
        query = layer_tensor(phys, 'ffn_res_query.weight')
        ffn_mixed = mix(s, blocks + [cur], query[:offset], 1)
        ffn_in = loop_ctx ? control(s, ffn_mixed, ffn_msg, phys, 'ffn') : ffn_mixed
        ffn_norm = rmsnorm(s, ffn_in, n: EMBED, weight: layer_tensor(phys, 'ffn_norm.weight')[:offset])

        router = matvec(s, layer_tensor(phys, 'ffn_gate_inp.weight'), ffn_norm, rows: N_EXPERT, cols: EMBED)
        s.marks["ffn_moe_logits-#{slot}"] = [router, N_EXPERT]
        bias_name = "blk.#{phys}.exp_probs_b.bias"
        bias = @tensors.key?(bias_name) ? @tensors[bias_name][:offset] : 0
        ids = s.alloc(N_USED)
        weights = s.alloc(N_USED)
        s.emit('router_topk', [router, bias, ids, weights, N_EXPERT, N_USED,
                               bits(@model.arch('expert_weights_scale')), bits(ZERO_EXPERT_EPS)], 1)
        moe = s.alloc(EMBED)
        gate_up = s.alloc(2 * N_FF)
        act = s.alloc(N_FF)
        beta = bits(@model.arch('activation.situ_beta'))
        lb = bits(@model.arch('activation.situ_linear_beta'))
        gate_up_info = layer_tensor(phys, 'ffn_gate_up_exps.weight')
        down_info = layer_tensor(phys, 'ffn_down_exps.weight')
        qx_ffn = fast_quant?(gate_up_info) ? quantize_input(s, ffn_norm, EMBED) : 0
        N_USED.times do |k|
          emit_expert(s, gate_up_info, ffn_norm, gate_up, rows: 2 * N_FF, k: k, ids_off: ids, qx: qx_ffn)
          s.emit('situ', [gate_up, act, N_FF, beta, lb], (N_FF + 63) / 64)
          qx_act = fast_quant?(down_info) ? quantize_input(s, act, N_FF, cache: false) : 0
          emit_expert(s, down_info, act, moe, rows: EMBED, k: k, ids_off: ids, scale_off: weights,
                      accum: k.positive?, qx: qx_act)
        end
        s.marks["ffn_moe_out-#{slot}"] = [moe, EMBED]
        ffn_conv = conv(s, moe, layer_tensor(phys, 'ffn_post_conv.weight'), slot, ch_offset: 2 * N_KV + EMBED,
                        channels: EMBED, inv: INV5)
        s.marks["ffn_out-#{slot}"] = [ffn_conv, EMBED]
        out = last ? @output_offset : s.alloc(EMBED)
        s.emit('add_scaled', [ffn_inp, ffn_conv, out, EMBED, bits(1.0), bits(1.0)], EMBED / 64)
        s.marks["l_out-#{slot}"] = [out, EMBED]
        out
      end

      def build_head(s)
        states = %i[b0 b6 b12 b18 hidden].map { |key| @slot_offset.fetch(key) }
        query = tensor('output_res_query.weight')
        mixed = mix(s, states, query[:offset], 1)
        normed = rmsnorm(s, mixed, n: EMBED, weight: tensor('output_norm.weight')[:offset])
        s.marks['result_norm'] = [normed, EMBED]
        logits = matvec(s, tensor('output.weight'), normed)
        cap = bits(@model.arch('final_logit_softcapping'))
        s.emit('softcap', [logits, @output_offset, @output_words, cap], (@output_words + 63) / 64)
        s.marks['result_output'] = [@output_offset, @output_words]
      end

      def create_context
        binaries = SHADERS.map { |name| File.binread(File.join(ROOT, "build/inkling2/#{name}.spv")) }
        @ctx = Compute.create(@bytes, binaries[0], @parent, 0, 0, 0, 0, @gpu_index)
        @kernels = {SHADERS[0] => 0}
        SHADERS.drop(1).each_with_index do |name, i|
          code = binaries[i + 1]
          Compute.check(Compute.add_kernel(@ctx, code, code.bytesize))
          @kernels[name] = i + 1
        end
      end

      def load_weights
        buffer = Compute.mapped(@ctx)
        buffer[@tables_offset * 4, @tables.bytesize] = @tables
        File.open(@model.path, 'rb') do |io|
          @tensors.each_value do |info|
            Weights.copy(io, info[:tensor], buffer, info[:offset] * 4, info[:bytes])
          end
        end
      end

      def zero_state
        buffer = Compute.mapped(@ctx)
        @state_ranges.each { |offset, words| buffer[offset * 4, words * 4] = "\0" * (words * 4) }
      end

      def upload_and_record
        Compute.check(Compute.upload(@ctx))
        capture_ranges = @capture_marks.values.map { |_, off, words| [off * 4, words * 4] }.uniq
        # The prompt cache copies the conv state and the K/V through the host
        # staging buffer, so those ranges stay mapped after compact_staging.
        extra = @state_ranges.map { |off, words| [off * 4, words * 4] }
        extra << [@kv_scratch[0] * 4, @kv_scratch[1] * 4] if @kv_scratch
        ranges = (@input_ranges + [@output_range] + capture_ranges + extra).sort_by(&:first)
        Compute.check(Compute.compact_staging(@ctx, ranges.flatten.pack('Q*'), ranges.size))
        @schedules.keys.sort.each do |mode|
          if mode == 3
            Compute.check(Compute.begin_extra(@ctx, 3))
            @schedules[mode].ops.each do |name, params, groups|
              Compute.record(@ctx, @kernels.fetch(name), params.pack('L16'), groups)
            end
            Compute.check(Compute.finish(@ctx))
          else
            record_schedule(mode, @schedules.fetch(mode))
          end
        end
        Compute.record_state_transfers(@ctx, @state_ranges) if @state_ranges.any?
      end

      def record_schedule(mode, s)
        Compute.check(Compute.begin_extra(@ctx, mode)) unless mode.zero?
        Compute.inputs(@ctx, @input_ranges)
        s.ops.each do |name, params, groups|
          Compute.record(@ctx, @kernels.fetch(name), params.pack('L16'), groups)
        end
        Compute.output(@ctx, @output_range[0], @output_range[1])
        @capture_marks.each_value do |m, off, words|
          Compute.output(@ctx, off * 4, words * 4) if m == mode
        end
        Compute.check(Compute.finish(@ctx))
      end
    end

    attr_reader :model, :capacity, :embedding, :last_segments

    def initialize(model, capacity: 2048, gpu_index: nil)
      @model = model
      @capacity = capacity
      @embedding = Embedding.new(model)
      @pre_a = Group.new(model, layers: [0, 1, 2, 3, 4], initial_blocks: [], pass_slots: [[0, 1, 2, 3, 4]],
                         capacity: capacity, gpu_index: gpu_index)
      parent = @pre_a.ctx
      @pre_b = Group.new(model, layers: [5], initial_blocks: [:b0], pass_slots: [[5]],
                         capacity: capacity, gpu_index: gpu_index, parent: parent)
      @core_a1 = Group.new(model, layers: [6, 7, 8], initial_blocks: [:b0],
                           pass_slots: [[6, 7, 8], [24, 25, 26], [36, 37, 38]],
                           capacity: capacity, gpu_index: gpu_index, parent: parent)
      @core_a2 = Group.new(model, layers: [9, 10], initial_blocks: %i[b0 b6],
                           pass_slots: [[9, 10], [27, 28], [39, 40]],
                           capacity: capacity, gpu_index: gpu_index, parent: parent)
      @core_a3 = Group.new(model, layers: [11], initial_blocks: %i[b0 b6],
                           pass_slots: [[11], [29], [41]],
                           capacity: capacity, gpu_index: gpu_index, parent: parent)
      @core_b1 = Group.new(model, layers: [12, 13, 14], initial_blocks: %i[b0 b6],
                           pass_slots: [[12, 13, 14], [30, 31, 32], [42, 43, 44]],
                           capacity: capacity, gpu_index: gpu_index, parent: parent)
      @core_b2 = Group.new(model, layers: [15, 16], initial_blocks: %i[b0 b6 b12],
                           pass_slots: [[15, 16], [33, 34], [45, 46]],
                           capacity: capacity, gpu_index: gpu_index, parent: parent)
      @core_b3 = Group.new(model, layers: [17], initial_blocks: %i[b0 b6 b12],
                           pass_slots: [[17], [35], [47]],
                           capacity: capacity, gpu_index: gpu_index, parent: parent)
      @suffix1 = Group.new(model, layers: [18, 19], initial_blocks: %i[b0 b6 b12],
                           pass_slots: [[18, 19]], capacity: capacity, gpu_index: gpu_index, parent: parent)
      @suffix2 = Group.new(model, layers: [20, 21], initial_blocks: %i[b0 b6 b12 b18],
                           pass_slots: [[20, 21]], capacity: capacity, gpu_index: gpu_index, parent: parent)
      @suffix3 = Group.new(model, layers: [22, 23], initial_blocks: %i[b0 b6 b12 b18],
                           pass_slots: [[22, 23]], capacity: capacity, gpu_index: gpu_index, parent: parent)
      @head = Group.new(model, layers: [], initial_blocks: [], pass_slots: [[]], capacity: capacity,
                        gpu_index: gpu_index, head: true, parent: parent)
      @groups = [@pre_a, @pre_b, @core_a1, @core_a2, @core_a3, @core_b1, @core_b2, @core_b3,
                 @suffix1, @suffix2, @suffix3, @head]
      @last_segments = {}
      # The groups holding prompt-cache state (all but the head) and the global
      # attention slots, in slot order.
      @state_groups = @groups.select { |g| g.state_ranges.any? }
      @global_kv_slots = @state_groups.flat_map { |g| g.global_kv.keys.map { |slot| [g, slot] } }
      @global_kv_slots.sort_by! { |_, slot| slot }
    end

    def bits(value) = Graph.bits(value)

    def reset_state!
      @groups.each(&:reset_state!)
    end

    # Bytes of the state that a checkpoint saves: the sliding-window K/V rings
    # (40 slots × 1024 positions × 4 KiB = 160 MiB) and the short-conv history
    # of all 48 slots (3 slices of 6656 channels each).
    def state_bytes = @state_groups.sum { |g| g.state_ranges.sum { |_, words| words * 4 } }

    # Copies the state to host staging and reads it back, one string per range.
    def snapshot_state
      Compute.check(Compute.run_chain(@state_groups.map(&:ctx), @state_groups.size, Compute::Mode::STATE_OUT))
      @state_groups.flat_map(&:read_state)
    end

    # Writes the parts (nil: zeros) and copies them to the device.
    def restore_state(parts)
      index = 0
      @state_groups.each do |group|
        count = group.state_ranges.size
        group.write_state(parts && parts[index, count])
        index += count
      end
      Compute.check(Compute.run_chain(@state_groups.map(&:ctx), @state_groups.size, Compute::Mode::STATE_IN))
    end

    # Bytes of the global-attention K/V that positions from...n occupy: one
    # 4 KiB F16 row per token per global slot (8 slots = 32 KiB per token).
    def kv_bytes(n) = @global_kv_slots.size * n * N_KV * 4

    # Copies the global-attention K/V of positions from...n between the device
    # and kv: an array of strings (one per global slot, appended when reading)
    # or a session file, which holds each slot's whole prefix one after the
    # other. with stored_tokens, kv is written to the device.
    def transfer_kv(n, kv, stored_tokens = nil, from: 0)
      return if n <= from
      upload = !stored_tokens.nil?
      file = kv.is_a?(File)
      stride = N_KV * 4
      count = n - from
      @global_kv_slots.each_with_index do |(group, slot), i|
        device = (group.kv_base(slot) + from * N_KV) * 4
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

    def decode_token(token_id, pos)
      raise ArgumentError, "position #{pos} exceeds KV capacity #{@capacity}" if pos >= @capacity && @capacity.positive?
      hidden = @embedding.lookup(token_id)
      pos_data = [pos].pack('L<')
      tau_data = [tau_bits(pos)].pack('L<')
      @groups.each do |group|
        group.write_input(:pos, pos_data)
        group.write_input(:tau, tau_data)
      end

      @pre_a.write_input(:hidden, hidden)
      @pre_a.run(0)
      h4 = @pre_a.read_output
      @pre_b.write_input(:hidden, h4)
      @pre_b.write_input(:b0, hidden)
      @pre_b.run(0)
      h0 = @pre_b.read_output
      segments = {prelude: h0}

      passes = []
      prev_b12 = nil
      prev_out = nil
      3.times do |pass|
        @core_a1.write_input(:hidden, h0)
        @core_a1.write_input(:b0, hidden)
        if pass.positive?
          @core_a1.write_input(:bank, prev_b12)
          @core_a1.write_input(:passout, prev_out)
        end
        @core_a1.run(pass)
        h8 = @core_a1.read_output

        @core_a2.write_input(:hidden, h8)
        @core_a2.write_input(:b0, hidden)
        @core_a2.write_input(:b6, h0)
        if pass.positive?
          @core_a2.write_input(:bank, prev_b12)
          @core_a2.write_input(:passout, prev_out)
        end
        @core_a2.run(pass)
        h10 = @core_a2.read_output

        @core_a3.write_input(:hidden, h10)
        @core_a3.write_input(:b0, hidden)
        @core_a3.write_input(:b6, h0)
        if pass.positive?
          @core_a3.write_input(:bank, prev_b12)
          @core_a3.write_input(:passout, prev_out)
        end
        @core_a3.run(pass)
        h11 = @core_a3.read_output

        @core_b1.write_input(:hidden, h11)
        @core_b1.write_input(:b0, hidden)
        @core_b1.write_input(:b6, h0)
        if pass.positive?
          @core_b1.write_input(:bank, prev_b12)
          @core_b1.write_input(:passout, prev_out)
        end
        @core_b1.run(pass)
        h14 = @core_b1.read_output

        @core_b2.write_input(:hidden, h14)
        @core_b2.write_input(:b0, hidden)
        @core_b2.write_input(:b6, h0)
        @core_b2.write_input(:b12, h11)
        if pass.positive?
          @core_b2.write_input(:bank, prev_b12)
          @core_b2.write_input(:passout, prev_out)
        end
        @core_b2.run(pass)
        h16 = @core_b2.read_output

        @core_b3.write_input(:hidden, h16)
        @core_b3.write_input(:b0, hidden)
        @core_b3.write_input(:b6, h0)
        @core_b3.write_input(:b12, h11)
        if pass.positive?
          @core_b3.write_input(:bank, prev_b12)
          @core_b3.write_input(:passout, prev_out)
        end
        @core_b3.run(pass)
        h17 = @core_b3.read_output

        segments[:"pass#{pass}_a"] = h11
        segments[:"pass#{pass}_b"] = h17
        passes << [h11, h17]
        prev_b12 = h11
        prev_out = h17
      end

      b12_final = passes.last[0]
      b18 = passes.last[1]
      @suffix1.write_input(:hidden, b18)
      @suffix1.write_input(:b0, hidden)
      @suffix1.write_input(:b6, h0)
      @suffix1.write_input(:b12, b12_final)
      @suffix1.run(0)
      h19 = @suffix1.read_output
      @suffix2.write_input(:hidden, h19)
      @suffix2.write_input(:b0, hidden)
      @suffix2.write_input(:b6, h0)
      @suffix2.write_input(:b12, b12_final)
      @suffix2.write_input(:b18, b18)
      @suffix2.run(0)
      h21 = @suffix2.read_output
      @suffix3.write_input(:hidden, h21)
      @suffix3.write_input(:b0, hidden)
      @suffix3.write_input(:b6, h0)
      @suffix3.write_input(:b12, b12_final)
      @suffix3.write_input(:b18, b18)
      @suffix3.run(0)
      h23 = @suffix3.read_output

      @head.write_input(:hidden, h23)
      @head.write_input(:b0, hidden)
      @head.write_input(:b6, h0)
      @head.write_input(:b12, b12_final)
      @head.write_input(:b18, b18)
      @head.run(0)
      segments[:suffix1] = h19
      segments[:suffix2] = h21
      segments[:final_hidden] = h23
      @last_segments = segments
      @head.read_output
    end

    def close
      @groups.each(&:close)
      @embedding&.close
    end
  end
end
