require_relative 'base'
require_relative 'compute'
require_relative 'weights'
require_relative 'graph'
require_relative 'dspark_layout'

class Citri::Engine::Inkling2::RX7900XTX
  # DSpark draft graph: anchor-first noise block, per-layer context K/V
  # injection from the target taps, sliding-window non-causal block attention,
  # Markov head (rnn_hidden) and optional confidence head. Groups mirror the
  # target graph: one Vulkan arena per layout group (< 4 GiB), with weights,
  # draft context K/V rings and scratch; the head group keeps the f_rnn ring
  # (ctx_rows = block_size + 1), output norm and Markov head weights.
  class DSparkGraph
    SHADERS = %w[
      rmsnorm f32matvec_tiled quantize_x quant_matvec_tiled softcap fill_zero
      dspark_copy dspark_add dspark_ctx_mix dspark_rope dspark_swiglu
      dspark_store_kv dspark_store_ring dspark_attn dspark_argmax
    ].freeze
    INT_TYPES = %w[Q8_0 IQ4_NL Q2_0 Q4_K Q5_K Q6_K IQ4_XS IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ1_S].freeze
    MODE_RESET = Compute::Mode.of(Compute::Kind::RESTORE, 0)
    MODE_JOINT = Compute::Mode.of(Compute::Kind::SAVE, 0)
    MODE_BIAS = Compute::Mode.of(Compute::Kind::SAVE, 1)
    MODE_CONF = Compute::Mode.of(Compute::Kind::SAVE, 2)
    MODE_ARGMAX = Compute::Mode.of(Compute::Kind::SAVE, 3)
    STATE_MODES = [Compute::Mode::STATE_OUT, Compute::Mode::STATE_IN].freeze

    def self.mode_forecast(width) = Compute::Mode.of(Compute::Kind::VERIFY, width)
    def self.mode_inject(rows) = Compute::Mode.of(Compute::Kind::INJECT, rows)

    attr_reader :model, :target, :layout, :max_width, :widths

    def initialize(model, target: nil, gpu_index: nil, max_width: nil, context_size: nil)
      @model = model
      @target = target
      @gpu_index = gpu_index
      model.validate_target!(target) if target
      @max_width = max_width || [2, 4, 8].select { |w| w <= model.block_size }.max || [2, model.block_size].min
      unless @max_width <= model.block_size
        raise ArgumentError, "max_width #{@max_width} exceeds draft block_size #{model.block_size}"
      end
      @widths = [2, 4, 8].select { |w| w <= model.block_size && w <= @max_width }
      @layout = DSparkLayout.new(model, target: target, width: @max_width, context_size: context_size)
      @injected_lo = 0
      @injected_hi = -1
      @io = Hash.new { |h, k| h[k] = {} }
      @groups = @layout.plan.groups.map do |spec|
        Group.new(self, spec, gpu_index: gpu_index, parent: @groups&.first&.ctx)
      end
      @layer_groups = {}
      @groups.each do |g|
        next unless g.spec.kind == :layers
        g.spec.layers.each { |l| @layer_groups[l] = g }
      end
      @head = @groups.find { |g| g.spec.kind == :head }
      @groups.each(&:reset_state!)
      @norm_cache = {}
      @bias_cache = {}
    end

    def embedding_length = model.embedding_length
    def n_target = model.target_layers.size
    def context_rows = model.context_rows

    # Target feature injection: features is packed F32 bytes
    # [rows][n_target][embedding_length]. Positions are pos..pos+rows-1.
    def inject(features, pos, rows = nil)
      unit = n_target * embedding_length * 4
      rows ||= features.bytesize / unit
      unless rows.positive? && features.bytesize == rows * unit
        raise ArgumentError, "invalid feature payload: #{features.bytesize} bytes for #{rows} rows"
      end
      raise ArgumentError, "invalid injection position #{pos}" if pos.negative?
      offset = 0
      while offset < rows
        chunk = [rows - offset, @layout.inject_rows].min
        data = features.byteslice(offset * unit, chunk * unit)
        @groups.each { |g| g.run_inject(data, pos + offset, chunk) }
        offset += chunk
      end
      if @injected_hi < 0 || pos > @injected_hi + 1
        @injected_lo = pos
        @injected_hi = pos + rows - 1
      else
        @injected_lo = [@injected_lo, pos].min
        @injected_hi = [@injected_hi, pos + rows - 1].max
      end
      rows
    end

    # Injects a single position from an array of target tap vectors (each F32
    # array of embedding_length for the model's target_layers order).
    def inject_taps(taps, pos)
      raise ArgumentError, "expected #{n_target} tap vectors, got #{taps.size}" unless taps.size == n_target
      data = taps.map { |t| t.pack('e*') }.join
      inject(data, pos, 1)
    end

    def reset_state!
      @groups.each(&:reset_state!)
      @injected_lo = 0
      @injected_hi = -1
      nil
    end

    # Draft state (context K/V rings + f_rnn ring) for snapshot/rewind tests.
    def state_bytes
      @groups.sum { |g| g.state_ranges.sum { |_, words| words * 4 } }
    end

    def snapshot_state
      state_groups = @groups.select { |g| g.state_ranges.any? }
      Compute.check(Compute.run_chain(state_groups.map(&:ctx), state_groups.size, Compute::Mode::STATE_OUT))
      parts = state_groups.flat_map(&:read_state)
      [parts, [@injected_lo, @injected_hi]]
    end

    def snapshot = snapshot_state

    def rewind(state)
      if state.nil? || (state.is_a?(Array) && state[0].nil? && state[1].nil?)
        reset_state!
      else
        restore_state(state[0], state[1])
      end
      nil
    end

    def restore_state(parts, meta = nil)
      state_groups = @groups.select { |g| g.state_ranges.any? }
      index = 0
      state_groups.each do |g|
        count = g.state_ranges.size
        g.write_state(parts && parts[index, count])
        index += count
      end
      if parts
        Compute.check(Compute.run_chain(state_groups.map(&:ctx), state_groups.size, Compute::Mode::STATE_IN))
        @injected_lo, @injected_hi = meta if meta
      else
        reset_state!
      end
      nil
    end

    def close
      @groups.each(&:close)
      @io_cache&.each_value(&:close)
      @io_cache = nil
    end

    # Anchor-first block forecast. pos is the position of the anchor input
    # token (next target position). Returns proposal hashes {id:, q:,
    # confidence:} for slots i_draft_beg..width-1 (sample_from_anchor=false
    # skips the bonus anchor slot 0).
    def propose(pos:, anchor:, width:, temperature: 0.0, rng: Random.new, top_k: 64, p_min: 0.0)
      width = @widths.include?(width) ? width : @max_width
      raise ArgumentError, "unsupported draft width #{width}" unless @widths.include?(width)
      if model.has_markov_context?
        state = f_rnn(pos - 1)
        return [] unless state
      else
        state = nil
      end
      input = block_input(anchor, width)
      hidden = input
      windows = Array.new(model.block_count) { |layer| ctx_window(pos, width, layer) }
      @groups.each do |group|
        next if group.spec.kind == :head
        out = group.forecast_hidden(hidden, pos, width, windows)
        hidden = out
      end
      greedy = temperature.to_f <= 0.0
      normed, base_logits = @head.forecast_head(hidden, width, ctx_window(pos, width), base: !greedy)
      vocab = model.vocab_size
      e = embedding_length
      r = model.markov_rank
      f_rnn_vec = state || []
      markov_state = Array.new(r, 0.0)
      prev = anchor
      first_slot = model.sample_from_anchor? ? 0 : 1
      proposals = []
      (first_slot...width).each do |slot|
        w1_prev = markov_row(prev)
        hidden_i = normed[slot * e, e]
        if model.has_markov_context?
          joint_in = markov_state + w1_prev + hidden_i + f_rnn_vec
          joint = @head.run_markov_joint(joint_in, r)
          gate = joint[0, r].map { |v| sigmoid(v) }
          cand = joint[r, r].map { |v| Math.tanh(v) }
          markov = joint[2 * r, r].map { |v| Math.tanh(v) }
          markov_state = markov_state.each_index.map { |i| cand[i] + gate[i] * (markov_state[i] - cand[i]) }
        else
          markov = w1_prev
        end
        conf = if model.has_confidence_head?
                 @head.run_markov_conf(hidden_i + markov)
               end
        break if p_min.positive? && conf && conf < p_min
        if greedy
          # Greedy: the softcap is monotonic, so the argmax of the raw sum is
          # the argmax of the capped logits; computed on the device over
          # base logits + markov bias + optional w2 bias.
          @head.run_markov_bias_device(markov)
          id = @head.run_markov_argmax(slot)
          q = {id => 1.0}
        else
          bias = @head.run_markov_bias(markov, vocab)
          wbias = markov_w2_bias
          cap = model.final_logit_softcapping
          col = Array.new(vocab) do |j|
            v = base_logits[slot * vocab + j] + bias[j]
            v += wbias[j] if wbias
            cap.positive? ? cap * Math.tanh(v / cap) : v
          end
          id, q = draw(col, temperature, rng, top_k)
        end
        proposals << {id: id, q: q, confidence: conf}
        prev = id
      end
      proposals
    end

    def f_rnn(pos)
      return nil if pos.negative? || pos < @injected_lo || pos > @injected_hi
      return nil if pos < @injected_hi - context_rows + 1
      raw = @head.read_slot(@head.f_rnn_ring + (pos % context_rows) * embedding_length,
                            embedding_length * 4)
      raw.unpack('e*')
    end

    private

    def ctx_window(pos, width, layer = nil)
      hi = [pos - 1, @injected_hi].min
      lo = if layer && model.respond_to?(:swa_layer?) && !model.swa_layer?(layer)
             [@injected_lo, 0].max
           else
             window = model.sliding_window
             window.positive? ? [pos - window + 1, @injected_lo, 0].max : [@injected_lo, 0].max
           end
      n = hi >= lo ? hi - lo + 1 : 0
      [lo, n]
    end

    def block_input(anchor, width)
      e = embedding_length
      out = Array.new(width * e, 0.0)
      anchor_vec = embedding_row(anchor)
      out[0, e] = anchor_vec
      mask = model.tensor('mask_embd.weight')
      (1...width).each do |slot|
        row = read_vector(mask, model.path, slot - 1, e)
        out[slot * e, e] = row
      end
      out.pack('e*')
    end

    def embedding_row(token_id)
      source_path = model.shared_embedding? ? (target&.path || raise('draft needs target embedding')) : model.path
      tensor = if model.shared_embedding?
                 target_tensor('token_embd.weight') || raise(ArgumentError, 'target has no token_embd.weight')
               else
                 model.tensor('token_embd.weight')
               end
      raw = read_vector(tensor, source_path, token_id, embedding_length)
      norm = token_embedding_norm
      return raw unless norm
      sum = raw.sum { |v| v * v }
      inv = 1.0 / Math.sqrt(sum / embedding_length + model.layer_norm_rms_epsilon)
      raw.each_index.map { |i| raw[i] * inv * norm[i] }
    end

    def token_embedding_norm
      return @token_norm if defined?(@token_norm)
      @token_norm = if model.tensors.key?('token_embd_norm.weight')
                      read_vector(model.tensor('token_embd_norm.weight'), model.path, 0, embedding_length)
                    else
                      nil
                    end
    end

    def target_tensor(name)
      return nil unless target
      if target.respond_to?(:tensor)
        target.tensor(name)
      elsif target.respond_to?(:tensors)
        target.tensors[name]
      end
    end

    def markov_row(token)
      tensor = model.tensor('markov_w1.weight')
      row = token.to_i
      raise RangeError, "token #{row} out of markov vocabulary" unless row >= 0 && row < model.vocab_size
      @markov_rows ||= {}
      @markov_rows[[row, model.markov_rank]] ||= read_vector(tensor, model.path, row, model.markov_rank)
    end

    def markov_w2_bias
      return @markov_bias if defined?(@markov_bias)
      @markov_bias = if model.tensors.key?('markov_w2.bias')
                       read_vector(model.tensor('markov_w2.bias'), model.path, 0, model.vocab_size)
                     end
    end

    def conf_bias
      return @conf_bias if defined?(@conf_bias)
      @conf_bias = if model.tensors.key?('conf_proj.bias')
                     read_vector(model.tensor('conf_proj.bias'), model.path, 0, 1).first
                   else
                     0.0
                   end
    end

    def read_vector(tensor, path, row, cols)
      row_bytes = Weights.row_bytes(tensor.type, cols)
      io = (@io_cache ||= {})[path] ||= File.open(path, 'rb')
      io.seek(tensor.offset + row * row_bytes)
      raw = io.read(row_bytes)
      raise EOFError, "short read for #{tensor.name} row #{row}" unless raw && raw.bytesize == row_bytes
      decode_vector(raw, tensor.type, cols)
    end

    def decode_vector(raw, type, cols)
      case type
      when 'F32'
        raw.unpack('e*')
      when 'F16'
        raw.unpack('S<*').map { |h| half_to_float(h) }
      when 'BF16'
        raw.unpack('S<*').map { |h| [h << 16].pack('L<').unpack1('e') }
      when 'Q8_0'
        out = Array.new(cols)
        (cols / 32).times do |b|
          off = b * 34
          d = half_to_float(raw.byteslice(off, 2).unpack1('S<'))
          qs = raw.byteslice(off + 2, 32).unpack('c*')
          32.times { |i| out[b * 32 + i] = d * qs[i] }
        end
        out
      else
        raise ArgumentError, "cannot read #{type} vector on the host; expected F32/F16/BF16/Q8_0"
      end
    end

    def half_to_float(bits)
      sign = (bits >> 15) & 1
      exp = (bits >> 10) & 0x1f
      frac = bits & 0x3ff
      value = if exp.zero?
                frac.zero? ? 0.0 : Math.ldexp(frac.to_f, -24)
              elsif exp == 31
                frac.zero? ? Float::INFINITY : Float::NAN
              else
                Math.ldexp(1.0 + frac / 1024.0, exp - 15)
              end
      sign == 1 ? -value : value
    end

    def sigmoid(x)
      1.0 / (1.0 + Math.exp(-x))
    end

    # Draws from softmax(top_k(col) / temperature), argmax when temp <= 0
    # (llama.cpp DSpark backend_sampling semantics).
    def draw(col, temperature, rng, top_k)
      vocab = col.size
      if temperature.to_f <= 0.0
        best = 0
        best_v = col[0]
        (1...vocab).each do |i|
          if col[i] > best_v
            best = i
            best_v = col[i]
          end
        end
        return [best, {best => 1.0}]
      end
      k = [top_k, vocab].min
      pairs = col.each_with_index.max_by(k) { |v, i| [v, -i] }
      pairs.sort_by! { |v, i| [-v, i] }
      scaled = pairs.map { |v, _| v.to_f / temperature }
      max = scaled.max
      exps = scaled.map { |v| Math.exp(v - max) }
      sum = exps.sum
      probs = exps.map { |v| v / sum }
      u = rng.rand
      cum = 0.0
      idx = 0
      probs.each_with_index do |p, i|
        cum += p
        if u <= cum
          idx = i
          break
        end
        idx = i
      end
      token = pairs[idx][1]
      q = {}
      pairs.each_with_index { |(_, id), i| q[id] = probs[i] }
      [token, q]
    end

    # One arena / Vulkan context of the draft graph.
    class Group
      attr_reader :spec, :ctx, :schedules, :state_ranges, :f_rnn_ring,
                  :io_hidden_in, :io_hidden_out, :io_pos, :io_ctx,
                  :io_inject_features, :io_inject_pos, :io_normed, :io_base_logits

      def initialize(graph, spec, gpu_index:, parent: nil)
        @graph = graph
        @model = graph.model
        @layout = graph.layout
        @spec = spec
        @gpu_index = gpu_index
        @tensors = spec.tensors
        @kv_rings = spec.kv_rings
        @scratch_start = spec.scratch_offset_words
        @scratch_words = spec.scratch_words
        @tables_offset = spec.tables_offset_words
        @schedules = {}
        @state_ranges = []
        setup_io
        create_context(parent)
        load_weights
        settle_bias if kind == :head
        build_schedules
        compact_and_record
        reset_state!
      end

      def kind = @spec.kind

      def build_schedules
        if kind == :layers
          @spec.layers.each { |layer| @state_ranges << [@kv_rings.fetch(layer)[:offset_words], @kv_rings.fetch(layer)[:words]] }
          (1..@layout.inject_rows).each { |rows| record_inject_schedule(rows) }
          @graph.widths.each { |w| record_forecast_schedule(w) }
        else
          @state_ranges << [@f_rnn_ring, @layout.context_ring_words]
          (1..@layout.inject_rows).each { |rows| record_head_inject_schedule(rows) }
          @graph.widths.each { |w| record_head_forecast_schedule(w) }
          record_markov_schedules
        end
        record_reset_schedule
      end

      def reset_state!
        run(DSparkGraph::MODE_RESET) if @schedules.key?(DSparkGraph::MODE_RESET)
      end

      def run(mode)
        raise ArgumentError, "no DSpark schedule mode #{mode}" unless @schedules.key?(mode)
        Compute.check(Compute.run_chain([@ctx], 1, mode))
        nil
      end

      def op_names(mode) = @schedules.fetch(mode).ops.map(&:first)

      def last_times(count)
        buf = "\0" * (8 * count)
        n = Compute.last_times(@ctx, buf, count)
        n.zero? ? [] : buf.unpack('d*')[0, n]
      end

      def read_state
        @state_ranges.map { |offset, words| Compute.read(@ctx, offset, words * 4) }
      end

      def write_state(parts)
        @state_ranges.each_with_index do |(offset, words), i|
          Compute.write(@ctx, offset, parts ? parts.fetch(i) : "\0" * (words * 4))
        end
      end

      def read_slot(offset_words, bytes)
        Compute.read(@ctx, offset_words, bytes)
      end

      def write_slot(offset_words, data)
        Compute.write(@ctx, offset_words, data)
      end

      def run_inject(features, pos, rows)
        mode = DSparkGraph.mode_inject(rows)
        s = @schedules.fetch(mode)
        write_slot(@io_inject_features, features)
        write_slot(@io_inject_pos, [pos].pack('L<'))
        run(mode)
        s
      end

      def forecast_hidden(hidden, pos, width, ctx_windows)
        mode = DSparkGraph.mode_forecast(width)
        write_slot(@io_hidden_in, hidden)
        write_slot(@io_pos, [pos].pack('L<'))
        write_slot(@io_ctx, ctx_windows.flatten.pack('L<*'))
        run(mode)
        read_slot(@io_hidden_out, width * @model.embedding_length * 4)
      end

      def forecast_head(hidden, width, ctx_window, base: true)
        mode = DSparkGraph.mode_forecast(width)
        write_slot(@io_hidden_in, hidden)
        write_slot(@io_pos, [0].pack('L<'))
        write_slot(@io_ctx, ctx_window.pack('L<2'))
        run(mode)
        normed = read_slot(@io_normed, width * @model.embedding_length * 4).unpack('e*')
        logits = base ? read_slot(@io_base_logits, width * @model.vocab_size * 4).unpack('e*') : nil
        [normed, logits]
      end

      def run_markov_joint(input, rank)
        write_slot(@io_markov_in, input.pack('e*'))
        run(DSparkGraph::MODE_JOINT)
        out = read_slot(@io_markov_joint, 3 * rank * 4).unpack('e*')
        if @markov_joint_bias
          out.each_index { |i| out[i] += @markov_joint_bias[i] }
        end
        out
      end

      def run_markov_bias(markov, vocab)
        write_slot(@io_markov_vec, markov.pack('e*'))
        run(DSparkGraph::MODE_BIAS)
        read_slot(@io_markov_bias, vocab * 4).unpack('e*')
      end

      def run_markov_bias_device(markov)
        write_slot(@io_markov_vec, markov.pack('e*'))
        run(DSparkGraph::MODE_BIAS)
        nil
      end

      def run_markov_argmax(slot)
        write_slot(@io_argmax_slot, [slot].pack('L<'))
        run(DSparkGraph::MODE_ARGMAX)
        read_slot(@io_argmax_out, 4).unpack1('L<')
      end

      def run_markov_conf(feat)
        write_slot(@io_conf_in, feat.pack('e*'))
        run(DSparkGraph::MODE_CONF)
        raw = read_slot(@io_conf_out, 4).unpack1('e')
        raw += @conf_bias if @conf_bias
        1.0 / (1.0 + Math.exp(-raw))
      end

      def close
        return unless @ctx
        Compute.free(@ctx)
        @ctx = nil
      end

      private

      def setup_io
        e = @model.embedding_length
        w = @graph.max_width
        @io_hidden_in = @scratch_start
        @io_hidden_out = @io_hidden_in + w * e
        @io_pos = @io_hidden_out + w * e
        @io_ctx = @io_pos + 1
        @io_ctx_words = 2 * @model.block_count
        @io_inject_features = @io_ctx + @io_ctx_words
        @io_inject_pos = @io_inject_features + @layout.inject_feature_words
        cursor = @io_inject_pos + 1
        if kind == :head
          r = @model.markov_rank
          v = @model.vocab_size
          @f_rnn_ring = cursor
          cursor += @layout.context_ring_words
          @io_normed = cursor
          cursor += w * e
          @io_base_logits = cursor
          cursor += w * v
          @io_markov_in = cursor
          cursor += 2 * e + 2 * r
          @io_markov_joint = cursor
          cursor += 3 * r
          @io_markov_vec = cursor
          cursor += r
          @io_markov_bias = cursor
          cursor += v
          @io_conf_in = cursor
          cursor += e + r
          @io_conf_out = cursor
          cursor += 1
          @io_argmax_slot = cursor
          cursor += 1
          @io_argmax_out = cursor
          cursor += 1
        end
        @scratch_base = cursor
        limit_words = @scratch_start + @scratch_words
        raise ArgumentError, "DSparkLayout scratch too small for group #{@spec.id} IO (#{@scratch_base} > #{limit_words})" if @scratch_base > limit_words
        @io_ranges = [
          [@io_hidden_in, w * e], [@io_hidden_out, w * e], [@io_pos, 1], [@io_ctx, @io_ctx_words],
          [@io_inject_features, @layout.inject_feature_words], [@io_inject_pos, 1]
        ]
        if kind == :head
          r = @model.markov_rank
          @io_ranges.concat([
            [@f_rnn_ring, @layout.context_ring_words], [@io_normed, w * e],
            [@io_base_logits, w * @model.vocab_size], [@io_markov_in, 2 * e + 2 * r],
            [@io_markov_joint, 3 * r], [@io_markov_vec, r], [@io_markov_bias, @model.vocab_size],
            [@io_conf_in, e + r], [@io_conf_out, 1],
            [@io_argmax_slot, 1], [@io_argmax_out, 1]
          ])
        end
        @io_ranges.each do |offset, words|
          if offset < @scratch_start || offset + words > limit_words
            raise ArgumentError, "DSparkLayout scratch overflow in group #{@spec.id}"
          end
        end
      end

      def create_context(parent)
        binaries = DSparkGraph::SHADERS.map do |name|
          File.binread(File.join(Citri::Engine::Inkling2::RX7900XTX::ROOT, "build/inkling2/#{name}.spv"))
        end
        profiling = ENV['CITRI_PROFILE_DRAFT'].to_s == '1' ? 1 : 0
        @ctx = Compute.create(@spec.bytes, binaries[0], parent, profiling, 0, 0, 0, @gpu_index)
        @kernels = {DSparkGraph::SHADERS[0] => 0}
        DSparkGraph::SHADERS.drop(1).each_with_index do |name, i|
          code = binaries[i + 1]
          Compute.check(Compute.add_kernel(@ctx, code, code.bytesize))
          @kernels[name] = i + 1
        end
      end

      def load_weights
        buffer = Compute.mapped(@ctx)
        tables = File.binread(File.join(Citri::Engine::Inkling2::RX7900XTX::ROOT, 'build/iq-tables.bin')) +
                 Graph::IQ4_PAIR_LUT + Graph::Q2_0_LUT
        buffer[@tables_offset * 4, tables.bytesize] = tables
        @tensors.each do |name, info|
          tensor = info[:tensor]
          path = tensor_path(name, tensor)
          bytes = info[:bytes]
          File.open(path, 'rb') do |io|
            io.seek(tensor.offset)
            buffer[info[:offset_words] * 4, bytes] = io.read(bytes)
          end
        end
        Compute.check(Compute.upload(@ctx))
      end

      def tensor_path(name, tensor)
        if @model.tensors.key?(name)
          @model.path
        elsif @graph.target
          @graph.target.respond_to?(:path) ? @graph.target.path : raise(ArgumentError, 'target path unavailable')
        else
          raise ArgumentError, "shared tensor #{name} needs a target model"
        end
      end

      def compact_and_record
        ranges = (@io_ranges.map { |off, words| [off * 4, words * 4] } +
                  @state_ranges.map { |off, words| [off * 4, words * 4] }).uniq.sort_by(&:first)
        Compute.check(Compute.compact_staging(@ctx, ranges.flatten.pack('Q*'), ranges.size))
        @schedules.each_value { |s| record_schedule(s) }
        Compute.record_state_transfers(@ctx, @state_ranges) if @state_ranges.any?
      end

      def record_schedule(s)
        Compute.check(Compute.begin_extra(@ctx, s.mode))
        Compute.inputs(@ctx, s.input_ranges) unless s.input_ranges.empty?
        s.ops.each do |name, params, groups|
          Compute.record(@ctx, @kernels.fetch(name), params.pack('L16'), groups)
        end
        s.output_ranges.each { |off, bytes| Compute.output(@ctx, off, bytes) }
        Compute.check(Compute.finish(@ctx))
      end

      def new_schedule(mode, rows)
        s = Schedule.new(@scratch_base, mode, rows)
        yield s
        if s.peak > @scratch_start + @scratch_words
          raise ArgumentError, "DSpark scratch overflow in #{@spec.id} mode #{mode}: peak #{s.peak} > #{@scratch_start + @scratch_words}"
        end
        @schedules[mode] = s
        s
      end

      def eps_bits = Graph.bits(@model.layer_norm_rms_epsilon)
      def freq_bits = Graph.bits(@model.rope_freq_base)

      def tensor_info(name)
        @tensors.fetch(name) { raise KeyError, "missing draft tensor #{name} in group #{@spec.id}" }
      end

      def layer_tensor(layer, suffix)
        tensor_info("blk.#{layer}.#{suffix}")
      end

      def rmsnorm(s, x, n:, rows:, weight:)
        out = s.alloc(rows * n)
        weight_off = weight.is_a?(Hash) ? weight[:offset_words] : weight
        s.emit('rmsnorm', [x, out, weight_off, n, Graph.bits(@model.layer_norm_rms_epsilon), 0], rows)
        out
      end

      def matvec(s, info, x, rows:, cols:, out: nil)
        batch = s.rows
        out ||= s.alloc(batch * rows)
        w_off = info[:offset_words]
        type = info[:type]
        if type == 'F32'
          grid = rows * ((batch + 15) / 16)
          s.emit('f32matvec_tiled', [w_off, x, out, rows, cols, batch], grid)
        else
          qtype = Graph::QTYPE_IDS.fetch(type) { raise ArgumentError, "unsupported draft weight type #{type}" }
          qx = 0
          if INT_TYPES.include?(type) && ENV['CITRON_SCALAR'].to_s.empty? && (cols % 32).zero?
            blocks = cols / 32
            qx = s.alloc(batch * blocks * 10)
            s.emit('quantize_x', [x, qx, blocks, batch], (batch * blocks + 63) / 64)
          end
          params = [w_off, x, out, rows, cols, qtype, info[:row_bytes], 0, 0,
                    Graph.bits(1.0), 0, 0, 0, @tables_offset, qx, batch]
          s.emit('quant_matvec_tiled', params, rows)
        end
        out
      end

      def head_rmsnorm(s, x, rows:, dim:, weight_info:)
        out = s.alloc(rows * dim)
        s.emit('rmsnorm', [x, out, weight_info[:offset_words], dim, Graph.bits(@model.layer_norm_rms_epsilon), 0], rows)
        out
      end

      def rope(s, x, out, rows:, n_heads:, pos_ptr:, n_rot:)
        s.emit('dspark_rope', [x, out, rows, n_heads, @model.head_dim, n_rot, pos_ptr, freq_bits], rows * n_heads)
        out
      end

      def record_inject_schedule(rows)
        mode = DSparkGraph.mode_inject(rows)
        new_schedule(mode, rows) do |s|
          s.add_input(@io_inject_features, rows * @model.target_layers.size * @model.embedding_length * 4)
          s.add_input(@io_inject_pos, 4)
          @spec.layers.each do |layer|
            mark = s.mark
            e = @model.embedding_length
            ctx = s.alloc(rows * e)
            s.emit('dspark_ctx_mix',
                   [@io_inject_features, layer_tensor(layer, 'ctx_mix.weight')[:offset_words],
                    layer_tensor(layer, 'ctx_norm.weight')[:offset_words], ctx,
                    @model.target_layers.size, e, Graph.bits(@model.layer_norm_rms_epsilon), rows], rows)
            kv_dim = @model.head_count_kv * @model.head_dim
            k = matvec(s, layer_tensor(layer, 'attn_k_ctx.weight'), ctx, rows: kv_dim, cols: e)
            v = matvec(s, layer_tensor(layer, 'attn_v_ctx.weight'), ctx, rows: kv_dim, cols: e)
            kn = head_rmsnorm(s, k, rows: rows * @model.head_count_kv, dim: @model.head_dim,
                              weight_info: layer_tensor(layer, 'attn_k_ctx_norm.weight'))
            kr = s.alloc(rows * kv_dim)
            rope(s, kn, kr, rows: rows, n_heads: @model.head_count_kv, pos_ptr: @io_inject_pos,
                 n_rot: @model.rope_dimension_count)
            ring = @kv_rings.fetch(layer)
            kcache = ring[:offset_words]
            kv_words = ring[:k_words]
            vcache = kcache + ring[:ring] * kv_words
            grid = (rows * kv_dim + 63) / 64
            s.emit('dspark_store_kv',
                   [kr, v, kcache, vcache, @io_inject_pos, rows, @model.head_count_kv,
                    @model.head_dim, ring[:ring] - 1, kv_words], grid)
            s.release(mark)
          end
        end
      end

      def record_forecast_schedule(width)
        mode = DSparkGraph.mode_forecast(width)
        new_schedule(mode, width) do |s|
          e = @model.embedding_length
          s.add_input(@io_hidden_in, width * e * 4)
          s.add_input(@io_pos, 4)
          s.add_input(@io_ctx, 8 * @model.block_count)
          x = @io_hidden_in
          @spec.layers.each_with_index do |layer, idx|
            mark = s.mark
            last = idx == @spec.layers.size - 1
            out = last ? @io_hidden_out : s.alloc(width * e)
            held = s.mark
            norm = rmsnorm(s, x, n: e, rows: width, weight: layer_tensor(layer, 'attn_norm.weight'))
            q_dim = @model.head_count * @model.head_dim
            kv_dim = @model.head_count_kv * @model.head_dim
            d = @model.head_dim
            q = matvec(s, layer_tensor(layer, 'attn_q.weight'), norm, rows: q_dim, cols: e)
            k = matvec(s, layer_tensor(layer, 'attn_k.weight'), norm, rows: kv_dim, cols: e)
            v = matvec(s, layer_tensor(layer, 'attn_v.weight'), norm, rows: kv_dim, cols: e)
            qn = head_rmsnorm(s, q, rows: width * @model.head_count, dim: d,
                              weight_info: layer_tensor(layer, 'attn_q_norm.weight'))
            kn = head_rmsnorm(s, k, rows: width * @model.head_count_kv, dim: d,
                              weight_info: layer_tensor(layer, 'attn_k_norm.weight'))
            qr = s.alloc(width * q_dim)
            kr = s.alloc(width * kv_dim)
            rope(s, qn, qr, rows: width, n_heads: @model.head_count, pos_ptr: @io_pos,
                 n_rot: @model.rope_dimension_count)
            rope(s, kn, kr, rows: width, n_heads: @model.head_count_kv, pos_ptr: @io_pos,
                 n_rot: @model.rope_dimension_count)
            attn_out = s.alloc(width * q_dim)
            ring = @kv_rings.fetch(layer)
            kcache = ring[:offset_words]
            kv_words = ring[:k_words]
            vcache = kcache + ring[:ring] * kv_words
            s.emit('dspark_attn',
                   [qr, kr, v, kcache, vcache, attn_out, @io_pos, @io_ctx + 2 * layer, width,
                    ring[:ring] - 1, @model.head_count, @model.head_count_kv, d,
                    kv_words], width * @model.head_count)
            proj = matvec(s, layer_tensor(layer, 'attn_output.weight'), attn_out, rows: e, cols: q_dim)
            res = s.alloc(width * e)
            s.emit('dspark_add', [x, proj, res, width * e], (width * e + 63) / 64)
            ffn_norm = rmsnorm(s, res, n: e, rows: width, weight: layer_tensor(layer, 'ffn_norm.weight'))
            f = @model.feed_forward_length
            gate = matvec(s, layer_tensor(layer, 'ffn_gate.weight'), ffn_norm, rows: f, cols: e)
            up = matvec(s, layer_tensor(layer, 'ffn_up.weight'), ffn_norm, rows: f, cols: e)
            act = s.alloc(width * f)
            s.emit('dspark_swiglu', [gate, up, act, width * f], (width * f + 63) / 64)
            down = matvec(s, layer_tensor(layer, 'ffn_down.weight'), act, rows: e, cols: f)
            s.emit('dspark_add', [res, down, out, width * e], (width * e + 63) / 64)
            s.release(held)
            x = out
          end
          s.add_output(@io_hidden_out, width * e * 4)
        end
      end

      def record_head_inject_schedule(rows)
        mode = DSparkGraph.mode_inject(rows)
        new_schedule(mode, rows) do |s|
          e = @model.embedding_length
          s.add_input(@io_inject_features, rows * @model.target_layers.size * e * 4)
          s.add_input(@io_inject_pos, 4)
          ctx = s.alloc(rows * e)
          s.emit('dspark_ctx_mix',
                 [@io_inject_features, tensor_info('markov_ctx_mix.weight')[:offset_words],
                  tensor_info('markov_ctx_norm.weight')[:offset_words], ctx,
                  @model.target_layers.size, e, Graph.bits(@model.layer_norm_rms_epsilon), rows], rows)
          s.emit('dspark_store_ring',
                 [ctx, @f_rnn_ring, @io_inject_pos, rows, e, @model.context_rows],
                 (rows * e + 63) / 64)
          s.add_output(@f_rnn_ring, @layout.context_ring_words * 4)
        end
      end

      def record_head_forecast_schedule(width)
        mode = DSparkGraph.mode_forecast(width)
        new_schedule(mode, width) do |s|
          e = @model.embedding_length
          v = @model.vocab_size
          s.add_input(@io_hidden_in, width * e * 4)
          s.add_input(@io_pos, 4)
          s.add_input(@io_ctx, 8)
          normed = s.alloc(width * e)
          s.emit('rmsnorm', [@io_hidden_in, normed, tensor_info('output_norm.weight')[:offset_words],
                             e, Graph.bits(@model.layer_norm_rms_epsilon), 0], width)
          s.emit('dspark_copy', [normed, @io_normed, width * e], (width * e + 63) / 64)
          matvec(s, tensor_info('output.weight'), normed, rows: v, cols: e, out: @io_base_logits)
          s.add_output(@io_normed, width * e * 4)
          s.add_output(@io_base_logits, width * v * 4)
        end
      end

      def record_markov_schedules
        r = @model.markov_rank
        e = @model.embedding_length
        n_joint = 2 * e + 2 * r
        new_schedule(DSparkGraph::MODE_JOINT, 1) do |s|
          s.add_input(@io_markov_in, n_joint * 4)
          matvec(s, tensor_info('joint_proj.weight'), @io_markov_in, rows: 3 * r, cols: n_joint,
                 out: @io_markov_joint)
          s.add_output(@io_markov_joint, 3 * r * 4)
        end
        new_schedule(DSparkGraph::MODE_BIAS, 1) do |s|
          s.add_input(@io_markov_vec, r * 4)
          matvec(s, tensor_info('markov_w2.weight'), @io_markov_vec, rows: @model.vocab_size,
                 cols: r, out: @io_markov_bias)
          s.add_output(@io_markov_bias, @model.vocab_size * 4)
        end
        new_schedule(DSparkGraph::MODE_ARGMAX, 1) do |s|
          s.add_input(@io_argmax_slot, 4)
          wbias = @model.tensors.key?('markov_w2.bias') ? tensor_info('markov_w2.bias')[:offset_words] : 0
          s.emit('dspark_argmax',
                 [@io_base_logits, @io_markov_bias, wbias, @io_argmax_out, @io_argmax_slot,
                  @model.vocab_size, wbias.zero? ? 0 : 1], 1)
          s.add_output(@io_argmax_out, 4)
        end
        return unless @model.has_confidence_head?
        new_schedule(DSparkGraph::MODE_CONF, 1) do |s|
          s.add_input(@io_conf_in, (e + r) * 4)
          matvec(s, tensor_info('conf_proj.weight'), @io_conf_in, rows: 1, cols: e + r,
                 out: @io_conf_out)
          s.add_output(@io_conf_out, 4)
        end
      end

      def record_reset_schedule
        s = Schedule.new(@scratch_base, DSparkGraph::MODE_RESET, 1)
        @state_ranges.each do |offset, words|
          s.emit('fill_zero', [offset, words], (words + 63) / 64)
        end
        @schedules[DSparkGraph::MODE_RESET] = s
      end

      def settle_bias
        @markov_joint_bias = if @model.tensors.key?('joint_proj.bias')
                               vec = read_bias('joint_proj.bias', 3 * @model.markov_rank)
                               vec
                             end
        @conf_bias = if @model.tensors.key?('conf_proj.bias')
                       read_bias('conf_proj.bias', 1).first
                     end
      end

      def read_bias(name, cols)
        # Bias tensors are loaded in the arena; read their F32 words from the
        # host staging after upload would race with device? They are static
        # weights, read directly from the mapped buffer only during setup.
        info = tensor_info(name)
        path = @graph.model.tensors.key?(name) ? @graph.model.path : @graph.target.path
        File.open(path, 'rb') do |io|
          io.seek(info[:tensor].offset)
          raw = io.read(Weights.tensor_bytes(info[:tensor]))
          @graph.send(:decode_vector, raw, info[:type], cols)
        end
      end
    end

    class Schedule
      attr_reader :ops, :input_ranges, :output_ranges, :peak, :mode, :rows

      def initialize(base_words, mode, rows)
        @words = @peak = base_words
        @mode = mode
        @rows = rows
        @ops = []
        @input_ranges = []
        @output_ranges = []
      end

      attr_reader :rows
      def mark = @words
      def release(m) = @words = m

      def alloc(n)
        offset = @words
        @words += n
        @peak = @words if @words > @peak
        offset
      end

      def emit(name, params, groups)
        raise ArgumentError, "too many params for #{name}" if params.size > 16
        raise ArgumentError, "invalid workgroup count #{groups} for #{name}" unless groups.is_a?(Integer) && groups.positive?
        row = params.dup
        row.fill(0, row.size...16)
        @ops << [name, row, groups]
      end

      def add_input(offset_words, bytes)
        @input_ranges << [offset_words * 4, bytes]
      end

      def add_output(offset_words, bytes)
        @output_ranges << [offset_words * 4, bytes]
      end
    end
  end
end
