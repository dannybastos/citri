require_relative 'base'
require_relative 'weights'

class Citri::Engine::Inkling2::RX7900XTX
  # Tensor/state layout and group decomposition of the DSpark draft graph.
  # Each group is one Vulkan arena (weights + draft context K/V ring +
  # scratch), kept under the 4 GiB storage-buffer limit (0xffffffff bytes),
  # mirroring the target's Graph::Group layout rules.
  class DSparkLayout
    ARENA_LIMIT = 0xffffffff
    TABLES_BYTES = 33_792 + 2048 # IQ grids + IQ4_PAIR_LUT + Q2_0_LUT (graph.rb)
    ALIGN_WORDS = 4
    LAYER_PAD = 4096
    INJECT_ROWS = 8

    Group = Struct.new(:id, :kind, :layers, :bytes, :weights_bytes, :kv_bytes, :scratch_bytes,
                       :tensors, :kv_rings, :scratch_offset_words, :scratch_words,
                       :tables_offset_words, keyword_init: true)
    Plan = Struct.new(:groups, :bytes, :max_group_bytes, keyword_init: true) do
      def head
        groups.find { |g| g.kind == :head }
      end

      def group_for_layer(layer)
        groups.find { |g| g.layers.include?(layer) }
      end
    end

    attr_reader :model, :target, :width, :n_layers, :embedding_length, :feed_forward_length,
                :head_count, :head_count_kv, :head_dim, :n_target, :markov_rank,
                :vocab_size, :block_size, :sliding_window, :context_rows, :context_size

    def initialize(model, target: nil, width: 4, context_size: nil)
      @model = model
      @target = target
      @n_layers = model.block_count
      @embedding_length = model.embedding_length
      @feed_forward_length = model.feed_forward_length
      @head_count = model.head_count
      @head_count_kv = model.head_count_kv
      @head_dim = model.head_dim
      @n_target = model.target_layers.size
      @markov_rank = model.markov_rank
      @vocab_size = model.vocab_size
      @block_size = model.block_size
      @sliding_window = model.sliding_window
      @context_rows = @block_size + 1
      unless width.is_a?(Integer) && width >= 1 && width <= @block_size
        raise ArgumentError, "draft block width must be between 1 and #{@block_size}, not #{width.inspect}"
      end
      @width = width
      @context_size = context_size
      unless @context_size.nil? || (@context_size.is_a?(Integer) && @context_size.positive?)
        raise ArgumentError, "draft context_size must be a positive integer, not #{context_size.inspect}"
      end
      resolve_context_size!
      plan
    end

    # F32 K+V words for one draft KV position (K and V share the buffer).
    def kv_words_per_position
      @kv_words_per_position ||= 2 * head_count_kv * head_dim
    end

    def kv_bytes_per_position
      @kv_bytes_per_position ||= kv_words_per_position * 4
    end

    def swa_layer?(layer)
      !model.respond_to?(:swa_layer?) || model.swa_layer?(layer)
    end

    def non_swa_layers?
      n_layers.times.any? { |layer| !swa_layer?(layer) }
    end

    def ring_size(layer)
      @ring_sizes ||= {}
      @ring_sizes[layer] ||= begin
        capacity = context_size
        span = if swa_layer?(layer)
                 [sliding_window, capacity].min
               else
                 capacity
               end
        span = [span, width].max
        raise ArgumentError, "invalid sliding window #{span} for layer #{layer}" unless span.positive?
        1 << (span - 1).bit_length
      end
    end

    def layer_kv_words(layer)
      ring_size(layer) * kv_words_per_position
    end

    def layer_kv_bytes(layer)
      layer_kv_words(layer) * 4
    end

    # Per-position f_rnn/tap context state kept for the markov head.
    def context_ring_words
      context_rows * embedding_length
    end

    def inject_rows = INJECT_ROWS
    def inject_feature_words = INJECT_ROWS * n_target * embedding_length

    # Shared IO buffer words of a group (hidden in/out, positions, per-layer
    # ctx window scalars [lo, n], injection features).
    def io_words
      2 * width * embedding_length + inject_feature_words + 2 * n_layers + 16
    end

    # Conservative per-layer scratch for a block of `width` rows: IO buffers,
    # projections, normalization/rope/attention temporaries and SwiGLU FFN
    # buffers plus the Q8_0 activation records of the quantized matvecs.
    def block_scratch_words
      w = width
      e = embedding_length
      h = head_count
      kv = head_count_kv
      d = head_dim
      f = feed_forward_length
      io_words + 14 * w * e + 5 * w * h * d + 5 * w * kv * d + 8 * w * f +
        6 * w * (e + f) / 32 * 10 + 512
    end

    def head_scratch_words
      w = width
      e = embedding_length
      r = markov_rank
      v = vocab_size
      io_words + context_ring_words + 3 * w * e + w * v + 6 * (2 * e + 2 * r) + 6 * r +
        v + (e + r) + 6 * w * v / 32 * 10 + 1024
    end

    def plan
      @plan ||= build_plan
    end

    def bytes = plan.bytes

    private

    def next_group_id
      @group_seq = (@group_seq || 0) + 1
      format('draft-%02d', @group_seq)
    end

    def aligned_words(words)
      (words + ALIGN_WORDS - 1) / ALIGN_WORDS * ALIGN_WORDS
    end

    def tensor_bytes_for(tensor)
      Weights.tensor_bytes(tensor)
    end

    def layer_tensor_names(layer)
      prefix = "blk.#{layer}."
      model.tensors.keys.select { |name| name.start_with?(prefix) }.sort
    end

    def root_tensor_names
      model.tensors.keys.reject { |name| name.match?(/\Ablk\.\d+\./) || name == 'token_embd.weight' }.sort
    end

    def target_tensor(name)
      return nil unless target
      if target.respond_to?(:tensor)
        target.tensor(name)
      elsif target.respond_to?(:tensors)
        target.tensors[name]
      end
    end

    def head_tensors
      entries = {}
      root_tensor_names.each do |name|
        t = model.tensors.fetch(name)
        entries[name] = [t, tensor_bytes_for(t)]
      end
      if model.respond_to?(:shared_output?) && model.shared_output?
        t = target_tensor('output.weight')
        raise ArgumentError, 'draft has no output.weight and target has no output.weight' unless t
        entries['output.weight'] = [t, tensor_bytes_for(t)]
      end
      entries
    end

    def layer_weights_bytes(layer)
      layer_tensor_names(layer).sum { |name| tensor_bytes_for(model.tensors.fetch(name)) }
    end

    def layer_cost(layer)
      layer_weights_bytes(layer) + layer_kv_bytes(layer)
    end

    # A camada global (não-SWA) precisa guardar o contexto inteiro no anel KV;
    # sem uma capacidade explícita, limita-a ao maior power of two que cabe na
    # arena de 4 GiB (o engine sempre passa a capacidade real resolvida).
    def resolve_context_size!
      return @context_size if @context_size
      owner = if target && target.respond_to?(:context_length) && target.context_length.to_i.positive?
                target
              elsif model.respond_to?(:context_length) && model.context_length.to_i.positive?
                model
              end
      requested = owner ? owner.context_length.to_i : 4096
      caps = [requested]
      n_layers.times do |layer|
        next if swa_layer?(layer)
        fixed = layer_weights_bytes(layer) + block_scratch_words * 4 + TABLES_BYTES + 4096
        available = ARENA_LIMIT - fixed
        max_positions = available / kv_bytes_per_position
        if max_positions < 2
          raise ArgumentError, "draft layer blk.#{layer} cannot hold any context position in the 4 GiB arena"
        end
        caps << (1 << (max_positions.bit_length - 1))
      end
      @context_size = caps.min
    end

    def build_plan
      fixed_bytes = block_scratch_words * 4 + TABLES_BYTES
      groups = []
      current = []
      current_cost = 0
      n_layers.times do |layer|
        cost = layer_cost(layer)
        if fixed_bytes + cost > ARENA_LIMIT
          raise ArgumentError, "draft layer blk.#{layer} needs #{cost + fixed_bytes} bytes and exceeds the 4 GiB arena limit"
        end
        if !current.empty? && fixed_bytes + current_cost + cost > ARENA_LIMIT
          groups << allocate_layer_group(current)
          current = []
          current_cost = 0
        end
        current << layer
        current_cost += cost
      end
      groups << allocate_layer_group(current) unless current.empty?
      groups << allocate_head_group
      total = groups.sum(&:bytes)
      max = groups.map(&:bytes).max || 0
      raise ArgumentError, "draft group of #{max} bytes exceeds the 4 GiB arena limit" if max > ARENA_LIMIT
      Plan.new(groups: groups, bytes: total, max_group_bytes: max)
    end

    def allocate_layer_group(layers)
      words = 0
      tensors = {}
      weights_bytes = 0
      layers.each do |layer|
        layer_tensor_names(layer).each do |name|
          t = model.tensors.fetch(name)
          bytes = tensor_bytes_for(t)
          offset = words
          words += aligned_words((bytes + 3) / 4)
          weights_bytes += bytes
          tensors[name] = tensor_info(offset, t, bytes)
        end
      end
      kv_rings = {}
      kv_bytes = 0
      layers.each do |layer|
        w = layer_kv_words(layer)
        offset = words
        words += aligned_words(w)
        kv_bytes += w * 4
        kv_rings[layer] = { offset_words: offset, words: w, ring: ring_size(layer),
                            per_position_words: kv_words_per_position,
                            k_words: head_count_kv * head_dim }
      end
      scratch_offset = words
      scratch_words = aligned_words(block_scratch_words)
      words += scratch_words
      tables_offset = words
      words += aligned_words((TABLES_BYTES + 3) / 4)
      total = words * 4
      if total > ARENA_LIMIT
        raise ArgumentError, "draft layer group #{layers.inspect} needs #{total} bytes and exceeds the 4 GiB arena limit"
      end
      Group.new(id: next_group_id, kind: :layers, layers: layers, bytes: total,
                weights_bytes: weights_bytes, kv_bytes: kv_bytes,
                scratch_bytes: scratch_words * 4, tensors: tensors, kv_rings: kv_rings,
                scratch_offset_words: scratch_offset, scratch_words: scratch_words,
                tables_offset_words: tables_offset)
    end

    def allocate_head_group
      words = 0
      tensors = {}
      weights_bytes = 0
      head_tensors.each do |name, (t, bytes)|
        offset = words
        words += aligned_words((bytes + 3) / 4)
        weights_bytes += bytes
        tensors[name] = tensor_info(offset, t, bytes)
      end
      scratch_offset = words
      scratch_words = aligned_words([head_scratch_words, block_scratch_words].max)
      words += scratch_words
      tables_offset = words
      words += aligned_words((TABLES_BYTES + 3) / 4)
      total = words * 4
      if total > ARENA_LIMIT
        raise ArgumentError, "draft head group needs #{total} bytes and exceeds the 4 GiB arena limit"
      end
      Group.new(id: next_group_id, kind: :head, layers: [], bytes: total,
                weights_bytes: weights_bytes, kv_bytes: 0,
                scratch_bytes: scratch_words * 4, tensors: tensors, kv_rings: {},
                scratch_offset_words: scratch_offset, scratch_words: scratch_words,
                tables_offset_words: tables_offset)
    end

    def tensor_info(offset, tensor, bytes)
      {
        offset_words: offset, bytes: bytes, type: tensor.type,
        cols: tensor.dims[0], rows: tensor.dims[1] || 1,
        row_bytes: Weights.row_bytes(tensor.type, tensor.dims[0]),
        name: tensor.name, tensor: tensor
      }
    end
  end
end
