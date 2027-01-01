require_relative 'base'
require_relative 'gguf'
require_relative 'weights'

class Citri::Engine::Inkling2::RX7900XTX
  # GGUF DSpark (dflash) layout mapped from deps/llama.cpp:
  #   - src/models/dflash.cpp + dspark.cpp (hparams, tensores e grafo)
  #   - gguf-py/gguf/constants.py (nomes de metadata/tensor)
  #   - conversion/inkling2.py (mtp.safetensors -> GGUF DSpark via --dspark)
  module DSparkSpec
    ARCH = 'dflash'.freeze
    TENSOR_PREFIX = 'dflash.'.freeze

    REQUIRED_METADATA = %w[
      dflash.block_count
      dflash.embedding_length
      dflash.feed_forward_length
      dflash.attention.head_count
      dflash.attention.head_count_kv
      dflash.attention.key_length
      dflash.attention.value_length
      dflash.attention.layer_norm_rms_epsilon
      dflash.attention.sliding_window
      dflash.block_size
      dflash.target_layers
      dflash.has_markov_context
    ].freeze

    OPTIONAL_METADATA = %w[
      dflash.context_length
      dflash.sample_from_anchor
      dflash.has_confidence_head
      dflash.attention.causal
      dflash.attention.sliding_window_pattern
      dflash.rope.dimension_count
      dflash.rope.freq_base
      dflash.final_logit_softcapping
      dflash.file_type
    ].freeze

    ROOT_TENSORS = %w[
      markov_w1.weight
      markov_w2.weight
      joint_proj.weight
      joint_proj.bias
      markov_ctx_mix.weight
      markov_ctx_norm.weight
      mask_embd.weight
      token_embd_norm.weight
      output_norm.weight
    ].freeze

    LAYER_TENSORS = %w[
      blk.%d.attn_norm.weight
      blk.%d.attn_q.weight
      blk.%d.attn_k.weight
      blk.%d.attn_v.weight
      blk.%d.attn_output.weight
      blk.%d.attn_q_norm.weight
      blk.%d.attn_k_norm.weight
      blk.%d.ffn_norm.weight
      blk.%d.ffn_gate.weight
      blk.%d.ffn_up.weight
      blk.%d.ffn_down.weight
      blk.%d.ctx_mix.weight
      blk.%d.ctx_norm.weight
      blk.%d.attn_k_ctx.weight
      blk.%d.attn_v_ctx.weight
      blk.%d.attn_k_ctx_norm.weight
    ].freeze

    OPTIONAL_TENSORS = %w[
      markov_w2.bias
      conf_proj.weight
      conf_proj.bias
      mask_embd.weight
      token_embd.weight
      output.weight
    ].freeze

    # mtp.safetensors (e o alvo compartilhado) -> GGUF DSpark, de
    # Inkling2DSparkModel em conversion/inkling2.py.
    CONVERSION = {
      'mtp.markov_head.markov_w1.weight' => 'markov_w1.weight',
      'mtp.markov_head.rnn_proj.weight' => 'joint_proj.weight',
      'mtp.markov_head.rnn_proj.bias' => 'joint_proj.bias',
      'mtp.markov_head.dflare_norm.weight' => 'markov_ctx_norm.weight',
      'mtp.markov_head.fold.weight' => 'markov_w2.weight',
      'mtp.markov_head.fold.bias' => 'markov_w2.bias',
      'mtp.norm.weight' => 'output_norm.weight',
      'target.embed_norm' => 'token_embd_norm.weight',
      'mtp.mask_embed' => 'mask_embd.weight'
    }.freeze

    CONVERSION_LAYERS = {
      'self_attn.k_proj_ctx.weight' => 'blk.%d.attn_k_ctx.weight',
      'self_attn.v_proj_ctx.weight' => 'blk.%d.attn_v_ctx.weight',
      'self_attn.k_norm_ctx.weight' => 'blk.%d.attn_k_ctx_norm.weight',
      'dflare_norm.weight' => 'blk.%d.ctx_norm.weight'
    }.freeze

    # mtp.fuse_weight (linhas por camada + markov) -> softmax por linha.
    FUSE_TENSORS = {
      layer: 'blk.%d.ctx_mix.weight',
      markov: 'markov_ctx_mix.weight'
    }.freeze
  end

  # Loader/validator of the Inkling-2-Mini DSpark draft GGUF (architecture
  # dflash, markov head rnn_hidden; optional confidence head and target
  # embedding/output fallback like llama.cpp's dflash/dspark loader).
  class DSparkModel
    attr_reader :path, :gguf

    def initialize(path, target: nil)
      @path = path
      @gguf = GGUF.new(path)
      @target = target
      validate!
    end

    def metadata = @gguf.metadata
    def tensors = @gguf.tensors
    def tensor(name) = @gguf.tensors[name]

    def architecture = metadata['general.architecture']
    def name = metadata['general.name']
    def arch(key) = metadata["#{DSparkSpec::ARCH}.#{key}"]

    def block_count = arch('block_count')
    def embedding_length = arch('embedding_length')
    def feed_forward_length = arch('feed_forward_length')
    def head_count = arch('attention.head_count')
    def head_count_kv = arch('attention.head_count_kv')
    def key_length = arch('attention.key_length')
    def value_length = arch('attention.value_length')
    def head_dim = key_length
    def layer_norm_rms_epsilon = arch('attention.layer_norm_rms_epsilon').to_f
    def sliding_window = arch('attention.sliding_window').to_i
    def block_size = arch('block_size').to_i
    def target_layers = arch('target_layers')
    alias target_layer_ids target_layers
    def n_target = target_layers.size
    def context_length = metadata['dflash.context_length']
    def final_logit_softcapping = metadata.fetch('dflash.final_logit_softcapping', 0.0).to_f
    def rope_dimension_count = metadata.fetch('dflash.rope.dimension_count', 0).to_i
    def rope_freq_base = metadata.fetch('dflash.rope.freq_base', 10_000.0).to_f
    # DSpark llama.cpp defaults sample_from_anchor to true when the key is absent.
    def sample_from_anchor? = flag('sample_from_anchor', true)
    def has_markov_context? = flag('has_markov_context', false)
    def has_confidence_head? = !!@confidence_head

    def markov_rank = tensor('markov_w1.weight').dims[0]
    def markov_vocab = tensor('markov_w2.weight').dims[1]
    def vocab_size = markov_vocab
    # Anchor-first block: slot 0 is the anchor; with sample_from_anchor=false
    # (Inkling2 conversion) slot 0 is a bonus anchor and not a prediction.
    def draft_capacity = sample_from_anchor? ? block_size : block_size - 1
    # Context rows kept for the markov head (h_nextn equivalent): block_size + 1.
    def context_rows = block_size + 1
    def shared_output? = !tensors.key?('output.weight')
    def shared_embedding? = !tensors.key?('token_embd.weight')

    def sliding_window_pattern
      @sliding_window_pattern
    end

    def swa_layer?(index)
      sliding_window_pattern.fetch(index)
    end

    # Validates runtime compatibility with the Inkling-2-Mini target (same
    # hidden size, vocab and visit-index space for target layers).
    def validate_target!(target = @target)
      raise ArgumentError, 'draft needs a target model for compatibility checks' unless target
      return true if @target_checked == target
      unless target.embedding_length == embedding_length
        raise ArgumentError, "draft embedding_length #{embedding_length} does not match target #{target.embedding_length}"
      end
      unless target.respond_to?(:slot_count)
        raise ArgumentError, 'target does not expose slot_count for target_layers validation'
      end
      max_visit = target.slot_count
      unless target_layers.all? { |v| v >= 0 && v <= max_visit }
        raise ArgumentError, "draft target_layers #{target_layers.inspect} exceed target visits 0..#{max_visit}"
      end
      target_vocab = target.respond_to?(:vocab_size_unpadded) ? target.vocab_size_unpadded : target.vocab_size
      unless vocab_size == target_vocab
        raise ArgumentError, "draft vocab #{vocab_size} does not match target unpadded vocab #{target_vocab}"
      end
      @target_checked = target
      true
    end

    private

    def flag(key, default)
      return default unless metadata.key?("dflash.#{key}")
      value = metadata["dflash.#{key}"]
      case value
      when true, 1 then true
      when false, 0 then false
      when 'true', '1' then true
      when 'false', '0' then false
      else raise ArgumentError, "invalid boolean dflash.#{key}: #{value.inspect}"
      end
    end

    def validate!
      unless architecture == DSparkSpec::ARCH
        raise ArgumentError, "unsupported architecture: #{architecture.inspect} (expected #{DSparkSpec::ARCH})"
      end
      DSparkSpec::REQUIRED_METADATA.each do |key|
        raise ArgumentError, "missing metadata: #{key}" unless metadata.key?(key)
      end
      validate_metadata!
      validate_tensors!
      validate_target!(@target) if @target
    end

    def validate_metadata!
      %w[block_count embedding_length feed_forward_length attention.head_count
         attention.head_count_kv attention.key_length attention.value_length
         attention.sliding_window block_size].each do |key|
        value = arch(key)
        raise ArgumentError, "invalid dflash.#{key}: #{value.inspect}" unless value.is_a?(Integer) && value.positive?
      end
      unless key_length == value_length
        raise ArgumentError, "dflash key_length #{key_length} differs from value_length #{value_length}"
      end
      if (head_count % head_count_kv).nonzero?
        raise ArgumentError, "dflash head_count #{head_count} is not divisible by head_count_kv #{head_count_kv}"
      end
      eps = arch('attention.layer_norm_rms_epsilon')
      raise ArgumentError, "invalid dflash.attention.layer_norm_rms_epsilon: #{eps.inspect}" unless eps.is_a?(Numeric) && eps.positive?
      raise ArgumentError, 'dflash.block_size must be at least 2' if block_size < 2
      layers = target_layers
      unless layers.is_a?(Array) && !layers.empty? &&
             layers.all? { |v| v.is_a?(Integer) && v >= 0 } &&
             layers == layers.uniq.sort
        raise ArgumentError, "invalid dflash.target_layers: #{layers.inspect} (expected sorted unique nonnegative visits)"
      end
      @sliding_window_pattern = if metadata.key?('dflash.attention.sliding_window_pattern')
                                  pattern = metadata['dflash.attention.sliding_window_pattern']
                                  unless pattern.is_a?(Array) && pattern.size == block_count
                                    raise ArgumentError, "expected dflash.attention.sliding_window_pattern to have #{block_count} entries"
                                  end
                                  pattern.map { |v| v == true || v == 1 }
                                else
                                  Array.new(block_count, true)
                                end
    end

    def validate_tensors!
      emb = embedding_length
      q_dim = head_count * head_dim
      kv_dim = head_count_kv * head_dim
      rank = nil
      vocab = nil
      expected = {}
      expected['markov_w1.weight'] = [[nil, nil], :derive_rank_vocab]
      expected['markov_w2.weight'] = [[nil, nil], :derive_rank_vocab]
      expected['output_norm.weight'] = [[emb], :any]
      expected['mask_embd.weight'] = [[emb, block_size - 1], :any] if block_size > 1
      if has_markov_context?
        # ranks/vocab derive below; joint dims depends on them
        expected['markov_ctx_mix.weight'] = [[n_target], :any]
        expected['markov_ctx_norm.weight'] = [[emb], :any]
      else
        if tensors.key?('markov_ctx_norm.weight') || tensors.key?('markov_ctx_mix.weight')
          raise ArgumentError, "DSpark model has markov_ctx_norm/markov_ctx_mix but 'dflash.has_markov_context' is not true"
        end
      end

      # markov_w1/w2: [rank, vocab], same rank and vocab.
      w1 = fetch_tensor!('markov_w1.weight')
      check_tensor_shape!(w1, 2, 'markov_w1.weight')
      w2 = fetch_tensor!('markov_w2.weight')
      check_tensor_shape!(w2, 2, 'markov_w2.weight')
      rank, vocab = w1.dims
      if w2.dims != [rank, vocab]
        raise ArgumentError, "unexpected dims #{w2.dims.inspect} for markov_w2.weight (expected [#{rank}, #{vocab}])"
      end
      validate_type!(w1)
      validate_type!(w2)
      check_optional('markov_w2.bias', [vocab])

      if has_markov_context?
        joint_in = 2 * emb + 2 * rank
        check_required('joint_proj.weight', [joint_in, 3 * rank])
        check_required('joint_proj.bias', [3 * rank])
        check_required('markov_ctx_mix.weight', [n_target])
        check_required('markov_ctx_norm.weight', [emb])
      elsif tensors.key?('joint_proj.weight')
        check_required('joint_proj.weight', [emb + 2 * rank, 3 * rank])
        check_optional('joint_proj.bias', [3 * rank])
      end

      check_optional('token_embd_norm.weight', [emb])
      check_optional('mask_embd.weight', [emb, block_size - 1]) if block_size > 1

      # confidence head: optional; metadata true requires the projection.
      @confidence_head = tensors.key?('conf_proj.weight')
      if flag('has_confidence_head', false) && !@confidence_head
        raise ArgumentError, "dflash.has_confidence_head is true but conf_proj.weight is missing"
      end
      if @confidence_head
        check_required('conf_proj.weight', [emb + rank, 1])
        check_optional('conf_proj.bias', [1])
      end

      # Shared target tensors: optional; when absent a target must be supplied
      # and is checked for compatibility.
      target_vocab = @target ? (@target.respond_to?(:vocab_size_unpadded) ? @target.vocab_size_unpadded : @target.vocab_size) : vocab
      check_optional('output.weight', [emb, @target ? @target.vocab_size : vocab])
      check_optional('token_embd.weight', [emb, @target ? @target.vocab_size : vocab])
      if (@target ? target_vocab : vocab) != vocab
        raise ArgumentError, "draft vocab #{vocab} does not match target unpadded vocab #{target_vocab}"
      end
      if !@target && (shared_output? || shared_embedding?)
        missing = []
        missing << 'output.weight' if shared_output?
        missing << 'token_embd.weight' if shared_embedding?
        raise ArgumentError, "draft is missing #{missing.join(' and ')} and no target model was given"
      end

      block_count.times do |i|
        prefix = "blk.#{i}."
        check_required("#{prefix}attn_norm.weight", [emb])
        check_required("#{prefix}attn_q.weight", [emb, q_dim])
        check_required("#{prefix}attn_k.weight", [emb, kv_dim])
        check_required("#{prefix}attn_v.weight", [emb, kv_dim])
        check_required("#{prefix}attn_output.weight", [q_dim, emb])
        check_required("#{prefix}attn_q_norm.weight", [head_dim])
        check_required("#{prefix}attn_k_norm.weight", [head_dim])
        check_required("#{prefix}ffn_norm.weight", [emb])
        check_required("#{prefix}ffn_gate.weight", [emb, feed_forward_length])
        check_required("#{prefix}ffn_up.weight", [emb, feed_forward_length])
        check_required("#{prefix}ffn_down.weight", [feed_forward_length, emb])
        check_required("#{prefix}ctx_mix.weight", [n_target])
        check_required("#{prefix}ctx_norm.weight", [emb])
        check_required("#{prefix}attn_k_ctx.weight", [emb, kv_dim])
        check_required("#{prefix}attn_v_ctx.weight", [emb, kv_dim])
        check_required("#{prefix}attn_k_ctx_norm.weight", [head_dim])
      end
      expected # keep rubocop quiet about unused local
    end

    def fetch_tensor!(name)
      tensors.fetch(name) { raise ArgumentError, "missing tensor: #{name}" }
    end

    def normalize_dims(dims)
      out = dims.dup
      out.pop while out.size > 1 && out.last == 1
      out
    end

    def check_required(name, dims)
      t = fetch_tensor!(name)
      expected_dims = normalize_dims(dims)
      if t.dims != expected_dims
        raise ArgumentError, "expected dims #{dims.inspect} for #{name}, got #{t.dims.inspect}"
      end
      validate_type!(t)
      t
    end

    def check_optional(name, dims)
      return nil unless tensors.key?(name)
      check_required(name, dims)
    end

    def check_tensor_shape!(tensor, ndim, name)
      unless tensor.dims.size == ndim
        raise ArgumentError, "expected #{ndim} dimensions for #{name}, got #{tensor.dims.inspect}"
      end
    end

    def validate_type!(tensor)
      unless Weights::BLOCKS.key?(tensor.type)
        raise ArgumentError, "unsupported weight type #{tensor.type.inspect} for #{tensor.name}"
      end
      cols = tensor.dims[0]
      Weights.row_bytes(tensor.type, cols)
    rescue ArgumentError => e
      raise ArgumentError, "invalid weight type/dims for #{tensor.name}: #{e.message}"
    end
  end
end
