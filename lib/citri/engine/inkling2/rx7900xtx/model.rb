require_relative 'base'
require_relative 'gguf'

class Citri::Engine::Inkling2::RX7900XTX
  # Architecture metadata of an inkling2_loop GGUF: 24 physical layers whose
  # core (loop.start...loop.end) runs loop.count times, 128 routed experts and
  # a sliding window on every layer but the global ones.
  class Model
    ARCH = 'inkling2_loop'.freeze
    REQUIRED_KEYS = %w[
      block_count context_length embedding_length feed_forward_length
      attention.key_length attention.value_length attention.head_count attention.head_count_kv
      attention.sliding_window attention.sliding_window_pattern
      attention.layer_norm_rms_epsilon attention.relative_length attention.relative_extent
      attention.relative_clip attention.qk_clip attention.log_scale_floor attention.log_scale_alpha
      expert_count expert_used_count expert_feed_forward_length expert_weights_scale
      activation.situ_beta activation.situ_linear_beta attn_res.block_size final_logit_softcapping
      shortconv.l_cache vocab_size vocab_size_unpadded
      loop.start loop.end loop.count loop.gate_rank
    ].freeze

    attr_reader :gguf, :path

    def initialize(path)
      @path = path
      @gguf = GGUF.new(path)
      validate!
    end

    def metadata = @gguf.metadata
    def tensors = @gguf.tensors
    def arch(key) = metadata["#{ARCH}.#{key}"]

    def name = metadata['general.name']
    def architecture = metadata['general.architecture']
    def block_count = arch('block_count')
    def embedding_length = arch('embedding_length')
    def feed_forward_length = arch('feed_forward_length')
    def head_count = arch('attention.head_count')
    def head_count_kv = arch('attention.head_count_kv')
    def key_length = arch('attention.key_length')
    def value_length = arch('attention.value_length')
    def sliding_window = arch('attention.sliding_window')
    def sliding_window_pattern = arch('attention.sliding_window_pattern')
    def expert_count = arch('expert_count')
    def expert_used_count = arch('expert_used_count')
    def expert_feed_forward_length = arch('expert_feed_forward_length')
    def context_length = arch('context_length')
    def vocab_size = arch('vocab_size')
    def vocab_size_unpadded = arch('vocab_size_unpadded')
    def loop_start = arch('loop.start')
    def loop_end = arch('loop.end')
    def loop_count = arch('loop.count')
    def loop_gate_rank = arch('loop.gate_rank')

    def chat_template = metadata['tokenizer.chat_template']
    def eos_token_id = metadata['tokenizer.ggml.eos_token_id']
    def eot_token_id = metadata['tokenizer.ggml.eot_token_id']
    def padding_token_id = metadata['tokenizer.ggml.padding_token_id']

    # Sampling defaults recorded by the converter; the engine uses them unless
    # a flag or request overrides them.
    def sampling_defaults
      {
        temperature: metadata.fetch('general.sampling.temp', 1.0),
        top_p: metadata.fetch('general.sampling.top_p', 1.0),
        top_k: metadata.fetch('general.sampling.top_k', 50),
        min_p: metadata.fetch('general.sampling.min_p', 0.0)
      }
    end

    # Physical layer each KV slot runs; slots 0...block_count are the physical
    # layers and the loop core repeats after them.
    def slot_physical_layers
      @slot_physical_layers ||= (0...block_count).to_a +
                                Array.new(loop_count - 1) { (loop_start...loop_end).to_a }.flatten
    end

    def slot_count = slot_physical_layers.size

    def swa_physical?(layer)
      pattern = sliding_window_pattern.fetch(layer)
      pattern == true || pattern == 1
    end

    def swa_slot?(slot)
      swa_physical?(slot_physical_layers.fetch(slot))
    end

    def global_slots = (0...slot_count).reject { |slot| swa_slot?(slot) }

    private

    def validate!
      raise ArgumentError, "unsupported architecture: #{architecture.inspect} (expected #{ARCH})" unless architecture == ARCH
      REQUIRED_KEYS.each do |key|
        raise ArgumentError, "missing metadata: #{ARCH}.#{key}" unless metadata.key?("#{ARCH}.#{key}")
      end
      %w[attention.head_count attention.head_count_kv attention.sliding_window_pattern].each do |key|
        value = arch(key)
        unless value.is_a?(Array) && value.size == block_count
          raise ArgumentError, "expected #{ARCH}.#{key} to have #{block_count} entries"
        end
      end
      raise ArgumentError, 'expected a nonempty tokenizer.chat_template' unless chat_template.is_a?(String) && !chat_template.empty?
      unless loop_start >= 0 && loop_start < loop_end && loop_end <= block_count && loop_count >= 1
        raise ArgumentError, 'invalid loop.start/loop.end/loop.count'
      end
      raise ArgumentError, 'expected a positive context_length' unless context_length.positive?
      raise ArgumentError, 'expected a matching vocab_size_unpadded' unless vocab_size_unpadded <= vocab_size
    end
  end
end
