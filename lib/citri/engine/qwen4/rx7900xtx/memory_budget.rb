require_relative 'base'
require_relative 'compute'
require_relative 'weights'

class Citri::Engine::Qwen4::RX7900XTX
  # Sizes the context and prompt batch to the GPU's actual VRAM so a 16 GiB
  # card (RX 7800 XT) chooses a layout that fits and a 24 GiB card (RX 7900
  # XTX) keeps its existing 262,144-token / 4096-row choices. Estimates from
  # benchmark.md: 11.86 KiB of K/V per token, 0.76 GiB extra when the DFlash2
  # verifier and Q8_0 drafter are loaded, 0.5 GiB minimum scratch, and a
  # conservative 0.75 MiB/row allowance for prompt temporaries.
  module MemoryBudget
    extend self

    GIB = 1024.0**3
    # Default context on the original 24 GiB target; automatic sizing never
    # exceeds it, while an explicit --context-size may use the model maximum.
    DEFAULT_CONTEXT = 262_144
    KV_BYTES_PER_TOKEN = 12_145
    RESERVE_BYTES = GIB.round
    MIN_SCRATCH_BYTES = (0.5 * GIB).round
    # Verifier layout (~0.47 GiB) plus the Q8_0 drafter (~0.29 GiB).
    DRAFT_EXTRA_BYTES = (0.76 * GIB).round
    # Prompt temporaries scale with the batch width; 0.75 MiB/row keeps the
    # 7900 XTX at 4096 while giving 256-512 rows on a 16 GiB card.
    PREFILL_BYTES_PER_ROW = (0.75 * 1024**2).round
    MIN_PREFILL_BATCH = 8

    # Total VRAM of the selected GPU (CITRON_VRAM_BUDGET overrides it).
    def vram_budget(gpu_index = nil)
      Compute.vram_total(gpu_index)
    rescue ArgumentError, RuntimeError
      nil
    end

    # Sum of the target transformer weights, the same accounting as
    # Graph#resident_weight_bytes. The PLE/embedding tables stay on the host.
    def weight_bytes(model)
      return 0 unless model
      blocks = if (arch = model.metadata['general.architecture']) && (count = model.metadata["#{arch}.block_count"])
                 count - model.metadata.fetch("#{arch}.nextn_predict_layers", 0)
               end
      model.tensors.each_value.sum do |t|
        next 0 if %w[token_embd.weight per_layer_token_embd.weight].include?(t.name)
        next 0 if blocks && t.name =~ /\Ablk\.(\d+)\./ && Regexp.last_match(1).to_i >= blocks
        Weights.row_size(t) * t.dims.drop(1).reduce(1, :*)
      end
    end

    def required_bytes(model, capacity, draft: false)
      weight_bytes(model) + capacity.to_i * KV_BYTES_PER_TOKEN + MIN_SCRATCH_BYTES +
        (draft ? DRAFT_EXTRA_BYTES : 0)
    end

    def candidates(model)
      maximum = [model.metadata.fetch('qwen4exp.context_length'), DEFAULT_CONTEXT].min
      powers = []
      value = 1 << (maximum.bit_length - 1)
      while value >= 1024
        powers << value if value <= maximum
        value >>= 1
      end
      ([maximum] + powers).uniq
    end

    # Largest supported context that fits with RESERVE_BYTES left over.
    def automatic_capacity(model, draft: false, budget: nil)
      maximum = [model.metadata.fetch('qwen4exp.context_length'), DEFAULT_CONTEXT].min
      return maximum unless budget
      candidates(model).find do |capacity|
        required_bytes(model, capacity, draft: draft) <= budget - RESERVE_BYTES
      end
    end

    # requested nil: pick the largest context that fits with one GiB reserve
    # and report the choice on stderr. An explicit requested capacity is kept
    # unless its estimated layout does not fit at all, in which case fail with
    # the accounting and the largest value that would fit.
    def resolve_capacity(model, requested, draft: false, gpu_index: nil, budget: nil, warn: false)
      maximum = model.metadata.fetch('qwen4exp.context_length')
      if requested
        capacity = Integer(requested)
        raise ArgumentError, "context size must be between 1 and #{maximum}" unless capacity.between?(1, maximum)
        budget ||= vram_budget(gpu_index)
        if budget
          need = required_bytes(model, capacity, draft: draft)
          if need > budget - RESERVE_BYTES
            suggestion = automatic_capacity(model, draft: draft, budget: budget)
            details = format('%.2f GiB of weights + %.2f GiB of KV',
                             weight_bytes(model) / GIB, capacity * KV_BYTES_PER_TOKEN / GIB)
            details += format(' + %.2f GiB of scratch', MIN_SCRATCH_BYTES / GIB)
            details += format(' + %.2f GiB of drafter', DRAFT_EXTRA_BYTES / GIB) if draft
            hint = suggestion ? "; use --context-size #{suggestion}" : ''
            raise ArgumentError, "context size #{capacity} needs #{details}, exceeding the #{format('%.2f', budget / GIB)} GiB VRAM budget with #{format('%.1f', RESERVE_BYTES / GIB)} GiB reserve#{hint}"
          end
        end
        capacity
      else
        budget ||= vram_budget(gpu_index)
        capacity = automatic_capacity(model, draft: draft, budget: budget)
        if capacity.nil?
          raise ArgumentError, format('%.2f GiB of weights + %.2f GiB of scratch do not fit the %.2f GiB VRAM budget',
                                      weight_bytes(model) / GIB, MIN_SCRATCH_BYTES / GIB, budget / GIB)
        end
        if warn
          warn format('context size not specified: using %d tokens (%.2f GiB weights + %.2f GiB KV of %.2f GiB VRAM, ' \
                      'leaving %.1f GiB reserve)', capacity, weight_bytes(model) / GIB,
                      capacity * KV_BYTES_PER_TOKEN / GIB, budget / GIB, RESERVE_BYTES / GIB)
        end
        capacity
      end
    end

    # Largest power-of-two prompt batch up to cap whose layout fits alongside
    # the chosen context, drafter and the one GiB reserve.
    def prefill_batch(model:, capacity:, cap:, draft: false, gpu_index: nil, budget: nil)
      budget ||= vram_budget(gpu_index)
      return cap unless budget
      allowed = budget - RESERVE_BYTES
      used = required_bytes(model, capacity, draft: draft)
      batch = cap
      while batch > MIN_PREFILL_BATCH && used + batch * PREFILL_BYTES_PER_ROW > allowed
        batch >>= 1
      end
      if used + batch * PREFILL_BYTES_PER_ROW > allowed
        raise ArgumentError, format('GPU memory is full: %.2f GiB of weights + %.2f GiB of KV leaves no room for a prefill batch in %.2f GiB of VRAM',
                                    weight_bytes(model) / GIB, capacity * KV_BYTES_PER_TOKEN / GIB, budget / GIB)
      end
      batch
    end

    # CITRON_PREFILL_BATCH caps the recorded wide-prefill width as a ceiling.
    # It only ever lowers the natural width. Main's schedules require a power
    # of two, so a non-power-of-two ceiling rounds down.
    def env_prefill_cap
      raw = Integer(ENV['CITRON_PREFILL_BATCH'], 10)
      return nil unless raw.positive?
      raw = [raw, 4096].min
      value = 1 << (raw.bit_length - 1)
      value.positive? ? value : nil
    rescue ArgumentError, TypeError
      nil
    end
  end
end
