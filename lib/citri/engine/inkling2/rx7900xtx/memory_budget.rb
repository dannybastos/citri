require_relative 'base'
require_relative 'weights'
require_relative 'compute'

class Citri::Engine::Inkling2::RX7900XTX
  # VRAM and per-group arena planning for Inkling2-Mini. The embedding table
  # stays in system RAM; KV cache is F16 (4 KiB per global slot per token).
  module MemoryBudget
    RESERVE_BYTES = 1 << 30
    SWA_KV_BYTES = 40 * 1024 * 4096
    CONV_STATE_BYTES = 48 * 3 * 6656 * 4
    OVERHEAD_BYTES = 64 << 20
    KV_GLOBAL_PER_TOKEN = 8 * 4096
    ARENA_LIMIT = 0xffffffff
    DEFAULT_CAP = 262_144
    # Batched prefill schedules: temporaries, MoE buffers and the loop passes'
    # alternate outputs (measured on the IQ3_S build: ~5.2 MiB in total and
    # ~0.6 MiB in the largest group per batch row).
    MAX_BATCH = 256
    DEFAULT_BATCH = 128
    BATCH_VRAM_PER_ROW = 6 << 20
    BATCH_GROUP_PER_ROW = 640 << 10
    # Groups that hold global-attention slots and their global slot count.
    GLOBAL_GROUPS = [
      {layers: [5], global_slots: 1, state_slots: 1},
      {layers: [11], global_slots: 3, state_slots: 3},
      {layers: [17], global_slots: 3, state_slots: 3},
      {layers: [22, 23], global_slots: 1, state_slots: 2}
    ].freeze

    module_function

    def weight_bytes(model, only_layers: nil)
      total = 0
      model.tensors.each_value do |tensor|
        next if tensor.name.start_with?('token_embd')
        if only_layers
          match = /\Ablk\.(\d+)\./.match(tensor.name)
          next unless match && only_layers.include?(match[1].to_i)
        end
        total += if tensor.name == 'output.weight'
                   Weights.row_bytes(tensor.type, tensor.dims[0]) * model.vocab_size_unpadded
                 else
                   Weights.tensor_bytes(tensor)
                 end
      end
      total
    end

    def vram_total(gpu_index)
      if (override = ENV['CITRI_VRAM_BUDGET']) && override.match?(/\A[1-9]\d*\z/)
        return override.to_i
      end
      Compute.native_probe_vram_total(gpu_index)
    rescue StandardError
      nil
    end

    # The prefill batch width: a power of two up to MAX_BATCH, capped by
    # CITRON_PREFILL_BATCH (a smaller power of two) like the Qwen4 engine.
    def prefill_batch(requested = nil)
      cap = DEFAULT_BATCH
      if (env = ENV['CITRON_PREFILL_BATCH']) && env.match?(/\A[1-9]\d*\z/)
        n = env.to_i
        cap = n.clamp(2, MAX_BATCH) if (n & (n - 1)).zero?
      end
      batch = requested || cap
      unless batch.positive? && batch <= MAX_BATCH && (batch & (batch - 1)).zero?
        raise ArgumentError, "prefill batch must be a power of two up to #{MAX_BATCH}, not #{batch}"
      end
      batch
    end

    def max_capacity(model, gpu_index: nil, batch: 1)
      caps = [model.context_length]
      if (vram = vram_total(gpu_index))
        available = vram - weight_bytes(model) - SWA_KV_BYTES - CONV_STATE_BYTES - OVERHEAD_BYTES - RESERVE_BYTES -
                    batch * BATCH_VRAM_PER_ROW
        caps << (available / KV_GLOBAL_PER_TOKEN) if available.positive?
      end
      GLOBAL_GROUPS.each do |group|
        weights = weight_bytes(model, only_layers: group[:layers])
        fixed = weights + group[:state_slots] * 3 * 6656 * 4 + (64 << 10) + (16 << 20) + batch * BATCH_GROUP_PER_ROW
        per_token = group[:global_slots] * 4096 + 24 * 4
        cap = (ARENA_LIMIT - fixed) / per_token
        caps << cap if cap.positive?
      end
      caps.min
    end

    def resolve(model, requested, gpu_index: nil, batch: 1)
      max = max_capacity(model, gpu_index: gpu_index, batch: batch)
      if requested
        if requested > max
          raise ArgumentError, "context-size #{requested} exceeds the #{max} tokens that fit " \
                               '(model limit, VRAM or the 4 GiB per-group arena)'
        end
        requested
      else
        [DEFAULT_CAP, max].min
      end
    end
  end
end
