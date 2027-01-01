require_relative 'base'
require_relative 'weights'
require_relative 'compute'
require_relative 'kv_layout'
require_relative 'dspark_layout'

class Citri::Engine::Inkling2::RX7900XTX
  # VRAM and per-group arena planning for Inkling2-Mini. The embedding table
  # stays in system RAM; the KV cache is F16 (4 KiB per global slot per token)
  # or Q8_0 (2304 B per slot/position, see KVLayout). The SWA checkpoint state
  # and per-token VRAM costs depend on the selected KV type.
  module MemoryBudget
    RESERVE_BYTES = 1 << 30
    SWA_KV_BYTES = 40 * 1024 * 4096 # F16 baseline; use swa_kv_bytes(kv_type)
    CONV_STATE_BYTES = 48 * 3 * 6656 * 4
    OVERHEAD_BYTES = 64 << 20
    KV_GLOBAL_PER_TOKEN = 8 * 4096 # F16 baseline; use kv_global_per_token(kv_type)
    ARENA_LIMIT = 0xffffffff
    DEFAULT_CAP = 262_144
    # Com Q8_0 o default sobe até 1M quando o modelo/VRAM/arena permitirem.
    DEFAULT_CAP_Q8 = 1_048_576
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

    def kv_type_name(kv_type)
      KVLayout.normalize(kv_type)
    end

    def swa_kv_bytes(kv_type)
      KVLayout.swa_state_bytes(kv_type)
    end

    def kv_global_per_token(kv_type)
      KVLayout.bytes_per_token(kv_type)
    end

    # Draft DSpark cost: the layout plan's total arena bytes and largest
    # group (each group is a separate <4 GiB arena).
    def draft_cost(draft, target: nil, width: nil, context_size: nil)
      return nil unless draft
      width ||= [4, draft.block_size].min
      layout = DSparkLayout.new(draft, target: target, width: width, context_size: context_size)
      plan = layout.plan
      {bytes: plan.bytes, max_group_bytes: plan.max_group_bytes,
       groups: plan.groups.size, layout: layout, plan: plan}
    end

    def draft_bytes(draft, target: nil, width: nil, context_size: nil)
      draft_cost(draft, target: target, width: width, context_size: context_size)&.fetch(:bytes)
    end

    MAX_SLOTS = 4

    def resident_slots(slots)
      raise ArgumentError, "slots must be an integer in 1...#{MAX_SLOTS}, not #{slots.inspect}" unless slots.is_a?(Integer) && slots.between?(1, MAX_SLOTS)
      slots
    end

    def max_capacity(model, gpu_index: nil, batch: 1, kv_type: KVLayout::F16,
                     draft: nil, draft_target: nil, draft_width: nil, slots: 1)
      kv = kv_type_name(kv_type)
      slots = resident_slots(slots)
      draft_info = draft ? draft_cost(draft, target: draft_target, width: draft_width) : nil
      draft_total = draft_info ? draft_info[:bytes] : 0
      caps = [model.context_length]
      caps << draft_info[:layout].context_size if draft_info && draft_info[:layout].non_swa_layers?
      if (vram = vram_total(gpu_index))
        # Cada slot residente tem seus próprios rings SWA, short-conv e K/V
        # global; os pesos são compartilhados.
        state_total = slots * (KVLayout.swa_state_bytes(kv) + CONV_STATE_BYTES)
        available = vram - weight_bytes(model) - state_total -
                    OVERHEAD_BYTES - RESERVE_BYTES - batch * BATCH_VRAM_PER_ROW - draft_total
        caps << (available / (slots * KVLayout.bytes_per_token(kv))) if available.positive?
      end
      GLOBAL_GROUPS.each do |group|
        weights = weight_bytes(model, only_layers: group[:layers])
        fixed = weights + slots * group[:state_slots] * 3 * 6656 * 4 + (64 << 10) + (16 << 20) +
                batch * BATCH_GROUP_PER_ROW
        # O KV global de cada slot é linear (capacity posições) com o layout
        # do tipo escolhido; o valor 0xffffffff valida a arena por grupo.
        per_token = group[:global_slots] * slots * KVLayout.bytes_per_position(kv) + 24 * 4
        cap = (ARENA_LIMIT - fixed) / per_token
        caps << cap if cap.positive?
      end
      caps.min
    end

    def resolve(model, requested, gpu_index: nil, batch: 1, kv_type: KVLayout::F16,
                draft: nil, draft_target: nil, draft_width: nil, slots: 1)
      kv = kv_type_name(kv_type)
      slots = resident_slots(slots)
      raise ArgumentError, 'context-size must be positive' if requested && !requested.positive?
      max = max_capacity(model, gpu_index: gpu_index, batch: batch, kv_type: kv,
                         draft: draft, draft_target: draft_target, draft_width: draft_width, slots: slots)
      if requested
        if requested > max
          raise ArgumentError, "context-size #{requested} exceeds the #{max} tokens that fit " \
                               "(model limit, VRAM or the 4 GiB per-group arena for kv-type #{kv})"
        end
        requested
      else
        default = kv == KVLayout::Q8_0 ? DEFAULT_CAP_Q8 : DEFAULT_CAP
        [default, max].min
      end
    end
  end
end
