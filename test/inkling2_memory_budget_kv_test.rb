require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/rx7900xtx/memory_budget'

# US-01.3/CA-1/CA-3 — MemoryBudget por tipo de KV (F16 e Q8_0), VRAM,
# estado SWA e limite de arena 0xffffffff por grupo.
class Inkling2MemoryBudgetKvTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX
  M = Q::MemoryBudget
  L = Q::KVLayout
  GIB = 1024**3
  Tensor = Struct.new(:name, :type, :dims)
  Model = Struct.new(:tensors, :context_length, :vocab_size_unpadded, :metadata)

  def model_with_weight(bytes, context: 1 << 20)
    rows = [bytes / 4, 1].max
    Model.new({'blk.5.weight' => Tensor.new('blk.5.weight', 'F32', [1, rows])}, context, 1024, {})
  end

  def with_vram(bytes)
    previous = ENV['CITRI_VRAM_BUDGET']
    ENV['CITRI_VRAM_BUDGET'] = bytes.to_s
    yield
  ensure
    previous.nil? ? ENV.delete('CITRI_VRAM_BUDGET') : ENV['CITRI_VRAM_BUDGET'] = previous
  end

  def test_q8_0_costs_and_resolve_are_coherent_with_kv_layout
    assert_equal 1_048_576, M::DEFAULT_CAP_Q8
    model = model_with_weight(10 * GIB)
    with_vram(24 * GIB) do
      f16 = M.max_capacity(model, batch: 128, kv_type: 'f16')
      q8 = M.max_capacity(model, batch: 128, kv_type: 'q8_0')
      assert_operator q8, :>, f16, 'Q8_0 deve caber mais tokens que F16'
      assert_operator q8, :>, 400_000
      assert_equal [M::DEFAULT_CAP, f16].min, M.resolve(model, nil, batch: 128, kv_type: 'f16')
      assert_equal q8, M.resolve(model, nil, batch: 128, kv_type: 'q8_0')
      # Contexto explícito acima do máximo é recusado e reporta o máximo.
      error = assert_raises(ArgumentError) { M.resolve(model, 1_048_576, batch: 128, kv_type: 'q8_0') }
      assert_includes error.message, q8.to_s
    end
  end

  def test_per_group_arena_limit_still_caps_both_types_on_large_vram
    model = model_with_weight(4 << 10)
    with_vram(1 << 40) do
      f16 = M.max_capacity(model, kv_type: 'f16')
      q8 = M.max_capacity(model, kv_type: 'q8_0')
      # Grupo com 3 slots globais: arena 0xffffffff / (3 * bytes_por_posição + 96).
      assert_operator f16, :<, 350_000
      assert_operator q8, :<, 620_000
      assert_operator q8, :>, 600_000
      assert_operator q8, :<, 1_048_576, 'o limite de arena por grupo ainda vale para Q8_0'
      # Default de contexto respeita o modelo e o máximo calculado.
      assert_equal [M::DEFAULT_CAP, f16].min, M.resolve(model, nil, kv_type: 'f16')
      assert_equal [M::DEFAULT_CAP_Q8, q8].min, M.resolve(model, nil, kv_type: 'q8_0')
    end
  end

  def test_kv_type_invalido_e_rejeitado
    model = model_with_weight(1 << 20)
    assert_raises(ArgumentError) { M.max_capacity(model, kv_type: 'q4_0') }
    assert_raises(ArgumentError) { M.resolve(model, 1024, kv_type: :int8) }
  end

  def test_q8_0_state_is_smaller_in_vram_budget
    # Sem pesos grandes: a diferença de VRAM disponível entre F16 e Q8_0 é
    # dominada pelo estado SWA dos 40 slots (160 MiB -> 90 MiB) e pelo KV.
    model = model_with_weight(20 * GIB)
    with_vram(24 * GIB) do
      f16 = M.max_capacity(model, batch: 1, kv_type: 'f16')
      q8 = M.max_capacity(model, batch: 1, kv_type: 'q8_0')
      assert_operator q8, :>, f16
    end
  end
end
