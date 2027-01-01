require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/rx7900xtx/memory_budget'

# US-01.3/CA-2/CA-3 — opções de orçamento/contexto e capacidade resultante.
class Inkling2KvOptionTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX
  M = Q::MemoryBudget
  GIB = 1024**3
  Tensor = Struct.new(:name, :type, :dims)
  Model = Struct.new(:tensors, :context_length, :vocab_size_unpadded, :metadata)

  def model_with_weight(bytes, context: 1 << 20)
    Model.new({'blk.5.weight' => Tensor.new('blk.5.weight', 'F32', [1, [bytes / 4, 1].max])}, context, 1024, {})
  end

  def with_vram(bytes)
    previous = ENV['CITRI_VRAM_BUDGET']
    ENV['CITRI_VRAM_BUDGET'] = bytes.to_s
    yield
  ensure
    previous.nil? ? ENV.delete('CITRI_VRAM_BUDGET') : ENV['CITRI_VRAM_BUDGET'] = previous
  end

  def test_invalid_context_size_is_rejected_for_both_kv_types
    model = model_with_weight(4 << 10)
    with_vram(32 * GIB) do
      %w[f16 q8_0].each do |kv|
        assert_raises(ArgumentError, kv) { M.resolve(model, 0, kv_type: kv) }
        assert_raises(ArgumentError, kv) { M.resolve(model, -10, kv_type: kv) }
      end
    end
  end

  def test_explicit_capacity_within_and_above_max_for_each_kv_type
    model = model_with_weight(10 * GIB)
    with_vram(32 * GIB) do
      %w[f16 q8_0].each do |kv|
        max = M.max_capacity(model, batch: 128, kv_type: kv)
        assert_equal 65_536, M.resolve(model, 65_536, batch: 128, kv_type: kv), kv
        assert_equal max, M.resolve(model, max, batch: 128, kv_type: kv), kv
        error = assert_raises(ArgumentError) { M.resolve(model, max + 1, batch: 128, kv_type: kv) }
        assert_includes error.message, max.to_s, kv
        assert_includes error.message, kv, kv
      end
    end
  end

  def test_q8_batch_costs_reduce_capacity_and_invalid_kv_type_is_rejected
    model = model_with_weight(10 * GIB)
    with_vram(24 * GIB) do
      one = M.max_capacity(model, batch: 1, kv_type: 'q8_0')
      wide = M.max_capacity(model, batch: 128, kv_type: 'q8_0')
      assert_operator wide, :<, one, 'lote maior consome mais VRAM por linha de batch'
      assert_operator wide, :>, 400_000
    end
    assert_raises(ArgumentError) { M.resolve(model, 1024, kv_type: 'fp8') }
    assert_raises(ArgumentError) { M.max_capacity(model, kv_type: nil) }
  end
end
