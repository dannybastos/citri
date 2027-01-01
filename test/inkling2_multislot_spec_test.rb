require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citri/engine/inkling2/engine'
require_relative '../lib/citri/engine/inkling2/rx7900xtx/prompt_cache'
require_relative '../lib/citri/engine/inkling2/rx7900xtx/graph'
require_relative '../lib/citri/engine/inkling2/rx7900xtx/memory_budget'

# US-04.1 / T-04.1.1 — mapeamento das capacidades necessárias ao multi-slot
# (resident_sessions > 1): codificação de modo por slot, orçamento de VRAM
# com N slots residentes e resident_sessions no PromptCache Inkling2.
class Inkling2MultiSlotSpecTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX
  M = Q::MemoryBudget
  Tensor = Struct.new(:name, :type, :dims)
  Model = Struct.new(:tensors, :context_length, :vocab_size_unpadded, :metadata)

  def test_schedule_mode_encodes_the_resident_slot
    assert_operator Q::Compute::SUBTYPES, :>=, 128
    assert_equal 0, Q::Compute::Mode.pass(0, 1, slot: 0)
    assert_equal 64, Q::Compute::Mode.pass(0, 1, slot: 1)
    assert_equal 98, Q::Compute::Mode.pass(2, 4, slot: 1)
    refute_equal Q::Compute::Mode.pass(0, 1, slot: 0), Q::Compute::Mode.pass(0, 1, slot: 1)
    assert_equal Q::Compute::Mode.pass(0, 1, slot: 0), Q::Compute::Mode::DECODE
    assert_equal 63 + 64, Q::Compute::Mode.reset(1)
    assert_equal Q::Compute::Mode.reset(0), Q::Compute::Mode::RESET
    assert_raises(ArgumentError) { Q::Compute::Mode.pass(0, 1, slot: 5) }
  end

  def test_memory_budget_accounts_for_multiple_resident_slots
    tensor = Tensor.new('blk.5.weight', 'F32', [1, 6 * (1 << 30) / 4])
    model = Model.new({ 'blk.5.weight' => tensor }, 1 << 20, 1024, {})
    previous = ENV['CITRI_VRAM_BUDGET']
    ENV['CITRI_VRAM_BUDGET'] = (32 << 30).to_s
    one = M.max_capacity(model, batch: 1, kv_type: 'f16', slots: 1)
    two = M.max_capacity(model, batch: 1, kv_type: 'f16', slots: 2)
    assert_operator two, :<, one, 'dois slots residentes precisam consumir mais VRAM/arena'
    assert_operator M.resolve(model, nil, kv_type: 'f16', slots: 2), :<=, two
  ensure
    previous.nil? ? ENV.delete('CITRI_VRAM_BUDGET') : ENV['CITRI_VRAM_BUDGET'] = previous
  end

  def test_prompt_cache_exposes_resident_sessions_and_forwards_slots_to_graph
    Tempfile.create('inkling2-model') do |file|
      file.write('weights')
      file.flush
      model = Struct.new(:path, :vocab_size_unpadded).new(file.path, 64)
      graph = Object.new
      graph.define_singleton_method(:close) { nil }
      one = Q::PromptCache.new(model, Object.new, 1024, graph: graph)
      two = Q::PromptCache.new(model, Object.new, 1024, graph: graph, slots: 2)
      assert_equal 1, one.resident_sessions
      assert_equal 2, two.resident_sessions
      refute two.instance_variable_get(:@graph_options).key?(:slots).nil?
      assert_equal 2, two.instance_variable_get(:@graph_options)[:slots]
      refute one.instance_variable_get(:@graph_options).key?(:slots)
    ensure
      one&.close
      two&.close
    end
  end
end
