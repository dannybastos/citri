require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/engine'
require_relative 'inkling2_dspark_fixture'

# US-02.2 / T-02.2.3 — custo do draft no MemoryBudget e validação da criação
# de arena (limite de 4 GiB por grupo).
class Inkling2DSparkMemoryTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX
  F = DSparkFixture
  M = Q::MemoryBudget
  GIB = 1024**3

  Tensor = Struct.new(:name, :type, :dims)
  FakeTargetModel = Struct.new(:tensors, :context_length, :vocab_size_unpadded, :metadata)

  def model_with_weight(bytes)
    rows = [bytes / 4, 1].max
    FakeTargetModel.new({ 'blk.5.weight' => Tensor.new('blk.5.weight', 'F32', [1, rows]) }, 1 << 20, 1024, {})
  end

  def with_vram(bytes)
    previous = ENV['CITRI_VRAM_BUDGET']
    ENV['CITRI_VRAM_BUDGET'] = bytes.to_s
    yield
  ensure
    previous.nil? ? ENV.delete('CITRI_VRAM_BUDGET') : ENV['CITRI_VRAM_BUDGET'] = previous
  end

  def test_draft_cost_matches_layout_and_stays_under_the_arena_limit
    F.with_model do |draft, _path|
      assert M.respond_to?(:draft_cost), 'MemoryBudget.draft_cost ausente'
      cost = M.draft_cost(draft, width: 4)
      assert_operator cost[:bytes], :>, 0
      assert_operator cost[:max_group_bytes], :<=, Q::DSparkLayout::ARENA_LIMIT
      assert_operator cost[:groups], :>=, 2
      layout = Q::DSparkLayout.new(draft, width: 4)
      assert_equal layout.plan.bytes, cost[:bytes]
      assert_equal layout.plan.max_group_bytes, cost[:max_group_bytes]
      assert_nil M.draft_cost(nil)
    end
  end

  def test_max_capacity_and_resolve_subtract_draft_bytes_from_vram
    F.with_model do |draft, _path|
      model = model_with_weight(14 * GIB)
      with_vram(24 * GIB) do
        without = M.max_capacity(model, batch: 1, kv_type: 'f16')
        cost = M.draft_cost(draft, width: 4)
        with_draft = M.max_capacity(model, batch: 1, kv_type: 'f16', draft: draft, draft_width: 4)
        assert_operator with_draft, :<, without
        expected = without - (cost[:bytes] / Q::KVLayout.bytes_per_token('f16')).ceil
        assert_in_delta expected, with_draft, 2
        assert_equal [M::DEFAULT_CAP, with_draft].min, M.resolve(model, nil, batch: 1, kv_type: 'f16', draft: draft, draft_width: 4)
        error = assert_raises(ArgumentError) do
          M.resolve(model, without, batch: 1, kv_type: 'f16', draft: draft, draft_width: 4)
        end
        assert_match(/context-size/, error.message)
      end
    end
  end

  def test_shared_target_output_weight_is_counted_in_draft_cost
    target_tensor = Tensor.new('output.weight', 'Q8_0', [64, 256])
    target = F.fake_target(emb: 64, tensors: { 'output.weight' => target_tensor })
    F.with_model(omit: %w[output.weight token_embd.weight], target: target) do |draft, _path|
      cost = M.draft_cost(draft, target: target, width: 4)
      shared_bytes = Q::Weights.tensor_bytes(target_tensor)
      assert_operator cost[:bytes], :>=, shared_bytes
      head = cost[:plan].head
      assert_equal shared_bytes, head.tensors['output.weight'][:bytes]
    end
  end

  def test_invalid_draft_width_or_overflowing_arena_raises_clear_error
    F.with_model do |draft, _path|
      assert_raises(ArgumentError) { M.draft_cost(draft, width: draft.block_size + 1) }
    end
    # Modelo sintético com uma camada > 4 GiB (F32 1,25e9 words) falha na
    # criação da arena do draft.
    huge_tensor = Tensor.new('blk.0.big.weight', 'F32', [1, 1_250_000_000])
    huge = Struct.new(:block_count, :embedding_length, :feed_forward_length, :head_count,
                      :head_count_kv, :head_dim, :n_target, :markov_rank, :vocab_size,
                      :block_size, :sliding_window, :sliding_window_pattern, :tensors, :path,
                      keyword_init: true) do
      def swa_layer?(_i) = true
      def target_layers = [0, 1, 2]
      def context_length = 4096
      def shared_output? = false
      def shared_embedding? = false
      def tensor(name) = tensors[name]
    end.new(block_count: 1, embedding_length: 64, feed_forward_length: 128, head_count: 4,
            head_count_kv: 2, head_dim: 32, n_target: 3, markov_rank: 32, vocab_size: 256,
            block_size: 4, sliding_window: 16, sliding_window_pattern: [true],
            tensors: {
              'output.weight' => Tensor.new('output.weight', 'F32', [64, 256]),
              'blk.0.big.weight' => huge_tensor
            })
    error = assert_raises(ArgumentError) { M.draft_cost(huge, width: 4) }
    assert_match(/4 GiB|arena|exceed/i, error.message)
  end

  def test_draft_graph_creation_on_synthetic_model_fits_arena
    F.with_gpu_model do |model, _path|
      cost = M.draft_cost(model, width: 4)
      graph = Q::DSparkGraph.new(model, max_width: 4)
      begin
        assert_operator graph.state_bytes, :>, 0
        assert_operator cost[:bytes], :>=, graph.state_bytes
      ensure
        graph.close
      end
    end
  end
end
