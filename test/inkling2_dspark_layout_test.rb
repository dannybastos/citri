require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/engine'
require_relative 'inkling2_dspark_fixture'

# US-02.2 / T-02.2.1 — layout de tensores/estado e grupos (< 4 GiB por arena)
# do grafo DSpark.
class Inkling2DSparkLayoutTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX
  F = DSparkFixture

  def layout_for(model, **options)
    assert Q.const_defined?(:DSparkLayout), 'DSparkLayout ausente'
    Q::DSparkLayout.new(model, **options)
  end

  def test_geometry_kv_ring_context_ring_and_scratch
    F.with_model do |model|
      layout = layout_for(model, width: 4)
      assert_equal 64, layout.embedding_length
      assert_equal 2, layout.n_layers
      assert_equal 3, layout.n_target
      assert_equal 5, layout.context_rows
      assert_equal 4, layout.width
      # KV do draft: K+V por head KV, F32 (4 B); 2*32*2 = 128 words/posição.
      assert_equal 128, layout.kv_words_per_position
      assert_equal 512, layout.kv_bytes_per_position
      assert_equal 1024, layout.ring_size(0)
      assert_equal 1024 * 128, layout.layer_kv_words(0)
      assert_equal 5 * 64, layout.context_ring_words
      assert_equal model.block_size + 1, layout.context_rows
      assert_operator layout.block_scratch_words, :>, 4 * layout.embedding_length
      wide = layout_for(model, width: 2)
      assert_operator wide.block_scratch_words, :<, layout.block_scratch_words
      assert_raises(ArgumentError) { layout_for(model, width: 0) }
      assert_raises(ArgumentError) { layout_for(model, width: model.block_size + 1) }
    end
  end

  def test_plan_allocates_offsets_without_overlap_and_under_arena_limit
    F.with_model do |model|
      plan = layout_for(model, width: 4).plan
      assert_equal 2, plan.groups.size # 2 camadas num grupo + head
      assert_equal 1, plan.groups.count { |g| g.kind == :layers }
      assert_equal [0, 1], plan.groups.find { |g| g.kind == :layers }.layers
      assert_equal 1, plan.groups.count { |g| g.kind == :head }
      assert_equal plan.groups.sum(&:bytes), plan.bytes
      assert_operator plan.max_group_bytes, :<=, Q::MemoryBudget::ARENA_LIMIT
      # Cada tensão recebe offset de words alinhado e não sobrepõe outro range.
      plan.groups.each do |group|
        ranges = []
        group.tensors.each do |name, info|
          assert_operator info[:offset_words], :>=, 0, name
          assert_operator info[:offset_words] + (info[:bytes] + 3) / 4, :<=, group.bytes / 4, name
          ranges << [info[:offset_words], info[:offset_words] + (info[:bytes] + 3) / 4]
        end
        group.kv_rings.each do |layer, info|
          assert_equal layout_for(model, width: 4).layer_kv_words(layer), info[:words]
          assert_operator info[:offset_words], :>=, 0
          ranges << [info[:offset_words], info[:offset_words] + info[:words]]
        end
        ranges << [group.scratch_offset_words, group.scratch_offset_words + group.scratch_words]
        ranges.sort.each_cons(2) do |(a0, a1), (b0, b1)|
          assert_operator a1, :<=, b0, "ranges sobrepostos no grupo #{group.id}: #{a0}..#{a1} vs #{b0}..#{b1}"
        end
      end
      layer0 = plan.groups.find { |g| g.layers.include?(0) }
      assert layer0.tensors.key?('blk.0.ffn_down.weight')
      assert layer0.kv_rings.key?(0)
      head = plan.groups.find { |g| g.kind == :head }
      %w[markov_w2.weight joint_proj.weight output_norm.weight output.weight mask_embd.weight].each do |name|
        assert head.tensors.key?(name), "tensor #{name} ausente no grupo head"
      end
      assert_equal layer0, plan.group_for_layer(0)
      assert_equal plan.groups.find { |g| g.kind == :head }, plan.head
    end
  end

  def test_splits_layers_across_groups_to_respect_4gib_arena
    tensor = Struct.new(:name, :type, :dims)
    # 2,5 GiB por camada (1,25e9 words? F32: 1 word/col -> dims [1, 625M] = 2,5 GB).
    big = tensor.new(nil, 'F32', [1, 625_000_000])
    model = Struct.new(:block_count, :embedding_length, :feed_forward_length, :head_count,
                       :head_count_kv, :head_dim, :n_target, :markov_rank, :vocab_size,
                       :block_size, :sliding_window, :sliding_window_pattern, :tensors, :path,
                       keyword_init: true) do
      def swa_layer?(_i) = true
      def target_layers = [0, 1, 2]
      def context_length = 4096
      def leading_tokens = []
      def shared_output? = false
      def shared_embedding? = false
      def tensor(name) = tensors[name]
    end.new(block_count: 3, embedding_length: 64, feed_forward_length: 128, head_count: 4,
            head_count_kv: 2, head_dim: 32, n_target: 3, markov_rank: 32, vocab_size: 256,
            block_size: 4, sliding_window: 16, sliding_window_pattern: [true, true, true],
            tensors: {
              'output.weight' => tensor.new('output.weight', 'F32', [64, 256]),
              'output_norm.weight' => tensor.new('output_norm.weight', 'F32', [64]),
              'markov_w2.weight' => tensor.new('markov_w2.weight', 'F32', [32, 256]),
              'joint_proj.weight' => tensor.new('joint_proj.weight', 'F32', [128, 96]),
              'mask_embd.weight' => tensor.new('mask_embd.weight', 'F32', [64, 3])
            })
    3.times do |i|
      model.tensors["blk.#{i}.big.weight"] = tensor.new("blk.#{i}.big.weight", 'F32', big.dims)
      model.tensors["blk.#{i}.small.weight"] = tensor.new("blk.#{i}.small.weight", 'F32', [64])
    end
    layout = layout_for(model, width: 4)
    plan = layout.plan
    assert_equal 4, plan.groups.size # 3 camadas pesadas + head
    assert_operator plan.max_group_bytes, :<=, Q::MemoryBudget::ARENA_LIMIT
    plan.groups.select { |g| g.kind == :layers }.each do |g|
      assert_operator g.bytes, :<=, Q::MemoryBudget::ARENA_LIMIT
      assert_equal 1, g.layers.size
    end
    # Camada única acima de 4 GiB é rejeitada com erro claro.
    huge = model.dup
    huge.tensors = model.tensors.dup
    huge.tensors['blk.0.big.weight'] = tensor.new('blk.0.big.weight', 'F32', [1, 1_250_000_000])
    error = assert_raises(ArgumentError) { layout_for(huge, width: 4) }
    assert_match(/4 GiB|arena|exceed/i, error.message)
    assert_match(/blk\.0/, error.message)
  end

  def test_shared_output_falls_back_to_target_weight_bytes
    target_tensor = Struct.new(:name, :type, :dims).new('output.weight', 'Q8_0', [64, 256])
    target = F.fake_target(emb: 64, tensors: { 'output.weight' => target_tensor })
    F.with_model(omit: %w[output.weight token_embd.weight], target: target) do |model|
      with_own = nil
      F.with_model do |own_model|
        with_own = layout_for(own_model, target: target, width: 4).plan
      end
      shared = layout_for(model, target: target, width: 4).plan
      own_head = with_own.head
      shared_head = shared.head
      assert shared_head.tensors.key?('output.weight')
      assert_equal own_head.tensors['output.weight'][:bytes], shared_head.tensors['output.weight'][:bytes]
      assert_operator shared.bytes, :>, 0
    end
  end

  # Caso real do dspark-Inkling-2-Mini-Q8_0.gguf: camada global no meio de
  # camadas SWA (sliding_window_pattern [1,0,1]) e context_length de 1M. A
  # arena de 4 GiB precisa limitar o anel global pela capacidade real de
  # contexto, não pelo context_length do metadata.
  def test_non_swa_layer_ring_is_bounded_by_context_capacity_and_arena
    tensor = Struct.new(:name, :type, :dims)
    model = Struct.new(:block_count, :embedding_length, :feed_forward_length, :head_count,
                       :head_count_kv, :head_dim, :n_target, :markov_rank, :vocab_size,
                       :block_size, :sliding_window, :sliding_window_pattern, :tensors, :path,
                       keyword_init: true) do
      def swa_layer?(i) = sliding_window_pattern[i]
      def target_layers = [0, 1, 2, 3]
      def context_length = 1_048_576
      def shared_output? = false
      def shared_embedding? = false
      def tensor(name) = tensors[name]
    end.new(block_count: 3, embedding_length: 2304, feed_forward_length: 9216, head_count: 24,
            head_count_kv: 8, head_dim: 128, n_target: 4, markov_rank: 256, vocab_size: 200_058,
            block_size: 8, sliding_window: 1025, sliding_window_pattern: [true, false, true],
            tensors: {
              'output.weight' => tensor.new('output.weight', 'F32', [2304, 256]),
              'blk.0.norm.weight' => tensor.new('blk.0.norm.weight', 'F32', [2304]),
              'blk.1.norm.weight' => tensor.new('blk.1.norm.weight', 'F32', [2304]),
              'blk.2.norm.weight' => tensor.new('blk.2.norm.weight', 'F32', [2304])
            })
    layout = layout_for(model, width: 4)
    assert_operator layout.context_size, :<, model.context_length
    assert_operator layout.ring_size(1), :<=, layout.context_size
    assert_equal layout.ring_size(1), 1 << (layout.context_size - 1).bit_length
    assert_operator layout.plan.max_group_bytes, :<=, Q::MemoryBudget::ARENA_LIMIT
    small = layout_for(model, width: 4, context_size: 256)
    assert_equal 256, small.ring_size(0)
    assert_equal 256, small.ring_size(1)
    assert_operator small.ring_size(1), :<, layout.ring_size(1)
  end
end
