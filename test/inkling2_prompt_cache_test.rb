require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citri/engine/inkling2/rx7900xtx/prompt_cache'

class Inkling2PromptCacheTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  # Models the state the cache saves: the K/V rows of the global-attention
  # slots (one word per position per slot here) and the short-conv history
  # (the last two tokens of each slot).
  class FakeGraph
    SLOTS = 2
    attr_reader :conv, :kv, :transfers

    def initialize
      @conv = Array.new(SLOTS) { [0, 0] }
      @kv = Array.new(SLOTS) { {} }
      @transfers = 0
    end

    def state_bytes = @conv.sum { |state| state.size * 4 }
    def kv_bytes(n) = SLOTS * n * 4

    def decode_token(id, pos)
      @conv.each { |state| state[0], state[1] = state[1], id }
      @kv.each { |slot| slot[pos] = id }
      "\0" * 4
    end

    # The fake has no batch schedules: one row at a time.
    def prefill(ids, pos)
      ids.each_with_index do |id, i|
        decode_token(id, pos + i)
        yield(pos + i, 1) if block_given?
      end
    end

    def snapshot_state = @conv.map { |state| state.pack('L2') }

    def restore_state(parts)
      @conv = parts ? parts.map { |part| part.unpack('L2') } : Array.new(SLOTS) { [0, 0] }
    end

    # One string per slot in RAM, each slot's full prefix one after the other
    # in a session file, as the decode graph does.
    def transfer_kv(n, kv, stored_tokens = nil, from: 0)
      @transfers += 1
      upload = !stored_tokens.nil?
      file = kv.is_a?(File)
      stride = 4
      @kv.each_with_index do |slot, i|
        count = n - from
        if file
          at = i * n * stride + from * stride
          if upload
            kv.pread(count * stride, at).unpack('L*').each_with_index { |id, k| slot[from + k] = id }
          else
            kv.pwrite((from...n).map { |p| slot.fetch(p) }.pack('L*'), at)
          end
        elsif upload
          kv.fetch(i).unpack('L*').each_with_index { |id, k| slot[from + k] = id }
        else
          kv << (from...n).map { |p| slot.fetch(p) }.pack('L*')
        end
      end
    end

    def close = nil
  end

  def setup
    @model = Struct.new(:path, :vocab_size_unpadded).new(nil, 64)
  end

  def cache(graph = FakeGraph.new, **options)
    Q::PromptCache.new(@model, Object.new, 1 << 20, graph: graph, **options)
  end

  def warm(c, ids, reuse: true)
    c.generate(ids, 0, sampling: nil, seed: 1, reuse: reuse)
    verify(c)
    c.cached_tokens
  end

  # The state on the device matches the target's token history: conv holds the
  # last two tokens of each slot and the K/V rows hold the tokens before the
  # current position.
  def verify(c)
    graph = c.send(:graph)
    target = c.instance_variable_get(:@target)
    verify_blocks(c)
    tokens = target.tokens
    assert_equal [[0, 0]] * graph.conv.size, graph.conv if tokens.empty?
    return if tokens.empty?
    expected = ([0, 0] + tokens).last(2)
    assert_equal [expected] * graph.conv.size, graph.conv
    tokens.each_with_index do |id, pos|
      graph.kv.each { |slot| assert_equal id, slot[pos], "K/V row #{pos}" }
    end
  end

  # The cache's block accounting: every reference count is that of the
  # sessions and the live conversation.
  def verify_blocks(c)
    get = ->(name) { c.instance_variable_get(name) }
    held = get[:@checkpoints].values + get[:@pieces].map(&:last)
    get[:@residents].each_value { |r| held.concat(r.checkpoints.values, r.pieces.map(&:last)) }
    get[:@sessions].each { |s| held.concat(s.checkpoints.values, s.pieces.map(&:last)) }
    counts = held.group_by(&:object_id).transform_values(&:size)
    held.uniq(&:object_id).each { |block| assert_equal counts[block.object_id], block.refs }
    assert_equal held.uniq(&:object_id).sum(&:bytes), get[:@blocks].bytes
  end

  def test_target_rewinds_to_a_snapshot
    graph = FakeGraph.new
    target = Q::Target.new(graph)
    assert_equal 0, target.position
    assert_equal graph.state_bytes, target.state_bytes
    assert_equal FakeGraph::SLOTS * 4 * 7, target.kv_bytes(7)
    chunks = []
    target.prefill([1, 2, 3]) { |first, n| chunks << [first, n] }
    assert_equal [[0, 1], [1, 1], [2, 1]], chunks
    assert_equal [1, 2, 3], target.tokens
    assert_equal [[2, 3]] * FakeGraph::SLOTS, graph.conv
    parts, meta = target.snapshot
    assert_equal graph.state_bytes, parts.sum(&:bytesize)
    assert_nil meta
    target.prefill([4, 5]) {}
    assert_equal 5, target.position
    target.rewind(3, [parts, meta])
    assert_equal [1, 2, 3], target.tokens
    assert_equal [[2, 3]] * FakeGraph::SLOTS, graph.conv
    target.prefill([9]) {}
    assert_equal [[3, 9]] * FakeGraph::SLOTS, graph.conv
    # A nil snapshot is the fresh state.
    target.rewind(0, nil)
    assert_empty target.tokens
    assert_equal [[0, 0]] * FakeGraph::SLOTS, graph.conv
  end

  def test_live_conversation_extends_without_kv_transfer
    graph = FakeGraph.new
    c = cache(graph)
    assert_equal 0, warm(c, [1, 2, 3])
    transfers = graph.transfers
    assert_equal 2, warm(c, [1, 2, 3, 4, 6, 7])
    assert_equal 5, warm(c, [1, 2, 3, 4, 6, 7, 8])
    assert_equal transfers, graph.transfers, 'the live conversation should not transfer its K/V'
  ensure
    c&.close
  end

  def test_sessions_restore_the_state_of_their_prefix
    [:ram, :file].each do |storage|
      graph = FakeGraph.new
      c = cache(graph, storage: storage)
      %w[A B C].each { |k| assert_equal 0, warm(c, [k.ord, 2, 3]) }
      # Each prompt comes back to its own prefix: the state is restored from a
      # parked session, not recomputed.
      assert_equal 2, warm(c, ['A'.ord, 2, 3])
      assert_equal 2, warm(c, ['C'.ord, 2, 3])
      assert_equal 2, warm(c, ['B'.ord, 2, 3])
      assert_equal 2, warm(c, ['A'.ord, 2, 3, 4])
      c.close
    end
  end

  def test_a_released_device_starts_with_a_clean_state
    graph = FakeGraph.new
    c = cache(graph)
    warm(c, [1, 2, 3])
    assert_equal [[1, 2]] * FakeGraph::SLOTS, graph.conv
    # As after a failed request: the cache drops its device state, and the next
    # request starts from a clean state, not the previous conversation's.
    c.send(:release_device)
    c.generate([7, 8, 9], 0, sampling: nil, seed: 1, reuse: true)
    verify(c)
    assert_equal [[7, 8]] * FakeGraph::SLOTS, graph.conv
  ensure
    c&.close
  end

  def test_save_and_restore_a_session_file
    Tempfile.create('inkling2-model') do |model_file|
      model_file.write('weights')
      model_file.flush
      model = Struct.new(:path, :vocab_size_unpadded).new(model_file.path, 64)
      Dir.mktmpdir do |dir|
        path = File.join(dir, 'session.bin')
        graph = FakeGraph.new
        c = Q::PromptCache.new(model, Object.new, 1 << 20, graph: graph)
        warm(c, [1, 2, 3, 4])
        tokens, bytes = c.save_session(path)
        assert_equal 3, tokens
        assert_operator bytes, :>, 0
        c.close

        graph2 = FakeGraph.new
        c2 = Q::PromptCache.new(model, Object.new, 1 << 20, graph: graph2)
        c2.allocate(nil)
        restored_tokens, read = c2.restore_session(path)
        assert_equal 3, restored_tokens
        assert_equal bytes, read
        assert_equal [1, 2, 3], c2.instance_variable_get(:@target).tokens
        assert_equal [[2, 3]] * FakeGraph::SLOTS, graph2.conv
        # Going on from the restored session reuses its prompt.
        assert_equal 3, warm(c2, [1, 2, 3, 5])
        c2.close
      end
    end
  end

  def test_session_file_for_another_model_is_refused
    Tempfile.create('inkling2-model') do |model_file|
      model_file.write('weights')
      model_file.flush
      model = Struct.new(:path, :vocab_size_unpadded).new(model_file.path, 64)
      other = Struct.new(:path, :vocab_size_unpadded).new(nil, 64)
      Tempfile.create('inkling2-other') do |other_file|
        other_file.write('other')
        other_file.flush
        other.path = other_file.path
        Dir.mktmpdir do |dir|
          path = File.join(dir, 'session.bin')
          c = Q::PromptCache.new(model, Object.new, 1 << 20, graph: FakeGraph.new)
          warm(c, [1, 2, 3])
          c.save_session(path)
          c.close
          c2 = Q::PromptCache.new(other, Object.new, 1 << 20, graph: FakeGraph.new)
          c2.allocate(nil)
          error = assert_raises(ArgumentError) { c2.restore_session(path) }
          assert_match(/fingerprint|another model|saved for/i, error.message)
        ensure
          c2&.close
        end
      end
    end
  end
end
