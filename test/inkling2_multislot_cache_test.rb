require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citri/engine/inkling2/engine'
require_relative 'inkling2_vision_fixture'

# US-04.1 / T-04.1.2 — multi-slot no graph/Target/PromptCache Inkling2:
# estado/KV/checkpoints isolados por slot, troca de slot preserva cada
# conversa, snapshot/rewind por slot e Images#with seguro entre requisições.
class Inkling2MultiSlotCacheTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  # Um Graph com N slots residentes, cada um com conv (últimos 2 tokens) e K/V
  # próprios; todas as operações dizem o slot quando há mais de um.
  class FakeSlotGraph
    SLOTS = 1
    attr_reader :conv, :kv, :transfers

    def initialize(slots = 2)
      @conv = Array.new(slots) { [0, 0] }
      @kv = Array.new(slots) { {} }
      @transfers = 0
    end

    def state_bytes = @conv.first.size * 4
    def kv_bytes(n) = n * 4

    def decode_token(id, pos, slot: 0)
      state = @conv.fetch(slot)
      state[0], state[1] = state[1], id
      @kv.fetch(slot)[pos] = id
      "\0" * 4
    end

    def prefill(ids, pos, slot: 0)
      ids.each_with_index do |id, i|
        decode_token(id, pos + i, slot: slot)
        yield(pos + i, 1) if block_given?
      end
    end

    def snapshot_state(slot: 0) = @conv.fetch(slot).map { |v| [v].pack('L') }

    def restore_state(parts, slot: 0)
      @conv[slot] = parts ? parts.map { |part| part.unpack1('L') } : [0, 0]
    end

    def transfer_kv(n, kv, stored_tokens = nil, from: 0, slot: 0)
      @transfers += 1
      target = @kv.fetch(slot)
      upload = !stored_tokens.nil?
      if upload
        kv.first.unpack('L*').each_with_index { |id, k| target[from + k] = id }
      else
        kv << (from...n).map { |p| target.fetch(p) }.pack('L*')
      end
    end

    def close = nil
  end

  def model
    Struct.new(:path, :vocab_size_unpadded).new(nil, 64)
  end

  def test_target_keeps_each_slot_history_and_state_isolated
    graph = FakeSlotGraph.new(2)
    target = Q::Target.new(graph, slots: 2)
    target.prefill([1, 2, 3], slot: 0) {}
    target.prefill([9, 8], slot: 1) {}
    assert_equal [1, 2, 3], target.tokens(slot: 0)
    assert_equal [9, 8], target.tokens(slot: 1)
    assert_equal 3, target.position(slot: 0)
    assert_equal 2, target.position(slot: 1)
    assert_equal [2, 3], graph.conv[0]
    assert_equal [9, 8], graph.conv[1]
    assert_equal({0 => 1, 1 => 2, 2 => 3}, graph.kv[0])
    assert_equal({0 => 9, 1 => 8}, graph.kv[1])

    snap = target.snapshot(slot: 1)
    target.prefill([7], slot: 1) {}
    target.rewind(2, snap, slot: 1)
    assert_equal [9, 8], target.tokens(slot: 1)
    assert_equal [9, 8], graph.conv[1]
    assert_equal [1, 2, 3], target.tokens(slot: 0), 'rewind de um slot não afeta o outro'
    assert_equal [2, 3], graph.conv[0]

    chunks = []
    target.transfer_kv(3, chunks, slot: 0)
    assert_equal [[1, 2, 3].pack('L*')], chunks
    assert_equal 1, graph.transfers
  end

  def test_prompt_cache_runs_independent_conversations_in_two_resident_slots
    graph = FakeSlotGraph.new(2)
    cache = Q::PromptCache.new(model, Object.new, 1024, graph: graph, slots: 2)
    assert_equal 2, cache.resident_sessions
    cache.generate([1, 2, 3], 0, sampling: nil, seed: 1, reuse: true, timings: nil)
    assert_equal 0, cache.cached_tokens
    cache.generate([10, 20], 0, sampling: nil, seed: 1, reuse: true, timings: nil)
    assert_equal 0, cache.cached_tokens
    # limit 0 processa o prompt exceto o último token (que o decode daria o
    # passo); cada slot mantém seu próprio conv/KV.
    assert_equal [1, 2], graph.conv[0]
    assert_equal [0, 10], graph.conv[1]
    assert_equal({0 => 1, 1 => 2}, graph.kv[0])
    assert_equal({0 => 10}, graph.kv[1])
    # Retomar a primeira conversa reusa o prefixo guardado no slot 0 sem tocar
    # no slot 1.
    cache.generate([1, 2, 3, 4], 0, sampling: nil, seed: 1, reuse: true, timings: nil)
    assert_equal 2, cache.cached_tokens
    assert_equal [2, 3], graph.conv[0]
    assert_equal [0, 10], graph.conv[1]
    assert_equal({0 => 10}, graph.kv[1])
  ensure
    cache&.close
  end

  def test_images_with_is_isolated_between_concurrent_requests
    metadata = VisionFixture.mmproj_metadata(Q::Images::SHAPE)
    VisionFixture.write_gguf(metadata) do |path|
      tokenized = []
      encoded = []
      tokenize = lambda do |_handle, bytes|
        tokenized << bytes
        [[0, 0, 0].pack('L*'), 1]
      end
      encode = lambda do |_handle, bytes|
        encoded << bytes
        [Array.new(2304, 1.0).pack('e*'), [0, 0, 0].pack('L*'), 1]
      end
      Q::Vision.stub(:native_open, ->(*) { :fake_handle }) do
        Q::Vision.stub(:tokenize, tokenize) do
          Q::Vision.stub(:encode, encode) do
            Q::Vision.stub(:close, ->(_) { nil }) do
            images = Q::Images.new(path, Object.new, 2304, threads: 1)
            bytes_a = 'imagem-A'.b
            bytes_b = 'imagem-B'.b
            index_a, ids_a = images.ids(bytes_a)
            index_b, ids_b = images.ids(bytes_b)
            entered = Queue.new
            release = Queue.new
            errors = Queue.new
            rows = Queue.new
            a = Thread.new do
              images.with({index_a => bytes_a}) do
                entered << :a
                release.pop
                images.encode(ids_a)
                rows << images.row(ids_a.first)
              end
            rescue StandardError => e
              errors << e
            end
            b = Thread.new do
              begin
                images.with({index_b => bytes_b}) do
                  entered << :b
                  images.encode(ids_b)
                  # Enquanto A está ativo, o encode de B não o derruba.
                  sleep 0.02
                  rows << images.row(ids_b.first)
                end
              rescue StandardError => e
                errors << e
              end
            end
            entered.pop
            # B já está pronto ou entrando; libera A para encodar depois de B
            # ter publicado seu pending.
            release << true
            [a, b].each(&:join)
            assert_empty [].tap { |list| list << errors.pop until errors.empty? }
            assert_equal [bytes_b, bytes_a].sort, encoded.uniq.sort
            assert_equal 2, rows.size
            assert_equal [bytes_a, bytes_b], tokenized
            # Depois dos dois with, os embeddings são descartados.
            assert_raises(RuntimeError) { images.row(ids_a.first) }
            assert_raises(RuntimeError) { images.row(ids_b.first) }
            images.close
            end
          end
        end
      end
    end
  end
end
