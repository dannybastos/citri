require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/engine'

# US-03.3 / T-03.3.2 — PromptCache com prompts multimodais: encoda as imagens
# antes do prefill, inclui o mmproj no fingerprint e não reusa checkpoints de
# uma imagem diferente (os IDs negativos são derivados do conteúdo).
class Inkling2VisionCacheTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  class FakeGraph
    SLOTS = 2

    attr_reader :conv, :kv, :log, :prefilled

    def initialize(log = [])
      @conv = Array.new(SLOTS) { [0, 0] }
      @kv = Array.new(SLOTS) { {} }
      @log = log
      @prefilled = []
    end

    def state_bytes = @conv.sum { |state| state.size * 4 }
    def kv_bytes(n) = SLOTS * n * 4

    def decode_token(id, pos)
      @log << [:decode, id, pos]
      @conv.each { |state| state[0], state[1] = state[1], id }
      @kv.each { |slot| slot[pos] = id }
      "\0" * 4
    end

    def prefill(ids, pos)
      @log << [:prefill, ids.dup, pos]
      @prefilled << [ids.dup, pos]
      ids.each_with_index do |id, i|
        decode_token(id, pos + i)
        yield(pos + i, 1) if block_given?
      end
    end

    def snapshot_state = @conv.map { |state| state.pack('L2') }

    def restore_state(parts)
      @conv = parts ? parts.map { |part| part.unpack('L2') } : Array.new(SLOTS) { [0, 0] }
    end

    def transfer_kv(n, kv, stored_tokens = nil, from: 0)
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

  class FakeImages
    attr_reader :encode_calls

    def initialize(name, log = [])
      @name = name
      @log = log
      @encode_calls = []
    end

    def encode(ids, from = 0)
      @encode_calls << [ids.dup, from]
      @log << [:encode, ids.drop(from), from]
      1
    end

    def fingerprint = "#{@name}-fingerprint"
  end

  def setup
    @model = Struct.new(:path, :vocab_size_unpadded).new(nil, 64)
  end

  def test_fingerprint_includes_the_projector
    a = Q::PromptCache.new(@model, Object.new, 1024, graph: FakeGraph.new, images: FakeImages.new('a'))
    b = Q::PromptCache.new(@model, Object.new, 1024, graph: FakeGraph.new, images: FakeImages.new('b'))
    assert_includes a.fingerprint, 'mmproj a-fingerprint'
    refute_equal a.fingerprint, b.fingerprint
  ensure
    a&.close
    b&.close
  end

  def test_images_are_encoded_before_prefill_on_first_segment
    log = []
    graph = FakeGraph.new(log)
    images = FakeImages.new('a', log)
    cache = Q::PromptCache.new(@model, Object.new, 1024, graph: graph, images: images)
    cache.generate([1, -100, 2], 0, sampling: nil, seed: 1, reuse: true, timings: nil)
    encode_index = log.index { |event| event[0] == :encode }
    prefill_index = log.index { |event| event[0] == :prefill }
    refute_nil encode_index
    refute_nil prefill_index
    assert_operator encode_index, :<, prefill_index, 'images must be encoded before prefill'
    assert_equal [[[1, -100, 2], 0]], images.encode_calls
    assert_equal [[[1, -100], 0]], graph.prefilled
  ensure
    cache&.close
  end

  def test_a_different_image_does_not_reuse_the_previous_checkpoint
    log = []
    graph = FakeGraph.new(log)
    images = FakeImages.new('a', log)
    cache = Q::PromptCache.new(@model, Object.new, 1024, graph: graph, images: images)
    cache.generate([1, -100, 2], 0, sampling: nil, seed: 1, reuse: true, timings: nil)
    images.encode_calls.clear
    graph.prefilled.clear
    log.clear
    cache.generate([1, -200, 2], 0, sampling: nil, seed: 1, reuse: true, timings: nil)
    assert_equal [[[1, -200, 2], 0]], images.encode_calls
    assert_equal [[[1, -200], 0]], graph.prefilled
    assert_equal :encode, log.first[0]
  ensure
    cache&.close
  end

  def test_the_same_image_reuses_the_prefix_without_encoding_it_again
    log = []
    graph = FakeGraph.new(log)
    images = FakeImages.new('a', log)
    cache = Q::PromptCache.new(@model, Object.new, 1024, graph: graph, images: images)
    cache.generate([1, -100, 2], 0, sampling: nil, seed: 1, reuse: true, timings: nil)
    images.encode_calls.clear
    graph.prefilled.clear
    log.clear
    cache.generate([1, -100, 2, 5], 0, sampling: nil, seed: 1, reuse: true, timings: nil)
    # the image tokens are in the cached prefix; only the text suffix is prefilled
    assert_equal [[[2], 2]], graph.prefilled
    assert_equal [], images.encode_calls.select { |ids, from| ids.drop(from).any?(&:negative?) }
  ensure
    cache&.close
  end
end
