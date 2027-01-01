require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/engine'
require_relative 'inkling2_vision_fixture'

# US-03.2 / T-03.2.2 — transporte das imagens (IDs negativos + bytes por
# índice no Prepared) até Target/Graph/PromptCache, sem confundir com tokens
# comuns, e ciclo with do encoder no complete.
class Inkling2VisionTransportTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  class FakeGraph
    attr_accessor :images
    attr_reader :processed

    def initialize
      @processed = []
    end

    def state_bytes = 0
    def kv_bytes(n) = 0
    def transfer_kv(*) = nil
    def snapshot_state = []
    def restore_state(_parts) = nil
    def close = nil

    def decode_token(id, pos)
      @processed << [id, pos]
      "\0" * 4
    end

    def prefill(ids, pos)
      ids.each_with_index do |id, i|
        decode_token(id, pos + i)
        yield(pos + i, 1) if block_given?
      end
    end
  end

  class FakeImages
    attr_reader :with_calls, :pending

    def initialize
      @with_calls = []
      @pending = nil
    end

    def encode(*) = 0

    def with(pending)
      @pending = pending
      @with_calls << pending
      yield
    ensure
      @pending = nil
    end
  end

  def test_negative_ids_are_image_tokens_and_plain_restores_the_placeholder
    images = Q::Images
    assert images.image?(-1)
    refute images.image?(0)
    refute images.image?(200054)
    assert_equal [1, images::TOKEN, 2, images::TOKEN], images.plain([1, -5, 2, -6])
    assert_equal 200054, images::TOKEN
  end

  def test_prompt_cache_passes_images_to_target_and_graph_on_bind
    model = Struct.new(:path, :vocab_size_unpadded).new(nil, 64)
    graph = FakeGraph.new
    images = FakeImages.new
    cache = Q::PromptCache.new(model, Object.new, 1024, graph: graph, images: images)
    cache.instance_variable_set(:@images, images) unless cache.instance_variable_get(:@images)
    cache.generate([1, 2], 0, sampling: nil, seed: 1, reuse: true, timings: nil)
    assert_same images, graph.images
  ensure
    cache&.close
  end

  def test_engine_complete_wraps_generation_with_the_request_images
    images = FakeImages.new
    pending = {7 => VisionFixture.png}
    seen = []
    cache = Object.new
    cache.define_singleton_method(:cached_tokens) { 0 }
    cache.define_singleton_method(:generate) do |_ids, _limit, **_opts, &_block|
      seen << images.pending
    end
    engine = Q.allocate
    engine.instance_variable_set(:@images, images)
    engine.instance_variable_set(:@cache, cache)
    engine.instance_variable_set(:@special_ids, {})
    engine.instance_variable_set(:@vocab, Object.new)
    sampling = Q::Sampling.new(reasoning: 'high', temperature: 0)
    prepared = Q::Prepared.new(ids: [1, 2], sampling: sampling, conversation: nil, images: pending)
    request = Citri::OpenAI::Request.new(chat: true, data: {}, sampling: {}, seed: 1, stops: [], reuse: true, cache_key: nil)
    reason, cached = engine.complete(prepared, request, 4, Citri::OpenAI::Timings.new)
    assert_equal 'stop', reason
    assert_equal 0, cached
    assert_equal [pending], seen
    assert_equal [pending], images.with_calls
    assert_nil images.pending
  end

  def test_engine_complete_without_images_does_not_wrap
    images = FakeImages.new
    seen = []
    cache = Object.new
    cache.define_singleton_method(:cached_tokens) { 0 }
    cache.define_singleton_method(:generate) { |*_args, **_opts, &_block| seen << images.pending }
    engine = Q.allocate
    engine.instance_variable_set(:@images, images)
    engine.instance_variable_set(:@cache, cache)
    engine.instance_variable_set(:@special_ids, {})
    engine.instance_variable_set(:@vocab, Object.new)
    sampling = Q::Sampling.new(reasoning: 'high', temperature: 0)
    prepared = Q::Prepared.new(ids: [1, 2], sampling: sampling, conversation: nil, images: {})
    request = Citri::OpenAI::Request.new(chat: true, data: {}, sampling: {}, seed: 1, stops: [], reuse: true, cache_key: nil)
    engine.complete(prepared, request, 4, Citri::OpenAI::Timings.new)
    assert_equal [nil], seen
    assert_empty images.with_calls
  end
end
