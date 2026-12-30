require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/engine'

class Inkling2GenerationTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  # Returns logits (float32 bytes) whose top token is +id+.
  def logits_for(id, vocab = 64)
    values = Array.new(vocab, -10.0)
    values[id] = 100.0
    values.pack('e*')
  end

  class FakeGraph
    attr_reader :calls
    def initialize(script, prompt_len:, vocab: 64)
      @script = script
      @vocab = vocab
      @prompt_len = prompt_len
      @index = 0
      @calls = []
    end

    # The prompt cache's view: this fake has no state to save.
    def state_bytes = 0
    def snapshot_state = []
    def restore_state(_parts) = nil
    def kv_bytes(n) = 0
    def transfer_kv(*) = nil

    def prefill(ids, pos)
      ids.each_with_index do |id, i|
        decode_token(id, pos + i)
        yield(pos + i, 1) if block_given?
      end
    end

    def decode_token(id, pos)
      call = @calls.size
      @calls << [id, pos]
      values = Array.new(@vocab, -10.0)
      return values.pack('e*') if call < @prompt_len - 1
      token = @script.fetch(@index)
      @index += 1
      values[token] = 100.0
      values.pack('e*')
    end
  end

  def build_engine(script, prompt_len: 1, vocab: 64)
    model = Struct.new(:vocab_size_unpadded).new(vocab)
    special_ids = {
      '<|message_model|>' => 10, '<|content_thinking|>' => 11, '<|content_text|>' => 12,
      '<|content_invoke_tool_json|>' => 13, '<|end_message|>' => 14,
      '<|content_model_end_sampling|>' => 15
    }
    graph = FakeGraph.new(script, prompt_len: prompt_len, vocab: vocab)
    cache = Q::PromptCache.new(model, Object.new, 1024, special_ids: special_ids, graph: graph)
    engine = Q.allocate
    engine.instance_variable_set(:@model, model)
    engine.instance_variable_set(:@vocab, Object.new)
    engine.instance_variable_set(:@default_seed, 1)
    engine.instance_variable_set(:@special_ids, special_ids)
    engine.instance_variable_set(:@cache, cache)
    [engine, graph]
  end

  def request(stops: [], seed: 1)
    Citri::OpenAI::Request.new(chat: true, data: {}, sampling: {}, seed: seed, stops: stops, reuse: false, cache_key: nil)
  end

  def piece_stub(pieces, &block)
    Q::Vocab.stub(:eog?, ->(_, id) { id == 15 }) do
      Q::Vocab.stub(:piece, ->(_, id) { pieces[id] || "t#{id} " }) do
        yield
      end
    end
  end

  def test_streams_reasoning_and_content_blocks
    script = [10, 11, 20, 21, 14, 10, 12, 30, 14, 15]
    engine, graph = build_engine(script, prompt_len: 2)
    sampling = Q::Sampling.new(reasoning: 'high', temperature: 0)
    prepared = Q::Prepared.new(ids: [5, 6], sampling: sampling, conversation: nil, images: {})
    timings = Citri::OpenAI::Timings.new
    events = []
    piece_stub({}) do
      reason, cached = engine.complete(prepared, request, 100, timings) { |field, value| events << [field, value] }
      assert_equal 'stop', reason
      assert_equal 0, cached
    end
    assert_equal [[5, 0], [6, 1], [10, 2], [11, 3], [20, 4], [21, 5], [14, 6], [10, 7], [12, 8], [30, 9], [14, 10]],
                 graph.calls
    reasoning = events.select { |field, _| field == :reasoning_content }.map(&:last).join
    content = events.select { |field, _| field == :content }.map(&:last).join
    assert_equal 't20 t21 ', reasoning
    assert_equal 't30 ', content
    assert_equal 10, timings.predicted_n
  end

  def test_parses_tool_call_blocks
    conversation = Q::Chat.new([{'role' => 'user', 'content' => 'q'}],
                               [{'type' => 'function', 'function' => {'name' => 'busca'}}])
    body = '{"name":"busca","args":{"q":"x"}}'
    script = [10, 13, 40, 14, 15]
    engine, = build_engine(script)
    sampling = Q::Sampling.new(reasoning: 'high', temperature: 0)
    prepared = Q::Prepared.new(ids: [5], sampling: sampling, conversation: conversation, images: {})
    timings = Citri::OpenAI::Timings.new
    tool_calls = []
    piece_stub({40 => body}) do
      reason, = engine.complete(prepared, request, 100, timings) do |field, value|
        tool_calls.concat(value) if field == :tool_calls
      end
      assert_equal 'tool_calls', reason
    end
    assert_equal 1, tool_calls.size
    assert_equal 'busca', tool_calls[0].dig(:function, :name)
    assert_equal({'q' => 'x'}, JSON.parse(tool_calls[0].dig(:function, :arguments)))
    assert_equal 0, tool_calls[0][:index]
  end

  def test_length_limit_and_stop_sequences
    script = [10, 12, 20, 21, 15]
    engine, = build_engine(script)
    sampling = Q::Sampling.new(reasoning: 'high', temperature: 0)
    prepared = Q::Prepared.new(ids: [5], sampling: sampling, conversation: nil, images: {})
    timings = Citri::OpenAI::Timings.new
    content = +''
    piece_stub({20 => 'hello ', 21 => 'world'}) do
      reason, = engine.complete(prepared, request(stops: ['STOP']), 3, timings) do |field, value|
        content << value if field == :content
      end
      assert_equal 'length', reason
    end
    assert_equal 'hello ', content
    assert_equal 3, timings.predicted_n

    script = [10, 12, 20, 21, 15]
    engine, = build_engine(script)
    prepared = Q::Prepared.new(ids: [5], sampling: sampling, conversation: nil, images: {})
    content = +''
    piece_stub({20 => 'hello ', 21 => 'STOP rest'}) do
      reason, = engine.complete(prepared, request(stops: ['STOP']), 100, Citri::OpenAI::Timings.new) do |field, value|
        content << value if field == :content
      end
      assert_equal 'stop', reason
    end
    assert_equal 'hello ', content
  end
end

class Inkling2SamplingLogitsTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  def logits(hash, vocab = 10)
    values = Array.new(vocab, 0.0)
    hash.each { |id, value| values[id] = value }
    values.pack('e*')
  end

  def test_greedy_and_sampling
    sampling = Q::Sampling.new(reasoning: 'high', temperature: 0)
    rng = Random.new(1)
    assert_equal 3, sampling.sample_logits(logits(0 => 1.0, 3 => 5.0, 7 => 2.0), vocab: 10, rng: rng)

    sampling = Q::Sampling.new(reasoning: 'high', temperature: 1.0, top_k: 3, top_p: 1.0, min_p: 0.0)
    seen = 50.times.map { sampling.sample_logits(logits(1 => 3.0, 2 => 2.0, 3 => 1.0), vocab: 10, rng: rng) }
    assert_includes seen, 1
    assert_includes seen, 2
    refute_includes seen, 3 if false # top_k includes 1,2,3 when all else 0; just check subset
    assert seen.all? { |id| [1, 2, 3].include?(id) }

    greedy_min_p = Q::Sampling.new(reasoning: 'high', temperature: 1.0, top_k: 10, top_p: 0.9, min_p: 0.5)
    ids = 20.times.map { greedy_min_p.sample_logits(logits(1 => 10.0, 2 => 1.0), vocab: 10, rng: rng) }
    assert_equal [1], ids.uniq
  end

  def test_penalties_and_temperature_override
    sampling = Q::Sampling.new(reasoning: 'high', temperature: 0, presence_penalty: 5.0, repetition_penalty: 2.0)
    rng = Random.new(1)
    # token 1 wins normally, but penalties remove it from contention
    assert_equal 2, sampling.sample_logits(logits(1 => 4.0, 2 => 1.0), vocab: 10, rng: rng, history: [1])

    sampling = Q::Sampling.new(reasoning: 'high', temperature: 0)
    assert_equal 1, sampling.sample_logits(logits(1 => 2.0, 2 => 1.0), vocab: 10, rng: rng, temperature: 0)
    # A positive thinking temperature makes the choice random rather than greedy.
    hot = Q::Sampling.new(reasoning: 'high', temperature: 0, reasoning_temperature: 2.0, top_k: 2)
    picks = 30.times.map { hot.sample_logits(logits(1 => 1.0, 2 => 1.0), vocab: 10, rng: rng, temperature: hot.reasoning_temperature) }
    assert_equal [1, 2], picks.uniq.sort
  end
end
