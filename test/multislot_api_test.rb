require 'minitest/autorun'
require 'json'
require 'stringio'
require 'rack/mock_request'
require 'tmpdir'
require_relative '../lib/citri/engine/inkling2/engine'
require_relative '../lib/citri/launcher'

# US-04.1 / T-04.1.3 — API multi-slot: `slot:` no PromptCache/chat-completions,
# `/slots` por slot (save/restore), erros de slot inválido/ocupado, `parallel`
# coerente e opção --parallel do engine Inkling2.
class MultiSlotPromptCacheTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  class FakeSlotGraph
    attr_reader :conv, :kv

    def initialize(slots = 2)
      @conv = Array.new(slots) { [0, 0] }
      @kv = Array.new(slots) { {} }
    end

    def state_bytes = 8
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
    def restore_state(parts, slot: 0) = @conv[slot] = parts ? parts.map { |p| p.unpack1('L') } : [0, 0]

    def transfer_kv(n, kv, stored_tokens = nil, from: 0, slot: 0)
      target = @kv.fetch(slot)
      if kv.is_a?(File)
        if stored_tokens
          kv.pread((n - from) * 4, from * 4).unpack('L*').each_with_index { |id, k| target[from + k] = id }
        else
          kv.pwrite((from...n).map { |p| target.fetch(p) }.pack('L*'), from * 4)
        end
      elsif stored_tokens
        kv.first.unpack('L*').each_with_index { |id, k| target[from + k] = id }
      else
        kv << (from...n).map { |p| target.fetch(p) }.pack('L*')
      end
    end

    def close = nil
  end

  def model = Struct.new(:path, :vocab_size_unpadded).new(nil, 64)

  def test_generate_accepts_an_explicit_slot_and_rejects_invalid_slots
    graph = FakeSlotGraph.new(2)
    cache = Q::PromptCache.new(model, Object.new, 1024, graph: graph, slots: 2)
    cache.generate([1, 2, 3], 0, sampling: nil, seed: 1, reuse: true, timings: nil, slot: 1)
    assert_equal [1, 2], graph.conv[1]
    assert_empty graph.kv[0]
    assert_equal({0 => 1, 1 => 2}, graph.kv[1])
    cache.generate([1, 2, 3, 4], 0, sampling: nil, seed: 1, reuse: true, timings: nil, slot: 1)
    assert_equal 2, cache.cached_tokens
    error = assert_raises(ArgumentError) do
      cache.generate([1], 0, sampling: nil, seed: 1, reuse: true, slot: 2)
    end
    assert_match(/slot/i, error.message)
    error = assert_raises(ArgumentError) do
      cache.generate([1], 0, sampling: nil, seed: 1, reuse: true, slot: -1)
    end
    assert_match(/slot/i, error.message)
  ensure
    cache&.close
  end

  def test_save_and_restore_a_session_per_slot
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'slot.bin')
      graph = FakeSlotGraph.new(2)
      cache = Q::PromptCache.new(model, Object.new, 1024, graph: graph, slots: 2)
      cache.generate([4, 5, 6], 0, sampling: nil, seed: 1, reuse: true, slot: 1)
      tokens, bytes = cache.save_session(path, slot: 1)
      assert_equal 2, tokens
      assert_operator bytes, :>, 0
      cache.close

      graph2 = FakeSlotGraph.new(2)
      cache2 = Q::PromptCache.new(model, Object.new, 1024, graph: graph2, slots: 2)
      cache2.allocate(nil)
      restored, read = cache2.restore_session(path, slot: 0)
      assert_equal 2, restored
      assert_equal bytes, read
      assert_equal({0 => 4, 1 => 5}, graph2.kv[0])
      assert_empty graph2.kv[1]
      cache2.close
    end
  end
end

class MultiSlotOpenAITest < Minitest::Test
  class Prepared
    attr_reader :prompt_tokens
    def initialize(prompt_tokens) = @prompt_tokens = prompt_tokens
  end

  class FakeCache
    attr_reader :calls, :saved, :restored, :resident_sessions

    def initialize(slots: 2)
      @resident_sessions = slots
      @calls = []
      @saved = []
      @restored = []
    end

    def fingerprint = 'fake-multislot'

    def generate(ids, limit, sampling:, seed:, reuse:, timings: nil, slot: nil, **_options, &emit)
      @calls << [ids.dup, slot]
      timings&.start_prompt(ids.size, 0)
      timings&.finish_prompt
      emit&.call(7)
    end

    def save_session(path, slot: nil)
      @saved << [path, slot]
      [2, 10]
    end

    def restore_session(path, slot: nil)
      @restored << [path, slot]
      [2, 10]
    end
  end

  class Engine
    include Citri::OpenAI
    attr_reader :model_id, :context_size, :default_seed, :max_output_tokens, :response_slot
    attr_accessor :slot_save_path, :gate

    def initialize(slots: 2)
      @model_id, @context_size, @default_seed, @max_output_tokens = 'fake', 64, 1, 8
      @cache = FakeCache.new(slots: slots)
      @parallel = slots
    end

    def prompt_cache = @cache
    def parallel = @parallel
    def properties = {}

    def prepare(request)
      raise ArgumentError, 'expected a nonempty text prompt' unless request.data['prompt'].is_a?(String)
      Prepared.new(request.data['prompt'].size)
    end

    def complete(prepared, request, limit, timings)
      @response_slot = request.slot
      gate.pop if gate
      @cache.generate([1, 2], limit, sampling: {}, seed: request.seed, reuse: true, timings: timings, slot: request.slot) do |id|
        yield :content, "t#{id} "
      end
      ['stop', 0]
    end

    def close; end
  end

  def call(engine, path, data = nil)
    env = Rack::MockRequest.env_for(path, method: data ? 'POST' : 'GET',
                                    input: data ? JSON.generate(data) : nil,
                                    'CONTENT_TYPE' => 'application/json')
    status, _headers, body = engine.call(env)
    text = body.respond_to?(:call) ? StringIO.new.tap { |io| body.call(io) }.string : body.join
    [status, text.empty? ? nil : JSON.parse(text)]
  end

  def test_props_and_slots_expose_the_resident_conversation_slots
    engine = Engine.new(slots: 2)
    status, props = call(engine, '/props')
    assert_equal 200, status
    assert_equal 2, props['total_slots']
    status, slots = call(engine, '/slots')
    assert_equal 200, status
    assert_equal [0, 1], slots.map { |s| s['id'] }
    assert_equal [false, false], slots.map { |s| s['is_processing'] }
  end

  def test_chat_completions_accepts_slot_and_rejects_invalid_or_busy_slot
    engine = Engine.new(slots: 2)
    status, body = call(engine, '/v1/chat/completions', prompt: 'oi', slot: 1)
    assert_equal 200, status, body.inspect
    assert_equal 1, engine.response_slot
    assert_equal [[[1, 2], 1]], engine.prompt_cache.calls

    status, body = call(engine, '/v1/completions', prompt: 'x', slot: 2)
    assert_equal 400, status
    assert_match(/slot/i, body.dig('error', 'message'))
    status, body = call(engine, '/v1/completions', prompt: 'x', slot: 'um')
    assert_equal 400, status
    assert_match(/slot/i, body.dig('error', 'message'))

    # Slot ocupado por outra requisição em andamento.
    gate = Queue.new
    engine.gate = gate
    quiet = capture_io do
      first = Thread.new { call(engine, '/v1/chat/completions', prompt: 'lento', slot: 1, stream: false) }
      sleep 0.02
      status, body = call(engine, '/v1/completions', prompt: 'outro', slot: 1)
      assert_equal 400, status
      assert_match(/busy|ocupado/i, body.dig('error', 'message'))
      gate << true
      first.join
    end
    _ = quiet
    engine.gate = nil
    # Depois de liberar, o slot volta a aceitar.
    status, = call(engine, '/v1/completions', prompt: 'de novo', slot: 1)
    assert_equal 200, status
  end

  def test_slot_actions_save_and_restore_per_slot_and_validate_ids
    Dir.mktmpdir do |dir|
      engine = Engine.new(slots: 2)
      engine.slot_save_path = dir
      status, body = call(engine, '/slots/1?action=save', filename: 'a.bin')
      assert_equal 200, status
      assert_equal [1, 'a.bin', 2, 10], body.values_at('id_slot', 'filename', 'n_saved', 'n_written')
      assert_equal [[File.join(dir, 'a.bin'), 1]], engine.prompt_cache.saved
      status, body = call(engine, '/slots/1?action=restore', filename: 'a.bin')
      assert_equal 200, status
      assert_equal 1, body['id_slot']
      assert_equal [[File.join(dir, 'a.bin'), 1]], engine.prompt_cache.restored
      status, = call(engine, '/slots/2?action=save', filename: 'a.bin')
      assert_equal 400, status
      status, = call(engine, '/slots/x?action=save', filename: 'a.bin')
      assert_equal 400, status
    end
  end
end

class Inkling2ParallelOptionTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  def test_engine_valid_options_help_and_validation_for_parallel
    options = Q.valid_options
    key = options.keys.find { |k| k.start_with?('--parallel') }
    refute_nil key, '--parallel ausente em valid_options'
    help = Citri::Launcher.help(Citri::Engine::Inkling2)
    assert_includes help, '--parallel'
    _launcher, parsed = Citri::Launcher.parse(['-e', 'Inkling2', '--parallel', '2'])
    assert_equal '2', parsed[:parallel]
    error = assert_raises(ArgumentError) { Q.new(model: '/nonexistent/model.gguf', parallel: 0) }
    assert_match(/parallel|slots/i, error.message)
    error = assert_raises(ArgumentError) { Q.new(model: '/nonexistent/model.gguf', parallel: 9) }
    assert_match(/parallel|slots/i, error.message)
    engine = Q.allocate
    engine.instance_variable_set(:@parallel, 2)
    assert_equal 2, engine.parallel
  end

  def test_prompt_cache_rejects_multislot_with_dspark_draft_for_now
    model = Struct.new(:path, :vocab_size_unpadded).new(nil, 64)
    draft = Struct.new(:path, :target_layers, :has_confidence_head?) do
      def has_confidence_head? = true
    end.new(nil, [0, 48], true)
    graph = Object.new
    graph.define_singleton_method(:close) { nil }
    error = assert_raises(ArgumentError) do
      Q::PromptCache.new(model, Object.new, 1024, graph: graph, draft: draft, slots: 2)
    end
    assert_match(/draft|parallel|slot/i, error.message)
  end
end
