require 'minitest/autorun'
require 'stringio'
require 'rack/mock_request'
require_relative '../lib/citri/engine/inkling2/engine'
require_relative 'inkling2_vision_fixture'

# US-03.4 / T-03.4.2 — testes de servidor/API OpenAI com imagem e rejeição
# sem --mmproj (inclui /props modalities.vision e validação antes de tokenizar).
class Inkling2VisionApiTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX
  Model = Struct.new(:path, :chat_template, :sampling_defaults)

  class FakeImages
    attr_reader :with_calls

    def initialize
      @with_calls = []
    end

    def ids(_bytes)
      [3, [-101, -102]]
    end

    def with(pending)
      @with_calls << pending
      yield
    ensure
      @with_calls = @with_calls
    end
  end

  def build_engine(images: nil)
    engine = Q.allocate
    engine.instance_variable_set(:@model, Model.new('model.gguf', 'template', {}))
    engine.instance_variable_set(:@vocab, Object.new)
    engine.instance_variable_set(:@reasoning, 'none')
    engine.instance_variable_set(:@sampling_options, {})
    engine.instance_variable_set(:@context_size, 4096)
    engine.instance_variable_set(:@images, images)
    engine.instance_variable_set(:@model_id, 'inkling2-test')
    engine.instance_variable_set(:@default_seed, 1)
    engine.instance_variable_set(:@max_output_tokens, nil)
    engine.instance_variable_set(:@kv_type, 'f16')
    engine.instance_variable_set(:@defaults, Q::Sampling.new(reasoning: 'none', defaults: {}))
    engine.instance_variable_set(:@special_ids, {
      '<|message_model|>' => 10, '<|content_thinking|>' => 11, '<|content_text|>' => 12,
      '<|content_invoke_tool_json|>' => 13, '<|end_message|>' => 14, '<|content_model_end_sampling|>' => 15
    })
    cache = Object.new
    cache.define_singleton_method(:cached_tokens) { 0 }
    cache.define_singleton_method(:generate) do |ids, _limit, timings:, **_opts, &emit|
      timings.start_prompt(ids.size, 0)
      timings.advance_prompt(ids.size)
      timings.finish_prompt
      emit.call(12)
      emit.call(20)
    end
    engine.instance_variable_set(:@cache, cache)
    engine
  end

  def call_app(app, path, data)
    env = Rack::MockRequest.env_for(path, method: 'POST', input: JSON.generate(data),
                                    'CONTENT_TYPE' => 'application/json')
    status, _headers, body = app.call(env)
    text = if body.respond_to?(:call)
             io = StringIO.new
             body.call(io)
             io.string
           else
             body.join
           end
    [status, JSON.parse(text)]
  end

  def get_app(app, path)
    status, _headers, body = app.call(Rack::MockRequest.env_for(path))
    [status, JSON.parse(body.join)]
  end

  def image_messages(bytes = VisionFixture.png)
    [{'role' => 'user',
      'content' => [{'type' => 'text', 'text' => 'cor?'},
                    {'type' => 'image_url', 'image_url' => {'url' => VisionFixture.data_url(bytes)}}]}]
  end

  def test_props_reports_the_vision_modality
    status, props = get_app(build_engine, '/props')
    assert_equal 200, status
    assert_equal({'vision' => false, 'audio' => false, 'video' => false}, props['modalities'])
    status, props = get_app(build_engine(images: FakeImages.new), '/props')
    assert_equal 200, status
    assert_equal({'vision' => true, 'audio' => false, 'video' => false}, props['modalities'])
  end

  def test_chat_completions_with_image_returns_200_and_counts_image_tokens
    engine = build_engine(images: FakeImages.new)
    prompt_tokens = [200000, 200005, 200054, 200010]
    Q::Vocab.stub(:tokens, ->(*_args) { prompt_tokens }) do
      Q::Vocab.stub(:piece, ->(*_args) { 'ok' }) do
        status, body = call_app(engine, '/v1/chat/completions',
                                {'messages' => image_messages, 'max_tokens' => 2, 'temperature' => 0.0})
        assert_equal 200, status, body.inspect
        assert_equal 'ok', body.dig('choices', 0, 'message', 'content')
        assert_equal 5, body.dig('usage', 'prompt_tokens')
      end
    end
  end

  def test_chat_completions_rejects_an_image_without_mmproj_before_tokenizing
    tokenized = false
    Q::Vocab.stub(:tokens, ->(*_args) { tokenized = true; [1] }) do
      status, body = call_app(build_engine, '/v1/chat/completions',
                              {'messages' => image_messages, 'max_tokens' => 1})
      assert_equal 400, status, body.inspect
      assert_match(/images need a server started with --mmproj/, body.dig('error', 'message'))
      refute tokenized, 'a imagem sem --mmproj deve ser rejeitada antes de tokenizar'
    end
  end
end
