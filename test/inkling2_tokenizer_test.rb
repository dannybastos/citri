require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/engine'

class Inkling2TokenizerTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  def setup
    @path = ENV['CITRI_INKLING2_MODEL']
    skip 'set CITRI_INKLING2_MODEL to a local Inkling-2-Mini GGUF' unless @path && File.file?(@path)
    @model = Q::Model.new(@path)
    @vocab = Q::Vocab.open(@path)
  end

  def teardown
    Q::Vocab.close(@vocab) if @vocab
  end

  def token_id(text)
    Q::Vocab.specials(@vocab).find { |_, piece, _| piece == text }&.first ||
      raise("no special token #{text}")
  end

  def test_template_markers_are_single_special_tokens
    %w[<|message_system|> <|message_user|> <|message_model|> <|message_tool|>
       <|content_text|> <|content_thinking|> <|content_invoke_tool_json|>
       <|content_image|> <|end_message|> <|content_model_end_sampling|> <|content_xml|>].each do |text|
      id = token_id(text)
      assert_equal [id], Q::Vocab.tokens(@vocab, text, true, false), text
    end
  end

  def test_tokenizes_rendered_prompt_without_bos
    chat = Q::Chat.new([{'role' => 'user', 'content' => 'oi'}])
    prompt = chat.prompt(Q::Sampling.new(reasoning: 'high'))
    ids = Q::Vocab.tokens(@vocab, prompt, true, false)
    assert_equal [token_id('<|message_system|>'), token_id('<|content_text|>')], ids.first(2)
    assert_equal [token_id('<|end_message|>'), token_id('<|message_user|>')], ids[11, 2]
    assert_equal token_id('<|end_message|>'), ids.last
    assert_equal ids, Q::Vocab.tokens(@vocab, prompt, true, false)
  end

  def test_pieces_roundtrip_plain_text_and_eog
    text = 'Thinking effort level: 0.9'
    ids = Q::Vocab.tokens(@vocab, text, false, false)
    assert_equal text, ids.map { |id| Q::Vocab.piece(@vocab, id) }.join
    assert Q::Vocab.eog?(@vocab, @model.eos_token_id)
    refute Q::Vocab.eog?(@vocab, token_id('<|message_user|>'))
  end

  def test_prepare_tokenizes_chat_and_raw_prompts
    engine = Q.new(model: @path, reasoning: 'high')
    request = Citri::OpenAI::Request.new(chat: true, data: {'messages' => [{'role' => 'user', 'content' => 'oi'}]},
                                         sampling: {}, seed: 1, stops: [], reuse: false, cache_key: nil)
    prepared = engine.prepare(request)
    expected = Q::Vocab.tokens(@vocab, Q::Chat.new([{'role' => 'user', 'content' => 'oi'}]).prompt(Q::Sampling.new(reasoning: 'high')), true, false)
    assert_equal expected, prepared.ids
    assert_equal expected.size, prepared.prompt_tokens
    raw = Citri::OpenAI::Request.new(chat: false, data: {'prompt' => 'olá'}, sampling: {}, seed: 1, stops: [], reuse: false, cache_key: nil)
    assert_equal Q::Vocab.tokens(@vocab, 'olá', true, false), engine.prepare(raw).ids
    bad = Citri::OpenAI::Request.new(chat: true, data: {'messages' => [{'role' => 'user', 'content' => 'x'}], 'reasoning_effort' => 'bogus'},
                                     sampling: {}, seed: 1, stops: [], reuse: false, cache_key: nil)
    error = assert_raises(ArgumentError) { engine.prepare(bad) }
    assert_includes error.message, 'Unknown reasoning_effort: bogus'
    assert_equal 262_144, engine.context_size
    engine.close
  end
end
