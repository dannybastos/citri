require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/engine'
require_relative 'inkling2_vision_fixture'

# US-03.2 / T-03.2.3 — testes de prompt/prepare e casos de borda: template e
# special tokens reais, base64 inválido/vazio, contagem de marcadores, imagem
# em papel inválido, limite de contexto após a expansão e rejeição sem mmproj.
class Inkling2VisionPrepareEdgesTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX
  Model = Struct.new(:sampling_defaults)

  class FakeImages
    def initialize(tokens_by_bytes)
      @tokens_by_bytes = tokens_by_bytes
      @calls = 0
    end

    attr_reader :calls

    def ids(bytes)
      @calls += 1
      @tokens_by_bytes.fetch(bytes)
    end
  end

  def build_engine(images, context_size: 4096, vocab: Object.new)
    engine = Q.allocate
    engine.instance_variable_set(:@model, Model.new({}))
    engine.instance_variable_set(:@vocab, vocab)
    engine.instance_variable_set(:@reasoning, 'high')
    engine.instance_variable_set(:@sampling_options, {})
    engine.instance_variable_set(:@context_size, context_size)
    engine.instance_variable_set(:@images, images)
    engine
  end

  def request(messages)
    Citri::OpenAI::Request.new(chat: true, data: {'messages' => messages}, sampling: {}, seed: 1,
                               stops: [], reuse: true, cache_key: nil)
  end

  def image_part(url) = {'type' => 'image_url', 'image_url' => {'url' => url}}

  def test_invalid_and_empty_base64_image_data_urls_are_rejected
    assert_raises(ArgumentError) { Q::Chat.image_bytes({'url' => 'not-a-data-url'}) }
    error = assert_raises(ArgumentError) { Q::Chat.image_bytes({'url' => 'data:image/png;base64,!!!not-base64!!!'}) }
    assert_match(/base64/i, error.message)
    error = assert_raises(ArgumentError) { Q::Chat.image_bytes({'url' => 'data:image/png;base64,'}) }
    assert_match(/empty|base64/i, error.message)
  end

  def test_marker_count_must_match_the_images
    bytes = VisionFixture.png
    fake = FakeImages.new(bytes => [7, [-1 - 7 * (1 << 16)]])
    engine = build_engine(fake)
    Q::Vocab.stub(:tokens, ->(*_args) { [200000, 200005, 200010] }) do
      error = assert_raises(ArgumentError) do
        engine.prepare(request([{'role' => 'user', 'content' => [image_part(VisionFixture.data_url(bytes))]}]))
      end
      assert_match(/image markers do not match the images/, error.message)
    end
  end

  def test_image_in_assistant_message_is_rejected_by_the_template_contract
    chat = Q::Chat.new([{'role' => 'assistant',
                         'content' => [image_part(VisionFixture.data_url(VisionFixture.png))]}])
    error = assert_raises(ArgumentError) { chat.render }
    assert_match(/only supported for user and tool messages/, error.message)
  end

  def test_expanded_image_tokens_count_against_the_context
    bytes = VisionFixture.png
    image_ids = [-1 - 9 * (1 << 16), -1 - 9 * (1 << 16) - 1, -1 - 9 * (1 << 16) - 2]
    fake = FakeImages.new(bytes => [9, image_ids])
    engine = build_engine(fake, context_size: 5)
    Q::Vocab.stub(:tokens, ->(*_args) { [200000, 200005, 200054, 200010] }) do
      error = assert_raises(ArgumentError) do
        engine.prepare(request([{'role' => 'user', 'content' => [image_part(VisionFixture.data_url(bytes))]}]))
      end
      assert_match(/prompt has 6 tokens but the context holds 5/, error.message)
    end
  end

  def test_same_image_twice_shares_the_pending_entry_and_tokens
    bytes = VisionFixture.png
    image_ids = [-1 - 5 * (1 << 16), -1 - 5 * (1 << 16) - 1]
    fake = FakeImages.new(bytes => [5, image_ids])
    engine = build_engine(fake)
    prompt_tokens = [200000, 200005, 200054, 200010, 200000, 200005, 200054, 200010]
    url = VisionFixture.data_url(bytes)
    messages = [{'role' => 'user', 'content' => [image_part(url), image_part(url)]}]
    Q::Vocab.stub(:tokens, ->(*_args) { prompt_tokens }) do
      prepared = engine.prepare(request(messages))
      assert_equal [200000, 200005, *image_ids, 200010, 200000, 200005, *image_ids, 200010], prepared.ids
      assert_equal({5 => bytes}, prepared.images)
      assert_equal 2, fake.calls
    end
  end

  def test_real_vocab_tokenizes_the_image_marker_as_two_special_tokens
    skip 'modelo local ausente (defina CITRI_INKLING2_MODEL)' unless File.file?(VisionFixture::MODEL)
    vocab = Q::Vocab.open(VisionFixture::MODEL)
    assert_equal [200005, 200054], Q::Vocab.tokens(vocab, Q::Chat::IMAGE, true, false)
    bytes = VisionFixture.png
    image_ids = [-1 - 3 * (1 << 16)]
    fake = FakeImages.new(bytes => [3, image_ids])
    engine = build_engine(fake, vocab: vocab)
    messages = [{'role' => 'user',
                 'content' => [{'type' => 'text', 'text' => 'o que é isto?'},
                               image_part(VisionFixture.data_url(bytes))]}]
    prepared = engine.prepare(request(messages))
    assert_includes prepared.ids, 200005
    assert_includes prepared.ids, *image_ids
    refute_includes prepared.ids, 200054
    assert_equal({3 => bytes}, prepared.images)
    assert_equal prepared.ids.size, prepared.prompt_tokens
  ensure
    Q::Vocab.close(vocab) if vocab
  end
end
