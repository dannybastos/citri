require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/engine'
require_relative 'inkling2_vision_fixture'

# US-03.2 / T-03.2.1 — Chat coleta os bytes das imagens e prepare substitui o
# token de imagem (<|unused_200054|>, 200054) pelas tokens da imagem na
# posição correta do prompt tokenizado, preservando o contrato de Prepared.
class Inkling2VisionPrepareTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX
  Model = Struct.new(:sampling_defaults)

  class FakeImages
    attr_reader :ids_calls, :with_pending

    def initialize(tokens_by_bytes)
      @tokens_by_bytes = tokens_by_bytes
      @ids_calls = []
    end

    def ids(bytes)
      @ids_calls << bytes
      @tokens_by_bytes.fetch(bytes)
    end

    def with(pending)
      @with_pending = pending
      yield
    ensure
      @with_pending = nil
    end
  end

  def build_engine(images)
    engine = Q.allocate
    engine.instance_variable_set(:@model, Model.new({}))
    engine.instance_variable_set(:@vocab, Object.new)
    engine.instance_variable_set(:@reasoning, 'high')
    engine.instance_variable_set(:@sampling_options, {})
    engine.instance_variable_set(:@context_size, 4096)
    engine.instance_variable_set(:@images, images)
    engine
  end

  def request(messages)
    Citri::OpenAI::Request.new(chat: true, data: {'messages' => messages}, sampling: {}, seed: 1,
                               stops: [], reuse: true, cache_key: nil)
  end

  def image_part(url) = {'type' => 'image_url', 'image_url' => {'url' => url}}

  def test_chat_collects_image_refs_and_decodes_data_urls
    bytes = VisionFixture.png
    url = VisionFixture.data_url(bytes)
    chat = Q::Chat.new([{'role' => 'user',
                         'content' => [{'type' => 'text', 'text' => 'olá'}, image_part(url)]}])
    prompt = chat.prompt(Q::Sampling.new(reasoning: 'high'))
    assert_includes prompt, '<|content_image|><|unused_200054|>'
    assert_predicate chat, :has_images?
    assert_respond_to chat, :images
    assert_equal [{'url' => url}], chat.images
    assert_equal bytes, Q::Chat.image_bytes(chat.images[0])
    assert_equal bytes, Q::Chat.image_bytes({'url' => url})
    error = assert_raises(ArgumentError) { Q::Chat.image_bytes('http://example.invalid/x.png') }
    assert_match(/base64 data URL/, error.message)
  end

  def test_prepare_expands_the_image_token_in_place
    bytes = VisionFixture.png
    url = VisionFixture.data_url(bytes)
    image_ids = [-1 - 7 * (1 << 16), -1 - 7 * (1 << 16) - 1]
    fake = FakeImages.new(bytes => [7, image_ids])
    engine = build_engine(fake)
    prompt_tokens = [200000, 200005, 200054, 200010]
    text = nil
    Q::Vocab.stub(:tokens, ->(*args) { text = args[1]; prompt_tokens }) do
      prepared = engine.prepare(request([{'role' => 'user', 'content' => [image_part(url)]}]))
      assert_includes text, '<|content_image|><|unused_200054|>'
      assert_equal [200000, 200005, *image_ids, 200010], prepared.ids
      assert_equal({7 => bytes}, prepared.images)
      assert_equal 5, prepared.prompt_tokens
      assert_equal [bytes], fake.ids_calls
    end
  end

  def test_prepare_expands_multiple_images_in_order_with_text
    bytes1 = VisionFixture.png(40, 40)
    bytes2 = VisionFixture.png2(40, 40)
    url1 = VisionFixture.data_url(bytes1)
    url2 = VisionFixture.data_url(bytes2)
    tokens1 = [-101, -102]
    tokens2 = [-201, -202]
    fake = FakeImages.new(bytes1 => [11, tokens1], bytes2 => [22, tokens2])
    engine = build_engine(fake)
    prompt_tokens = [
      200000, 200004, 1, 200010,
      200000, 200005, 200054, 200010,
      200000, 200004, 2, 200010,
      200000, 200005, 200054, 200010
    ]
    messages = [{'role' => 'user', 'content' => [
      {'type' => 'text', 'text' => 'a'}, image_part(url1),
      {'type' => 'text', 'text' => 'b'}, image_part(url2)
    ]}]
    text = nil
    Q::Vocab.stub(:tokens, ->(*args) { text = args[1]; prompt_tokens }) do
      prepared = engine.prepare(request(messages))
      assert_equal 2, text.scan('<|unused_200054|>').size
      expected = [
        200000, 200004, 1, 200010,
        200000, 200005, *tokens1, 200010,
        200000, 200004, 2, 200010,
        200000, 200005, *tokens2, 200010
      ]
      assert_equal expected, prepared.ids
      assert_equal({11 => bytes1, 22 => bytes2}, prepared.images)
      assert_equal expected.size, prepared.prompt_tokens
      assert_equal [bytes1, bytes2], fake.ids_calls
    end
  end
end
