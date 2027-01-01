require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citri/engine/inkling2/engine'
require_relative 'inkling2_vision_fixture'

# US-03.1 / T-03.1.3 — testes de carregamento e erro do mmproj (arquivo
# inválido/incompatível, ausente, sem --mmproj, fechamento) e do encoder.
class Inkling2VisionErrorsTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX
  M = Q::Models

  def images_class
    assert Q.const_defined?(:Images), 'Images ausente'
    Q::Images
  end

  def test_invalid_mmproj_files_fail_with_clear_errors
    images = images_class
    Tempfile.create(['not-gguf', '.gguf']) do |file|
      file.write('not a gguf')
      file.flush
      error = assert_raises(ArgumentError) { images.check(file.path) }
      assert_match(/not an Inkling2 vision projector/, error.message)
      error = assert_raises(ArgumentError) { M.resolve_mmproj('/nonexistent/mmproj.gguf') }
      assert_match(/mmproj file not found/, error.message)
    end
    # A GGUF from another architecture/projector must be refused before mtmd.
    VisionFixture.write_gguf(VisionFixture.mmproj_metadata(images::SHAPE,
                                                           over: {'clip.vision.projector_type' => 'qwen3vl_merger'})) do |path|
      error = assert_raises(ArgumentError) { images.check(path) }
      assert_match(/not an Inkling2 vision projector/, error.message)
    end
  end

  def test_images_rejects_a_width_that_does_not_match_the_projector
    skip 'mmproj/modelo locais ausentes (CITRI_INKLING2_MMPROJ/CITRI_INKLING2_MODEL)' \
      unless File.file?(VisionFixture::MMPROJ) && File.file?(VisionFixture::MODEL)
    images = images_class
    vocab = Q::Vocab.open(VisionFixture::MODEL)
    error = assert_raises(ArgumentError) { images.new(VisionFixture::MMPROJ, vocab, 2048, threads: 1) }
    assert_match(/2304/, error.message)
  ensure
    Q::Vocab.close(vocab) if vocab
  end

  def test_invalid_image_and_missing_request_image_errors
    skip 'mmproj/modelo locais ausentes (CITRI_INKLING2_MMPROJ/CITRI_INKLING2_MODEL)' \
      unless File.file?(VisionFixture::MMPROJ) && File.file?(VisionFixture::MODEL)
    images = images_class
    vocab = Q::Vocab.open(VisionFixture::MODEL)
    encoder = images.new(VisionFixture::MMPROJ, vocab, 2304, threads: 1)
    error = assert_raises(ArgumentError) { encoder.ids('not an image') }
    assert_match(/could not decode the image/, error.message)
    index, ids = encoder.ids(VisionFixture.png(40, 40))
    encoder.with({}) do
      error = assert_raises(KeyError) { encoder.encode(ids) }
      assert_match(/did not send this image/, error.message)
    end
    error = assert_raises(KeyError) { encoder.encode([-(1 + 99 * images::SPAN)]) }
    assert_match(/no longer known/, error.message)
  ensure
    encoder&.close
    Q::Vocab.close(vocab) if vocab
  end

  def test_engine_without_mmproj_keeps_rejecting_images
    engine = Q.allocate
    model = Struct.new(:sampling_defaults).new({})
    engine.instance_variable_set(:@model, model)
    engine.instance_variable_set(:@vocab, Object.new)
    engine.instance_variable_set(:@reasoning, 'high')
    engine.instance_variable_set(:@sampling_options, {})
    engine.instance_variable_set(:@context_size, 4096)
    engine.instance_variable_set(:@images, nil)
    request = Citri::OpenAI::Request.new(
      chat: true, sampling: {}, seed: 1, stops: [], reuse: true, cache_key: nil,
      data: {'messages' => [{'role' => 'user',
                             'content' => [{'type' => 'image_url',
                                            'image_url' => {'url' => VisionFixture.data_url(VisionFixture.png)}}]}]}
    )
    error = assert_raises(ArgumentError) { engine.prepare(request) }
    assert_match(/images need a server started with --mmproj/, error.message)
  end

  def test_engine_opens_the_mmproj_and_closes_it
    skip 'mmproj/modelo locais ausentes (CITRI_INKLING2_MMPROJ/CITRI_INKLING2_MODEL)' \
      unless File.file?(VisionFixture::MMPROJ) && File.file?(VisionFixture::MODEL)
    engine = Q.new(model: VisionFixture::MODEL, mmproj: VisionFixture::MMPROJ, context_size: 4096)
    images = engine.instance_variable_get(:@images)
    assert_kind_of images_class, images
    engine.close
    assert_nil engine.instance_variable_get(:@images)
  end
end
