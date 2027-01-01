require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/engine'
require_relative 'inkling2_vision_fixture'

# US-03.1 / T-03.1.1 — mapeamento do mmproj do Inkling2 (inkling2v) e do
# contrato Vision/mtmd (vision.c / Qwen4) usado pelo motor.
class Inkling2VisionSpecTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  def images_class
    assert Q.const_defined?(:Images), 'Images (contrato mmproj/mtmd do Inkling2) ausente'
    Q::Images
  end

  def test_mmproj_contract_matches_the_inkling2v_projector
    assert_equal 'mmproj-Inkling-2-Mini-BF16.gguf', Q::Models::MMPROJ
    assert_equal 'ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF', Q::Models::REPO
    images = images_class
    assert_equal 200054, images::TOKEN
    expected = {
      'has_vision_encoder' => 1,
      'vision.projector_type' => 'inkling2v',
      'vision.embedding_length' => 1024,
      'vision.block_count' => 23,
      'vision.patch_size' => 20,
      'vision.spatial_merge_size' => 2,
      'vision.projection_dim' => 2304,
      'vision.image_size' => 640
    }
    assert_equal expected, images::SHAPE
    # The chat template emits <|content_image|> (mtmd img_beg) followed by
    # <|unused_200054|>, the processor's image_token replaced by the image rows.
    assert_equal '<|content_image|><|unused_200054|>', Q::Chat::IMAGE
    # Vision binding contract from ext/citri/common/vision.c (shared with Qwen4).
    %i[native_open close encode tokenize].each { |name| assert_respond_to Q::Vision, name }
  end

  def test_check_accepts_inkling2v_metadata_and_rejects_other_projectors
    images = images_class
    VisionFixture.write_gguf(VisionFixture.mmproj_metadata(images::SHAPE)) do |path|
      assert images.check(path)
    end
    bad = VisionFixture.mmproj_metadata(images::SHAPE, over: {'clip.vision.projector_type' => 'qwen3vl_merger'})
    VisionFixture.write_gguf(bad) do |path|
      error = assert_raises(ArgumentError) { images.check(path) }
      assert_match(/not an Inkling2 vision projector/, error.message)
    end
    missing = VisionFixture.mmproj_metadata(images::SHAPE, over: {'clip.vision.block_count' => nil})
    VisionFixture.write_gguf(missing) do |path|
      error = assert_raises(ArgumentError) { images.check(path) }
      assert_match(/not an Inkling2 vision projector/, error.message)
    end
  end

  def test_real_mmproj_metadata_matches_the_shape
    skip 'mmproj local ausente (defina CITRI_INKLING2_MMPROJ)' unless File.file?(VisionFixture::MMPROJ)
    meta = Q::GGUF.new(VisionFixture::MMPROJ).metadata
    images_class::SHAPE.each { |key, value| assert_equal value, meta["clip.#{key}"], "clip.#{key}" }
  end
end
