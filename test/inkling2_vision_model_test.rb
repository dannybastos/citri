require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citri/engine/inkling2/engine'
require_relative 'inkling2_vision_fixture'

# US-03.1 / T-03.1.2 — abertura/validação do mmproj no engine Inkling2
# (--mmproj, preset, vida útil e close) e do encoder mtmd (Images).
class Inkling2VisionModelTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX
  M = Q::Models

  def images_class
    assert Q.const_defined?(:Images), 'Images ausente'
    Q::Images
  end

  def test_resolve_mmproj_disabled_preset_and_local
    assert M.respond_to?(:resolve_mmproj), 'Models.resolve_mmproj ausente'
    assert_nil M.resolve_mmproj(nil)
    assert_nil M.resolve_mmproj(false)
    assert_nil M.resolve_mmproj('')
    calls = []
    fetched = '/tmp/hf/mmproj-Inkling-2-Mini-BF16.gguf'
    Citri::HFCache.stub(:fetch, ->(repo, path) { calls << [repo, path]; fetched }) do
      assert_equal fetched, M.resolve_mmproj(true)
      assert_equal fetched, M.resolve_mmproj('ista:mmproj')
      assert_equal [[M::REPO, M::MMPROJ], [M::REPO, M::MMPROJ]], calls
    end
    Tempfile.create(['mmproj-local', '.gguf']) do |file|
      file.write('GGUF')
      file.flush
      assert_equal file.path, M.resolve_mmproj(file.path)
    end
    error = assert_raises(ArgumentError) { M.resolve_mmproj('/nonexistent/mmproj-missing.gguf') }
    assert_match(/mmproj/, error.message)
    assert_match(/not found/i, error.message)
  end

  def test_engine_rejects_missing_and_invalid_mmproj_before_loading_the_model
    error = assert_raises(ArgumentError) do
      Q.new(model: '/nonexistent/model.gguf', mmproj: '/nonexistent/mmproj.gguf')
    end
    assert_match(/mmproj file not found/, error.message)
    VisionFixture.write_gguf('general.architecture' => [8, 'clip']) do |path|
      error = assert_raises(ArgumentError) { Q.new(model: '/nonexistent/model.gguf', mmproj: path) }
      assert_match(/not an Inkling2 vision projector/, error.message)
    end
  end

  def test_images_opens_tokenizes_and_encodes_with_the_real_mmproj
    skip 'mmproj/modelo locais ausentes (CITRI_INKLING2_MMPROJ/CITRI_INKLING2_MODEL)' \
      unless File.file?(VisionFixture::MMPROJ) && File.file?(VisionFixture::MODEL)
    images = images_class
    %i[ids encode row close].each { |name| assert images.method_defined?(name), "Images##{name} ausente" }
    vocab = Q::Vocab.open(VisionFixture::MODEL)
    encoder = images.new(VisionFixture::MMPROJ, vocab, 2304, threads: 2)
    bytes = VisionFixture.png(40, 40)
    index, ids = encoder.ids(bytes)
    assert_kind_of Integer, index
    assert_equal 1, ids.size, '40x40 -> 1 token (patch 20 * merge 2)'
    assert ids.all?(&:negative?)
    _, again = encoder.ids(bytes)
    assert_equal ids, again, 'same image gives the same negative IDs'
    other_index, other_ids = encoder.ids(VisionFixture.png2(40, 40))
    refute_equal index, other_index
    refute_equal ids, other_ids
    error = assert_raises(RuntimeError) { encoder.row(ids[0]) }
    assert_match(/not encoded/, error.message)
    encoder.with({index => bytes}) do
      assert_equal 1, encoder.encode(ids)
      row = encoder.row(ids[0])
      assert_equal 2304 * 4, row.bytesize
      assert row.unpack('e*').all?(&:finite?)
      assert_equal 0, encoder.encode(ids), 'already encoded image is not encoded again'
    end
    assert_raises(RuntimeError) { encoder.row(ids[0]) }
    encoder.close
    encoder.close
  ensure
    Q::Vocab.close(vocab) if vocab
  end
end
