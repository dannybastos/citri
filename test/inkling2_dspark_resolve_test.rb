require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citri/engine/inkling2/engine'

# US-02.1 / T-02.1.3 — resolução do preset DSpark no cache HF e arquivo local,
# sem shard, coerente com o padrão de Models.resolve do alvo.
class Inkling2DSparkResolveTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX
  M = Q::Models

  def resolve_draft(*args, **kwargs)
    assert M.respond_to?(:resolve_draft), 'Models.resolve_draft ausente'
    M.resolve_draft(*args, **kwargs)
  end

  def test_draft_filename_has_no_shard
    refute_match(/-\d{5}-of-\d{5}/, M::DRAFT)
    assert_equal 'dspark-Inkling-2-Mini-Q8_0.gguf', M::DRAFT
  end

  def test_disabled_draft_resolves_to_nil
    assert_nil resolve_draft(nil)
    assert_nil resolve_draft(false)
    assert_nil resolve_draft('')
  end

  def test_hf_preset_resolves_the_draft_file_from_the_model_repo
    calls = []
    fetched = '/tmp/hf/dspark-Inkling-2-Mini-Q8_0.gguf'
    Citri::HFCache.stub(:fetch, ->(repo, path) { calls << [repo, path]; fetched }) do
      assert_equal fetched, resolve_draft(true)
      assert_equal fetched, resolve_draft('ista:dspark')
      assert_equal [[M::REPO, M::DRAFT], [M::REPO, M::DRAFT]], calls
    end
  end

  def test_local_draft_path_is_used_without_shard
    Tempfile.create(['dspark-local', '.gguf']) do |file|
      file.write('GGUF')
      file.flush
      assert_equal file.path, resolve_draft(file.path)
    end
  end

  def test_missing_local_draft_raises_clear_error
    error = assert_raises(ArgumentError) { resolve_draft('/nonexistent/dspark-missing.gguf') }
    assert_match(/draft/, error.message)
    assert_match(/not found|missing|ausente/i, error.message)
  end

  def test_target_preset_resolution_is_unchanged
    Tempfile.create(['inkling-local', '.gguf']) do |file|
      file.write('GGUF')
      file.flush
      assert_equal file.path, M.resolve(file.path)
    end
    assert_equal M::DEFAULT, 'ista:iq3s'
  end
end
