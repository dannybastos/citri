require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citri/engine/inkling2/engine'
require_relative '../lib/citri/engine/inkling2/rx7900xtx/prompt_cache'
require_relative '../lib/citri/launcher'

# US-01.3/CA-2/CA-4 — opção --kv-type (CLI/engine), propagação ao Graph e
# fingerprint do prompt_cache.
class Inkling2EngineKvTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  class FakeGraph
    def state_bytes = 0
    def kv_bytes(n) = 0
    def transfer_kv(*) = nil
    def close = nil
  end

  def test_engine_valid_options_and_help_document_kv_type
    options = Citri::Engine::Inkling2.valid_options
    key = options.keys.find { |k| k.include?('--kv-type') }
    refute_nil key, 'opção --kv-type ausente em valid_options'
    assert_match(/f16/, options[key])
    assert_match(/q8_0/, options[key])
    help = Citri::Launcher.help(Citri::Engine::Inkling2)
    assert_includes help, '--kv-type'
    launcher, parsed = Citri::Launcher.parse(['-e', 'Inkling2', '--kv-type', 'q8_0'])
    assert_equal 'Inkling2', launcher[:engine]
    assert_equal 'q8_0', parsed[:kv_type]
  end

  def test_engine_rejects_invalid_kv_type_without_touching_model
    error = assert_raises(ArgumentError) { Q.new(model: '/nonexistent/model.gguf', kv_type: 'q4_0') }
    assert_match(/kv-type/i, error.message)
    assert_match(/f16/, error.message)
    assert_match(/q8_0/, error.message)
  end

  def test_prompt_cache_propagates_kv_type_to_graph_and_fingerprint
    Tempfile.create('inkling2-model') do |model_file|
      model_file.write('weights')
      model_file.flush
      model = Struct.new(:path, :vocab_size_unpadded).new(model_file.path, 64)
      c16 = Q::PromptCache.new(model, Object.new, 1024, graph: FakeGraph.new, kv_type: 'f16')
      c8 = Q::PromptCache.new(model, Object.new, 1024, graph: FakeGraph.new, kv_type: 'q8_0')
      assert_equal 'f16', c16.instance_variable_get(:@graph_options)[:kv_type]
      assert_equal 'q8_0', c8.instance_variable_get(:@graph_options)[:kv_type]
      assert_includes c16.fingerprint, 'kv f16'
      assert_includes c8.fingerprint, 'kv q8_0'
      refute_equal c16.fingerprint, c8.fingerprint
      assert_raises(ArgumentError) do
        Q::PromptCache.new(model, Object.new, 1024, graph: FakeGraph.new, kv_type: 'bogus')
      end
    end
  end
end

# US-01.4/CA-1 — os diagnósticos de logits aceitam o tipo de KV para a
# validação com cp.type_k/v=Q8_0.
class Inkling2F4ValidationToolTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  def test_inkling2_logits_diagnostic_accepts_kv_type
    path = File.join(Q::ROOT, 'diagnostics/inkling2-logits')
    assert File.file?(path), "diagnostics/inkling2-logits ausente em #{path}"
    content = File.read(path)
    assert_includes content, 'KV_TYPE'
    assert_includes content, 'kv_type:'
  end
end
