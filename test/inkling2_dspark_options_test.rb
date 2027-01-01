require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/engine'
require_relative '../lib/citri/launcher'

# US-02.4 / T-02.4.1 — opções --draft/--disable-draft e parâmetros de largura/
# confiança, propagação ao PromptCache e Timings#record_drafts.
class Inkling2DSparkOptionsTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  class FakeGraph
    def state_bytes = 0
    def kv_bytes(n) = 0
    def transfer_kv(*) = nil
    def close = nil
  end

  def test_engine_valid_options_and_launcher_document_draft_options
    options = Citri::Engine::Inkling2.valid_options
    %w[--draft --disable-draft --draft-width --draft-p-min].each do |flag|
      key = options.keys.find { |k| k.start_with?(flag) }
      refute_nil key, "opção #{flag} ausente em valid_options"
    end
    assert_match(/DSpark/, options.keys.find { |k| k.start_with?('--draft ') } && options[options.keys.find { |k| k.start_with?('--draft ') }])
    help = Citri::Launcher.help(Citri::Engine::Inkling2)
    %w[--draft --disable-draft --draft-width --draft-p-min].each { |flag| assert_includes help, flag }
    _launcher, parsed = Citri::Launcher.parse(['-e', 'Inkling2', '--draft', '/tmp/d.gguf', '--draft-width', '8', '--draft-p-min', '0.2'])
    assert_equal '/tmp/d.gguf', parsed[:draft]
    assert_equal '8', parsed[:draft_width]
    assert_equal '0.2', parsed[:draft_p_min]
    _launcher, nop = Citri::Launcher.parse(['-e', 'Inkling2', '--disable-draft'])
    assert_equal false, nop[:draft]
    _launcher, preset = Citri::Launcher.parse(['-e', 'Inkling2', '--enable-draft'])
    assert_equal true, preset[:draft]
  end

  def test_engine_rejects_invalid_draft_options_before_touching_the_model
    error = assert_raises(ArgumentError) { Q.new(model: '/nonexistent/model.gguf', draft_width: 3) }
    assert_match(/draft-width/i, error.message)
    assert_match(/2, 4 or 8/, error.message)
    error = assert_raises(ArgumentError) { Q.new(model: '/nonexistent/model.gguf', draft_p_min: 1.5) }
    assert_match(/draft-p-min/i, error.message)
    error = assert_raises(ArgumentError) { Q.new(model: '/nonexistent/model.gguf', draft: 42) }
    assert_match(/draft/i, error.message)
    error = assert_raises(ArgumentError) { Q.new(model: '/nonexistent/model.gguf', draft_p_min: 'abc') }
    assert_match(/draft-p-min/i, error.message)
  end

  def test_prompt_cache_propagates_draft_width_confidence_and_taps
    model = Struct.new(:path, :vocab_size_unpadded).new(nil, 64)
    draft = Struct.new(:path, :target_layers, :has_confidence_head?) do
      def has_confidence_head? = true
    end.new(nil, [0, 48], true)
    c = Q::PromptCache.new(model, Object.new, 1024, graph: FakeGraph.new,
                           draft: draft, draft_width: 8, draft_p_min: 0.25)
    assert_equal 8, c.instance_variable_get(:@draft_width)
    assert_in_delta 0.25, c.instance_variable_get(:@draft_p_min), 1e-9
    assert_equal [0, 48], c.instance_variable_get(:@graph_options)[:taps]
    assert_includes c.fingerprint, 'draft 8 0.25'
    assert_includes c.fingerprint, 'taps 0,48'
    c.close

    no_conf = Struct.new(:path, :target_layers, :has_confidence_head?) do
      def has_confidence_head? = false
    end.new(nil, [0, 48], false)
    error = assert_raises(ArgumentError) do
      Q::PromptCache.new(model, Object.new, 1024, graph: FakeGraph.new,
                         draft: no_conf, draft_width: 4, draft_p_min: 0.1)
    end
    assert_match(/confidence head/, error.message)
  end

  def test_timings_exposes_draft_counters_and_rates
    timings = Citri::OpenAI::Timings.new
    timings.start_prompt(4, 0)
    timings.record_token
    timings.finish_prompt
    timings.record_drafts(5, 3)
    h = timings.to_h
    assert_equal 5, h[:draft_n]
    assert_equal 3, h[:draft_n_accepted]
    assert_in_delta 0.6, h[:draft_n_accepted].to_f / h[:draft_n], 1e-9
    # sem draft, os campos não aparecem
    plain = Citri::OpenAI::Timings.new
    plain.start_prompt(1, 0)
    plain.record_token
    plain.finish_prompt
    refute plain.to_h.key?(:draft_n)
  end
end
