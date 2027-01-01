require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citri/engine/inkling2/engine'
require_relative '../lib/citri/launcher'

# US-02.4 / T-02.4.2 — testes de CLI/launcher/engine e de timings com draft
# ativo; textos de --help.
class Inkling2DSparkCliTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  def test_help_documents_draft_default_and_parameters
    help = Citri::Launcher.help(Citri::Engine::Inkling2)
    assert_match(/--draft FILE\s+Use this DSpark draft GGUF/, help)
    assert_match(/--disable-draft\s+Decode without a DSpark drafter \(default\)/, help)
    assert_match(/--draft-width N\s+Speculative verification width: 2, 4 or 8 \(default 4\)/, help)
    assert_match(/--draft-p-min P\s+Minimum DSpark confidence/, help)
    assert_match(/requires a confidence head/, help)
  end

  def test_launcher_passes_draft_options_to_the_engine_constructor
    _l, options = Citri::Launcher.parse(['-e', 'Inkling2', '--draft', 'ista:dspark',
                                         '--draft-width=8', '--draft-p-min=0.35'])
    assert_equal 'ista:dspark', options[:draft]
    assert_equal '8', options[:draft_width]
    assert_equal '0.35', options[:draft_p_min]
    # a opção générica --enable-draft/--disable-draft vira draft: true/false
    _l, enabled = Citri::Launcher.parse(['-e', 'Inkling2', '--enable-draft'])
    assert_equal true, enabled[:draft]
    _l, disabled = Citri::Launcher.parse(['-e', 'Inkling2', '--disable-draft'])
    assert_equal false, disabled[:draft]
  end

  def test_engine_draft_option_validation_precedes_model_loading
    error = assert_raises(ArgumentError) { Q.new(model: '/nonexistent/model.gguf', draft: '/nonexistent/dspark.gguf') }
    assert_match(/draft file not found/, error.message)
    error = assert_raises(ArgumentError) { Q.new(model: '/nonexistent/model.gguf', draft: false, draft_width: 8) }
    assert_match(/model not found/, error.message)
    error = assert_raises(ArgumentError) { Q.new(model: '/nonexistent/model.gguf', draft: 'ista:dspark', draft_width: 8, draft_p_min: 0) }
    # ista:dspark é aceito como preset (a falha aqui é do modelo alvo ausente)
    assert_match(/model not found|Hugging Face|offline/, error.message)
  end

  # Fake alvo/drafter mínimos para provar que o PromptCache regista os
  # contadores de draft no Timings.
  class FakeGraph
    def initialize(transform, vocab: 64)
      @transform = transform
      @vocab = vocab
      @processed = []
      @capture = []
      @pending = nil
    end

    attr_reader :processed

    def taps_enabled? = true
    def state_bytes = 64
    def snapshot_state = ["\0" * 64]
    def restore_state(*) = nil
    def kv_bytes(n) = 0
    def transfer_kv(*) = nil
    def close = nil

    def read_taps(rows = 1)
      ids = @capture.last(rows)
      { 0 => ids.map(&:to_f).pack('e*'), 48 => ids.map(&:to_f).pack('e*') }
    end

    def logits_for(id)
      values = Array.new(@vocab, -10.0)
      values[id] = 100.0
      values.pack('e*')
    end

    def decode_token(id, pos)
      raise "position mismatch" unless pos == @processed.size
      @processed << id
      @capture = [id]
      logits_for(@transform.call(id))
    end

    def prefill(ids, pos)
      ids.each_with_index do |id, i|
        decode_token(id, pos + i)
        yield(pos + i, 1) if block_given?
      end
    end

    def verify_tokens(ids, pos)
      raise 'pending' if @pending
      raise 'width' unless [2, 4, 8].include?(ids.size)
      @pending = {ids: ids.dup, pos: pos}
      @capture = ids.dup
      ids.map { |id| logits_for(@transform.call(id)) }
    end

    def commit_tokens(count)
      p = @pending
      @processed = @processed[0...p[:pos]] + p[:ids].first(count)
      @pending = nil
      count
    end
  end

  class FakeDrafter
    def initialize(transform)
      @transform = transform
    end

    def reset_state!; end
    def inject(*) = 1
    def state_bytes = 64
    def snapshot = [["\0" * 64], nil]
    def rewind(*); end
    def close = nil

    def propose(pos:, anchor:, width:, temperature:, rng:, top_k:, p_min:)
      cur = anchor
      (width - 1).times.map do
        nxt = @transform.call(cur)
        cur = nxt
        {id: nxt, q: {nxt => 1.0}, confidence: 0.9}
      end
    end
  end

  def test_timings_reports_draft_rejected_and_acceptance_rate
    timings = Citri::OpenAI::Timings.new
    timings.start_prompt(4, 0)
    timings.record_token
    timings.finish_prompt
    timings.record_drafts(7, 4)
    timings.record_drafts(7, 3)
    h = timings.to_h
    assert_equal 14, h[:draft_n]
    assert_equal 7, h[:draft_n_accepted]
    assert_equal 7, h[:draft_n_rejected]
    assert_in_delta 0.5, h[:draft_acceptance_rate], 1e-9
  end

  def test_prompt_cache_reports_draft_counts_in_timings
    Tempfile.create(['inkling2-model', '.gguf']) do |mf|
      mf.write('weights'); mf.flush
      transform = ->(id) { (id % 13) + 1 }
      model = Struct.new(:path, :vocab_size_unpadded).new(mf.path, 64)
      graph = FakeGraph.new(transform)
      drafter = FakeDrafter.new(transform)
      c = Q::PromptCache.new(model, Object.new, 1024, graph: graph, taps: [0, 48],
                             dspark: drafter, draft_width: 4, draft_p_min: 0.0)
      timings = Citri::OpenAI::Timings.new
      out = []
      Q::Vocab.stub(:eog?, ->(_, id) { id == 15 }) do
        c.generate([1, 2, 3], 5, sampling: Q::Sampling.new(reasoning: 'high', temperature: 0),
                   seed: 1, reuse: true, timings: timings) { |id| out << id }
      end
      assert_equal [4, 5, 6, 7, 8], out
      h = timings.to_h
      assert_equal 5, timings.predicted_n
      assert_operator h[:draft_n].to_i, :>, 0
      assert_operator h[:draft_n_accepted].to_i, :>, 0
      assert_operator h[:draft_n_accepted], :<=, h[:draft_n]
      assert_equal h[:draft_n] - h[:draft_n_accepted], h[:draft_n_rejected]
      assert_in_delta h[:draft_n_accepted].to_f / h[:draft_n], h[:draft_acceptance_rate], 1e-9
      c.close
    end
  end
end
