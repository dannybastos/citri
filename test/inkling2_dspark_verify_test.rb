require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/engine'

# US-02.3 / T-02.3.2 — verificação em lote no alvo (width 2/4/8) com aceite
# total/parcial/rejeição, confiança/p-min, limites e EOG, usando FakeGraph e
# o Target real sobre o contrato verify/commit.
class Inkling2DSparkVerifyTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  class FakeVerifierGraph
    attr_reader :processed, :verify_calls, :pending

    def initialize(transform, vocab: 64)
      @transform = transform
      @vocab = vocab
      @processed = []
      @verify_calls = []
      @pending = nil
    end

    def logits_for(id)
      values = Array.new(@vocab, -10.0)
      values[id] = 100.0
      values.pack('e*')
    end

    def taps_enabled? = false
    def state_bytes = 0
    def snapshot_state = []
    def restore_state(*) = nil
    def kv_bytes(n) = 0
    def transfer_kv(*) = nil
    def close = nil

    def decode_token(id, pos)
      raise "position mismatch #{pos} != #{@processed.size}" unless pos == @processed.size
      @processed << id
      logits_for(@transform.call(id))
    end

    def prefill(ids, pos)
      ids.each_with_index do |id, i|
        decode_token(id, pos + i)
        yield(pos + i, 1) if block_given?
      end
    end

    def verify_tokens(ids, pos)
      raise 'pending verification' if @pending
      raise 'width must be 2/4/8' unless [2, 4, 8].include?(ids.size)
      @verify_calls << [ids.dup, pos]
      rows = ids.map { |id| logits_for(@transform.call(id)) }
      @pending = {ids: ids.dup, pos: pos}
      rows
    end

    def commit_tokens(count)
      p = @pending || raise('no pending verification')
      raise 'invalid count' unless count.between?(0, p[:ids].size)
      @processed = @processed[0...p[:pos]] + p[:ids].first(count)
      @pending = nil
      count
    end
  end

  # Contrato de verificação greedy via argmax na GPU (sem ler logits ao host).
  class FakeGreedyVerifierGraph < FakeVerifierGraph
    attr_reader :argmax_calls

    def initialize(transform, vocab: 64)
      super
      @argmax_calls = []
    end

    def verify_tokens_argmax(ids, pos)
      raise 'pending verification' if @pending
      raise 'width must be 2/4/8' unless [2, 4, 8].include?(ids.size)
      @argmax_calls << [ids.dup, pos]
      ids_out = ids.map { |id| @transform.call(id) }
      @pending = {ids: ids.dup, pos: pos}
      ids_out
    end
  end

  class FakeDraft
    attr_reader :calls, :model

    def initialize(transform, fault_at: nil, confidences: nil, model: Struct.new(:has_confidence_head?).new(true))
      @transform = transform
      @fault_at = fault_at
      @confidences = confidences
      @model = model
      @calls = []
    end

    def propose(pos:, anchor:, width:, temperature:, rng:, top_k:, p_min:)
      @calls << {pos: pos, anchor: anchor, width: width, temperature: temperature, p_min: p_min}
      cur = anchor
      (width - 1).times.map do |i|
        nxt = @transform.call(cur)
        nxt = 63 if @fault_at == i
        cur = nxt
        {
          id: nxt,
          q: {nxt => 1.0},
          confidence: @confidences ? @confidences.fetch(i, 0.9) : 0.9
        }
      end
    end
  end

  def transform = ->(id) { (id % 13) + 1 }

  def normal_decode(graph, prompt, limit, eog: ->(id) { id == 15 })
    target = Q::Target.new(graph)
    target.prefill(prompt[0...-1])
    logits = target.step(prompt.last)
    sampling = Q::Sampling.new(reasoning: 'high', temperature: 0)
    rng = Random.new(11)
    out = []
    loop do
      id = sampling.sample_logits(logits, vocab: 64, rng: rng)
      break if eog.call(id)
      out << id
      break if out.size >= limit
      logits = target.step(id)
    end
    [out, graph.processed.dup, target]
  end

  def speculative(graph, draft, prompt, limit, width: 4, p_min: 0.0, eog: ->(id) { id == 15 })
    target = Q::Target.new(graph)
    target.prefill(prompt[0...-1])
    logits = target.step(prompt.last)
    decoder = Q::DSparkDecoder.new(target: target, draft: draft, vocab: 64, model_end_id: 15,
                                   width: width, p_min: p_min)
    sampling = Q::Sampling.new(reasoning: 'high', temperature: 0)
    rng = Random.new(11)
    out = []
    timings = Citri::OpenAI::Timings.new
    timings.start_prompt(0, 0)
    decoder.decode(logits, limit: limit, sampling: sampling, rng: rng, timings: timings, eog: eog) { |id| out << id }
    [out, graph.processed.dup, decoder, target, timings]
  end

  def test_full_accept_matches_non_speculative_path_for_widths_2_4_8
    [2, 4, 8].each do |width|
      normal_graph = FakeVerifierGraph.new(transform)
      expected, normal_processed, = normal_decode(normal_graph, [1, 2], 10)
      graph = FakeVerifierGraph.new(transform)
      draft = FakeDraft.new(transform)
      out, processed, decoder, target, timings = speculative(graph, draft, [1, 2], 10, width: width)
      assert_equal expected, out, "width #{width}: saída greedy idêntica ao caminho sem draft"
      assert_equal normal_processed, processed, "width #{width}: estado do alvo consistente"
      assert_equal [width], graph.verify_calls.map { |ids, _| ids.size }.uniq
      assert_operator decoder.rounds, :>, 0
      assert_operator decoder.accepted, :>, 0
      assert_operator decoder.proposed, :>, 0
      assert_equal 10, timings.predicted_n
      refute target.pending_verification?
    end
  end

  def test_greedy_verification_uses_argmax_id_contract_when_available
    normal_graph = FakeVerifierGraph.new(transform)
    expected, normal_processed, = normal_decode(normal_graph, [1, 2], 8)
    graph = FakeGreedyVerifierGraph.new(transform)
    out, processed, decoder, = speculative(graph, FakeDraft.new(transform), [1, 2], 8, width: 4)
    assert_equal expected, out
    assert_equal normal_processed, processed
    assert_empty graph.verify_calls
    assert_operator graph.argmax_calls.size, :>, 0
    assert_equal [4], graph.argmax_calls.map { |ids, _| ids.size }.uniq
    assert_operator decoder.accepted, :>, 0
  end

  def test_partial_acceptance_and_rejection_commit_prefix_and_rollback_suffix
    [1, 0].each do |fault_at|
      normal_graph = FakeVerifierGraph.new(transform)
      expected, normal_processed, = normal_decode(normal_graph, [1, 2], 8)
      graph = FakeVerifierGraph.new(transform)
      draft = FakeDraft.new(transform, fault_at: fault_at)
      out, processed, decoder, = speculative(graph, draft, [1, 2], 8, width: 4)
      assert_equal expected, out, "fault_at #{fault_at}: saída idêntica ao alvo"
      assert_equal normal_processed, processed, "fault_at #{fault_at}: prefixo commitado/rollback consistente"
      assert_equal 4, graph.verify_calls.first[0].size
      assert_operator decoder.accepted, :<, decoder.proposed
      assert_nil graph.pending
    end
  end

  def test_width_2_pads_below_confidence_and_p_min_truncates_proposals
    normal_graph = FakeVerifierGraph.new(transform)
    expected, normal_processed, = normal_decode(normal_graph, [1, 3], 6)
    graph = FakeVerifierGraph.new(transform)
    # confiança baixa no primeiro slot => nenhuma proposta; fallback não especulativo
    draft = FakeDraft.new(transform, confidences: [0.1, 0.9, 0.9])
    out, processed, decoder, = speculative(graph, draft, [1, 3], 6, width: 4, p_min: 0.5)
    assert_equal expected, out
    assert_equal normal_processed, processed
    assert_empty graph.verify_calls
    assert_equal 0, decoder.accepted
    # confiança baixa no segundo slot trunca para 1 proposta => verificação width 2
    graph2 = FakeVerifierGraph.new(transform)
    draft2 = FakeDraft.new(transform, confidences: [0.9, 0.1, 0.9])
    out2, processed2, = speculative(graph2, draft2, [1, 3], 6, width: 4, p_min: 0.5)
    assert_equal expected, out2
    assert_equal normal_processed, processed2
    assert_equal [2], graph2.verify_calls.map { |ids, _| ids.size }.uniq
  end

  def test_limit_and_eog_stop_without_extra_emission_or_processing
    # limite: saída e estado do alvo iguais ao caminho sem draft
    [1, 2, 4, 7].each do |limit|
      normal_graph = FakeVerifierGraph.new(transform)
      expected, normal_processed, = normal_decode(normal_graph, [1, 2], limit)
      graph = FakeVerifierGraph.new(transform)
      out, processed, = speculative(graph, FakeDraft.new(transform), [1, 2], limit, width: 4)
      assert_equal expected, out, "limit #{limit}"
      assert_equal normal_processed, processed, "limit #{limit}: estado alvo"
      assert_operator out.size, :<=, limit
    end
    # EOG: o token de parada não é emitido nem processado, como no loop normal
    eog_transform = ->(id) { id == 13 ? 14 : (id == 14 ? 15 : (id % 13) + 1) }
    normal_graph = FakeVerifierGraph.new(eog_transform)
    expected, normal_processed, = normal_decode(normal_graph, [10, 12], 10)
    graph = FakeVerifierGraph.new(eog_transform)
    out, processed, = speculative(graph, FakeDraft.new(eog_transform), [10, 12], 10, width: 4)
    assert_equal expected, out
    assert_equal normal_processed, processed
    refute_includes out, 15
  end

  def test_decoder_rejects_p_min_without_confidence_head_and_invalid_width
    target = Q::Target.new(FakeVerifierGraph.new(transform))
    draft = FakeDraft.new(transform, model: Struct.new(:has_confidence_head?).new(false))
    error = assert_raises(ArgumentError) do
      Q::DSparkDecoder.new(target: target, draft: draft, vocab: 64, model_end_id: 15, width: 4, p_min: 0.2)
    end
    assert_match(/confidence/, error.message)
    assert_raises(ArgumentError) do
      Q::DSparkDecoder.new(target: target, draft: draft, vocab: 64, model_end_id: 15, width: 3)
    end
    assert_raises(ArgumentError) do
      Q::DSparkDecoder.new(target: target, draft: draft, vocab: 64, model_end_id: 15, width: 4, p_min: 1.5)
    end
  end

  def test_stats_and_timings_report_drafted_and_accepted
    graph = FakeVerifierGraph.new(transform)
    draft = FakeDraft.new(transform, fault_at: 1)
    out, processed, decoder, target, timings = speculative(graph, draft, [1, 2], 8, width: 4)
    assert_equal 8, out.size
    assert_operator decoder.proposed, :>, 0
    assert_operator decoder.accepted, :>, 0
    assert_operator decoder.accepted, :<, decoder.proposed
    assert_equal out.size, timings.predicted_n
    refute target.pending_verification?
    assert_equal out.size - 1, processed.size - 2 # o último emitido não é processado
  end
end
