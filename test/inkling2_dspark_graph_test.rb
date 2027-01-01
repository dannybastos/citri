require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/engine'
require_relative 'inkling2_dspark_fixture'

# US-02.2 / T-02.2.2 — shaders e Graph/grupos do draft (anchor-first, Markov
# head, confiança) com profiling por kernel; sanidade em GPU com GGUF
# sintético (modelo real opcional fora do teste).
class Inkling2DSparkGraphTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX
  F = DSparkFixture

  def graph_class
    assert Q.const_defined?(:DSparkGraph), 'DSparkGraph ausente'
    Q::DSparkGraph
  end

  def test_dspark_shaders_and_binaries_are_present
    g = graph_class
    %w[dspark_copy dspark_add dspark_ctx_mix dspark_rope dspark_swiglu
       dspark_store_kv dspark_store_ring dspark_attn dspark_argmax].each do |name|
      assert_includes g::SHADERS, name
      comp = File.join(Q::ROOT, 'shaders/inkling2', "#{name}.comp")
      spv = File.join(Q::ROOT, 'build/inkling2', "#{name}.spv")
      assert File.file?(comp), "shader fonte ausente: #{comp}"
      assert File.file?(spv), "shader não compilado: #{spv}"
      assert_equal 0x07230203, File.binread(spv, 4).unpack1('L<'), "#{name}.spv não é SPIR-V"
    end
    # Argmax greedy das linhas de logits do alvo (verify sem leitura de logits).
    assert_includes Q::Graph::SHADERS, 'argmax_rows'
    %w[shaders/inkling2/argmax_rows.comp build/inkling2/argmax_rows.spv].each do |rel|
      assert File.file?(File.join(Q::ROOT, rel)), "artefato ausente: #{rel}"
    end
    assert_equal 0x07230203,
                 File.binread(File.join(Q::ROOT, 'build/inkling2/argmax_rows.spv'), 4).unpack1('L<')
    assert_equal Q::Compute::Mode.of(Q::Compute::Kind::VERIFY, 4), g.mode_forecast(4)
    assert_equal Q::Compute::Mode.of(Q::Compute::Kind::INJECT, 3), g.mode_inject(3)
  end

  def test_synthetic_gpu_inject_and_greedy_propose_sanity
    F.with_gpu_model do |model, _path|
      g = graph_class.new(model, max_width: 4)
      begin
        assert_equal [2, 4], g.widths
        assert_operator g.state_bytes, :>, 0
        rng = Random.new(7)
        rows = 3
        features = Array.new(rows * model.target_layers.size * model.embedding_length) { rng.rand(-0.2..0.2) }.pack('e*')
        assert_equal rows, g.inject(features, 0)
        state = g.f_rnn(2)
        assert state
        assert_equal model.embedding_length, state.size
        assert state.all?(&:finite?)
        # duas execuções greedy determinísticas produzem as mesmas propostas
        p1 = g.propose(pos: 3, anchor: 5, width: 4, temperature: 0.0)
        p2 = g.propose(pos: 3, anchor: 5, width: 4, temperature: 0.0)
        assert_equal 3, p1.size, 'sample_from_anchor=false: slots 1..3'
        assert_equal p1.map { |h| h[:id] }, p2.map { |h| h[:id] }
        p1.each do |h|
          assert_kind_of Integer, h[:id]
          assert_operator h[:id], :>=, 0
          assert_operator h[:id], :<, model.vocab_size
          assert h[:q].is_a?(Hash)
          assert_in_delta 1.0, h[:q].values.sum, 1e-6
          assert_nil h[:confidence] unless model.has_confidence_head?
        end
        p2w = g.propose(pos: 3, anchor: 5, width: 2, temperature: 0.0)
        assert_equal 1, p2w.size
        # amostragem determinística por seed e distribuição válida
        s1 = g.propose(pos: 3, anchor: 5, width: 4, temperature: 0.8, rng: Random.new(99))
        s2 = g.propose(pos: 3, anchor: 5, width: 4, temperature: 0.8, rng: Random.new(99))
        assert_equal s1.map { |h| h[:id] }, s2.map { |h| h[:id] }
        # sem contexto injetado para pos-1 não há draft (estado do markov ausente)
        g2 = graph_class.new(model, max_width: 4)
        begin
          assert_empty g2.propose(pos: 3, anchor: 5, width: 4, temperature: 0.0)
          assert_nil g2.f_rnn(2)
        ensure
          g2.close
        end
        # reset zera estado e invalida o contexto
        g.reset_state!
        assert_empty g.propose(pos: 3, anchor: 5, width: 4, temperature: 0.0)
      ensure
        g.close
      end
    end
  end

  def test_confidence_head_metadata_and_schedule_when_present
    over = {
      'conf_proj.weight' => [[F::DIMS[:emb] + F::DIMS[:rank], 1], 0],
      'conf_proj.bias' => [[1], 0]
    }
    F.with_gpu_model(metadata_over: { 'dflash.has_confidence_head' => [7, true] },
                     tensor_over: over) do |model, _path|
      assert model.has_confidence_head?
      g = graph_class.new(model, max_width: 2)
      begin
        rng = Random.new(3)
        rows = 2
        features = Array.new(rows * model.target_layers.size * model.embedding_length) { rng.rand(-0.2..0.2) }.pack('e*')
        g.inject(features, 0)
        props = g.propose(pos: 2, anchor: 7, width: 2, temperature: 0.0)
        assert_equal 1, props.size
        assert_kind_of Float, props[0][:confidence]
        assert props[0][:confidence].between?(0.0, 1.0)
        # p_min acima da confiança trunca as propostas
        assert_empty g.propose(pos: 2, anchor: 7, width: 2, temperature: 0.0, p_min: 1.01)
      ensure
        g.close
      end
    end
  end

  def test_profiling_ops_are_exposed_for_forecast_and_inject
    F.with_gpu_model do |model, _path|
      g = graph_class.new(model, max_width: 4)
      begin
        group = g.instance_variable_get(:@head)
        inject_ops = group.op_names(Q::DSparkGraph.mode_inject(2))
        assert_includes inject_ops, 'dspark_ctx_mix'
        assert_includes inject_ops, 'dspark_store_ring'
        forecast_ops = group.op_names(Q::DSparkGraph.mode_forecast(4))
        assert_includes forecast_ops, 'rmsnorm'
        assert_includes forecast_ops, 'f32matvec_tiled'
      ensure
        g.close
      end
    end
  end
end
