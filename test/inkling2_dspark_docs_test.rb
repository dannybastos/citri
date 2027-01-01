require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/engine'

# US-02.4 / T-02.4.4 — documentação baseline viva e inventário do DSpark.
class Inkling2DSparkDocsTest < Minitest::Test
  CANDIDATES = [ENV['CITRI_META_ROOT'], File.expand_path('../..', Dir.pwd), '/home/deck/workspaces/citri'].compact
  ROOT = CANDIDATES.find { |d| File.directory?(File.join(d, 'documentacao')) } || CANDIDATES.first
  DOCS = File.join(ROOT, 'documentacao')

  def doc(rel)
    path = File.join(DOCS, rel)
    assert File.file?(path), "documento ausente: #{rel}"
    File.read(path)
  end

  def test_new_feature_module_flow_and_data_docs_exist
    feat = doc('funcionalidades/FEAT-12-dspark-inkling2.md')
    assert_includes feat, 'REG-22'
    assert_includes feat, 'DSparkModel'
    assert_includes feat, 'dspark-check.rb'
    assert_includes doc('arquitetura/modulos/MOD-14-dspark-inkling2.md'), 'DSparkGraph'
    assert_includes doc('fluxos/FLW-11-rodada-especulativa-dspark.md'), 'flowchart'
    assert_includes doc('arquitetura/dados.md'), 'DATA-08'
    assert_includes doc('arquitetura/execucao.md'), '--draft-width'
    assert_includes doc('arquitetura/integracoes.md'), 'draft_n_rejected'
    assert_includes doc('referencia/testes-e-qualidade.md'), 'dspark-check'
    assert_includes doc('funcionalidades/index.md'), 'FEAT-12'
    assert_includes doc('arquitetura/index.md'), 'MOD-14'
  end

  def test_inventory_has_dspark_ids_and_revised_risk
    inv = doc('referencia/inventario.md')
    %w[FEAT-12 MOD-14 FLW-11 DATA-08 REG-22 REG-23 REG-24 REG-25 REG-26 REG-27 REG-28 RISK-12].each do |id|
      assert_match(/\|\s*#{id}\s*\|/, inv, "ID #{id} ausente no inventário")
    end
    assert_match(/\|\s*RISK-07\s*\|.*DSpark implementado/, inv)
    riscos = doc('referencia/riscos-e-debitos.md')
    assert_match(/RISK-07 — DSpark.*implementado/i, riscos)
    assert_includes riscos, 'RISK-12'
    assert_includes riscos, 'dspark-Inkling-2-Mini-Q8_0.gguf'
  end

  def test_feature_list_requirements_glossary_and_baseline_reflect_dspark
    feat4 = doc('funcionalidades/FEAT-04-motor-inkling2.md')
    assert_includes feat4, 'FEAT-12'
    assert_includes feat4, '--draft'
    feat8 = doc('funcionalidades/FEAT-08-dflash2-especulativo.md')
    assert_includes feat8, 'FEAT-12'
    mod2 = doc('arquitetura/modulos/MOD-02-engine-inkling2.md')
    assert_includes mod2, '--draft-width'
    assert_includes mod2, 'dspark_graph'
    mod7 = doc('arquitetura/modulos/MOD-07-cache-e-target-inkling2.md')
    assert_includes mod7, 'DSparkDecoder'
    assert_includes mod7, '#verify'
    [doc('arquitetura/modulos/MOD-09-draftgraph-e-dflash2.md'), doc('arquitetura/modulos/MOD-11-verifier-e-geracao-qwen4.md')].each do |text|
      assert_includes text, 'MOD-14'
    end
    gloss = doc('referencia/glossario.md')
    dspark_line = gloss.lines.find { |l| l.start_with?('| DSpark |') }
    refute_nil dspark_line
    assert_includes dspark_line, 'FEAT-12'
    refute_includes dspark_line, 'não implementado'
    req = doc('referencia/requisitos.md')
    f5 = req.lines.find { |l| l.include?('F5 DSpark') }
    refute_nil f5
    assert_includes f5, 'FEAT-12'
    assert_match(/pendente|RISK-12/i, f5)
    assert_includes doc('index.md'), 'EP-02'
  end
end
