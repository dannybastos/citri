require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/engine'

# US-03.4 / T-03.4.4 — documentação baseline viva e inventário da visão
# Inkling2 (--mmproj, mtmd/inkling2v) e revisão do RISK-06.
class Inkling2VisionDocsTest < Minitest::Test
  CANDIDATES = [ENV['CITRI_META_ROOT'], File.expand_path('../..', Dir.pwd), '/home/deck/workspaces/citri'].compact
  ROOT = CANDIDATES.find { |d| File.directory?(File.join(d, 'documentacao')) } || CANDIDATES.first
  DOCS = File.join(ROOT, 'documentacao')

  def doc(rel)
    path = File.join(DOCS, rel)
    assert File.file?(path), "documento ausente: #{rel}"
    File.read(path)
  end

  def test_new_feature_module_flow_and_data_docs_exist
    feat = doc('funcionalidades/FEAT-13-visao-inkling2.md')
    assert_includes feat, 'REG-29'
    assert_includes feat, 'Images'
    assert_includes feat, 'vision-check.rb'
    assert_includes doc('arquitetura/modulos/MOD-15-vision-inkling2.md'), 'input_hidden_rows'
    assert_includes doc('fluxos/FLW-12-encoding-de-imagem-inkling2.md'), 'flowchart'
    assert_includes doc('arquitetura/dados.md'), 'DATA-09'
    assert_includes doc('arquitetura/execucao.md'), '--mmproj'
    assert_includes doc('arquitetura/integracoes.md'), 'ista:mmproj'
    assert_includes doc('referencia/testes-e-qualidade.md'), 'vision-check'
    assert_includes doc('funcionalidades/index.md'), 'FEAT-13'
    assert_includes doc('arquitetura/index.md'), 'MOD-15'
  end

  def test_inventory_has_vision_ids_and_revised_risk
    inv = doc('referencia/inventario.md')
    %w[FEAT-13 MOD-15 FLW-12 DATA-09 REG-29 REG-30 REG-31 REG-32 RISK-13].each do |id|
      assert_match(/\|\s*#{id}\s*\|/, inv, "ID #{id} ausente no inventário")
    end
    assert_match(/\|\s*RISK-06\s*\|.*implementad/i, inv)
    riscos = doc('referencia/riscos-e-debitos.md')
    assert_match(/RISK-06 — Visão no Inkling2.*implementad/i, riscos)
    assert_includes riscos, 'mmproj-Inkling-2-Mini-BF16.gguf'
    assert_includes riscos, 'RISK-13'
  end

  def test_feature_list_requirements_glossary_and_baseline_reflect_vision
    feat4 = doc('funcionalidades/FEAT-04-motor-inkling2.md')
    assert_includes feat4, 'FEAT-13'
    assert_includes feat4, '--mmproj'
    feat6 = doc('funcionalidades/FEAT-06-chat-template-inkling2.md')
    assert_includes feat6, 'FEAT-13'
    assert_includes feat6, 'image_bytes'
    feat9 = doc('funcionalidades/FEAT-09-visao-qwen4.md')
    assert_includes feat9, 'FEAT-13'
    mod2 = doc('arquitetura/modulos/MOD-02-engine-inkling2.md')
    assert_includes mod2, '--mmproj'
    assert_includes mod2, 'images.rb'
    assert_includes doc('arquitetura/modulos/MOD-06-nucleo-nativo-e-bindings.md'), 'Inkling2'
    mod7 = doc('arquitetura/modulos/MOD-07-cache-e-target-inkling2.md')
    assert_includes mod7, 'mmproj'
    assert_includes mod7, 'begin_prompt'
    gloss = doc('referencia/glossario.md')
    assert_includes gloss, 'inkling2v'
    req = doc('referencia/requisitos.md')
    f6 = req.lines.find { |line| line.start_with?('| F6') }
    refute_nil f6
    assert_includes f6, 'FEAT-13'
    assert_includes doc('index.md'), 'EP-03'
  end
end
