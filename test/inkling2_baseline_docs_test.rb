require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/engine'

# US-04.2 / T-04.2.2 — documentação baseline viva coerente com EP-01..EP-04:
# funcionalidades, arquitetura, fluxos/diagramas, riscos, inventário e index.
class Inkling2BaselineDocsTest < Minitest::Test
  CANDIDATES = [ENV['CITRI_META_ROOT'], File.expand_path('../..', Dir.pwd), '/home/deck/workspaces/citri'].compact
  ROOT = CANDIDATES.find { |d| File.directory?(File.join(d, 'documentacao')) } || CANDIDATES.first
  DOCS = File.join(ROOT, 'documentacao')

  def doc(path) = File.read(File.join(DOCS, path))

  def test_feature_and_api_documents_describe_multislot_and_current_state
    feat04 = doc('funcionalidades/FEAT-04-motor-inkling2.md')
    assert_match(/multi-slot/i, feat04)
    assert_match(/--parallel/, feat04)
    assert_match(/slot:/, feat04)
    feat02 = doc('funcionalidades/FEAT-02-servidor-e-api-openai.md')
    assert_match(/slot/, feat02)
    assert_match(%r{/slots/:id}, feat02)
    assert_match(/busy|ocupado/i, feat02)
    assert_match(/total_slots/, feat02)
    feat03 = doc('funcionalidades/FEAT-03-prompt-cache-e-sessoes.md')
    assert_match(/resident_sessions/, feat03)
    assert_match(/multi-slot|slots residentes/i, feat03)
    feat09 = doc('funcionalidades/FEAT-09-visao-qwen4.md')
    assert_match(/Inkling2|por thread|concorrent/i, feat09)
    feat10 = doc('funcionalidades/FEAT-10-modelos-e-hf-cache.md')
    assert_match(/dspark|mmproj/i, feat10)
    feat08 = doc('funcionalidades/FEAT-08-dflash2-especulativo.md')
    assert_match(/DSpark|Inkling2/, feat08)
  end

  def test_architecture_modules_flows_and_diagrams_are_updated
    mod02 = doc('arquitetura/modulos/MOD-02-engine-inkling2.md')
    assert_match(/--parallel/, mod02)
    assert_match(/slot/, mod02)
    mod04 = doc('arquitetura/modulos/MOD-04-servidor-e-api.md')
    assert_match(/slot/, mod04)
    mod05 = doc('arquitetura/modulos/MOD-05-prompt-cache-e-locks.md')
    assert_match(/slot/, mod05)
    mod07 = doc('arquitetura/modulos/MOD-07-cache-e-target-inkling2.md')
    assert_match(/slot/i, mod07)
    execucao = doc('arquitetura/execucao.md')
    assert_match(/--parallel/, execucao)
    assert_match(/CITRI_SUBTYPES|256/, execucao)
    dados = doc('arquitetura/dados.md')
    assert_match(/slot/i, dados)
    integ = doc('arquitetura/integracoes.md')
    assert_match(%r{/slots/:id}, integ)
    assert_match(/slot/, integ)
    flw03 = doc('fluxos/FLW-03-prompt-cache-e-sessoes.md')
    assert_match(/slot/, flw03)
    flw02 = doc('fluxos/FLW-02-requisicao-de-completion.md')
    assert_match(/slot/, flw02)
    er = doc('diagramas/ER-01-dados-sessao-e-cache.md')
    assert_match(/slot/i, er)
  end

  def test_risks_inventory_and_index_record_the_resolution
    risks = doc('referencia/riscos-e-debitos.md')
    assert_match(/RISK-01.*(resolvido|revisado)/i, risks)
    assert_match(/RISK-02.*(resolvido|revisado)/i, risks)
    assert_match(/RISK-08.*(resolvido|revisado|multi-slot)/i, risks)
    inv = doc('referencia/inventario.md')
    assert_match(/REG-33/, inv)
    assert_match(/REG-34/, inv)
    assert_match(/slot/i, inv)
    index = doc('index.md')
    assert_match(/EP-04/, index)
    assert_match(/22d3e6f/, index)
  end

  def test_documentation_verifier_is_green
    out = IO.popen(['bash', File.join(ROOT, 'workflow', 'verificar-documentacao.sh')], chdir: ROOT,
                   err: %i[child out], &:read)
    assert_match(/Resultado: 0 erro\(s\), 0 aviso\(s\)/, out, out[-2000..] || out)
  end
end
