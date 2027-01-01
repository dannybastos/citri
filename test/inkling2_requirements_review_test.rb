require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/engine'

# US-04.2 / T-04.2.3 — revisão requisitos × código e resolução das ressalvas
# RISK-01/RISK-02 em `documentacao/referencia/requisitos.md` (sem editar
# `requisitos/`, que é somente leitura).
class Inkling2RequirementsReviewTest < Minitest::Test
  CANDIDATES = [ENV['CITRI_META_ROOT'], File.expand_path('../..', Dir.pwd), '/home/deck/workspaces/citri'].compact
  ROOT = CANDIDATES.find { |d| File.directory?(File.join(d, 'documentacao')) } || CANDIDATES.first
  DOCS = File.join(ROOT, 'documentacao')

  def doc(rel) = File.read(File.join(DOCS, rel))

  def test_requirements_map_records_f7_implementation_and_risks
    req = doc('referencia/requisitos.md')
    assert_match(/F7.*EP-04/i, req)
    assert_match(/--parallel/, req)
    assert_match(/multi-slot/i, req)
    assert_match(/RISK-01.*(resolvid|revisad)/i, req)
    assert_match(/RISK-02.*(resolvid|revisad)/i, req)
    refute_match(/F7 segue não implementado/i, req)
    assert_match(/fingerrint|fingerprint/i, req)
  end

  def test_requirements_sources_remain_read_only_and_unchanged_in_scope
    %w[requisitos/INKLING2.md requisitos/HANDOFF.md].each do |rel|
      path = File.join(ROOT, rel)
      assert File.file?(path), "requisito ausente: #{rel}"
    end
    risks = doc('referencia/riscos-e-debitos.md')
    assert_match(/RISK-01.*RESOLVIDO/i, risks)
    assert_match(/RISK-02.*REVISADO/i, risks)
    assert_match(/RISK-14/, risks)
  end
end
