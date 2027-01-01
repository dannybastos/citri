require 'minitest/autorun'
require 'rubygems/package'
require_relative '../lib/citri/engine/inkling2/engine'

# US-04.4 / T-04.4.3 — publicação em rubygems (somente com autorização)
# comprovada pela evidência real do `gem push`. Fica fora de `test/*_test.rb`
# enquanto a publicação está bloqueada (sem credenciais RubyGems) para não
# interromper a suíte dos demais itens; rode manualmente:
#   RUBYLIB=lib ruby test/inkling2_gem_publish_check.rb
class Inkling2GemPublishCheckTest < Minitest::Test
  CANDIDATES = [ENV['CITRI_META_ROOT'], File.expand_path('../..', Dir.pwd), '/home/deck/workspaces/citri'].compact
  ROOT = CANDIDATES.find { |d| File.directory?(File.join(d, 'documentacao')) } || CANDIDATES.first

  def test_gem_publication_evidence
    log = File.join(ROOT, 'evidencias/EP-04/T-04.4.3-green.log')
    assert File.file?(log), 'T-04.4.3 pendente: falta evidencias/EP-04/T-04.4.3-green.log (gem publicada)'
    text = File.read(log)
    assert_match(/Successfully registered gem:\s*citri-inkling2-0\.1\.0/m, text)
    assert_match(%r{https://rubygems\.org/gems/citri-inkling2}, text)
  end
end
