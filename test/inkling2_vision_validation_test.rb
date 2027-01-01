require 'minitest/autorun'
require 'open3'
require 'rbconfig'
require_relative '../lib/citri/engine/inkling2/engine'
require_relative 'inkling2_vision_fixture'

# US-03.3 / T-03.3.3 — validação ponta a ponta: diagnóstico de encoding e
# geração com imagem real (env) e recusa explícita (`pending`, exit 2) sem os
# artefatos, sem inventar resultados.
class Inkling2VisionValidationTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX
  SCRIPT = File.join(Q::ROOT, 'diagnostics/vision-check.rb')

  def run_script(*args, env: {})
    cmd = [RbConfig.ruby, SCRIPT, *args]
    Open3.capture3(env, *cmd, chdir: Q::ROOT)
  end

  def test_vision_check_script_exists_and_reports_pending_without_models
    assert File.file?(SCRIPT), "diagnóstico ausente: #{SCRIPT}"
    env = {'CITRI_INKLING2_MODEL' => nil, 'CITRI_INKLING2_MMPROJ' => nil}
    out, err, status = run_script('--encode', env: env)
    assert_equal 2, status.exitstatus, "sem modelos deve sair 2:\n#{out}\n#{err}"
    text = out + err
    assert_match(/pending/i, text)
    assert_match(/CITRI_INKLING2_MODEL/, text)
    assert_match(/CITRI_INKLING2_MMPROJ/, text)
    out, err, status = run_script('--generate', env: env)
    assert_equal 2, status.exitstatus
    assert_match(/pending/i, out + err)
  end

  def test_encode_check_runs_with_the_real_mmproj
    skip 'mmproj/modelo locais ausentes (CITRI_INKLING2_MMPROJ/CITRI_INKLING2_MODEL)' \
      unless File.file?(VisionFixture::MMPROJ) && File.file?(VisionFixture::MODEL)
    env = {'CITRI_INKLING2_MODEL' => VisionFixture::MODEL, 'CITRI_INKLING2_MMPROJ' => VisionFixture::MMPROJ}
    out, err, status = run_script('--encode', env: env)
    assert status.success?, "vision-check --encode falhou:\n#{out}\n#{err}"
    assert_includes out, 'vision encode: ok'
    assert_match(/tokens=\d+/, out)
    assert_match(/width=2304/, out)
    assert_includes out, 'finite=true'
  end
end
