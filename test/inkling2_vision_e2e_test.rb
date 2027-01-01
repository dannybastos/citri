require 'minitest/autorun'
require 'open3'
require 'rbconfig'
require_relative '../lib/citri/engine/inkling2/engine'
require_relative 'inkling2_vision_fixture'

# US-03.4 / T-03.4.3 — validação ponta a ponta pela API OpenAI com modelo e
# mmproj reais: chat com imagem (200) e rejeição sem --mmproj (400).
class Inkling2VisionE2ETest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX
  SCRIPT = File.join(Q::ROOT, 'diagnostics/vision-check.rb')

  def run_script(*args, env: {})
    cmd = [RbConfig.ruby, SCRIPT, *args]
    Open3.capture3(env, *cmd, chdir: Q::ROOT)
  end

  def test_api_mode_reports_pending_without_real_models
    env = {'CITRI_INKLING2_MODEL' => nil, 'CITRI_INKLING2_MMPROJ' => nil}
    out, err, status = run_script('--api', env: env)
    assert_equal 2, status.exitstatus
    text = out + err
    assert_match(/pending/i, text)
    assert_match(/CITRI_INKLING2_MODEL/, text)
    assert_match(/CITRI_INKLING2_MMPROJ/, text)
  end

  def test_api_validation_accepts_image_and_rejects_without_mmproj
    skip 'modelo/mmproj locais ausentes (CITRI_INKLING2_MMPROJ/CITRI_INKLING2_MODEL)' \
      unless File.file?(VisionFixture::MMPROJ) && File.file?(VisionFixture::MODEL)
    env = {'CITRI_INKLING2_MODEL' => VisionFixture::MODEL, 'CITRI_INKLING2_MMPROJ' => VisionFixture::MMPROJ}
    out, err, status = run_script('--api', '--context', '4096', '--limit', '1', env: env)
    assert status.success?, "vision-check --api falhou:\n#{out}\n#{err}"
    assert_includes out, 'api image: ok'
    assert_includes out, 'api rejection: ok'
  end
end
