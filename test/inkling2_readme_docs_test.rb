require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/engine'

# US-04.2 / T-04.2.1 — README principal do Citri inclui o Inkling2 (F3/WMMA,
# KV Q8_0, DSpark, visão, multi-slot --parallel, presets/flags, build/gem) e
# remove as afirmações desatualizadas de RISK-01 (scalar only/245 tok/s).
class Inkling2ReadmeDocsTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  def readme
    File.read(File.join(Q::ROOT, 'README.md'))
  end

  def test_main_overview_lists_the_inkling2_engine_and_current_features
    text = readme
    assert_match(/Inkling-2-Mini/i, text.split('# Citri for Qwen4').first, 'visão geral principal deve citar Inkling2')
    %w[-e\ Inkling2 ista:iq3s --kv-type --draft --mmproj --parallel].each do |token|
      assert_includes text, token, "README deve documentar #{token}"
    end
    assert_match(/WMMA|cooperative[- ]matrix/i, text)
    assert_match(/28\s+.*(?:shaders|\.comp)/i, text)
    assert_match(/437|458|50\s*tok\/s|50\.2/i, text, 'README deve refletir o desempenho atual da F3/HANDOFF')
    assert_match(/rake\s+gem|citri-inkling2/, text)
  end

  def test_obsolete_scalar_only_and_planned_assertions_are_gone
    text = readme
    refute_match(/still scalar \(no cooperative-matrix kernels yet\)/i, text)
    refute_match(/decode and prefill kernels are still scalar/i, text)
    refute_match(/DSpark speculative decoding, vision \(`--mmproj`\) and quantized KV for\s+1M-token contexts on the R9700 are planned/i, text)
    refute_match(/245 tok\/s/i, text)
    refute_match(/The engine has no multi-slot support yet/i, text)
  end

  def test_readme_describes_qwen4_multislot_state_without_claiming_it_is_global
    text = readme
    assert_match(/parallel|slots/i, text)
    # O Qwen4 continua single-sequence (parallel=1); a afirmação fica restrita
    # ao servidor/motor quando aplicável, sem contradizer o Inkling2 `--parallel`.
    assert_match(/Inkling2/, text)
  end
end
