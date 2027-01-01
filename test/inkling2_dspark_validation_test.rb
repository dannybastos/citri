require 'minitest/autorun'
require 'open3'
require 'rbconfig'
require_relative '../lib/citri/engine/inkling2/engine'

# US-02.4 / T-02.4.3 — ferramenta de validação/benchmark do DSpark: sanidade
# sintética em GPU e recusa explícita (sem inventar resultados) quando o
# modelo real está ausente.
class Inkling2DSparkValidationTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX
  SCRIPT = File.join(Q::ROOT, 'diagnostics/dspark-check.rb')

  def run_script(*args, env: {})
    cmd = [RbConfig.ruby, SCRIPT, *args]
    Open3.capture3(env, *cmd, chdir: Q::ROOT)
  end

  def test_diagnostic_script_exists_and_runs_synthetic_gpu_sanity
    assert File.file?(SCRIPT), "diagnóstico ausente: #{SCRIPT}"
    out, err, status = run_script('--synthetic')
    assert status.success?, "dspark-check --synthetic falhou:\n#{out}\n#{err}"
    assert_includes out, 'synthetic: ok'
    assert_includes out, 'inject='
    assert_includes out, 'propose='
    assert_includes out, 'deterministic=true'
  end

  def test_real_validation_reports_pending_without_the_dspark_model
    env = {'CITRI_DSPARK_MODEL' => nil, 'CITRI_INKLING2_MODEL' => nil}
    out, err, status = run_script('--validate', env: env)
    refute status.success?, 'sem modelo DSpark a validação real não pode fingir sucesso'
    assert_equal 2, status.exitstatus
    text = out + err
    assert_match(/pending/i, text)
    assert_match(/CITRI_DSPARK_MODEL/, text)
  end

  def test_benchmark_requires_model_and_prints_pending
    out, err, status = run_script('--benchmark', env: {'CITRI_DSPARK_MODEL' => nil})
    refute status.success?
    assert_equal 2, status.exitstatus
    assert_match(/pending/i, out + err)
    assert_match(/CITRI_DSPARK_MODEL/, out + err)
  end
end
