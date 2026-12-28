require 'minitest/autorun'
require_relative '../lib/citri/engine/qwen4/rx7900xtx/memory_budget'
require_relative '../lib/citri/engine/qwen4/rx7900xtx/qwen4'

class MemoryBudgetTest < Minitest::Test
  Q = Citri::Engine::Qwen4::RX7900XTX
  GIB = 1024.0**3
  Tensor = Struct.new(:name, :type, :dims)
  Model = Struct.new(:metadata, :tensors)

  def setup
    # 13.06 GiB of F32 weights (one column, 4 bytes per row).
    rows = (13.06 * GIB).round / 4
    @model = Model.new({'qwen4exp.context_length' => 262_144},
                       {'blk.0.weight' => Tensor.new('blk.0.weight', 'F32', [1, rows])})
    @budget16 = (15.98 * GIB).round
    @budget24 = (23.984 * GIB).round
  end

  def test_automatic_capacity_fits_16_gib_with_and_without_drafter
    assert_equal 65_536, Q::MemoryBudget.resolve_capacity(@model, nil, budget: @budget16)
    assert_equal 32_768, Q::MemoryBudget.resolve_capacity(@model, nil, draft: true, budget: @budget16)
    assert_equal 262_144, Q::MemoryBudget.resolve_capacity(@model, nil, draft: true, budget: @budget24)
  end

  def test_explicit_capacity_that_does_not_fit_reports_the_accounting
    error = assert_raises(ArgumentError) do
      Q::MemoryBudget.resolve_capacity(@model, 262_144, draft: true, budget: @budget16)
    end
    assert_match(/GiB of weights \+ .* GiB of KV/, error.message)
    assert_match(/15\.98 GiB VRAM budget/, error.message)
    assert_match(/use --context-size 32768/, error.message)
  end

  def test_prefill_batch_shrinks_on_16_gib_and_stays_4096_on_24_gib
    assert_equal 512, Q::MemoryBudget.prefill_batch(model: @model, capacity: 65_536, cap: 4096, budget: @budget16)
    assert_equal 256, Q::MemoryBudget.prefill_batch(model: @model, capacity: 32_768, cap: 4096, draft: true, budget: @budget16)
    assert_equal 4096, Q::MemoryBudget.prefill_batch(model: @model, capacity: 262_144, cap: 4096, draft: true, budget: @budget24)
  end

  def test_env_cap_rounds_down_to_a_supported_power_of_two
    previous = ENV['CITRON_PREFILL_BATCH']
    ENV['CITRON_PREFILL_BATCH'] = '768'
    assert_equal 512, Q::Qwen4.prefill_batch
    assert_equal 128, Q::Qwen4.prefill_batch(looped: true)
    assert_equal 512, Q::MemoryBudget.env_prefill_cap
  ensure
    ENV['CITRON_PREFILL_BATCH'] = previous
  end

  def test_gpu_family_names
    assert Q::Compute.rdna3?('AMD Radeon RX 7900 XTX (RADV NAVI31)')
    assert Q::Compute.rdna3?('AMD Radeon RX 7800 XT (RADV NAVI32)')
    refute Q::Compute.rdna4?('AMD Radeon RX 7800 XT (RADV NAVI32)')
    assert Q::Compute.rdna4?('AMD Radeon AI PRO R9700 (RADV GFX1201)')
    refute Q::Compute.supported_radeon?('NVIDIA GeForce RTX 4090')
  end

  def test_rdna4_shader_paths_and_scalar_fallback
    graph = Q::Graph.allocate
    graph.instance_variable_set(:@matrix_layout, 2)
    graph.instance_variable_set(:@matrix_cores, true)
    assert_equal File.join(Q::ROOT, 'build/rdna4/qwen4_dense_wmma.spv'), graph.shader_path('qwen4_dense_wmma')
    graph.workspace_bytes = 1
    assert_equal File.join(Q::ROOT, 'build/workspace/rdna4/qwen4_dense_wmma.spv'), graph.shader_path('qwen4_dense_wmma')
    assert_equal File.join(Q::ROOT, 'build/./qwen4_loop.spv'), graph.shader_path('qwen4_loop')
    graph.instance_variable_set(:@matrix_layout, 1)
    assert_equal File.join(Q::ROOT, 'build/workspace/qwen4_dense_wmma.spv'), graph.shader_path('qwen4_dense_wmma')
    graph.workspace_bytes = nil
    graph.instance_variable_set(:@matrix_layout, 0)
    graph.instance_variable_set(:@matrix_cores, false)
    assert_equal File.join(Q::ROOT, 'build/./qwen4_dense_wmma.spv'), graph.shader_path('qwen4_dense_wmma')
  end

  def test_automatic_capacity_is_capped_at_the_default_window
    wide = Model.new({'qwen4exp.context_length' => 1_048_576},
                     {'blk.0.weight' => Tensor.new('blk.0.weight', 'F32', [1, (13.06 * GIB).round / 4])})
    budget32 = (31.86 * GIB).round
    assert_equal 262_144, Q::MemoryBudget.resolve_capacity(wide, nil, draft: true, budget: budget32)
    assert_equal 1_048_576, Q::MemoryBudget.resolve_capacity(wide, 1_048_576, budget: budget32)
  end
end
