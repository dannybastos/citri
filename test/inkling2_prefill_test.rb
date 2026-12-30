require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/rx7900xtx/compute'
require_relative '../lib/citri/engine/inkling2/rx7900xtx/memory_budget'

class Inkling2PrefillTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  def test_pass_mode_encoding
    # Pass p, rows = 2^n: subtype p * 16 + n, with decode (pass 0, 1 row) first.
    assert_equal 0, Q::Compute::Mode.pass(0, 1)
    assert_equal 1, Q::Compute::Mode.pass(0, 2)
    assert_equal 4, Q::Compute::Mode.pass(0, 16)
    assert_equal 16, Q::Compute::Mode.pass(1, 1)
    assert_equal 33, Q::Compute::Mode.pass(2, 2)
    assert_equal 32, Q::Compute::Mode.pass(2, 1)
    assert_equal Q::Compute::Mode::DECODE, Q::Compute::Mode.pass(0, 1)
    assert_equal 1, Q::Compute::Mode.subtype(Q::Compute::Mode.pass(0, 2))
    assert_equal 34, Q::Compute::Mode.subtype(Q::Compute::Mode.pass(2, 4))
    assert_raises(ArgumentError) { Q::Compute::Mode.pass(0, 3) }
    assert_raises(ArgumentError) { Q::Compute::Mode.pass(0, 0) }
    # Every pass and width the engine records has its own schedule slot.
    modes = (0..2).flat_map { |pass| [1, 2, 4, 8, 16, 32, 64, 128, 256].map { |rows| Q::Compute::Mode.pass(pass, rows) } }
    assert_equal modes.size, modes.uniq.size
    assert modes.all? { |mode| Q::Compute::Mode.subtype(mode) < Q::Compute::SUBTYPES }
  end

  def test_prefill_batch_is_a_power_of_two_with_an_env_cap
    previous = ENV['CITRON_PREFILL_BATCH']
    ENV.delete('CITRON_PREFILL_BATCH')
    assert_equal 128, Q::MemoryBudget.prefill_batch
    assert_equal 1, Q::MemoryBudget.prefill_batch(1)
    assert_equal 64, Q::MemoryBudget.prefill_batch(64)
    ENV['CITRON_PREFILL_BATCH'] = '32'
    assert_equal 32, Q::MemoryBudget.prefill_batch
    ENV['CITRON_PREFILL_BATCH'] = '48' # not a power of two: ignored
    assert_equal 128, Q::MemoryBudget.prefill_batch
    ENV['CITRON_PREFILL_BATCH'] = '1024' # clamped to MAX_BATCH
    assert_equal 256, Q::MemoryBudget.prefill_batch
    ENV['CITRON_PREFILL_BATCH'] = 'bogus'
    assert_equal 128, Q::MemoryBudget.prefill_batch
    assert_raises(ArgumentError) { Q::MemoryBudget.prefill_batch(3) }
  ensure
    previous.nil? ? ENV.delete('CITRON_PREFILL_BATCH') : ENV['CITRON_PREFILL_BATCH'] = previous
  end

  def test_batched_schedules_cost_arena_and_vram
    tensor = Struct.new(:name, :type, :dims, :data)
    model = Struct.new(:tensors, :context_length, :vocab_size_unpadded, :metadata).new(
      {'blk.5.weight' => tensor.new('blk.5.weight', 'F32', [1, 1024])}, 1 << 20, 1024, {}
    )
    previous = ENV['CITRI_VRAM_BUDGET']
    ENV['CITRI_VRAM_BUDGET'] = (32 << 30).to_s
    one = Q::MemoryBudget.max_capacity(model, batch: 1)
    wide = Q::MemoryBudget.max_capacity(model, batch: 128)
    assert_operator wide, :<, one, 'a wider prefill batch must leave less room (per-group arena)'
    assert_operator wide, :>, 262_144
    assert_equal 262_144, Q::MemoryBudget.resolve(model, nil, batch: 128)
  ensure
    previous.nil? ? ENV.delete('CITRI_VRAM_BUDGET') : ENV['CITRI_VRAM_BUDGET'] = previous
  end
end
