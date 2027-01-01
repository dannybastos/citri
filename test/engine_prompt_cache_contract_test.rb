require 'minitest/autorun'
require_relative '../lib/citri/prompt_cache'

# US-04.3 / T-04.3.1 — caracterização do contrato atual do Citri::PromptCache
# relevante para a investigação de `test/engine_prompt_cache_test.rb`:
# snapshots são [parts, meta] com strings (não Integers), K/V é transferido
# como strings de bytes, sessões ficam em @sessions/@blocks (não @parked) e o
# spill vive em Blocks (@spill), não no PromptCache.
class EnginePromptCacheContractTest < Minitest::Test
  class Target
    attr_reader :tokens
    def initialize = (@tokens = [])

    def position = @tokens.size
    def state_bytes = 16
    def kv_bytes(n) = 8 * n
    def snapshot = [[[position, @tokens.sum].pack('Q2')], @tokens.last]
    def prefill(ids)
      n = position
      @tokens.concat(ids)
      yield n, ids.size
    end
    def rewind(n, saved)
      @tokens.slice!(n..)
      raise 'wrong checkpoint' unless n.zero? || saved == snapshot
    end
    def transfer_kv(n, kv, stored_tokens = nil, from: 0)
      raise 'K/V must be byte strings' unless kv.is_a?(Array) || kv.is_a?(File)
      @last_kv = kv
    end
  end

  class Cache < Citri::PromptCache
    def initialize(target, **opts)
      super(1 << 20, **opts)
      @target = target
    end

    def bind(*) = @target

    def prefill_segment(ids, pos, stop, timings)
      @target.prefill(ids.slice(pos, stop - pos)) { |_, n| timings&.advance_prompt(n) }
    end
  end

  def test_snapshot_is_a_parts_meta_pair_and_prompt_cache_has_no_removed_attributes
    target = Target.new
    cache = Cache.new(target, storage: :ram)
    cache.generate([1, 2, 3], 0, sampling: nil, seed: 1, reuse: true)
    parts, meta = target.snapshot
    assert_kind_of Array, parts
    assert parts.all? { |p| p.is_a?(String) }
    assert_equal 2, meta
    refute cache.instance_variable_defined?(:@parked), '@parked foi removido do PromptCache'
    assert_nil cache.instance_variable_get(:@spill), 'o spill vive em Blocks, não no PromptCache'
    assert_kind_of Hash, cache.instance_variable_get(:@checkpoints)
    assert_kind_of Array, cache.instance_variable_get(:@sessions)
  ensure
    cache&.close
  end

  def test_file_backed_blocks_own_the_spill_file
    blocks = Citri::Blocks.new(true)
    block = blocks.add(8, [[["\0" * 8], nil]])
    assert_kind_of Citri::SpillFile, blocks.instance_variable_get(:@spill)
    assert_equal [["\0" * 8]], blocks.read(block).map(&:first)
  ensure
    blocks&.close
  end
end
