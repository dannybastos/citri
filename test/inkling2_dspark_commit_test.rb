require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citri/engine/inkling2/engine'

# US-02.3 / T-02.3.3 — commit/rewind de KV/estado e consistência de
# snapshot/rewind/sessões com o draft ativo (alvo + drafter snapshots no core).
class Inkling2DSparkCommitTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  class FakeSessionGraph
    attr_reader :processed, :verify_calls, :last_taps, :verify_taps, :pending

    def initialize(transform, vocab: 64)
      @transform = transform
      @vocab = vocab
      @processed = []
      @verify_calls = []
      @capture = []
      @pending = nil
      @last_taps = nil
      @verify_taps = nil
    end

    def taps_enabled? = true

    def read_taps(rows = 1)
      ids = @capture.last(rows)
      { 0 => ids.map(&:to_f).pack('e*'), 48 => ids.map(&:to_f).pack('e*') }
    end

    def logits_for(id)
      values = Array.new(@vocab, -10.0)
      values[id] = 100.0
      values.pack('e*')
    end

    def decode_token(id, pos)
      raise "position mismatch #{pos} != #{@processed.size}" unless pos == @processed.size
      @processed << id
      @capture = [id]
      @last_taps = read_taps(1)
      logits_for(@transform.call(id))
    end

    def prefill(ids, pos)
      ids.each_with_index do |id, i|
        decode_token(id, pos + i)
        yield(pos + i, 1) if block_given?
      end
    end

    def verify_tokens(ids, pos)
      raise 'pending verification' if @pending
      raise 'width must be 2/4/8' unless [2, 4, 8].include?(ids.size)
      @verify_calls << [ids.dup, pos]
      @pending = {ids: ids.dup, pos: pos}
      @capture = ids.dup
      @verify_taps = read_taps(ids.size)
      ids.map { |id| logits_for(@transform.call(id)) }
    end

    def commit_tokens(count)
      p = @pending || raise('no pending verification')
      raise 'invalid count' unless count.between?(0, p[:ids].size)
      @processed = @processed[0...p[:pos]] + p[:ids].first(count)
      @pending = nil
      count
    end

    STATE_BYTES = 512
    def state_bytes = STATE_BYTES

    def snapshot_state
      data = [@processed.size].pack('L<') + @processed.pack('L<*')
      [data.ljust(STATE_BYTES, "\0")]
    end

    def restore_state(parts)
      if parts && parts.first
        data = parts.first
        n = data.byteslice(0, 4).unpack1('L<')
        @processed = data.byteslice(4, n * 4).unpack('L<*') || []
      else
        @processed = []
      end
    end

    def kv_bytes(n) = 0
    def transfer_kv(*) = nil
    def close = nil
  end

  class FakeDrafter
    attr_reader :state, :injections

    def initialize(transform, model: nil)
      @transform = transform
      @model = model
      @state = {}
      @injections = []
    end

    def reset_state!
      @state = {}
    end

    def inject(features, pos, rows)
      unit = features.bytesize / rows
      rows.times { |r| @state[pos + r] = features.byteslice(r * unit, unit) }
      @injections << [pos, rows]
      rows
    end

    STATE_BYTES = 512
    def state_bytes = STATE_BYTES

    def snapshot
      keys = @state.keys.sort
      data = [keys.size].pack('L<') + keys.pack('L<*')
      [[data.ljust(STATE_BYTES, "\0")], nil]
    end

    def rewind(state)
      if state.nil?
        @state = {}
      else
        parts, = state
        data = parts.first
        n = data.byteslice(0, 4).unpack1('L<')
        keys = data.byteslice(4, n * 4).unpack('L<*') || []
        @state = keys.to_h { |k| [k, ''] }
      end
      nil
    end

    def propose(pos:, anchor:, width:, temperature:, rng:, top_k:, p_min:)
      cur = anchor
      (width - 1).times.map do
        nxt = @transform.call(cur)
        cur = nxt
        {id: nxt, q: {nxt => 1.0}, confidence: 0.9}
      end
    end

    def close = nil
  end

  def transform = ->(id) { (id % 13) + 1 }

  def build_cache(model, draft_model, graph, drafter, **opts)
    Q::PromptCache.new(model, Object.new, 1024, graph: graph, taps: [0, 48],
                       dspark: drafter, draft: draft_model, **opts)
  end

  def model_struct(path)
    Struct.new(:path, :vocab_size_unpadded).new(path, 64)
  end

  def draft_model_struct(path)
    Struct.new(:path, :target_layers, :has_confidence_head?) do
      def has_confidence_head? = true
    end.new(path, [0, 48], true)
  end

  def sampling = Q::Sampling.new(reasoning: 'high', temperature: 0)

  def test_draft_state_follows_target_processed_positions_and_limits
    Tempfile.create(['inkling2-model', '.gguf']) do |mf|
      mf.write('weights'); mf.flush
      graph = FakeSessionGraph.new(transform)
      drafter = FakeDrafter.new(transform)
      c = build_cache(model_struct(mf.path), draft_model_struct(nil), graph, drafter,
                      draft_width: 4, draft_p_min: 0.0)
      out = []
      Q::Vocab.stub(:eog?, ->(_, id) { id == 15 }) do
        c.generate([1, 2, 3], 5, sampling: sampling, seed: 1, reuse: true) { |id| out << id }
      end
      assert_equal [4, 5, 6, 7, 8], out
      assert_equal [1, 2, 3, 4, 5, 6, 7], graph.processed
      assert_equal (0...graph.processed.size).to_a, drafter.state.keys.sort,
                   'o draft injetou exatamente as posições processadas pelo alvo'
      assert_equal 1, graph.verify_calls.size
      assert_equal 4, graph.verify_calls.first[0].size
      assert_nil graph.pending
      c.close
    end
  end

  def test_rewind_and_commit_clear_stale_target_taps
    graph = FakeSessionGraph.new(transform)
    target = Q::Target.new(graph)
    target.prefill([1, 2]) {}
    target.step(3)
    refute_nil target.last_taps
    snap = target.snapshot
    target.step(4)
    target.verify([4, 5, 6, 7])
    refute_nil target.verify_taps
    target.commit(2)
    assert_nil target.verify_taps, 'commit não pode deixar verify_taps de um bloco já consumido'
    target.rewind(2, snap)
    assert_nil target.last_taps, 'rewind não pode deixar last_taps de uma posição descartada'
    assert_nil target.verify_taps
    target.rewind(0, nil)
    assert_nil target.last_taps
  end

  def test_snapshot_rewind_restores_target_and_draft_state
    Tempfile.create(['inkling2-model', '.gguf']) do |mf|
      mf.write('weights'); mf.flush
      graph = FakeSessionGraph.new(transform)
      drafter = FakeDrafter.new(transform)
      c = build_cache(model_struct(mf.path), draft_model_struct(nil), graph, drafter,
                      draft_width: 4, draft_p_min: 0.0)
      c.allocate(sampling)
      target = c.instance_variable_get(:@target)
      target.prefill([1, 2, 3]) {}
      # injeta as features dos tokens prefillados como o prefill_segment faria
      (0...3).each do |pos|
        taps = {0 => [pos + 1.0].pack('e*'), 48 => [pos + 1.0].pack('e*')}
        c.send(:inject_taps, taps, pos, 1)
      end
      assert_equal [1, 2, 3], target.tokens
      assert_equal [0, 1, 2], drafter.state.keys.sort
      target_snap = target.snapshot
      draft_snap = drafter.snapshot
      # avança além do snapshot e depois faz rewind para o ponto consistente
      target.prefill([4, 5]) {}
      c.send(:inject_taps, {0 => [4.0].pack('e*'), 48 => [4.0].pack('e*')}, 3, 1)
      c.send(:inject_taps, {0 => [5.0].pack('e*'), 48 => [5.0].pack('e*')}, 4, 1)
      assert_equal 5, target.position
      c.send(:rewind, 3, [target_snap, draft_snap])
      assert_equal [1, 2, 3], target.tokens
      assert_equal [1, 2, 3], graph.processed
      assert_equal [0, 1, 2], drafter.state.keys.sort
      # continuação após o rewind volta a injetar na posição 3
      target.prefill([6]) {}
      c.send(:inject_taps, {0 => [6.0].pack('e*'), 48 => [6.0].pack('e*')}, 3, 1)
      assert_equal [1, 2, 3, 6], target.tokens
      assert_equal [0, 1, 2, 3], drafter.state.keys.sort
      c.close
    end
  end

  # verify_taps traz todas as linhas do bloco verificado (largura 2/4/8); o
  # callback de commit parcial só pode injetar o prefixo aceito (count linhas).
  def test_inject_taps_slices_only_committed_rows_from_a_verified_block
    Tempfile.create(['inkling2-model', '.gguf']) do |mf|
      mf.write('weights'); mf.flush
      graph = FakeSessionGraph.new(transform)
      drafter = FakeDrafter.new(transform)
      drafter.define_singleton_method(:embedding_length) { 1 }
      c = build_cache(model_struct(mf.path), draft_model_struct(nil), graph, drafter,
                      draft_width: 4, draft_p_min: 0.0)
      taps = {0 => [10.0, 20.0, 30.0, 40.0].pack('e*'),
              48 => [11.0, 21.0, 31.0, 41.0].pack('e*')}
      c.send(:inject_taps, taps, 5, 2)
      assert_equal [5, 6], drafter.state.keys.sort
      assert_equal [10.0, 11.0].pack('e*'), drafter.state[5]
      assert_equal [20.0, 21.0].pack('e*'), drafter.state[6]
      c.close
    end
  end

  def test_session_save_and_restore_include_draft_state
    Tempfile.create(['inkling2-model', '.gguf']) do |mf|
      Tempfile.create(['dspark-draft', '.gguf']) do |df|
        Tempfile.create(['inkling2-session', '.bin']) do |sf|
          mf.write('weights'); mf.flush
          df.write('draft-weights'); df.flush
          dm = draft_model_struct(df.path)
          graph = FakeSessionGraph.new(transform)
          drafter = FakeDrafter.new(transform)
          c = build_cache(model_struct(mf.path), dm, graph, drafter,
                          draft_width: 4, draft_p_min: 0.0)
          out = []
          Q::Vocab.stub(:eog?, ->(_, id) { id == 15 }) do
            c.generate([1, 2, 3], 5, sampling: sampling, seed: 1, reuse: true) { |id| out << id }
          end
          assert_equal [4, 5, 6, 7, 8], out
          tokens, bytes = c.save_session(sf.path)
          assert_equal 7, tokens
          assert_operator bytes, :>, 0
          assert_includes c.fingerprint, 'draft 4 0.0'
          c.close

          graph2 = FakeSessionGraph.new(transform)
          drafter2 = FakeDrafter.new(transform)
          c2 = build_cache(model_struct(mf.path), dm, graph2, drafter2,
                           draft_width: 4, draft_p_min: 0.0)
          c2.allocate(sampling)
          restored, read = c2.restore_session(sf.path)
          assert_equal 7, restored
          assert_equal bytes, read
          target2 = c2.instance_variable_get(:@target)
          assert_equal [1, 2, 3, 4, 5, 6, 7], target2.tokens
          assert_equal [1, 2, 3, 4, 5, 6, 7], graph2.processed
          assert_equal (0...7).to_a, drafter2.state.keys.sort
          # continuação na sessão restaurada emite o mesmo próximo token do alvo
          out2 = []
          Q::Vocab.stub(:eog?, ->(_, id) { id == 15 }) do
            c2.generate([1, 2, 3, 4, 5, 6, 7, 8], 2, sampling: sampling, seed: 1, reuse: true) { |id| out2 << id }
          end
          assert_equal [9, 10], out2
          assert_equal (0...graph2.processed.size).to_a, drafter2.state.keys.sort
          c2.close
        end
      end
    end
  end
end
