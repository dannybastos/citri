require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/engine'

# US-02.3 / T-02.3.1 — captura dos estados do alvo por posição (visitas
# target_layer_ids), armazenamento/links no Graph e uso por Target/PromptCache.
class Inkling2DSparkCaptureTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  Model = Struct.new(:loop_start, :loop_end, :loop_count, :slot_count, keyword_init: true)

  # Fake alvo com taps por posição e estado checkpointável.
  class FakeTapGraph
    attr_reader :state, :calls
    def initialize
      @state = []
      @calls = []
      @last = []
    end

    def taps_enabled? = true

    def read_taps(rows = 1)
      ids = @last.last(rows)
      { 0 => ids.pack('e*'), 48 => ids.pack('e*') }
    end

    def decode_token(id, pos)
      @calls << [id, pos]
      @state << [pos, id]
      @last << id
      [0.0, 0.0].pack('e*')
    end

    def prefill(ids, pos)
      ids.each_with_index do |id, i|
        decode_token(id, pos + i)
        yield(pos + i, 1)
      end
    end

    def verify_tokens(ids, pos)
      ids.each_with_index { |id, i| @state << [pos + i, id] }
      @last.concat(ids)
      ids.map { [0.0, 0.0, 0.0].pack('e*') }
    end

    def commit_tokens(count)
      @last.concat(Array.new(count, :committed))
      count
    end

    def snapshot_state = @state.map { |p, id| [p, id].pack('L<2') }
    def restore_state(parts)
      @state = parts ? parts.map { |s| s.unpack('L<2') } : []
      @last = []
    end

    def state_bytes = 8
    def kv_bytes(n) = 0
    def transfer_kv(*) = nil
    def close = nil
  end

  def test_target_layer_visit_mapping_matches_inkling2_loop_visits
    model = Model.new(loop_start: 6, loop_end: 18, loop_count: 3, slot_count: 48)
    g = Q::Graph::Group
    # Prelude 0..5 -> visitas 0..5; core 6..17 x 3 passes -> 6..41;
    # sufixo 18..23 -> 42..47; saída final normalizada = 48.
    (0..5).each { |phys| assert_equal phys, g.visit_for(model, phys, 0) }
    (6..17).each do |phys|
      3.times do |pass|
        assert_equal phys + 12 * pass, g.visit_for(model, phys, pass)
      end
    end
    (18..23).each { |phys| assert_equal phys + 24, g.visit_for(model, phys, 0) }
    visits = (0..5).map { |p| g.visit_for(model, p, 0) } +
             (6..17).flat_map { |p| (0..2).map { |pass| g.visit_for(model, p, pass) } } +
             (18..23).map { |p| g.visit_for(model, p, 0) }
    assert_equal (0..47).to_a, visits.sort
    # o slot de saída final (48) é a última visita do alvo
    assert_equal 48, model.slot_count
  end

  def test_target_captures_taps_on_prefill_decode_verify_and_rewind
    graph = FakeTapGraph.new
    target = Q::Target.new(graph)
    assert target.taps_enabled?
    prefills = []
    target.prefill([11, 12, 13]) { |first, n, taps| prefills << [first, n, taps] }
    assert_equal [[0, 1], [1, 1], [2, 1]], prefills.map { |a| a[0, 2] }
    assert prefills.all? { |_, _, taps| taps.is_a?(Hash) && taps.keys.sort == [0, 48] }
    target.step(14)
    assert_equal 1, target.last_taps[0].bytesize / 4
    rows = target.verify([14, 15, 16, 17])
    assert_equal 4, rows.size
    assert target.pending_verification?
    assert_equal [0, 48], target.verify_taps.keys.sort
    target.commit(2)
    assert_equal [11, 12, 13, 14, 14, 15], target.tokens[0, 6]
    refute target.pending_verification?
    snap = target.snapshot
    target.prefill([20, 21]) {}
    target.rewind(5, snap)
    assert_equal [11, 12, 13, 14, 14], target.tokens
    assert_equal 5, target.position
    # após rewind o alvo volta a expor taps das posições restauradas
    target.step(30)
    assert_equal [0, 48], target.last_taps.keys.sort
  end

  def test_target_rejects_operations_during_pending_verification
    target = Q::Target.new(FakeTapGraph.new)
    target.prefill([1, 2]) {}
    target.verify([2, 3])
    assert_raises(RuntimeError) { target.step(4) }
    assert_raises(RuntimeError) { target.prefill([4]) {} }
    assert_raises(RuntimeError) { target.snapshot }
    assert_raises(RuntimeError) { target.rewind(0, nil) }
    target.commit(1)
    target.step(4)
  end

  def test_prompt_cache_forwards_target_taps_to_graph_and_fingerprint
    require 'tempfile'
    Tempfile.create('inkling2-model') do |file|
      file.write('weights')
      file.flush
      model = Struct.new(:path, :vocab_size_unpadded).new(file.path, 64)
      graph = FakeTapGraph.new
      c = Q::PromptCache.new(model, Object.new, 1024, graph: graph, taps: [0, 48])
    assert_equal [0, 48], c.instance_variable_get(:@graph_options)[:taps]
    assert_includes c.fingerprint, 'taps 0,48'
    opts = c.instance_variable_get(:@graph_options)
    assert_equal({ capacity: 1024, gpu_index: nil, batch: 1, kv_type: 'f16', taps: [0, 48] }, opts)
      c.instance_variable_set(:@graph_options, opts)
    ensure
      c&.close
    end
  end
end
