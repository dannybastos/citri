require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/engine'

# US-03.3 / T-03.3.1 — Graph#decode_token/prefill e Target aceitam linhas de
# embedding de imagem (IDs negativos) sem confundir com embeddings de texto,
# tanto no decode token a token quanto no prefill em lote.
class Inkling2VisionInjectionTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  class FakeEmbedding
    def lookup(id)
      raise RangeError, "negative text token #{id}" if id.negative?
      "text:#{id}"
    end
  end

  class FakeImages
    def row(id)
      "img:#{id}"
    end
  end

  class FakeGroup
    attr_reader :written

    def initialize
      @written = []
    end

    def ctx = :ctx
    def write_input(key, value) = @written << [key, value]
    def read_output(*) = "\0" * 4
  end

  class FakeTargetGraph
    attr_reader :prefilled, :decoded

    def initialize
      @prefilled = []
      @decoded = []
    end

    def state_bytes = 0
    def kv_bytes(n) = 0
    def transfer_kv(*) = nil
    def snapshot_state = []
    def restore_state(_parts) = nil
    def close = nil

    def prefill(ids, pos)
      @prefilled << [ids.dup, pos]
      yield(pos, ids.size) if block_given?
    end

    def decode_token(id, pos)
      @decoded << [id, pos]
      "\0" * 4
    end
  end

  def allocated_graph(images: FakeImages.new, embedding: FakeEmbedding.new)
    graph = Q::Graph.allocate
    graph.instance_variable_set(:@embedding, embedding)
    graph.images = images
    graph.instance_variable_set(:@pre_a, FakeGroup.new)
    graph.instance_variable_set(:@pre_b, FakeGroup.new)
    %i[@core_a1 @core_a2 @core_a3 @core_b1 @core_b2 @core_b3
       @suffix1 @suffix2 @suffix3 @head].each { |name| graph.instance_variable_set(name, FakeGroup.new) }
    graph.instance_variable_set(:@capacity, 1000)
    graph.instance_variable_set(:@batch, 4)
    graph.instance_variable_set(:@target_taps, [])
    graph.instance_variable_set(:@decode_links, true)
    graph.define_singleton_method(:write_positions) { |_rows, _pos| }
    graph
  end

  def test_graph_resolves_text_and_image_rows_without_confusing_them
    graph = allocated_graph
    assert_equal 'text:5', graph.input_hidden(5)
    assert_equal 'img:-1', graph.input_hidden(-1)
    assert_equal 'text:5img:-1text:6', graph.input_hidden_rows([5, -1, 6])
    graph.images = nil
    error = assert_raises(ArgumentError) { graph.input_hidden(-1) }
    assert_match(/image tokens need an image encoder/, error.message)
  end

  def test_decode_token_injects_the_image_row
    graph = allocated_graph
    Q::Compute.stub(:run_chain, nil) do
      Q::Compute.stub(:check, nil) do
        graph.decode_token(-7, 3)
      end
    end
    assert_equal [[:hidden, 'img:-7']], graph.instance_variable_get(:@pre_a).written
  end

  def test_batched_prefill_mixes_text_and_image_rows_in_order
    graph = allocated_graph
    chunks = []
    Q::Compute.stub(:run_chain, nil) do
      Q::Compute.stub(:check, nil) do
        graph.prefill([5, -6, 7], 0) { |first, count| chunks << [first, count] }
      end
    end
    assert_equal [[0, 2], [2, 1]], chunks
    assert_equal [[:hidden, 'text:5img:-6'], [:hidden, 'text:7']],
                 graph.instance_variable_get(:@pre_a).written
  end

  def test_target_keeps_image_ids_and_positions_in_prefill_and_step
    graph = FakeTargetGraph.new
    target = Q::Target.new(graph)
    target.prefill([5, -1, 6]) {}
    assert_equal [[[5, -1, 6], 0]], graph.prefilled
    assert_equal [5, -1, 6], target.tokens
    target.step(-2)
    assert_equal [[-2, 3]], graph.decoded
    assert_equal 4, target.position
  end
end
