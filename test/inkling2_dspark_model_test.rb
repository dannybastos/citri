require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citri/engine/inkling2/engine'

# US-02.1 / T-02.1.2 — loader/validação do GGUF DSpark (dflash) e
# compatibilidade com o alvo Inkling-2-Mini.
class Inkling2DSparkModelTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  def gguf_string(text)
    [text.bytesize].pack('Q<') + text
  end

  def gguf_value(type, value)
    case type
    when 4 then [value].pack('L<')
    when 6 then [value].pack('e')
    when 7 then [value ? 1 : 0].pack('C')
    when 8 then gguf_string(value)
    when 9
      element, values = value
      [element, values.size].pack('L<Q<') + values.map { |v| gguf_value(element, v) }.join
    else raise "unsupported test type #{type}"
    end
  end

  def write_gguf(metadata, tensors = [])
    Tempfile.create(['dspark-test', '.gguf']) do |file|
      file.binmode
      file.write('GGUF' + [3, tensors.size, metadata.size].pack('L<Q<Q<'))
      metadata.each do |key, (type, value)|
        file.write(gguf_string(key) + [type].pack('L<') + gguf_value(type, value))
      end
      tensors.each do |name, dims, type|
        file.write(gguf_string(name) + [dims.size].pack('L<') + dims.pack('Q<*') + [type, 0].pack('L<Q<'))
      end
      file.write("\0" * ((32 - file.pos % 32) % 32))
      file.write("\0" * 64)
      file.flush
      yield file.path
    end
  end

  # Dimensões pequenas sintéticas (todas múltiplas dos blocos ggml quando
  # quantizadas). O alvo sintético compartilha embedding/output quando o
  # draft não os traz.
  DIMS = {
    emb: 64, heads: 4, kv: 2, head_dim: 32, n_ff: 128, vocab: 256,
    rank: 32, block_size: 4, taps: 3, layers: 2, taps_visit: 48
  }.freeze

  def metadata(over = {})
    d = DIMS
    base = {
      'general.architecture' => [8, 'dflash'],
      'general.name' => [8, 'DSpark test'],
      'dflash.block_count' => [4, d[:layers]],
      'dflash.context_length' => [4, 4096],
      'dflash.embedding_length' => [4, d[:emb]],
      'dflash.feed_forward_length' => [4, d[:n_ff]],
      'dflash.attention.head_count' => [4, d[:heads]],
      'dflash.attention.head_count_kv' => [4, d[:kv]],
      'dflash.attention.key_length' => [4, d[:head_dim]],
      'dflash.attention.value_length' => [4, d[:head_dim]],
      'dflash.attention.layer_norm_rms_epsilon' => [6, 1e-6],
      'dflash.attention.sliding_window' => [4, 1024],
      'dflash.attention.sliding_window_pattern' => [9, [7, Array.new(d[:layers], true)]],
      'dflash.rope.dimension_count' => [4, d[:head_dim]],
      'dflash.rope.freq_base' => [6, 10_000.0],
      'dflash.final_logit_softcapping' => [6, 30.0],
      'dflash.block_size' => [4, d[:block_size]],
      'dflash.target_layers' => [9, [4, [0, 6, d[:taps_visit]]]],
      'dflash.sample_from_anchor' => [7, false],
      'dflash.has_markov_context' => [7, true],
      'dflash.has_confidence_head' => [7, false],
      'tokenizer.ggml.eos_token_id' => [4, 2]
    }
    over.each { |k, v| v.nil? ? base.delete(k) : base[k] = v }
    base
  end

  def tensor_specs(over = {}, omit: [])
    d = DIMS
    e = d[:emb]
    q_dim = d[:heads] * d[:head_dim]
    kv_dim = d[:kv] * d[:head_dim]
    list = {
      'markov_w1.weight' => [[d[:rank], d[:vocab]], 0],
      'markov_w2.weight' => [[d[:rank], d[:vocab]], 0],
      'markov_w2.bias' => [[d[:vocab]], 0],
      'joint_proj.weight' => [[2 * e + 2 * d[:rank], 3 * d[:rank]], 0],
      'joint_proj.bias' => [[3 * d[:rank]], 0],
      'markov_ctx_mix.weight' => [[d[:taps]], 0],
      'markov_ctx_norm.weight' => [[e], 0],
      'mask_embd.weight' => [[e, d[:block_size] - 1], 0],
      'token_embd_norm.weight' => [[e], 0],
      'output_norm.weight' => [[e], 0],
      'output.weight' => [[e, d[:vocab]], 8],
      'token_embd.weight' => [[e, d[:vocab]], 8]
    }
    d[:layers].times do |i|
      p = "blk.#{i}."
      list[p + 'attn_norm.weight'] = [[e], 0]
      list[p + 'attn_q.weight'] = [[e, q_dim], 0]
      list[p + 'attn_k.weight'] = [[e, kv_dim], 0]
      list[p + 'attn_v.weight'] = [[e, kv_dim], 0]
      list[p + 'attn_output.weight'] = [[q_dim, e], 0]
      list[p + 'attn_q_norm.weight'] = [[d[:head_dim]], 0]
      list[p + 'attn_k_norm.weight'] = [[d[:head_dim]], 0]
      list[p + 'ffn_norm.weight'] = [[e], 0]
      list[p + 'ffn_gate.weight'] = [[e, d[:n_ff]], 0]
      list[p + 'ffn_up.weight'] = [[e, d[:n_ff]], 0]
      list[p + 'ffn_down.weight'] = [[d[:n_ff], e], 0]
      list[p + 'ctx_mix.weight'] = [[d[:taps]], 0]
      list[p + 'ctx_norm.weight'] = [[e], 0]
      list[p + 'attn_k_ctx.weight'] = [[e, kv_dim], 0]
      list[p + 'attn_v_ctx.weight'] = [[e, kv_dim], 0]
      list[p + 'attn_k_ctx_norm.weight'] = [[d[:head_dim]], 0]
    end
    over.each { |k, v| list[k] = v }
    omit.each { |k| list.delete(k) }
    list.map { |name, (dims, type)| [name, dims, type] }
  end

  def klass
    assert Q.const_defined?(:DSparkModel), 'DSparkModel (loader/validação do GGUF DSpark) ausente'
    Q::DSparkModel
  end

  def with_draft(path, target: nil)
    yield klass.new(path, target: target)
  end

  def test_loads_and_exposes_metadata_and_tensors
    write_gguf(metadata, tensor_specs) do |path|
      with_draft(path) do |m|
        assert_equal 'dflash', m.architecture
        assert_equal DIMS[:layers], m.block_count
        assert_equal DIMS[:emb], m.embedding_length
        assert_equal DIMS[:n_ff], m.feed_forward_length
        assert_equal DIMS[:heads], m.head_count
        assert_equal DIMS[:kv], m.head_count_kv
        assert_equal DIMS[:head_dim], m.head_dim
        assert_equal DIMS[:block_size], m.block_size
        assert_equal DIMS[:taps], m.target_layers.size
        assert_equal [0, 6, DIMS[:taps_visit]], m.target_layers
        assert_equal DIMS[:rank], m.markov_rank
        assert_equal DIMS[:vocab], m.vocab_size
        assert m.has_markov_context?
        refute m.sample_from_anchor?
        refute m.has_confidence_head?
        assert_equal DIMS[:block_size] - 1, m.draft_capacity
        assert_equal DIMS[:block_size] + 1, m.context_rows
        assert_in_delta 1e-6, m.layer_norm_rms_epsilon, 1e-12
        assert_in_delta 30.0, m.final_logit_softcapping, 1e-9
        assert m.swa_layer?(0)
        assert_equal 'Q8_0', m.tensor('output.weight').type
        assert_equal 'F32', m.tensor('markov_w2.weight').type
        refute m.shared_output?
        refute m.shared_embedding?
      end
    end
  end

  def test_rejects_other_architecture_and_missing_metadata
    write_gguf(metadata('general.architecture' => [8, 'inkling2_loop']), tensor_specs) do |path|
      error = assert_raises(ArgumentError) { klass.new(path) }
      assert_match(/unsupported architecture/, error.message)
      assert_match(/dflash/, error.message)
    end
    missing = metadata
    missing.delete('dflash.block_size')
    write_gguf(missing, tensor_specs) do |path|
      error = assert_raises(ArgumentError) { klass.new(path) }
      assert_match(/missing metadata: dflash\.block_size/, error.message)
    end
  end

  def test_rejects_invalid_target_layers_and_block_size
    write_gguf(metadata('dflash.target_layers' => [9, [4, [6, 0, 6]]]), tensor_specs) do |path|
      error = assert_raises(ArgumentError) { klass.new(path) }
      assert_match(/target_layers/, error.message)
    end
    write_gguf(metadata('dflash.block_size' => [4, 1]), tensor_specs) do |path|
      error = assert_raises(ArgumentError) { klass.new(path) }
      assert_match(/block_size/, error.message)
    end
  end

  def test_rejects_missing_or_wrong_tensors
    write_gguf(metadata, tensor_specs({}, omit: ['blk.1.ffn_down.weight'])) do |path|
      error = assert_raises(ArgumentError) { klass.new(path) }
      assert_match(/missing tensor: blk\.1\.ffn_down\.weight/, error.message)
    end
    # matrix com shape inesperado
    bad = tensor_specs({'blk.0.attn_q.weight' => [[DIMS[:emb], 7], 0]})
    write_gguf(metadata, bad) do |path|
      error = assert_raises(ArgumentError) { klass.new(path) }
      assert_match(/blk\.0\.attn_q\.weight/, error.message)
      assert_match(/expected dims/, error.message)
    end
    # tipo de quantização/desconhecido
    bad_type = tensor_specs
    bad_type << ['markov_w2.weight', [DIMS[:rank], DIMS[:vocab]], 3]
    write_gguf(metadata, bad_type) do |path|
      error = assert_raises(ArgumentError) { klass.new(path) }
      assert_match(/markov_w2\.weight/, error.message)
      assert_match(/type/, error.message)
    end
  end

  def test_requires_confidence_tensors_when_metadata_declares_head
    write_gguf(metadata('dflash.has_confidence_head' => [7, true]), tensor_specs) do |path|
      error = assert_raises(ArgumentError) { klass.new(path) }
      assert_match(/conf_proj/, error.message)
    end
    extra = tensor_specs({
      'conf_proj.weight' => [[DIMS[:emb] + DIMS[:rank], 1], 0],
      'conf_proj.bias' => [[1], 0]
    })
    write_gguf(metadata('dflash.has_confidence_head' => [7, true]), extra) do |path|
      with_draft(path) do |m|
        assert m.has_confidence_head?
      end
    end
  end

  def test_shared_tensors_fall_back_to_target_and_validate_target
    target = Struct.new(:embedding_length, :slot_count, :vocab_size, :vocab_size_unpadded, :path)
                   .new(DIMS[:emb], 48, DIMS[:vocab], DIMS[:vocab], '/tmp/target.gguf')
    write_gguf(metadata, tensor_specs({}, omit: %w[output.weight token_embd.weight])) do |path|
      error = assert_raises(ArgumentError) { klass.new(path) }
      assert_match(/output\.weight|token_embd\.weight|target/, error.message)
      with_draft(path, target: target) do |m|
        assert m.shared_output?
        assert m.shared_embedding?
        assert_equal DIMS[:vocab], m.vocab_size
      end
    end
    bad_target = Struct.new(:embedding_length, :slot_count, :vocab_size, :vocab_size_unpadded, :path)
                       .new(DIMS[:emb] + 32, 48, DIMS[:vocab], DIMS[:vocab], '/tmp/t.gguf')
    write_gguf(metadata, tensor_specs) do |path|
      error = assert_raises(ArgumentError) { klass.new(path, target: bad_target) }
      assert_match(/embedding_length/, error.message)
    end
    small_target = Struct.new(:embedding_length, :slot_count, :vocab_size, :vocab_size_unpadded, :path)
                        .new(DIMS[:emb], 40, DIMS[:vocab], DIMS[:vocab], '/tmp/t.gguf')
    write_gguf(metadata, tensor_specs) do |path|
      error = assert_raises(ArgumentError) { klass.new(path, target: small_target) }
      assert_match(/target_layers/, error.message)
    end
  end

  def test_rejects_bad_sliding_window_pattern_and_head_geometry
    write_gguf(metadata('dflash.attention.sliding_window_pattern' => [9, [7, [true]]]), tensor_specs) do |path|
      error = assert_raises(ArgumentError) { klass.new(path) }
      assert_match(/sliding_window_pattern/, error.message)
    end
    write_gguf(metadata('dflash.attention.head_count_kv' => [4, 3]), tensor_specs) do |path|
      error = assert_raises(ArgumentError) { klass.new(path) }
      assert_match(/head_count/, error.message)
    end
  end
end
