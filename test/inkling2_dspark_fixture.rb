require 'tempfile'

# Synthetic DSpark GGUF fixture shared by the EP-02 tests (não é um teste).
module DSparkFixture
  Q = Citri::Engine::Inkling2::RX7900XTX
  DIMS = {
    emb: 64, heads: 4, kv: 2, head_dim: 32, n_ff: 128, vocab: 256,
    rank: 32, block_size: 4, taps: 3, layers: 2, taps_visit: 48
  }.freeze

  module_function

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

  def metadata(dims: DIMS, over: {})
    d = dims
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

  def tensor_specs(dims: DIMS, over: {}, omit: [])
    d = dims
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
    list.map { |name, (dims_v, type)| [name, dims_v, type] }
  end

  def with_model(dims: DIMS, metadata_over: {}, tensor_over: {}, omit: [], target: nil)
    write_gguf(metadata(dims: dims, over: metadata_over), tensor_specs(dims: dims, over: tensor_over, omit: omit)) do |path|
      yield Q::DSparkModel.new(path, target: target), path
    end
  end

  # Full synthetic GGUF (all tensors F32) for GPU sanity tests: real offsets
  # and finite deterministic weights.
  def write_full_gguf(metadata, tensor_defs, &block)
    specs = tensor_defs.map do |name, dims, _type|
      elems = dims.reduce(1, :*)
      [name, dims, elems]
    end
    offsets = {}
    cursor = 0
    specs.each do |name, _dims, elems|
      cursor = (cursor + 31) / 32 * 32
      offsets[name] = cursor
      cursor += elems * 4
    end
    Tempfile.create(['dspark-gpu', '.gguf']) do |file|
      file.binmode
      file.write('GGUF' + [3, specs.size, metadata.size].pack('L<Q<Q<'))
      metadata.each do |key, (type, value)|
        file.write(gguf_string(key) + [type].pack('L<') + gguf_value(type, value))
      end
      specs.each do |name, dims, _elems|
        file.write(gguf_string(name) + [dims.size].pack('L<') + dims.pack('Q<*') + [0, offsets[name]].pack('L<Q<'))
      end
      file.write("\0" * ((32 - file.pos % 32) % 32))
      base = file.pos
      rng = Random.new(20_260_123)
      specs.each do |name, dims, elems|
        pad = (base + offsets[name]) - file.pos
        raise 'consecutive write bug' if pad.negative?
        file.write("\0" * pad) if pad.positive?
        values = if name.end_with?('_norm.weight') || name.include?('norm.weight')
                   Array.new(elems, 1.0)
                 elsif name.end_with?('ctx_mix.weight')
                   Array.new(elems, 1.0 / [dims[0], 1].max)
                 else
                   Array.new(elems) { rng.rand(-0.05..0.05) }
                 end
        file.write(values.pack('e*'))
      end
      file.flush
      yield file.path
    end
  end

  def with_gpu_model(dims: DIMS, metadata_over: {}, tensor_over: {}, omit: [], target: nil)
    specs = tensor_specs(dims: dims, over: tensor_over, omit: omit).map { |n, d, _t| [n, d, 0] }
    write_full_gguf(metadata(dims: dims, over: metadata_over), specs) do |path|
      yield Q::DSparkModel.new(path, target: target), path
    end
  end

  # Fake target exposing only the loader/layout compatibility surface.
  def fake_target(emb:, slot_count: 48, vocab: DIMS[:vocab], tensors: {})
    Struct.new(:embedding_length, :slot_count, :vocab_size, :vocab_size_unpadded, :path, :tensors, keyword_init: true) do
      def tensor(name) = tensors && tensors[name]
    end.new(embedding_length: emb, slot_count: slot_count, vocab_size: vocab, vocab_size_unpadded: vocab,
            path: '/tmp/target.gguf', tensors: tensors)
  end
end
