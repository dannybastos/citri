require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citri/engine/inkling2/rx7900xtx/model'

class Inkling2GgufTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  def gguf_string(text)
    [text.bytesize].pack('Q<') + text
  end

  def gguf_value(type, value)
    case type
    when 4 then [value].pack('L<')
    when 6 then [value].pack('e')
    when 8 then gguf_string(value)
    when 7 then [value ? 1 : 0].pack('C')
    when 9
      element, values = value
      [element, values.size].pack('L<Q<') + values.map { |v| gguf_value(element, v) }.join
    else raise "unsupported test type #{type}"
    end
  end

  def write_gguf(metadata, tensors = [])
    Tempfile.create(['inkling2-test', '.gguf']) do |file|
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

  def metadata(model: 'inkling2_loop', extra: {}, pattern: (0...24).map { |i| [5, 11, 17, 23].include?(i) ? false : true })
    base = {
      'general.architecture' => [8, model],
      'general.name' => [8, 'Inkling test'],
      'general.sampling.temp' => [6, 1.0],
      'general.sampling.top_p' => [6, 1.0],
      'general.sampling.top_k' => [4, 50],
      'general.sampling.min_p' => [6, 0.0],
      'inkling2_loop.block_count' => [4, 24],
      'inkling2_loop.context_length' => [4, 1_048_576],
      'inkling2_loop.embedding_length' => [4, 2304],
      'inkling2_loop.feed_forward_length' => [4, 1152],
      'inkling2_loop.attention.key_length' => [4, 128],
      'inkling2_loop.attention.value_length' => [4, 128],
      'inkling2_loop.attention.head_count' => [9, [4, Array.new(24, 24)]],
      'inkling2_loop.attention.head_count_kv' => [9, [4, Array.new(24, 8)]],
      'inkling2_loop.attention.sliding_window' => [4, 1024],
      'inkling2_loop.attention.sliding_window_pattern' => [9, [7, pattern]],
      'inkling2_loop.attention.layer_norm_rms_epsilon' => [6, 1e-6],
      'inkling2_loop.attention.relative_length' => [4, 16],
      'inkling2_loop.attention.relative_extent' => [4, 1024],
      'inkling2_loop.attention.relative_clip' => [6, 8.0],
      'inkling2_loop.attention.qk_clip' => [6, 22.6274],
      'inkling2_loop.attention.log_scale_floor' => [4, 8192],
      'inkling2_loop.attention.log_scale_alpha' => [6, 0.1],
      'inkling2_loop.expert_count' => [4, 128],
      'inkling2_loop.expert_used_count' => [4, 8],
      'inkling2_loop.expert_feed_forward_length' => [4, 1152],
      'inkling2_loop.expert_weights_scale' => [6, 8.0],
      'inkling2_loop.activation.situ_beta' => [6, 4.0],
      'inkling2_loop.activation.situ_linear_beta' => [6, 25.0],
      'inkling2_loop.attn_res.block_size' => [4, 6],
      'inkling2_loop.final_logit_softcapping' => [6, 30.0],
      'inkling2_loop.shortconv.l_cache' => [4, 4],
      'inkling2_loop.vocab_size' => [4, 201_024],
      'inkling2_loop.vocab_size_unpadded' => [4, 200_058],
      'inkling2_loop.loop.start' => [4, 6],
      'inkling2_loop.loop.end' => [4, 18],
      'inkling2_loop.loop.count' => [4, 3],
      'inkling2_loop.loop.gate_rank' => [4, 64],
      'tokenizer.chat_template' => [8, '{{ messages }}'],
      'tokenizer.ggml.eos_token_id' => [4, 200_006]
    }.merge(extra)
    base
  end

  def test_reads_metadata_arrays_and_q2_0_tensors
    meta = metadata.merge('inkling2_loop.vocab_size' => [4, 201_024])
    write_gguf(meta, [['token_embd.weight', [2304, 201_024], 8], ['blk.0.ffn_down_exps.weight', [1152, 2304, 128], 42]]) do |path|
      gguf = Q::GGUF.new(path)
      assert_equal %w[token_embd.weight blk.0.ffn_down_exps.weight], gguf.tensors.keys
      assert_equal 'Q2_0', gguf.tensors['blk.0.ffn_down_exps.weight'].type
      assert_equal 42, Q::GGUF::TYPES.index('Q2_0')
      assert_equal [1152, 2304, 128], gguf.tensors['blk.0.ffn_down_exps.weight'].dims
      assert_equal [1, 1], gguf.metadata['inkling2_loop.attention.sliding_window_pattern'][0, 2]
      model = Q::Model.new(path)
      assert_equal 'inkling2_loop', model.architecture
      assert_equal 24, model.block_count
      assert_equal 2304, model.embedding_length
      assert_equal 128, model.expert_count
      assert_equal 8, model.expert_used_count
      assert_equal 1024, model.sliding_window
      assert_equal 48, model.slot_count
      assert_equal [5, 11, 17, 23, 29, 35, 41, 47], model.global_slots
      assert_equal 40, (0...model.slot_count).count { |slot| model.swa_slot?(slot) }
      assert_equal({temperature: 1.0, top_p: 1.0, top_k: 50, min_p: 0.0}, model.sampling_defaults)
      assert_equal 200_006, model.eos_token_id
    end
  end

  def test_rejects_other_architectures
    write_gguf(metadata(model: 'qwen4exp')) do |path|
      error = assert_raises(ArgumentError) { Q::Model.new(path) }
      assert_includes error.message, 'unsupported architecture: "qwen4exp"'
    end
  end

  def test_rejects_missing_metadata_and_bad_arrays
    incomplete = metadata
    incomplete.delete('inkling2_loop.loop.gate_rank')
    write_gguf(incomplete) do |path|
      error = assert_raises(ArgumentError) { Q::Model.new(path) }
      assert_includes error.message, 'missing metadata: inkling2_loop.loop.gate_rank'
    end
    bad = metadata(pattern: [true, false])
    write_gguf(bad) do |path|
      error = assert_raises(ArgumentError) { Q::Model.new(path) }
      assert_includes error.message, 'expected inkling2_loop.attention.sliding_window_pattern to have 24 entries'
    end
  end

  def test_reads_real_model_when_available
    path = ENV['CITRI_INKLING2_MODEL']
    skip 'set CITRI_INKLING2_MODEL to a local Inkling-2-Mini GGUF' unless path && File.file?(path)
    model = Q::Model.new(path)
    assert_equal 'inkling2_loop', model.architecture
    assert_equal 48, model.slot_count
    assert_equal [5, 11, 17, 23, 29, 35, 41, 47], model.global_slots
  end
end
