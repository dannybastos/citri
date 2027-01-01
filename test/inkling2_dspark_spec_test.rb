require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/engine'

# US-02.1 / T-02.1.1 — mapeamento do GGUF DSpark em deps/llama.cpp
# (dflash.*, dspark-*, mtp.safetensors -> conversão).
class Inkling2DSparkSpecTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  def spec
    assert Q.const_defined?(:DSparkSpec), 'DSparkSpec (mapeamento do GGUF DSpark) ausente'
    Q::DSparkSpec
  end

  def test_architecture_metadata_and_required_keys_match_llama_cpp
    s = spec
    assert_equal 'dflash', s::ARCH
    required = s::REQUIRED_METADATA
    %w[
      dflash.block_count dflash.embedding_length dflash.feed_forward_length
      dflash.attention.head_count dflash.attention.head_count_kv
      dflash.attention.key_length dflash.attention.value_length
      dflash.attention.layer_norm_rms_epsilon dflash.attention.sliding_window
      dflash.block_size dflash.target_layers dflash.has_markov_context
    ].each { |key| assert_includes required, key }
    optional = s::OPTIONAL_METADATA
    %w[
      dflash.sample_from_anchor dflash.has_confidence_head dflash.attention.causal
      dflash.attention.sliding_window_pattern dflash.rope.dimension_count
      dflash.rope.freq_base dflash.final_logit_softcapping dflash.context_length
    ].each { |key| assert_includes optional, key }

    constants = File.read(File.join(Q::ROOT, 'deps/llama.cpp/gguf-py/gguf/constants.py'))
    dflash = File.read(File.join(Q::ROOT, 'deps/llama.cpp/src/models/dflash.cpp'))
    dspark = File.read(File.join(Q::ROOT, 'deps/llama.cpp/src/models/dspark.cpp'))
    %w[BLOCK_SIZE TARGET_LAYERS HAS_MARKOV_CONTEXT SAMPLE_FROM_ANCHOR HAS_CONFIDENCE_HEAD].each do |name|
      assert_match(/\b#{name}\b/, constants, "constante #{name} ausente em gguf constants")
    end
    assert_includes dflash, 'LLM_KV_DFLASH_HAS_MARKOV_CONTEXT'
    assert_includes dspark, 'dspark_markov_w1'
    assert_includes dspark, 'dspark_conf_proj'
    assert_includes dspark, 'dspark_joint_proj'
    assert_includes dspark, 'dspark_mask_embd'
    assert_includes dspark, 'dspark_markov_ctx_mix'
  end

  def test_root_and_layer_tensor_names_match_loader
    s = spec
    %w[
      markov_w1.weight markov_w2.weight joint_proj.weight joint_proj.bias
      markov_ctx_mix.weight markov_ctx_norm.weight mask_embd.weight
      token_embd_norm.weight output_norm.weight
    ].each { |name| assert_includes s::ROOT_TENSORS, name }
    %w[
      blk.%d.attn_norm.weight blk.%d.attn_q.weight blk.%d.attn_k.weight
      blk.%d.attn_v.weight blk.%d.attn_output.weight blk.%d.attn_q_norm.weight
      blk.%d.attn_k_norm.weight blk.%d.ffn_norm.weight blk.%d.ffn_gate.weight
      blk.%d.ffn_up.weight blk.%d.ffn_down.weight blk.%d.ctx_mix.weight
      blk.%d.ctx_norm.weight blk.%d.attn_k_ctx.weight blk.%d.attn_v_ctx.weight
      blk.%d.attn_k_ctx_norm.weight
    ].each { |name| assert_includes s::LAYER_TENSORS, name }
    %w[markov_w2.bias conf_proj.weight conf_proj.bias token_embd.weight output.weight].each do |name|
      assert_includes s::OPTIONAL_TENSORS, name
    end

    arch = File.read(File.join(Q::ROOT, 'deps/llama.cpp/src/llama-arch.cpp'))
    %w[markov_w1 markov_w2 markov_ctx_mix markov_ctx_norm mask_embd joint_proj conf_proj].each do |name|
      assert_includes arch, "\"#{name}\""
    end
    %w[attn_k_ctx attn_v_ctx attn_k_ctx_norm ctx_norm ctx_mix].each do |name|
      assert_includes arch, "\"blk.%d.#{name}\""
    end
  end

  def test_mtp_safetensors_conversion_map_matches_inkling2_py
    s = spec
    map = s::CONVERSION
    assert_equal 'markov_w1.weight', map['mtp.markov_head.markov_w1.weight']
    assert_equal 'joint_proj.weight', map['mtp.markov_head.rnn_proj.weight']
    assert_equal 'joint_proj.bias', map['mtp.markov_head.rnn_proj.bias']
    assert_equal 'markov_ctx_norm.weight', map['mtp.markov_head.dflare_norm.weight']
    assert_equal 'token_embd_norm.weight', map['target.embed_norm']
    assert_equal 'output_norm.weight', map['mtp.norm.weight']
    assert_equal 'markov_w2.weight', map['mtp.markov_head.fold.weight']
    assert_equal 'markov_w2.bias', map['mtp.markov_head.fold.bias']

    py = File.read(File.join(Q::ROOT, 'deps/llama.cpp/conversion/inkling2.py'))
    %w[
      mtp.markov_head.markov_w1.weight mtp.markov_head.rnn_proj.weight
      mtp.markov_head.dflare_norm.weight mtp.markov_head.fold.weight
      mtp.mask_embed mtp.fuse_weight self_attn.k_proj_ctx.weight
    ].each { |name| assert_includes py, name }
    assert_equal 'blk.%d.attn_k_ctx.weight', s::CONVERSION_LAYERS['self_attn.k_proj_ctx.weight']
    assert_equal 'blk.%d.attn_v_ctx.weight', s::CONVERSION_LAYERS['self_attn.v_proj_ctx.weight']
    assert_equal 'blk.%d.attn_k_ctx_norm.weight', s::CONVERSION_LAYERS['self_attn.k_norm_ctx.weight']
  end
end
