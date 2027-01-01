.DEFAULT_GOAL := all
.PHONY: all
CFLAGS ?= -O2 -Wall -Wextra

LLAMA_SRC = deps/llama.cpp

INKLING2_SHADERS = rmsnorm f32matvec quant_matvec conv mix control_apply router_topk situ \
    softcap fill_zero quantize_x quant_matvec_tiled f32matvec_tiled \
    attn_prep attn_split attn_combine f32matmul moe_plan moe_gate_up_situ moe_down \
    moe_gate_up_situ_wmma moe_down_wmma quant_matvec_list quant_matvec_list_wmma quant_matvec_wmma rmsnorm_q rmsnorm2 control_gf \
    dspark_copy dspark_add dspark_ctx_mix dspark_rope dspark_swiglu dspark_store_kv dspark_store_ring dspark_attn dspark_argmax argmax_rows

# KV Q8_0 shader variants of attn_prep (store) and attn_split (read); same
# source with -DKV_Q8_0, selected by Graph when kv_type == q8_0.
KV_Q8_SHADERS = attn_prep_q8 attn_split_q8 attn_prep_had attn_prep_q8_had

all: $(addprefix build/inkling2/,$(addsuffix .spv,$(INKLING2_SHADERS) $(KV_Q8_SHADERS)))

build/inkling2:
	mkdir -p $@

$(addprefix build/inkling2/,$(addsuffix .spv,$(INKLING2_SHADERS))): build/inkling2/%.spv: shaders/inkling2/%.comp shaders/inkling2/common.glsl shaders/inkling2/quant_blocks.glsl shaders/inkling2/quant_int.glsl | build/inkling2
	glslc --target-env=vulkan1.3 -O $< -o $@

build/inkling2/attn_prep_q8.spv: shaders/inkling2/attn_prep.comp shaders/inkling2/common.glsl shaders/inkling2/quant_blocks.glsl shaders/inkling2/quant_int.glsl | build/inkling2
	glslc --target-env=vulkan1.3 -O -DKV_Q8_0 $< -o $@

build/inkling2/attn_split_q8.spv: shaders/inkling2/attn_split.comp shaders/inkling2/common.glsl shaders/inkling2/quant_blocks.glsl shaders/inkling2/quant_int.glsl | build/inkling2
	glslc --target-env=vulkan1.3 -O -DKV_Q8_0 $< -o $@

build/inkling2/attn_prep_had.spv: shaders/inkling2/attn_prep.comp shaders/inkling2/common.glsl shaders/inkling2/quant_blocks.glsl shaders/inkling2/quant_int.glsl | build/inkling2
	glslc --target-env=vulkan1.3 -O -DHADAMARD $< -o $@

build/inkling2/attn_prep_q8_had.spv: shaders/inkling2/attn_prep.comp shaders/inkling2/common.glsl shaders/inkling2/quant_blocks.glsl shaders/inkling2/quant_int.glsl | build/inkling2
	glslc --target-env=vulkan1.3 -O -DKV_Q8_0 -DHADAMARD $< -o $@

# RDNA4/gfx12 builds of the accumulator-indexed cooperative-matrix kernels
# (-DRDNA4_ACC selects the measured gfx12 fragment layout, see
# rdna4-port-analysis.md §2b); graph.rb picks them when matrix_layout == 2.
RDNA4_WMMA = quant_matvec_wmma quant_matvec_list_wmma moe_gate_up_situ_wmma moe_down_wmma
all: $(addprefix build/inkling2/rdna4/,$(addsuffix .spv,$(RDNA4_WMMA)))
build/inkling2/rdna4/%.spv: shaders/inkling2/%.comp shaders/inkling2/common.glsl shaders/inkling2/quant_blocks.glsl shaders/inkling2/quant_int.glsl | build/inkling2
	@mkdir -p $(@D)
	glslc --target-env=vulkan1.3 -O -DRDNA4_ACC $< -o $@
