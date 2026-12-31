.DEFAULT_GOAL := all
.PHONY: all
CFLAGS ?= -O2 -Wall -Wextra

LLAMA_SRC = deps/llama.cpp

INKLING2_SHADERS = rmsnorm f32matvec quant_matvec conv mix control_apply router_topk situ \
    softcap fill_zero quantize_x quant_matvec_tiled f32matvec_tiled \
    attn_prep attn_split attn_combine f32matmul moe_plan moe_gate_up_situ moe_down \
    moe_gate_up_situ_wmma moe_down_wmma quant_matvec_list quant_matvec_list_wmma quant_matvec_wmma rmsnorm_q rmsnorm2 control_gf

all: $(addprefix build/inkling2/,$(addsuffix .spv,$(INKLING2_SHADERS)))

build/inkling2:
	mkdir -p $@

$(addprefix build/inkling2/,$(addsuffix .spv,$(INKLING2_SHADERS))): build/inkling2/%.spv: shaders/inkling2/%.comp shaders/inkling2/common.glsl shaders/inkling2/quant_blocks.glsl shaders/inkling2/quant_int.glsl | build/inkling2
	glslc --target-env=vulkan1.3 -O $< -o $@

# RDNA4/gfx12 builds of the accumulator-indexed cooperative-matrix kernels
# (-DRDNA4_ACC selects the measured gfx12 fragment layout, see
# rdna4-port-analysis.md §2b); graph.rb picks them when matrix_layout == 2.
RDNA4_WMMA = quant_matvec_wmma quant_matvec_list_wmma moe_gate_up_situ_wmma moe_down_wmma
all: $(addprefix build/inkling2/rdna4/,$(addsuffix .spv,$(RDNA4_WMMA)))
build/inkling2/rdna4/%.spv: shaders/inkling2/%.comp shaders/inkling2/common.glsl shaders/inkling2/quant_blocks.glsl shaders/inkling2/quant_int.glsl | build/inkling2
	@mkdir -p $(@D)
	glslc --target-env=vulkan1.3 -O -DRDNA4_ACC $< -o $@
