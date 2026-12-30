.DEFAULT_GOAL := all
.PHONY: all
CFLAGS ?= -O2 -Wall -Wextra

LLAMA_SRC = deps/llama.cpp

INKLING2_SHADERS = rmsnorm f32matvec quant_matvec l2clip conv mix control_apply router_topk situ \
    kv_store attn_scores attn_softmax attn_values sigmoid_mul add_scaled softcap fill_zero quantize_x quant_matvec_tiled f32matvec_tiled \
    attn_rows f32matmul moe_plan moe_gate_up_situ moe_down moe_combine quant_matvec_list rmsnorm_q rmsnorm2 control_gf

all: $(addprefix build/inkling2/,$(addsuffix .spv,$(INKLING2_SHADERS)))

build/inkling2:
	mkdir -p $@

$(addprefix build/inkling2/,$(addsuffix .spv,$(INKLING2_SHADERS))): build/inkling2/%.spv: shaders/inkling2/%.comp shaders/inkling2/common.glsl shaders/inkling2/quant_blocks.glsl shaders/inkling2/quant_int.glsl | build/inkling2
	glslc --target-env=vulkan1.3 -O $< -o $@
