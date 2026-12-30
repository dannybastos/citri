.DEFAULT_GOAL := all
.PHONY: all
CFLAGS ?= -O2 -Wall -Wextra

LLAMA_SRC = deps/llama.cpp

INKLING2_SHADERS = rmsnorm f32matvec quant_matvec l2clip conv mix control_apply router_topk situ \
    kv_store attn_scores attn_softmax attn_values sigmoid_mul add_scaled softcap fill_zero

all: $(addprefix build/inkling2/,$(addsuffix .spv,$(INKLING2_SHADERS)))

build/inkling2:
	mkdir -p $@

$(addprefix build/inkling2/,$(addsuffix .spv,$(INKLING2_SHADERS))): build/inkling2/%.spv: shaders/inkling2/%.comp shaders/inkling2/common.glsl | build/inkling2
	glslc --target-env=vulkan1.3 -O $< -o $@
