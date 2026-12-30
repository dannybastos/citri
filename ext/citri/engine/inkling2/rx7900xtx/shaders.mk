.DEFAULT_GOAL := all
.PHONY: all

# Inkling2 shaders are added with the native kernels; the build target exists
# from the first milestone so rake compile covers every engine.
LLAMA_SRC = deps/llama.cpp
all:
