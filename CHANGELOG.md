# Changelog

## 0.1.0 — 2026-12-31

- Initial `citri-inkling2` gem for the `Inkling2` engine (Inkling-2-Mini on
  RDNA3/RDNA4 Radeons through Vulkan): presets `ista:iq3s`, `ista:iq3xxs`,
  `ista:q2kxl` and `ista:iq2s`; 28 core + 9 DSpark shaders; F16 and Q8_0 KV
  (`--kv-type`, Hadamard global); F2 batched prefill (up to 256, default 128);
  F3 WMMA/cooperative-matrix kernels with RDNA4 accumulator variants; DSpark
  speculative draft (`--draft`, `--draft-width`, `--draft-p-min`); vision
  (`--mmproj`/`ista:mmproj`, mtmd `inkling2v`); multi-slot resident conversations
  (`--parallel 1..4`, `slot:` in requests, `/slots/:id` save/restore).
- Requires `citri >= 0.2.2` (multi-slot PromptCache/OpenAI slot API).
- Installing the gem builds the native engine and fetches the pinned llama.cpp
  commit (`submodules.pin`); glslc, CMake, Vulkan headers/loader and Ruby >= 3.2
  are required.
