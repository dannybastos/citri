**Citron has become [Citri](https://github.com/kazuho/citri): a runtime, and engines that each run one model on one kind of hardware, distributed as RubyGems. This repository, Citron's original home, now maintains the engine for Qwen4 on the Radeon RX 7900 XTX (`Qwen4/RX7900XTX`). See [#29](https://github.com/kazuho/citri-qwen4-rx7900xtx/issues/29) for the migration.**

**Engines for other hardware, including macOS, are listed on the [Citri wiki](https://github.com/kazuho/citri/wiki).**

# Citri for Qwen4 on RX 7900 XTX

This engine is designed for long contexts and agentic work on a single Radeon RX 7900 XTX. It targets Qwen4-35B-A3B in the GSQ-RCO-IQ3_XXS quantization and defaults to a **256K-token context** (262,144 tokens shared by the prompt and response) on 24 GiB cards. Other RDNA3 cards and RDNA4 cards (such as the Radeon AI PRO R9700) are supported, provided that they have enough memory; on 16 GiB cards the context and prefill batch are sized automatically to fit.

At commit `595609a`, Citri achieved the following throughput (tokens/s) with 65,024-token prompts in its default 256K window.

| Workload | Prefill | Decode | Prefill (DFlash2) | Decode (DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| English | 4,568.3 | 178.02 | 4,565.9 | 232.34 |
| Python | 4,571.2 | 170.48 | 4,567.3 | 304.16 |

[Benchmark details, near-full-window results, comparisons with llama.cpp and Strata, and reproduction commands](benchmark.md)

This repository is the `Qwen4/RX7900XTX` engine of Citri. The `citri` command, its OpenAI-compatible server and the chat UI come from the [citri core repository](https://github.com/kazuho/citri).

## Install Using Gem

Installing the gem builds the engine. It needs Ruby 3.2 or later with its development headers, Git and Git LFS, CMake, GNU Make, C and C++ compilers with OpenMP, Vulkan headers and loader, `glslc` from shaderc 2025.2 or later, SPIR-V Tools and `unzip`.

```sh
gem install citri-qwen4-rx7900xtx
citri --engine Qwen4/RX7900XTX --listen
```

The gem brings in the `citri` gem and fetches the llama.cpp and LangFix commits it pins. `citri` then serves the OpenAI-compatible endpoint at `http://127.0.0.1:8080/v1` and the chat UI at `http://127.0.0.1:8080/`.

- The first start downloads the following into the Hugging Face cache, as llama.cpp does. Later starts reuse them, and offline starts use the cache.

  | Download | From |
  | --- | --- |
  | GSQ-RCO IQ3_XXS model (15.5 GB) and its shared Q8_0 n-gram table (21.8 GB) | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) |
  | DFlash2 drafter (BF16, 0.8 GB), gufo-org's conversion of [RadixArk's](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | [gufo-org](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF) |
  | Vision projector (BF16, 0.9 GB) | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) |

- `-m ista:iq3xxs` names this default and `-m ista:q4ks` selects the Q4_K_S model (20.9 GB). The engine links the n-gram table next to the first shard under the second shard's name, which the loaders look for. `-m FILE` runs a local GGUF instead: pass its first shard, and the engine finds the second in the same directory. [Unsloth's UD-IQ4_XS and UD-Q4_K_M files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) are also supported.
- DFlash2 speculative decoding and image input are on by default. `--disable-draft` and `--disable-vision` turn them off; `--draft FILE` and `--mmproj FILE` use local files.
- `--listen 9000` or `--listen HOST:PORT` choose another address; a port alone binds to loopback. The API accepts requests without authentication. Without `--listen`, the prompt on stdin is sent as one user message; the answer goes to stdout and the reasoning to stderr.
- Get the model ID from `GET /v1/models` and send messages to `POST /v1/chat/completions`.
- Reasoning defaults to `high`; `--reasoning off|low|high|xhigh` changes it. Sampling follows the [defaults recommended by Unsloth](https://unsloth.ai/docs/jp/moderu/qwen4), including temperature 1.0 with reasoning on and 0.7 with reasoning off.
- `citri --engine Qwen4/RX7900XTX --help` lists the engine's options.

## Building Manually

Build from a checkout with the tools above and Rake, using the `citri` gem for the command and the chat UI:

```sh
gem install citri
git clone https://github.com/kazuho/citri-qwen4-rx7900xtx.git
cd citri-qwen4-rx7900xtx
git submodule update --init
rake
citri -I lib --engine Qwen4/RX7900XTX --listen
```

`-I lib` adds this checkout to the launcher's load path. `rake test` runs the tests; with Minitest 6, first run `gem install minitest minitest-mock`. `bin/citri-engine` runs one generation in this engine directly and reports its timings, for benchmarks and profiling; it accepts the same model and sampling options, and `--raw-prompt` completes stdin verbatim. `rake gem` builds the gem from the checkout.

## Features

### DFlash2 Drafter

Speculative decoding with the DFlash2 drafter is on by default. The engine loads gufo-org's BF16 drafter as `llama-quantize --tensor-type 'selector_.*=bf16' … q8_0` would convert it, with its matrices in Q8_0 and its selector tables in BF16, so no conversion step is needed. `--disable-draft` turns it off, and `--draft FILE` uses a local BF16 or Q8_0 drafter.

### Images

Image input is on by default, with ISTA-DASLab's vision projector. Chat messages can include images as `image_url` parts with base64 data URLs. Citri encodes each image on the CPU with llama.cpp’s mtmd, which maps the projector (about 0.9 GB) from the file, so the system can reclaim its pages between images. `--disable-vision` turns it off, and `--mmproj FILE` uses a local projector.

### Fixing Language Mixtures

Use `--enable-langfix` to reduce unintended language switching in the answer. Citri skips the correction inside `<think>…</think>`. [Qwen4 LangFix](https://github.com/yi-sudo/qwen4-langfix)

### Raising the Reasoning Temperature
[@raspy135 reported](https://x.com/raspy135/status/2129447779777015836) that a higher temperature during reasoning improved Qwen4’s scores on GPQA Diamond and AIME 2024. Try `--reasoning-temperature 0.9 --temperature 0.6`.

### Three-pass Adapter

Download Jason Titus’s [three-pass adapter](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/1574631bdf25566d969a65292cc41234da4228c8/mlx/default_t3/loop_adapter_mlx.safetensors) and pass its path with `--looped /path/to/loop_adapter_mlx.safetensors`. DFlash2 works with the three-pass target as well.

### Command-line Mode

Without `--listen`, Citri reads a prompt from stdin, sends it as one user message, and writes the answer to stdout and any reasoning to stderr.

```sh
echo 'What is the purpose of HTTP caching?' | citri -e Qwen4/RX7900XTX
```

## RDNA4, 16 GiB cards and memory sizing

The engine accepts RDNA3 and RDNA4 Radeons by family (`RX 7`/`PRO W7`/`NAVI3`/`GFX11`, and `RX 9`/`R97`/`PRO R9`/`NAVI4`/`GFX12`), preferring a 7900 XTX, then another discrete GPU, then an integrated one. Matrix support is decided at runtime from `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`: RDNA4 qualifies for WMMA when it exposes 16×16×16 `f16→f32` and `s8→s32` shapes (gfx1201 does).

The kernels that index accumulator fragments by hand (`qwen4_dense_wmma` and its `_small`/`_backbone`/`_hc` variants, `qwen4_routed_wmma`, `qwen4_iq4_matrix_prompt`/`_q8`) are compiled as `-DRDNA4_ACC` variants for the gfx12 fragment layout (row `e + 8*(lane/16)` instead of `2*e + lane/16`; measured with `diagnostics/wmma-layout-probe`). `prompt_attention` and `qwen4_delta_wave` only load/store whole tiles, so the driver maps them on both layouts unchanged. `qwen4_scores_matrix` and the `qwen4_sparse_*` kernels hand-build A/B fragments at 16 elements/lane on gfx11 (8 on gfx12); until that port lands they use their scalar fallbacks on RDNA4. RDNA3 binaries stay byte-identical.

On cards with less than 24 GiB the engine detects total device-local VRAM before building graphs: an omitted `--context-size` selects the largest power-of-two context that fits with a 1 GiB reserve (e.g. 32,768 tokens with the drafter on 16 GiB), an explicit `--context-size` that does not fit fails early with the weights + KV accounting and a suggestion, and `Qwen4.prefill_batch` picks the largest power-of-two prompt batch (up to 4096, or 128 with `--looped`) whose layout fits (256–512 rows on 16 GiB; 4096 on 24 GiB). `CITRON_VRAM_BUDGET` (bytes) overrides the detected total for debugging and testing. On 24 GiB cards the previous 262,144-token / 4096-row choices are unchanged.

Environment knobs:

- `CITRON_FORCE_SCALAR=1` — route every dispatch to the scalar kernels (rollback/debug path; no matrix cores).
- `CITRON_PREFILL_BATCH=<N>` — cap the wide-prefill width (rounded down to a supported power of two; only ever lowers it). On a GPU that also drives the desktop, a long server prompt in one submission can exceed the amdgpu preemption window and trip a ring reset; `256` was confirmed stable on the R9700 with an agent-sized prompt.
- `CITRON_DFLASH2_WIDTH=<2|4|8>` and `CITRON_DFLASH2_CONFIDENCE=<0..1>` — served speculative width and cutoff.
- `CITRON_VRAM_BUDGET=<bytes>` — override the VRAM total used by the automatic sizing.

Hardware facts, measurements and the RDNA4 phase log are in [`rdna4-port-analysis.md`](rdna4-port-analysis.md) and [`R9700-PLAN.md`](R9700-PLAN.md); the 16 GiB RX 7800 XT plan is [`RX7800XT-PLAN.md`](RX7800XT-PLAN.md). Build with `rake compile`; it also emits `build/rdna4/` and `build/workspace/rdna4/`.

### Serving on RDNA4 (Radeon AI PRO R9700)

On the 32 GiB R9700 the operations launcher (`~/iaEngines/ops/citri-ops/serve-qwen4.sh`)
runs the engine as a single sequence (`parallel = 1`, one slot) with an explicit
**512K-token context** (`CTX=524288`, i.e. 1 × 512K), DFlash2 width 4 and
`CITRON_PREFILL_BATCH=256`, leaving headroom for the desktop. `CTX=auto` falls back
to the engine's automatic 262,144-token sizing; `CTX=1048576` also fits with the
drafter (about 26 GiB), but 512K is the default operational window. The engine has
no multi-slot support yet: `parallel` is fixed at 1 and `/slots` exposes one slot.

### Vulkan queue selection

When the device exposes a compute-only queue family (no `VK_QUEUE_GRAPHICS_BIT`),
the engine uses it for inference, falling back to a graphics-capable compute family
only if none exists. On RADV this places inference on the dedicated compute rings
instead of the graphics queue shared with the desktop compositor, avoiding desktop
stutter while prompt processing or decoding. Sparse binding is preserved when the
device needs it for the K/V regions.

## Frequently Asked Questions

### Any plan to support other models or video cards?

No. But you can fork the repository and have an AI agent adjust the code. Forks are listed on the [Citri wiki](https://github.com/kazuho/citri/wiki).

Citri takes a minimalist approach. It is easy for the agents to vibe code support for new models or GLSL shaders optimized for each deployment.
