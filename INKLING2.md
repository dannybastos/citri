# Inkling2 — motor Citri para Inkling-2-Mini em Radeons RDNA3/RDNA4

Documento de contexto da sessão que criou o motor `Citri::Engine::Inkling2`
neste repositório, e guia de referência para adicionar novos modelos ao
mesmo esquema. Escrito em 30/12/2026. Repositório:
`/home/deck/iaEngines/citri`, branch **`inkling2-engine`** (criada a partir de
`rdna4-rx7800xt-port` / HEAD `2d2bd2b`).

## 1. Estado atual (resumo executivo)

- Motor `Citri::Engine::Inkling2` (`-e Inkling2`), gem **`citri-inkling2`**,
  rodando **Inkling-2-Mini** nos GGUF GSQ-RCO da DASLab em Vulkan/RDNA3/RDNA4,
  com entrada `lib/citri/engine/inkling2/engine.rb` e implementação interna em
  `lib/citri/engine/inkling2/rx7900xtx/`.
- Pipeline nativo completo de **decode de 1 token** (embedding na CPU, 24
  camadas físicas com loop 6..18 ×3 = 48 slots, atenção SWA/global com viés
  relativo/short-conv/sink, MoE 128 experts top-8 com SITU, controle do loop,
  mistura de blocos de atenção-residual, softcap final), KV em **F16**, todas
  as 14 quantizações dos 4 presets + F16/BF16.
- Geração/servidor/CLI integrados ao core `Citri::OpenAI`:
  template Jinja nativo, raciocínio por blocos, tool calls, sampling,
  `finish_reason`, `MemoryBudget` automático (default 262 144 tokens).
- **Prompt/session cache** (fase F1): `PromptCache < Citri::PromptCache`
  integrado (reuso de prefixo, checkpoints, `POST /slots` save/restore), com
  transferência do K/V global e snapshot do estado (rings SWA + short-conv).
- **Prefill em lote** (fase F2): lotes de potência de dois até 128 linhas
  (`CITRON_PREFILL_BATCH`) com kernels multi-linha (matvec/atenção/MoE
  agrupado/rmsnorm/conv/...), links device→device entre grupos e uma
  submissão por encadeamento; paridade de top-1 com o decode validada (ver
  §8/§13).
- **Kernels otimizados** (fase F3, em andamento): caminho inteiro
  (`dp4a`) com ativação Q8 por chunk de 32 colunas para os 13 tipos
  quantizados (`quant_int.glsl`), MoE agrupado também no decode, reduções por
  `subgroupClusteredAdd/Max/Min` e 256 threads nos kernels pequenos.
  No R9700 com o IQ3_S: prefill **245 tok/s** (421 tokens, batch 128) e decode
  **25,9 tok/s** (38,6 ms/token); ver §8/§13.
- **Validado** contra `reference-logits` do llama.cpp (CPU) em dois modelos:
  `ggml-org/Inkling-2-Mini-GGUF` (IQ4_NL local) e **DASLab IQ3_S** (preset
  default), com top-1 idêntico nos 5 tokens testados.
- Shaders **sem WMMA/cooperative matrix** ainda (F3 em aberto): o gargalo
  atual é a decodificação por chunk + dp4a (~40–90 instr por 32 pesos) e o
  número de dispatches (~2200 por passe de 128 linhas).
- Commits da sessão (branch `inkling2-engine`):
  1. `af2aad4` — layout `<modelo>/engine.rb`, gems escopadas, `ext/citri/common/`
  2. `5bd92bd` — Inkling2 M0: GGUF/model, tokenizer, template/parser (42 fixtures)
  3. `2e41a4d` — Inkling2 M1–M3: decode nativo ponta a ponta
  4. `60ece9e` — Inkling2 M4–M5: geração, F16 KV, auto-sizing, 14 quantizações
  5. `5c42038` — matvec tiled com dot inteiro, BF16/F16, router paralelo, README
  6. `6048016` — `INKLING2.md` com o contexto da sessão e o guia de novos modelos
  (F1) — prompt/session cache do core integrado (ver §13)
  7. `ab66247` — F1: prompt/session cache
  8. `96d07ea` — F2: prefill em lote (potências de dois até 128 linhas)
  9. `b920868` — profiling por kernel (timestamps por dispatch) + HANDOFF.md
  10. `320b4e9` — F3: caminho inteiro (dp4a) + ativação Q8 por chunk (13 tipos)
  11. `8b18b96` — F3: rmsnorm/mix/f32matvec_tiled 256 threads + subgroup reduce
  12. `d4ea844` — F3: MoE agrupado no decode + subgroup reduce nas reduções
  13. `d827af8` — F3: router_topk com subgroup + f32matvec_tiled (linha × tile)

## 2. Ambiente e hardware usado

- GPU: **AMD Radeon AI PRO R9700** 32 GiB (RADV, GFX1201/RDNA4, Mesa 26.3.3),
  `/dev/dri/renderD128`; `maxStorageBufferRange = 0xffffffff` (4 GiB por buffer).
- CPU/RAM: 16 núcleos, 62 GiB RAM; Ruby 4.0.10 (asdf); cmake, glslc, Vulkan
  loader presentes.
- `queue_preemption_timeout_ms = 9000` no amdgpu: submissão muito longa pode
  causar reset de anel (`comp_1.0.1 timeout`). Histórico de resets desta sessão
  foi causado por bug de shader (posição lida como offset de arena, ver §9),
  não pelo tempo em si.
- `src/compute.c` já usa fila **compute-only** quando disponível (fix recente do
  Qwen4) e fila compartilhada entre os grupos via `parent`.
- Modelos locais:
  - `~/iaModels/citron/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (10,5 GB, DASLab,
    preset default `ista:iq3s`; movido de `build/inkling2-ref/`).
  - `~/iaModels/llama.cpp/models--ggml-org--Inkling-2-Mini-GGUF/snapshots/e8a2cecf0e78914f07cc27b9be711a9b2c7561d9/Inkling-2-Mini-IQ4_NL.gguf`
    (17,6 GB, mesma arquitetura, usado no desenvolvimento).
  - Artefatos de desenvolvimento não versionados em `build/` (ver §8).

## 3. Decisões de design acordadas

- Hardware: mesma família do repo (RDNA3/RDNA4 Vulkan, detecção de VRAM).
- Código: mesmo repositório, novo módulo/gem (`citri-inkling2`), core e
  `deps/llama.cpp` compartilhados. Layout migrado para
  `lib/citri/engine/<modelo>/engine.rb` para os dois motores, com fallback no
  launcher para o layout antigo e para `-e Qwen4/RX7900XTX`.
- Estratégia: kernels Vulkan/GLSL **próprios desde o início** (sem embrulhar o
  backend Vulkan do llama.cpp para inferência; llama.cpp só como referência e
  para vocabulário/mtmd).
- v1: texto + servidor OpenAI + reasoning effort + template completo (tools
  incluídas); DSpark (speculative), visão (`mmproj`) e KV Q8_0 para 1M ficam
  para fase 2.
- Presets: `ista:iq3s` (default), `ista:iq3xxs`, `ista:q2kxl`, `ista:iq2s`,
  baixados da DASLab; compatível com GGUF local em `-m FILE`.
- Contexto: KV F16, auto-sizing; default 262 144 quando couber, override até o
  máximo; 1M no R9700 só com KV Q8_0 (fase 2).
- Quantizações: todas as 14 dos 4 presets nativas na v1 (implementadas e
  validadas contra ggml).
- Template nativo fiel ao Jinja embutido no GGUF; sampling default do próprio
  GGUF (`general.sampling.*`: temp 1.0, top_p 1.0, top_k 50, min_p 0.0).
- Critério de pronto: logits/greedy paritários com `reference-logits` do
  llama.cpp, benchmarks documentados, testes Ruby, sem regressão de VRAM.
- Ordem de bring-up: decode de 1 token ponta-a-ponta primeiro, com checkers por
  operador; prefill em lote e WMMA/otimização depois.
- Pin de `deps/llama.cpp`: mantido (fork kazuho/llama.cpp, worktree já contém
  `inkling2_loop`, DSpark e mtmd; submodule desinicializado no disco, gitlink
  `60fe89e00b99728ff0d25c3cf578043313f35a4d`).

## 4. Arquitetura do Inkling-2-Mini (fatos do GGUF/llama.cpp)

Fonte: `deps/llama.cpp/src/models/inkling2.cpp`, `inkling2-loop.cpp`,
`conversion/inkling2.py`, `common/parsers/inkling.cpp`, `tests/test-chat.cpp`,
cards da DASLab/Thinking Machines. Compatível com todas as versões GSQ-RCO
(0..2 GB variando tipo de quant por tensor) e com o IQ4_NL do ggml-org.

### Metadados (`general.architecture = inkling2_loop`)
- hidden `embedding_length=2304`, `block_count=24`, `context_length=1048576`,
  `vocab_size=201024`, `vocab_size_unpadded=200058`.
- Atenção: 24 Q heads / 8 KV heads (GQA, head_dim 128), `sliding_window=1024`,
  `sliding_window_pattern` bool[24]: SWA em 20 camadas físicas, **global** em
  `5, 11, 17, 23`; sem RoPE (`rope.dimension_count=0`).
- Bias relativo: `attention.relative_length=16`, `relative_extent=1024`,
  `relative_clip=8.0`; `qk_clip=22.6274166`; `log_scale_floor=8192`,
  `log_scale_alpha=0.1`.
- Loop: `loop.start=6`, `loop.end=18`, `loop.count=3`, `loop.gate_rank=64`,
  `loop.varying=0` → `slot_physical_layers = [0..23] + [6..17] + [6..17]` (48
  slots; globais em `5,11,17,23,29,35,41,47`).
- MoE: `expert_count=128`, `expert_used_count=8`, `expert_feed_forward_length=1152`,
  `expert_weights_scale=8.0`, `activation.situ_beta=4.0`,
  `activation.situ_linear_beta=25.0`, `final_logit_softcapping=30.0`,
  `attn_res.block_size=6`, `shortconv.l_cache=4`,
  `attention.layer_norm_rms_epsilon≈1e-6`, `attention.key/value_length=128`.
- Tokenizer: GPT2/inkling2, `eos_token_id=200006` (`<|content_model_end_sampling|>`),
  `padding_token_id=199999`, sem BOS; `tokenizer.chat_template` embutido.

### Tokens especiais (base comum entre os presets; confirmar no GGUF)
`200000 <|message_user|>`, `200001 <|message_model|>`, `200002 <|message_system|>`,
`200003 <|message_tool|>`, `200004 <|content_text|>`, `200005 <|content_image|>`,
`200006 <|content_model_end_sampling|>` (EOS/EOT), `200008 <|content_thinking|>`,
`200010 <|end_message|>`, `200022 <|content_tool_error|>`,
`200024 <|content_xml|>`, `200049 <|content_invoke_tool_json|>`,
`200057 <|content_invoke_tool_text|>`. EOG: `199999` e `200006`.

### Tensores (704 no IQ4_NL; 57 BF16 no IQ3_S)
- Não-bloco: `token_embd.weight` [2304,201024] BF16/Q8_0 (fica na RAM),
  `token_embd_norm.weight` F32, `output.weight` [2304,201024] quantizado,
  `output_norm.weight` F32, `output_res_query.weight` F32.
- Por camada física `blk.N.*` (N=0..23): `attn_q`, `attn_k`, `attn_v`,
  `attn_output`, `attn_gate`, `attn_q_clip` [128,24], `attn_sink_proj` [2304,24],
  `attn_rel` [2304,384], `attn_rel_bias` [16,1024], `attn_rel_clip` [16,24],
  `attn_k_conv`/`attn_v_conv` [4,1024], `attn_post_conv`/`ffn_post_conv` [4,2304],
  `ffn_norm`, `ffn_gate_inp` F32 [2304,128], `exp_probs_b.bias` F32 [128],
  `ffn_gate_up_exps` [2304,2304,128], `ffn_down_exps` [1152,2304,128].
- SWA: `attn_norm` [2304]. Globais (5,11,17,23): `attn_q_inp_norm`,
  `attn_k_inp_norm`, `attn_v_inp_norm`, `attn_k_conv_proj`/`attn_v_conv_proj`
  [2304,32] em vez de `attn_norm`. `attn_res_query` em N>0 ([2304,1] SWA ou
  [2304,3] global); `ffn_res_query` [2304] em todas.
- Só nas camadas core 6..17: `loop_msg_query.weight` [2304,4] F32 e, para
  ctrl ∈ {q,k,v,ffn}: `loop_<ctrl>_ctrl_down.weight` [4608,64],
  `loop_<ctrl>_ctrl_gain.weight` [64,2304], `loop_<ctrl>_ctrl_forget.weight`
  [64,2304] (todos F32).
- No build DASLab IQ3_S, `attn_rel`, `attn_sink_proj`, `attn_k/v_conv_proj` e o
  embedding podem vir em **BF16**; o resto dos matmuls usa os 14 tipos GGUF
  (`IQ1_S`, `IQ1_M`, `IQ2_XXS/XS/S`, `IQ3_XXS/S`, `Q2_0`, `IQ4_NL`, `IQ4_XS`,
  `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`), com `ffn_down_exps` restrito a `Q2_0`/`IQ4_NL`
  (colunas 1152 não divisíveis por 256) e `ffn_gate_up_exps` em 256-block/types
  baixos.

### Operações por camada (ordem exata em `inkling2.cpp`)
1. `inpSA = cur`.
2. Mistura de entrada de atenção (`attn_res_query` em N>0): `mix(blocks, cur,
   query)` = estados normalizados RMS (eps 1e-6) de `[blocks…, cur]`, scores
   `dot/√2304`, softmax, soma ponderada; 1 query (SWA) ou 3 (Q,K,V) nas globais.
3. Em passes 2/3 (loop): `messages = mix([b12_prevpass, out_prevpass],
   loop_msg_query)` (4 queries); para q/k/v/ffn:
   `control(cur,msg,ctrl)`: `rms_norm(cur)` e `rms_norm(msg)` concatenados (4608),
   `down` (4608→64), `gain=tanh(gain@r)`, `forget=tanh(forget@r)`,
   `out = (1-forget)*cur + gain*msg`.
4. Normas: SWA uma `attn_norm` (3 entradas iguais; distintas se loop);
   globais `attn_q/k/v_inp_norm` separadas.
5. Projeções `wq,wk,wv,wo,attn_gate,attn_sink_proj,attn_rel`.
6. Short-conv causal k=4 em K e V (estado por slot, 3 amostras de histórico
   por canal; pesos `[4,canal]`, taps dinâmicos para camadas globais vindos de
   `attn_k/v_conv_proj` [2304,32] → `lag + head*4`; saída
   `(cur + conv)×1/√( (dyn?2:1)*4+1 )` = 1/√5 SWA ou 1/3 global).
7. Clips L2: Q (`attn_q_clip`, limiar `qk_clip`), K (sem escala, `qk_clip`),
   V (RMSNorm sem peso por head 128), R (`attn_rel_clip`, `relative_clip`).
   Em globais `Qcur*=tau`, `Rcur*=tau`, com
   `tau = 1 + alpha*ln(max(1,(pos+1)/floor))` (1 para pos<8192).
8. Atenção: score = `dot(q_h,k_kvh)/√128 + Σ_r rel_bias[d,r]*Rcur[h,r] - sink_h`
   para distância `d<1024` (senão só `-sink_h`); softmax com sink logit 0
   extra (`denom += exp(-max)`); GQA `kvh=h/3`; SWA últimas 1024 posições em
   ring buffer, globais todas as posições.
9. `attn_out * sigmoid(attn_gate)`, projeção `wo`, short-conv `attn_post_conv`
   (offset de canais 2048).
10. Residual por blocos: se `ip % 6 == 0` empilha `inpSA` em `blocks` e **não**
    soma residual; senão `cur = inpSA + attn_out`.
11. FFN: `ffn_in = mix(blocks+cur, ffn_res_query)` (e `control` se loop),
    `ffn_norm` RMSNorm, router `ffn_gate_inp` → `sigmoid` (seleção usa
    `probs + exp_probs_b`), top-8, pesos `probs/(sum+1e-20)*8.0`;
    por expert: `gate_up` [2304], SITU nas metades gate/up
    (`β*tanh(g/β)*sigmoid(g) * lb*tanh(u/lb)`), `down` [2304], soma ponderada.
12. Short-conv `ffn_post_conv` (offset 4352); `cur = ffn_inp + ffn_conv`.
13. Saída: `mix(blocks+cur, output_res_query)`, `output_norm`, `output.weight`
    (200 058 linhas), softcap `30*tanh(x/30)`.
14. Loop: passes 1/2 reiniciam de `cur` após camada 5 e `blocks=[b0]`; cada
    passe usa novos KV slots (24..35, 36..47); `bank` do msg mix é
    `blocks` do passe anterior após o primeiro bloco extra (`[b12_prev]`) e
    `bank_out` é a saída do passe anterior (`h17_prev`); `b6 = h0(prelude)`.

### Template/chat
- Jinja embutido (cópia de referência em
  `deps/llama.cpp/models/templates/thinkingmachines-Inkling-2-Small.jinja`).
- Esforço: `none:0.0, minimal:0.1, low:0.2, medium:0.7, high:0.9 (default),
  xhigh:0.99, max:0.99`; numérico em `[0.0, 0.99]`; bloco
  `<|message_system|><|content_text|>Thinking effort level: <num><|end_message|>`.
- Ferramentas: `<|message_system|>tool_declare<|content_xml|>[JSON]<|end_message|>`;
  chamada de modelo: `<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>`;
  texto: `<|message_model|><|content_text|>…<|end_message|>`; raciocínio:
  `<|content_thinking|>…<|end_message|>`; fim de turno do assistente:
  `<|content_model_end_sampling|>`.
- `sampling.rb` usa formatação numérica/floats compatível com minja
  (`template_json.rb`; JSON cru UTF-8, floats estilo Python).

## 5. Estrutura do repositório (o que foi criado/movido)

```
lib/citri/launcher.rb                          # carrega engine/<modelo>/engine.rb (+fallback)
lib/citri/engine/qwen4/engine.rb               # antes rx7900xtx.rb; Citri::Engine::Qwen4 (fachada)
lib/citri/engine/qwen4/rx7900xtx/*.rb
lib/citri/engine/inkling2/engine.rb            # entrada Citri::Engine::Inkling2
lib/citri/engine/inkling2/rx7900xtx/
  base.rb gguf.rb model.rb template_json.rb sampling.rb chat.rb
  models.rb memory_budget.rb weights.rb compute.rb graph.rb target.rb
  prompt_cache.rb native.rb
ext/citri/common/                              # bindings genéricos: bindings.h buffer.c compute.c weights.c
                                               # vocab.c vision.c iq-tables.c
ext/citri/engine/qwen4/rx7900xtx/              # bindings.c (só Init), CMakeLists, extconf, shaders.mk, ...
ext/citri/engine/inkling2/rx7900xtx/           # bindings.c, CMakeLists.txt, extconf.rb, shaders.mk
shaders/inkling2/                              # 26 shaders .comp + common.glsl + quant_blocks.glsl
                                               # (+ attn_rows, f32matmul, moe_plan/gate_up_situ/down/combine)
diagnostics/jinja-render.cpp                   # renderer de template via minja (llama.cpp)
diagnostics/gen-inkling2-chat-fixtures.rb
diagnostics/inkling2-logits                    # MODEL.gguf TOKENS.bin > LOGITS.f32
test/launcher_test.rb                          # +Inkling2 e fallback
test/inkling2_{chat,generation,gguf,prefill,prompt_cache,sampling,tokenizer}_test.rb
test/fixtures/inkling2_chat.json               # 42 fixtures geradas pelo minja
citri-inkling2.gemspec  citri.gemspec  citri-qwen4-rx7900xtx.gemspec  Rakefile  .gitignore
README.md                                      # seção Inkling2
```

- `citri.gemspec` exclui `lib/citri/engine/**`; cada gem de motor inclui apenas
  seu `lib/citri/engine/<modelo>/**/*.rb`, `ext/...`, `ext/citri/common/**/*`,
  `src/**/*`, `shaders/**/*` (a gem Inkling2 inclui `shaders/inkling2/**/*`).
- `Rakefile`: `ENGINE_EXTS` mapeia
  `ext/citri/engine/{qwen4,inkling2}/rx7900xtx` → builds
  `build/citri-native` / `build/citri-native-inkling2` e targets CMake
  `citri_qwen4_rx7900xtx` / `citri_inkling2_rx7900xtx`; `rake native` e
  `rake shaders` compilam os motores presentes; `rake gem` gera
  `submodules.pin` em cada ext e constrói `citri-*.gemspec`.
- `ext/citri/common` é compartilhado compilado dentro de cada `.so`; cada motor
  tem apenas `bindings.c` com `Init_citri_<modelo>_<hw>` chamando
  `citri_init_buffer/compute/weights/vocab/vision`. `iq-tables.bin` é gerado de
  `ext/citri/common/iq-tables.c` (6 grids: offsets em words: iq2xxs 0, iq3s 512,
  iq3xxs 1024, iq2s 1280, iq2xs 3328, iq1s 4352; total 8448 words).

## 6. Grafo de decode (`lib/citri/engine/inkling2/rx7900xtx/graph.rb`)

### Grupos e arenas (< 4 GiB cada, `parent` compartilha VkDevice/queue)
| grupo | camadas físicas | slots por passe | passes/schedules | global slots |
| --- | --- | --- | --- | --- |
| `@pre_a` | 0..4 | 0..4 | 1 | 0 |
| `@pre_b` | 5 | 5 | 1 | 1 |
| `@core_a1` | 6..8 | 6..8, 24..26, 36..38 | 3 | 0 |
| `@core_a2` | 9..10 | 9..10, 27..28, 39..40 | 3 | 0 |
| `@core_a3` | 11 | 11, 29, 41 | 3 | 3 |
| `@core_b1` | 12..14 | 12..14, 30..32, 42..44 | 3 | 0 |
| `@core_b2` | 15..16 | 15..16, 33..34, 45..46 | 3 | 0 |
| `@core_b3` | 17 | 17, 35, 47 | 3 | 3 |
| `@suffix1` | 18..19 | 18..19 | 1 | 0 |
| `@suffix2` | 20..21 | 20..21 | 1 | 0 |
| `@suffix3` | 22..23 | 22..23 | 1 | 1 |
| `@head` | — | — | 1 | 0 |

Motivo da divisão: cada arena tem pesos + KV F16 + estado conv + scratch e deve
caber em `0xffffffff` bytes; grupos com camada global (3 slots globais, ex. 11 e
17) ficam sozinhos para deixar espaço ao KV em 262k. O fallback de 32 GiB usa
`MemoryBudget` para escolher `context_size`; local IQ3_S: pesos 9,77 GiB,
`max_capacity=306171`, default 262144 (local IQ4_NL 17,12 GB → max 295940).

### Layout de slots/caches
- KV F16 por slot e posição: `N_KV=1024` words = 4 KiB (K 1024 halfs + V 1024
  halfs; words [0..511]=K pares, [512..1023]=V pares). SWA: ring de 1024
  posições; global: `capacity` posições lineares.
- Conv state por slot: `3 slices × 6656 F32` words (histórico das 3 entradas
  anteriores por canal; offsets de canais: K=0 (1024), V=1024 (1024),
  attn_post=2048 (2304), ffn_post=4352 (2304)).
- Inputs (slots fixos copiados host→device em cada run): `hidden`, `b0`, `b6`,
  `b12`, `b18`, `bank`, `passout` (2304 words cada), `pos` e `tau` (1 word).
- SAÍDA: `hidden` (2304 words) nos grupos de camada, `logits` (200058 words) no
  head.
- Tabelas de quantização: `build/iq-tables.bin` carregado em cada arena
  (`@tables_offset`).
- Schedules: modo 0 = passe 0 (ou único); modos 1/2 = passes 1/2 com loop
  control (somente grupos core); modo 3 = `reset_state!` (`fill_zero` no conv
  state; chamado no início de cada requisição em `complete`).
- (O scratch de scores do antigo `attn_scores` não existe mais; `attn_rows`
  usa só shared interno.)
  (`24 × max(1024, capacity)` words).
- Gravação: `Compute.create` com 1º shader, `add_kernel` para os demais →
  índice em `@kernels`; pesos/tabelas carregados no buffer host mapeado →
  `Compute.upload` → `Compute.compact_staging` (mantém só ranges de input/output
  + capturas) → `record_schedule` (`inputs` + dispatches + `output` + `finish`).
- Execução: `Compute.run_chain([ctx], 1, mode)` por grupo; Ruby copia vetores
  (9 KiB) entre grupos e conduz o loop:
  prelude `pre_a→pre_b`; 3 passes `a1→a2→a3→b1→b2→b3`; sufixo `s1→s2→s3`;
  head. `bank`/`passout` do passe p>0 = `b12_prev` (saída de a3) e `out_prev`
  (saída de b3) do passe anterior; `b6 = h0` (saída do prelude).
- Marks de captura opcionais (`CITRI_INK_CAPTURE=nome1,nome2`):
  `Qcur-<slot>`, `Kcur-<slot>`, `Vcur-<slot>`, `Rcur-<slot>`,
  `attn_out-<slot>`, `ffn_inp-<slot>`, `ffn_moe_logits-<slot>`,
  `ffn_moe_out-<slot>`, `ffn_out-<slot>`, `l_out-<slot>`, `result_norm`,
  `result_output` (este último não é copiado por coincidir com a saída).

### Shaders (`shaders/inkling2/`)
- `common.glsl`: leitura byte/word/half/f32 da arena.
- `quant_blocks.glsl`: decodificadores escalares F32 dos 14 tipos GGUF +
  F16/BF16 (caminho de fallback: `qx == 0`, tipos sem caminho inteiro e
  `CITRON_SCALAR=1`), helpers de grid/iq4/ksigns.
- `quant_int.glsl` (F3): decodificadores **inteiros por chunk de 32 elementos**
  para os 13 tipos quantizados (Q8_0, IQ4_NL, Q2_0, Q4_K, Q5_K, Q6_K, IQ4_XS,
  IQ1_S, IQ2_XXS/XS/S, IQ3_XXS/S): `load_chunk(qtype, base, c, Chunk)` devolve
  `c0..c7` (32 int8 empacotados), `f` (multiplicadores lo/hi) e `m` (termo de
  `bsum`); `chunk_dot(ch, qxbase)` faz 8 `dotPacked4x8EXT` contra o registro
  Q8_0 de ativação. Os códigos são escalares nomeados (sem array: ver lição 18).
  Tabelas de grid: iq2xxs @0, iq3s @2048 (512×4 B), iq3xxs @4096 (256×4 B),
  iq2s @5120, iq2xs @13312, iq1s @17408.
- `quantize_x.comp`: quantiza ativação F32 em **registros Q8_0 de 10 words por
  32 colunas**: `[d float][8 words int8][bsum int32]` (o `bsum` é a soma
  assinada dos 32 quants, usada pelos tipos com mínimo/delta).
- `quant_matvec_tiled.comp` (1 workgroup/linha, **64 threads dividem os chunks
  de 32 colunas** — todos os tipos têm `cols/32` chunks, não só 9 blocos de
  256; com `batch > 1`, tiles de 16 linhas e o chunk de peso decodificado 1×
  por tile) e `quant_matvec.comp` (full-row: 1 thread/linha; só fallback
  escalar — no caminho inteiro o tiled é 4,6× mais rápido no head de 201k
  linhas). `fast_quant?` = todos os tipos de `INT_TYPES` (13), desligável com
  `CITRON_SCALAR=1` (volta ao caminho escalar F32, bit-idêntico ao baseline).
- `f32matvec.comp` / `f32matvec_tiled.comp` / `f32matmul.comp`: F32. O tiled
  usa 256 threads (8 waves) + `subgroupClusteredAdd`, grade `rows ×
  ceil(batch/16)` (1 WG por linha × tile de 16 tokens) e serve também as
  matrizes 2304×64 (controles de loop) que antes caíam no `f32matmul` full-row
  (0,235 → 0,031 ms em 2304×64 batch 16). `f32matmul` fica só para linhas >
  4096.
- `attn_split.comp` + `attn_combine.comp` (atenção em splits de 256 chaves:
  parciais `(m, l, acc)` por (linha, head, split) e combine log-sum-exp com o
  gate + Q8), `attn_prep.comp` (3 L2 clips + RMSNorm do v + gravação do anel
  K/V F16 numa grade linhas × 64 tarefas), `moe_plan.comp`,
  `moe_gate_up_situ.comp`, `moe_down.comp`, `moe_combine.comp` (MoE agrupado
  por expert). `moe_gate_up_situ`
  e `moe_down` têm também o **caminho decode** (qx != 0 e `stride == 1`): grade
  = linha × slot de job (`ids` no lugar de `order`, sem `moe_plan`) e uma única
  redução por `subgroupClusteredAdd`; o caminho em lote usa a mesma redução por
  subgroup por tile de jobs (no lugar da árvore de 6 rodadas de barreira).
- `rmsnorm.comp` (e o antigo `l2clip.comp`, agora dentro de `attn_prep`),
  `conv.comp` (short-conv com taps dinâmicos + atualização do estado + soma do
  residual opcional `addv`), `mix.comp` (atenção sobre blocos de residual/loop;
  256 threads + `subgroupClusteredAdd` por estado, laço de elementos por fora
  desenrolado 2x), `control_apply.comp`, `router_topk.comp` (sigmoid/bias,
  top-8 com `subgroupClusteredMax`/`Min` em vez de varredura serial;
  normalização ×8), `situ.comp`, `softcap.comp`, `fill_zero.comp`,
  `rmsnorm_q.comp` (norma + Q8 com um bloco por cluster de 32 lanes),
  `rmsnorm2.comp` (norma dupla cur/msg do loop control), `control_gf.comp`
  (gain/forget/apply fundidos), `quant_matvec_list.comp` (multi-matvec das
  projeções de atenção). Removidos: `attn_scores/attn_softmax/attn_values`
  (o `attn_rows` os substituiu), e depois `attn_rows`, `l2clip`, `kv_store`,
  `sigmoid_mul`, `sigmoid_mul_q`, `add_scaled` e `moe_combine` (fundidos em
  `attn_split` + `attn_combine`, `attn_prep`, `conv` e
  `moe_gate_up_situ_wmma`/`moe_down_wmma`).
- **WMMA (cooperative matrix 16×16×16 int8)** — `quant_matvec_wmma.comp`,
  `quant_matvec_list_wmma.comp`, `moe_gate_up_situ_wmma.comp`,
  `moe_down_wmma.comp`: 256 threads (8 subgrupos wave32) = 64 linhas de
  saída × 32 tokens, 2–4 chunks por estágio decodificados em shared com
  `load_chunk`, 2 `coopMatMulAdd` por chunk (16 colunas baixas/altas) e a
  escala `dx*(f.x*lo + f.y*hi - m*bsum)` no epílogo. Layout do acumulador
  por geração (`-DRDNA4_ACC` para gfx12; builds em `build/inkling2/rdna4/`,
  seleção por `Compute.probe_matrix_layout`: 0 nenhum/1 RDNA3/2 RDNA4,
  `CITRON_FORCE_SCALAR=1` desliga). Registrados com
  `Compute.add_matrix_kernel` (wave32 obrigatório). No lote; o decode e o
  fallback escalar/F16/BF16 seguem nos kernels por chunk (28 shaders no
  total, 4 deles com variante rdna4).
- `quantize_x` é emitido sob demanda por `matvec`/`emit_expert` e cacheado por
  offset de x dentro de um schedule (nunca reutilizado para `act` do MoE, que
  muda por expert).
- `shaders/inkling2/shaders.mk` em `ext/citri/engine/inkling2/rx7900xtx/`
  compila tudo para `build/inkling2/*.spv` (dependência de `common.glsl`,
  `quant_blocks.glsl` e `quant_int.glsl`).

### Prompt/session cache (F1, `target.rb` + `prompt_cache.rb`)

O estado persistente por token é pequeno e vive nos grupos, então o cache do
core (`Citri::PromptCache`) é alimentado por dois canais:

- **Estado (`snapshot_state`/`restore_state`)**: tudo o que não é indexado por
  posição — os rings SWA (40 slots × 1024 posições × 4 KiB = 160 MiB) e o
  histórico de short-conv (48 slots × 3 fatias × 6656 canais × 4 B ≈ 3,66 MiB),
  total **163,7 MiB por checkpoint**. Cada grupo com estado registra
  `STATE_OUT`/`STATE_IN` (`Compute.record_state_transfers`) e mantém os ranges
  de estado + um scratch de K/V de 1 Mi palavras (4 MiB) mapeados no staging
  após `compact_staging`. `restore_state(nil)` zera o estado (conversa nova).
- **K/V (`kv_bytes`/`transfer_kv`)**: só os 8 slots globais (lineares);
  `kv_bytes(n) = 8 × n × 4096` B (32 KiB/token). `transfer_kv(n, kv,
  stored_tokens = nil, from: 0)` copia, por slot, `(n-from) × 4 KiB` entre o
  device e `kv` — array de 8 strings (RAM, uma por slot) ou arquivo de sessão
  (cada slot ocupa seu prefixo inteiro em sequência, como o `SessionFile` lê).
  A cópia usa `Compute.transfer_kv` em chunks de 4 MiB pelo scratch do grupo.
- `Target` (`target.rb`) embrulha o `Graph` para o cache: `tokens`, `position`,
  `step`, `prefill` (reporta progresso em blocos de 64), `snapshot`, `rewind`.
- `PromptCache` (`prompt_cache.rb`): `bind` cria o `Graph` preguiçosamente e
  um `Target` novo com estado zerado; `prefill_segment` usa `Target#prefill`;
  `decode` faz o passo do último token do prompt e o loop de sampling (parando
  em EOG/model_end), respeitando o `reasoning_temperature` via
  `Sampling#thinking`/`stream_temperature`; `fingerprint` (modelo + tamanho do
  estado) habilita `/slots` save/restore; `release_device` solta o `Target` sem
  descarregar os pesos (o estado é zerado no próximo `bind`).
- Estado observado: K/V de sessão para 960 tokens ≈ 31 MB; arquivo `/slots`
  com 1 checkpoint ≈ 375 MB (2 × 163,7 MiB de estado + K/V). `--cache-size`
  (default 4096 MiB) limita os checkpoints guardados em RAM/arquivo.

### Prefill em lote (F2, `graph.rb` + shaders novos)

- **Modos**: `Compute::Mode.pass(pass, rows)` = subtipo `pass * 16 +
  log2(rows)` do kind `PREFILL` (`CITRI_SUBTYPES` subiu de 13 para 64 em
  `src/compute.h`); subtipo 0 é o decode (pass 0, 1 linha), 63 é o reset. Cada
  grupo com loop grava um schedule por passe (0..2) e largura (1, 2, 4, …,
  `batch`, default 128, até 256).
- **Layouts**: ativações em lote são `[rows × dim]` (linha por token). O
  `matvec` lê a linha do peso uma vez por tile de 16 linhas
  (`quant_matvec_tiled`/`f32matvec_tiled` com `batch`); o `qx` (ativação
  Q8_0) tem blocos por linha (`quantize_x` com `rows`, `[r × blocks × 9]`) e
  os Q8_0/IQ4_NL usam `block_dot_at` com o `qbase` da linha — o lote tem a
  mesma matemática do decode. Tipos F32 com > 512 linhas usam `f32matmul`
  (1 thread por linha).
- **Kernels por linha**: `rmsnorm` ganhou `out_stride` (concatenação do
  `control`), `l2clip` ganhou `wrows` (escala e `tau` por token), `conv`
  itera as linhas atualizando o estado sequencialmente, `kv_store` escreve
  `base + r`, `router_topk` usa 1 workgroup por linha, `situ` recebe `rows`,
  `mix` indexa `states + row * n_embd` e gera `[q][row][n_embd]`.
- **Atenção**: `attn_split.comp` + `attn_combine.comp` substituem
  scores/softmax/values (e o `attn_rows`): 1 workgroup por (linha, head,
  split), online softmax em blocos de 256 chaves com o sink 0 como máximo
  inicial só no split 0; o combine faz log-sum-exp dos parciais, o gate e os
  registros Q8. O lote usa `n_split = 1`; o decode usa 8 splits (era 1 WG por
  head, 24 WGs de 2 waves em 64 CUs, limitado por latência em contexto
  longo).
- **MoE em lote**: `moe_plan` agrupa os `rows * 8` jobs por expert (1 WG, 128
  threads); `moe_gate_up_situ` (1 WG por linha de `n_ff`, percorre os experts
  e lê a linha de peso 1× por tile de 8 jobs) e `moe_down` (1 WG por linha de
  `EMBED`, tile de 16) compartilham `act`/`down` por schedule;
  `moe_combine` soma os 8 slots com os pesos do router (mesma ordem do decode).
- **Arena**: todos os schedules alocam temporários da mesma base
  (`@temp_base`) e cada camada devolve o ponteiro ao sair (só a saída da
  camada sobrevive); o tamanho do arena é o **pico** (`Schedule#peak`), não o
  `words` final. `CITRI_INK_CAPTURE` desliga a reutilização (marcas de
  diagnóstico únicas). `pre_a` ganhou `max_rows * EMBED` para os inputs;
  `core_a3`/`core_b3` têm uma saída alternativa para o passe ímpar
  (`output_offset_for(pass)`).
- **Links device→device**: com `batch > 1`, cada grupo só recebe do host pelo
  `pre_a` (`hidden` = embeddings, `pos`, `tau`); `b0` vem do slot `hidden` do
  `pre_a`, `b6` da saída do `pre_b`, `b12`/`bank` das saídas 2/p-1 do
  `core_a3`, `b18`/`passout` das do `core_b3`, e `hidden` encadeia do grupo
  anterior; `Compute.link` (copias no cmd buffer de destino) é gravado em
  `record_schedule`. Assim `run_batch` faz 5 submissões por lote (prelude, 3
  passes × 6 grupos core, sufixo) e não lê nada de volta ao host; os schedules
  de lote não têm range de saída.
- **Orquestração**: `Graph#prefill(ids, pos)` decompõe o trecho em potências de
  dois ≤ `batch` (o 1 restante cai no `decode_token`, descartando os logits);
  `Target#prefill` delega e reporta progresso por lote. `MemoryBudget` ganhou
  `prefill_batch` (default 128, `CITRON_PREFILL_BATCH`) e cobra
  `6 MiB/linha` de VRAM e `640 KiB/linha` no maior grupo (medido: 666 MiB no
  total e 76 MiB no `core_a3` para batch 128).

## 7. Engine Ruby e contrato com o core

- `RX7900XTX#initialize`: opções (`-m/--model`, `--context-size`, `--gpu`,
  `--model-id`, `--max-output-tokens`, `--seed`, `--reasoning`, `--temperature`,
  `--reasoning-temperature`, `--top-p/k/min-p`, `--presence/repetition-penalty`,
  `--cache-*`), resolve preset via `Models.resolve` (HFCache; arquivos únicos,
  sem shard/ngram), valida `Model`, calcula contexto em `MemoryBudget.resolve`,
  abre `Vocab.open` (llama.cpp), guarda `@special_ids`, resolve o lote de
  prefill em `MemoryBudget.prefill_batch` (default 128, `CITRON_PREFILL_BATCH`)
  e cria o `PromptCache` (`sessions`/`storage`/`ram_mib` de `--cache-*`,
  `prefill_batch`).
- `prepare(request)` (chat ou completions): renderiza `Chat#prompt(sampling)`,
  rejeita imagens na v1, tokeniza com `Vocab.tokens(@vocab, text, true, false)`
  (`parse_special=true`, sem BOS), valida `ids.size <= context_size`; devolve
  `Prepared(ids, sampling, conversation, images)` com `prompt_tokens`.
- `complete(prepared, request, limit, timings)`: delega prefill/sampling/loop ao
  `@cache.generate(ids, limit, sampling:, seed:, reuse:, key:, timings:)` e, no
  bloco de tokens gerados, interpreta os tokens de controle (`header/think/
  text/tool_json/end`) emitindo `:reasoning_content`, `:content` e
  `:tool_calls` via `Citri::OpenAI::Output` (stops/UTF-8), alternando
  `sampling.thinking` (o decode usa `Sampling#stream_temperature` ⇒
  `reasoning_temperature` dentro do bloco de raciocínio); devolve
  `[reason, @cache.cached_tokens]`.
- O `Graph` é criado preguiçosamente pelo `PromptCache#bind` (`Graph.new(@model,
  capacity: @context_size, gpu_index: @gpu_index)`) e reutilizado entre
  requests; `close` fecha o cache (Graph incluído) e o Vocab.
- `properties`: `modalities.vision=false`, `chat_template` do GGUF,
  `chat_template_caps.reasoning_effort_levels`, defaults de geração.
- `prompt_cache` devolve o `PromptCache` (o `fingerprint` habilita `POST
  /slots/0?action=save|restore`); `known_tokens`/`text:`/`offset:` ainda não
  são usados pelo engine (como no Qwen4).
- `Models`: presets map para
  `Inkling-2-Mini-GSQ-RCO-{IQ3_S,IQ3_XXS,Q2_K_XL,IQ2_S}.gguf` no repo
  `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`; constantes `MMPROJ`, `DRAFT`
  (`dspark-Inkling-2-Mini-Q8_0.gguf`) prontas para a fase 2.
- `Chat` (template/parser) foi validado contra 42 fixtures geradas pelo minja
  (`diagnostics/jinja-render.cpp` + `gen-inkling2-chat-fixtures.rb`); aceita
  argumentos de tool call como JSON string (canonicaliza) e `developer→system`.

## 8. Comandos, testes e validação

### Build
```sh
rake native          # compila citri_qwen4_rx7900xtx e citri_inkling2_rx7900xtx
rake shaders         # compila shaders/ e shaders/inkling2/ para build/
rake gem             # gera submodules.pin e as duas gems
```
(Dependências: Ruby ≥3.2, cmake, glslc, Vulkan, OpenMP, deps/llama.cpp
presente no worktree; submodule desinicializado mas conteúdo necessário existe.)

### Testes
```sh
for f in test/inkling2_*_test.rb test/launcher_test.rb; do RUBYLIB=lib ruby "$f"; done
CITRI_INKLING2_MODEL=~/iaModels/citron/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf \
  RUBYLIB=lib ruby test/inkling2_tokenizer_test.rb
```
- Passam: chat (42 fixtures, 88 asserts), generation (5 runs/26), prompt_cache
  (6 runs/273: reuso de prefixo, sessões, snapshot/rewind do conv, K/V em RAM e
  arquivo, `/slots`, estado limpo após `release_device`), prefill (3 runs/24:
  codificação dos modos, `prefill_batch` + env, custo dos arenas em lote), gguf
  (sintético + real opcional), sampling, tokenizer (com `CITRI_INKLING2_MODEL`),
  launcher, native, server, etc.
- **Falha pré-existente** (também em worktree limpo no HEAD original):
  `test/engine_prompt_cache_test.rb` (2 falhas + 3 erros), por isso `rake test`
  aborta nesse arquivo; não tem relação com o Inkling2.

### Validação de logits
Ferramentas de referência (em `build/`, não versionadas):
- Build CPU do llama.cpp: `build/llama-cpu` (libs `libllama.so`, `libggml*.so`).
- `build/inkling2-ref/reference-logits` (de `diagnostics/reference-logits.cpp`,
  `cp.type_k/v=Q8_0`) e `reference-f32`/`reference-f32noflash` (variantes com KV
  F32 e flash_attn desligado).
- `build/inkling2-ref/quant-ref` (de `build/quant-ref.cpp`): quantiza linhas
  aleatórias com `ggml_quantize_chunk` e gera referência de dot via
  `dequantize_row_*`; validou os 14 tipos + F16/BF16 (erro ~1e-7) com
  `build/test-quant.rb` (`quant_matvec` e `quant_matvec_tiled`).
- Comparação:
```sh
# tokens: int32 little-endian
M=~/iaModels/citron/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf
build/inkling2-ref/reference-logits "$M" tokens.bin > ref.bin 2>/dev/null
ruby -Ilib diagnostics/inkling2-logits "$M" tokens.bin > actual.bin 2>/dev/null
ruby diagnostics/compare-logits 200058 ref.bin actual.bin
```
- Resultados (prompt "The capital of France is", 5 tokens): local IQ4_NL e
  DASLab IQ3_S → **top-1 igual nos 5 tokens**, top-20 overlap 19–20; relL2
  ~0,4–1,4% (IQ4_NL) e ~1,2–2,9% (IQ3_S) — explicado pela quantização Q8_0 da
  ativação no matvec da CPU do llama.cpp (nosso matvec oscila entre F32/ Q8;
  Q8_0/IQ4_NL usam ativação Q8_0).
- Geração real:
```sh
echo "The capital of France is" | ruby -Ilib bin/citri -e Inkling2 \
  -m ~/iaModels/citron/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf \
  --context-size 128 --reasoning high --temperature 0 --max-output-tokens 64
```
  → raciocínio em stderr e `Paris.` em stdout; `reason=stop` via EOG.
- Cache (F1), validado no R9700 com o IQ3_S (`build/gen-cache-check{,2,3,4}.rb`):
  - frio = caminho direto `Graph#decode_token` token a token (5 tokens idênticos);
  - quente: `cached_tokens = 4` (de 5) e tokens idênticos;
  - prompt irmão (prefixo comum até o checkpoint): `cached = 4`, saída idêntica
    a um cache novo;
  - 960 tokens: prefill 49,8 s (19,3 tok/s), irmão restaurado do checkpoint em
    0,53 s; `save_session` 0,19 s / 375 MB e `restore_session` 0,14 s com
    continuação idêntica;
  - troca de conversa no mesmo slot (park/resume): `cached = 4` e saída
    idêntica ao cache novo;
  - `Graph.new` em `max_capacity=306171` cria em 6,7 s com `state_bytes =
    163,7 MiB` e `kv_bytes(1) = 32768`;
  - servidor: `POST /slots/0?action=save|restore` 200 (216 ms / 194 ms) e
    request seguinte com `cache_n = 19` de 20 tokens do prompt.
- Prefill em lote (F2), validado no R9700 com o IQ3_S
  (`build/gen-prefill-check*.rb`, `gen-prefill-cache-check.rb`,
  `gen-prefill-bench.rb`, `gen-arena-size.rb`):
  - paridade lote × decode (prompt de 22 tokens, `batch=4`): com o `qx` e o
    caminho F32 dos dois lados a diferença é ruído de ponto flutuante
    (`relL2 = 3,1e-5`); com o `qx` só no decode/`batch` F32 é ~4–8e-2 e com
    `qx` dos dois lados ~4e-2 em 22 tokens — causado por flips de roteamento
    do MoE (amplificação de ~1e-6 para ~1e-2/4e-2), como o llama.cpp entre
    larguras de lote; top-1 e top-5 batem em 5 prompts (`overlap5` 4–5/5);
  - lote 2 e lote 4 são idênticos bit a bit; `batch=1` (decode) é o caminho
    antigo, bit-idêntico ao `das-actual.bin` e ao `reference-logits`;
  - cache + lote (`prefill_batch=16`): frio = quente (`cached=22`) = caminho
    de 1 token para um prompt de 30 tokens;
  - desempenho (421 tokens): decode token a token 18,4 s (22,9 tok/s),
    `batch=16` 9,8 s (43,2 tok/s), `batch=64/128` 9,35 s (~50 tok/s) — ~2,2×;
    arena total 10,3 → 11,0 GiB (+666 MiB em `batch=128`);
  - `MemoryBudget`: `max_capacity` 306 118 (batch 1) / 299 397 (batch 128),
    default 262 144 cabe;
  - ponta a ponta (`bin/citri -e Inkling2` com prompt de 434 tokens, IQ3_S):
    log do core `prefill 434 tokens (44.4 tok/s)`. Com prompt pequeno (21
    tokens) o lote não ajuda (≈21,7 tok/s, lotes de 16 e 4).
- Perfil por kernel (F3, `build/profile-ops.rb`): `PROFILE=decode N=5 ruby
  build/profile-ops.rb` / `PROFILE=batch WIDTH=16 N=80 ruby
  build/profile-ops.rb`. Usa `CITRI_PROFILE_PROMPT=1` (todos os schedules
  cronometrados via `Compute.begin_prompt`; `Group#op_names`/`#last_times`)
  e timestamps por dispatch do C (`MAX_TIMESTAMPS=8192` → 4096 dispatches por
  contexto; em lote grande use WIDTH=16; `WIDTH=128 N=130` também funciona
  porque o pool é resetado por schedule). Números e ranking em `HANDOFF.md` §3.
- **Kernels inteiros (F3, validados no R9700 com o IQ3_S)**:
  `build/quant-int-ref.cpp` gera `build/inkling2-ref/quant-int/q<type>.bin`
  (peso quantizado, ativação `x`, registros Q8_0 de 10 words e a referência =
  dot do peso desquantizado pelo ggml com a ativação Q8 dequantizada);
  `build/test-quant-int.rb` roda `quantize_x` e `quant_matvec_tiled` (batch 1
  e 2) e `quant_matvec` para os 13 tipos: erro relativo ~5e-8 em todos (só o
  `d` do `quantize_x` difere 1 ulp do C++ por causa da divisão por 127).
  `build/test-quant-batch.rb` continua validando o caminho escalar (16 tipos,
  ~1e-7). `build/bench-kernels.rb` mede kernels isolados in-situ (200
  repetições, wall/N).
- **Desempenho F3 (R9700, IQ3_S; baseline de F2 entre parênteses)** — atenção
  à carga externa na GPU: com outro app usando RADV tudo infla ~1,15–1,25×
  (anote `uptime` junto com a medição; os números abaixo são de GPU livre,
  exceto onde indicado):
  - prefill 421 tokens (`build/gen-prefill-bench.rb`, top=1377 nos dois):
    `batch=128` 9,35 s (50 tok/s) → **0,92–0,96 s (437–458 tok/s)**;
    `batch=16` 9,8 s → 2,52 s (167 tok/s);
  - decode (`build/gen.rb`, 18 tokens, temp 0): 64,6 ms/token (15,5 tok/s) →
    **19,9 ms/token (50,2 tok/s)**; com `CITRON_SCALAR=1` (rollback)
    53,5 ms/token. O ganho final vem de `build/bench-decode-split.rb`:
    `decode_token` ~15,5 ms + `sample_logits` 4,4 ms (era 11,7 ms) + ~1 ms de
    engine;
  - perfil lote/WIDTH=16: 417,6 → **96,4 ms/run** (moe_gate_up_situ 132 → 27,
    quant_matvec_tiled 120 → 19,5, moe_down 34 → 17,4, f32matvec_tiled 37,6 →
    9,6, rmsnorm 34,7 → 8,7);
  - perfil lote/WIDTH=128: 506 → **~188 ms** por passe de 128 linhas
    (moe_gate_up_situ_wmma 44,9; moe_down_wmma 30,3; quant_matvec_list_wmma
    28,3; quant_matvec_list escalar 23,6; control_gf 10,0; conv 10,1;
    quant_matvec_wmma 7,9; f32matvec_tiled 8,0; attn_combine 5,2; attn_split
    2,7; moe_plan 0,5);
  - perfil decode (contexto curto, **1243 despachos/token**): 68,0 →
    **19,7–19,9 ms/run** (quant_matvec_list 2,7, moe_gate_up_situ 2,5, mix
    2,05, rmsnorm_q 1,97, quant_matvec_tiled 1,78, moe_down 1,76,
    f32matvec_tiled 1,52, conv 1,28, rmsnorm2 1,17, control_gf 0,91,
    attn_split 0,72, attn_combine 0,63, router_topk 0,55, attn_prep 0,33,
    quantize_x 0,22);
  - **contexto longo** (`build/bench-long-ctx.rb`, GPU livre): decode 15,3 ms
    a 2048 chaves, 16,0 ms a 4096 e 17,2 ms a 8192 (sem splits: 47,9 ms a
    2048 crescendo linear). Prefill de 2048 tokens ~4,2 s; **8192 tokens
    18,6 s** (era 60,7 s antes dos splits+K coalescido+WMMA);
  - paridade: top-1/top-5 do prefill × decode iguais em 5 prompts
    (`build/gen-prefill-check5.rb`): top-1 MATCH em todos, overlap5 4–5/5,
    relL2 1,7–5,2e-2 (o lote usa WMMA e o decode o caminho por chunk: a soma
    é reagrupada e o MoE amplifica ~1e-7 para ~1e-2/5e-2, lição 16/19/22).
    Logits de decode: top-1 igual ao `reference-logits` nos 5 tokens, top-20
    overlap 19–20, relL2 1,1–3,1%; com `CITRON_SCALAR=1` o baseline escalar
    é reproduzido (relL2 ≤2e-5); `CITRON_NO_LINKS=1`/cada fusão de despacho
    validados bit a bit com `build/gen-logits-dump.rb` + `cmp`;
    `CITRON_FORCE_SCALAR=1` volta ao caminho por chunk no lote;
  - arena: 10 315,0 MiB batch 1 / 10 908,9 MiB batch 128.
- Template fixtures: compilar `diagnostics/jinja-render.cpp` (linkando
  `common/jinja/*.cpp`, `common/unicode.cpp`, `common/json.cpp` e stub
  `ggml_abort`) para `build/jinja-render`, depois
  `ruby diagnostics/gen-inkling2-chat-fixtures.rb`.
- Ferramentas auxiliares deixadas em `build/` (gitignored): `gen.rb`,
  `capture.rb`, `compare-segments.rb`, `quant-ref.cpp`, `test-quant.rb`,
  `bench-kernel.rb`, `bench-ops.rb`, `ref-f32.cpp`, `llama-cpu/`,
  `inkling2-ref/` (tokens, logits, fixtures de quant). Se recriar o ambiente,
  reproduza esses passos.

### Tempos/benchmark no R9700 (contexto 128, prompt 18 tokens, IQ4_NL local)
- Antes das otimizações (M4): decode ~6,2 tok/s, prefill ~7,1 tok/s.
- Depois (tiled+dot inteiro+router): decode **~18,0–18,5 tok/s**, prefill
  **~28,4–29,4 tok/s**.
- DASLab IQ3_S: decode **~16,3 tok/s**, prefill **~24,4 tok/s** (via build/gen.rb).
- Perfil por grupo (token, IQ4_NL local): prelude 0..4 ~5–7 ms;
  core 6..8 m1/m2 ~6–8 ms cada; cabeça ~1,2 ms; total ~55 ms/token.
  Timestamps por op no grupo 0..4 (5 camadas, somatório ~5–6 ms):
  `quant_matvec_tiled` ~2,0–2,4 ms, `mix` ~0,65 ms, `router_topk` ~0,45 ms,
  `f32matvec_tiled` ~0,45 ms, `rmsnorm` ~0,45 ms, `add_scaled` ~0,34 ms,
  `quantize_x` ~0,25–0,4 ms, `situ` ~0,2 ms, `conv/attn_*` ~0,1 ms.
  ~63 dispatches/layer × 48 execuções de camada ≈ 3000 dispatches/token
  (overhead de dispatch/barrier ~3–5 µs cada).

## 9. Lições/bugs da sessão (importantes para novos modelos)

1. **GPU resets/ring timeout**: causas eram `pos` sendo passado como offset da
   arena para `kv_store/attn_scores/attn_softmax/attn_values`, que o usavam como
   posição (`n_keys ≈ 915M`) → loops gigantes e `ring comp_1.0.1 timeout`.
   Correção: ler `uint pos = w[p.pos]` dentro dos shaders. Em `RADV_DEBUG=hang`
   o driver gerou dump em `~/radv_dumps_*` (removido com autorização); não rodar
   debug de hang sem necessidade (escreve fora do projeto).
2. **Arena >4 GiB**: cada buffer storage tem no máximo `0xffffffff` bytes.
   Solução: dividir camadas em grupos e manter embeddings/`token_embd_norm` na
   CPU (RAM) e KV F16; `MemoryBudget` valida VRAM e arena por grupo.
3. **BF16 em tensores pequenos**: DASLab IQ3_S tem 57 tensores BF16
   (`attn_rel`, `attn_sink_proj`, `attn_k/v_conv_proj`, `token_embd`); não
   assumir F32 nesses tensores. `quant_matvec` agora cobre F16/BF16; embedding
   CPU decodifica Q8_0 e BF16.
4. **Ativação F32 vs Q8**: o matvec da CPU do llama.cpp quantiza ativação para
   Q8_0; isso explica ~0,4–3% de diferença de L2 mesmo com shaders corretos.
   Comparar top-1/top-20 e, para precisão fina, usar `reference-f32` ou aceitar
   a diferença; a validação de cada tipo de quantização foi feita isoladamente
   contra `dequantize_row_*` do ggml (erro ~1e-7).
5. **Cuidado com parâmetros de push constant**: `params.pack('L16')` sempre 64
   bytes; qualquer shader novo precisa da mesma ordem de campos do struct
   `P`; adicionar campos novos exige atualizar todos os `emit` do Ruby
   (ex.: `qx` foi o 15º campo, `tables` o 14º).
6. **`shaders.mk`**: regra de padrão precisa listar `quant_blocks.glsl` e
   `common.glsl` como pré-requisitos; não criar regra separada sem receita para
   os mesmos alvos (sobrescreve `$<`).
7. **`compact_staging`**: ranges devem estar ordenados e não sobrepostos;
   `result_output`/`l_out` do último grupo coincidem com o range de saída e
   foram excluídos da captura para evitar overlap.
8. **`parent` no `Compute.create`**: compartilhar VkDevice/queue entre grupos
   (como o Qwen4 faz); com contextos independentes, erros de shader apareciam
   como contexto "inocente" em outro device e dificultavam diagnóstico.
9. **`reset_state!`**: o estado de short-conv precisa ser zerado a cada nova
   requisição (schedule 3 com `fill_zero`); o KV não precisa porque só se lê
   posições já escritas na sequência atual (rings são sobrescritos).
10. **`Sampling#sample_logits`**: usar `max_by(k)` (O(n log k)) para top-k em
    200k logits; `Output#write` retornando `false` para stop sequence deixa o
    pending com o stop — ao dar `throw`, não chamar `finish` no Output (senão o
    stop vaza para o texto); `complete` zera `output` antes de dar `throw`.
11. **Download HF**: arquivos são únicos (sem `-00001-of-00002`); nomes dos
    presets conferidos na API: `Inkling-2-Mini-GSQ-RCO-{IQ3_S,IQ3_XXS,Q2_K_XL,IQ2_S}.gguf`.
12. **Cache de prompt (F1)**: o K/V SWA é ring por posição e não pode ser
    reconstituído ao trocar de sessão — vai no estado do checkpoint (junto ao
    short-conv, 163,7 MiB); só o K/V global (32 KiB/token) é transferido por
    posição. Após erro/release o estado precisa ser zerado antes da próxima
    conversa (`bind` chama `restore_state(nil)`; sem isso a conversa nova
    herdava o `conv` da anterior).
13. **Arena de schedules em lote**: temporárias são alocadas da mesma base em
    todos os schedules (só um roda por vez) e liberadas por camada; o tamanho
    do arena é o **pico** (`Schedule#peak`), não o `words` final — usar o final
    causava offsets fora do buffer (saída zerada/NaN). Com
    `CITRI_INK_CAPTURE` a reutilização é desligada para as marcas não colidirem.
14. **Links entre grupos no lote**: `Compute.link` precisa que o contexto de
    origem já tenha `local_buffer` — por isso `prepare!` cria todos os
    contextos/arenas e `record!` só então grava as schedules (links inclusive).
    O passe ímpar do loop usa a saída alternativa (`alt_output`) de
    `core_a3`/`core_b3` para o `bank`/`passout` do passe seguinte não colidir
    com a saída corrente.
15. **MoE em lote**: agrupar jobs por expert com grid `128 × linhas` explode o
    número de workgroups (15,9 M por lote de 64 só no MoE) e não melhora nada;
    1 workgroup por linha de saída percorrendo os 128 experts internamente é
    bem mais barato. O ganho real do lote fica limitado pela dequantização
    escalar reexecutada por linha do tile (ver F3).
16. **Lote × decode**: com MoE, a seleção top-8 é discreta; diferenças de
    ponto flutuante (~1e-6) entre caminhos podem trocar um expert e dar
    `relL2` ~1e-2–4e-2 nos logits (o llama.cpp também varia com a largura do
    lote). Compare top-1/top-5 e valide com o `qx` ligado dos dois lados para
    isolar bugs reais (aí a diferença cai a 3e-5).
17. **Duas tentativas de F3 regrediram e foram revertidas** (o F2 ficou
    intacto, 45–50 tok/s e testes passando):
    1. *Tile escalar* (`block_dot_tile` decodificando 1 peso para `acc[0..nb)`
       com `xb[16]`/`acc[16]`): **correto** — validou os 16 tipos contra
       `build/inkling2-ref/quant` (rel ~1e-7, `build/test-quant-batch.rb`), mas
       caiu de 50 para 19–26 tok/s. Arrays locais indexados por variável
       (memória local) e `switch` grande por bloco matam o codegen.
    2. *Especialização por tipo* (`layout(constant_id=0) const uint QTYPE` em
       `quant_blocks.glsl` + `Compute.add_variant` por tipo, com `@kernels`
       nome→{tipo→índice}): `quant_matvec`/`quant_matvec_tiled` não mudaram
       nada (45,8 vs 45,0 tok/s), e especializar `moe_gate_up_situ` deixou o
       lote **4× mais lento** (5,02 s vs 1,33 s em 60 tokens/32 linhas) — o
       decoder especializado foi inlinado duas vezes (gate e up) e estourou
       registradores/ocupância; `moe_down` não regrediu. Lição: antes de mexer
       nesses kernels, medir por kernel (o Qwen4 usa `Compute.last_ticks` e
       `CITRON_REPLAY`; o Inkling2 ainda não tem esse profiling ligado) e
       considerar WMMA/cooperative matrix (matrizes) em vez de micro-tiles
       escalares — o ganho de 10–50× do F3 provavelmente vem dos matrix cores
       e de fusões, não do `switch` de tipo.
19. **Fusão de projeções e os passes de loop (bug pego pela comparação
    bit-a-bit)**: no multi-matvec, `attn_k`/`attn_v` só compartilham a norma
    com `attn_q` nas camadas SWA *fora* dos passes de loop; nos passes 1/2
    (`loop_ctx`) `inputs = att_in.map { rmsnorm }` são três linhas distintas
    (como nas camadas globais). Agrupar tudo em `inputs[0]` degradava os
    logits em 1–10% **sem mexer no top-1** — só apareceu ao comparar os
    logits byte a byte contra o caminho não fundido (`CITRON_NO_LIST=1`).
    Lição: valide fusões com `compare-logits` (relL2 = 0) contra o caminho
    antigo, não só top-1; e iguale a ordem de redução (o `subgroupClusteredAdd`
    vs árvore de 64 threads dá ~1e-7 por matvec, que vira 1–2% nos logits
    pelos flips de MoE). O `control_gf` (gain/forget/apply fundidos) ficou
    ~1–2 ulp diferente do `control_apply` + 2 matvecs mesmo com a mesma forma
    de expressão no SPIR-V (o `precise` muda o codegen e quebra a identidade
    com o caminho antigo) — fica documentado que esse par difere a ~1e-6 e que
    `CITRON_OLD_CONTROL=1` reproduz o caminho antigo byte a byte.
18. **O que de fato acelerou (F3, lições para os próximos kernels)**:
    1. *Paralelismo por chunk de 32 colunas*: os kernels por linha tinham 64
       threads para `cols/256` blocos (9 threads ativos em 2304 colunas!);
       distribuir `cols/32` chunks pelos 64 threads e decodificar o chunk de
       peso 1× por tile de linhas deu 4–6× no lote e no decode (e habilitou o
       caminho inteiro/dp4a para os 13 tipos).
    2. *Arrays locais indexados por variável = Function storage*:
       `Chunk.codes[8]`, `acc[16]`/`ag[8]` como arrays (mesmo com
       `[[unroll]]`) fizeram o glslc alocar `%_ptr_Function__arr_*` — 10× mais
       lento (head 17 ms vs 0,9 ms). Escrever acumuladores/códigos como
       escalares nomeados via `#define` e conferir com
       `spirv-dis build/inkling2/X.spv | grep Function__arr` antes de medir.
       Macros de 16 cópias inlined também inflam o SPIR-V: o fallback escalar
       virou um laço por linha (1 instância de `scalar_block_dot`).
    3. *`subgroupClusteredAdd/Max/Min` (cluster 32)* no lugar de árvores de
       redução em shared: 1 barreira por rodada em vez de 6–8 (rmsnorm 41 → 13
       µs, mix 165 → 35 µs, router_topk 155 → 19 µs, MoE decode 4,9 → 2,6
       ms/token).
    4. *256 threads (8 waves) por workgroup* nos kernels pequenos: com 64
       threads e 16 linhas o WG tinha 2 waves e a GPU ficava em latência
       (rmsnorm/mix/f32matvec_tiled).
    5. *Grade = linhas × tiles* quando o número de linhas é pequeno
       (`f32matvec_tiled` nos controles de loop 64×4608: 64 WGs → 512 WGs no
       batch 128, 80 → 24 ms/passe).
    6. *Despacho importa*: ~2200 dispatches por passe de 128 linhas e ~2500 por
       token, cada dispatch custa ~5 µs de barreira; o MoE do decode sozinho
       emitia 32 dispatches por execução de camada (8 experts × [gate_up, situ,
       quantize_x, down]) — usar os kernels agrupados cortou para 5. Fusions
       (rmsnorm+quantize_x, matvecs que compartilham x) e WMMA continuam em
       aberto (F3).
20. **Nem todo o decode é GPU** (medido com `build/bench-decode-split.rb`):
    com 1619 dispatches/token o `decode_token` custava ~24 ms, mas o
    `build/gen.rb` media 36–38 ms/token. A diferença era
    `Sampling#sample_logits` em Ruby: `unpack('e*')` dos 200 058 logits mais
    `each_with_index.max_by(k)`/argmax com bloco chamado uma vez por entrada do
    vocabulário (11,7 ms/token, 31% do decode). `Array#max`/`index` no
    ganancioso e `Array#max(k)` + uma varredura `while` no top-k (com
    fallback via `rescue` para NaN) levaram o sampling a 4,4 ms/token e o
    `gen.rb` a 21 ms/token. As 19 submissões que os links de dispositivo no
    decode eliminaram custavam só ~1,5 ms/token: medir antes de otimizar e
    conferir `uptime`/carga da GPU (outro app usando RADV infla 1,15–1,25×).
21. **`(1...nil)` é um range sem fim**: usar um ivar ainda não inicializado
    como limite (`(1...@modes)` antes de `@modes = @pass_slots.size`) fez o
    `each` iterar para sempre allocando até estourar a memória (>50 GB de RSS
    numa execução). Inicialize os ivars antes de `allocate_io` e prefira um
    `Array` explícito.
22. **Paralelismo da atenção e amplificação por MoE**: com 1 workgroup por
    (linha, head) o decode tinha só 24 WGs de 2 waves em 64 CUs e ficava
    limitado por latência (0,87 ms/dispatch com 1024 chaves, 1,7 ms com 2048
    = ~70% do token). Dividir os blocos de chaves em splits (`attn_split` +
    `attn_combine`) levou o decode a 2048 de 47,9 para 20,5 ms (8 splits foi
    melhor que 16: o combine lê 2x mais parciais sem ganho). O reagrupamento
    do online softmax muda só ~4e-6 na saída da atenção, mas isso vira **~10%
    de relL2 nos logits** por flips de roteamento do MoE (top-1/top-5
    preservados) — o mesmo efeito da lição 16/19; por isso prefill × decode só
    é bit-idêntico enquanto o agrupamento coincide (`n_blocks <= n_split`).
    Duas armadilhas de medição: dados de preenchimento 0x11 viram NaN/Inf em
    half; e `bench-kernels.rb` deixa as tabelas IQ zeradas (todos os lanes
    leem a mesma entrada da grade — para tipos IQ use
    `build/bench-iq-table.rb`, que carrega `iq-tables.bin` e pesos aleatórios:
    no formato real de 8 jobs/expert as buscas nas grades são só 17–28% do
    kernel MoE, e as cargas de qx 21%).
24. **WMMA/cooperative matrix no Inkling2** (spike em `build/exp/wmma`,
    kernels em `shaders/inkling2/*_wmma.comp`):
    - O gfx12 só tem 16×16×16 int8 (K=16, não 32), e isso **casa** com o chunk
      do Inkling2: 32 colunas = 2 metades de 16 com `f.x`/`f.y` → 2
      `coopMatMulAdd` por chunk e a correção `-m*bsum` no epílogo
      (`dx*(f.x*lo + f.y*hi - m*bsum)`), valendo para todos os 13 tipos.
    - **`add_matrix_kernel` (wave32) é obrigatório**: o primeiro shader de um
      contexto entra por `citri_create` sem `requiredSubgroupSize` → o RADV
      escolhe wave64, o fragmento do acumulador passa a ter 4 elementos por
      lane e só 4 dos 8 `c[e]` saem certos (foi o sintoma do spike: metade
      das linhas zerada).
    - Layout do acumulador: `row = 2*e + lane/16` (gfx11) ou
      `e + 8*(lane/16)` (gfx12, `-DRDNA4_ACC`); `col = lane%16` nas duas
      (`diagnostics/wmma-layout-probe`, `rdma4-port-analysis.md` §2b).
    - `coopMatLoad(A, buf, offset, stride, RowMajor)` em `uint[]`: offset e
      stride em *words*; A 16×16 int8 = 4 words por linha (stride 8 words
      para metades de 16 de um chunk de 32); B 16×16 ColumnMajor idem por
      coluna (token).
    - O tile de tokens é 16 (N da matriz): no MoE os experts têm ~8 jobs no
      lote 128, então o WG de 256 threads faz 2 metades de 16 jobs e a
      segunda pula o trabalho de matriz quando não há jobs (o decode dos
      pesos, que é caro, continua com 256 threads). 128 threads por WG (4
      subgrupos) para 16 jobs ficou 25% mais lento (o decode por WG cai para
      metade das threads).
    - O primeiro shader do spike tem que ser adicionado via `add_matrix_kernel`
      mesmo em harness de teste; `bench-wmma.rb`/`bench-wmma-lib.rb` em
      `build/exp/wmma` comparam contra `quant_matvec_tiled` no mesmo arena
      (relL2 1,7e-7, 3–5× na forma 3072×2304).
23. **Onde o bloqueio de registradores funciona (e onde não)**: os matvecs de
    MoE têm 1 wave (32 threads) por workgroup e sem barreiras; bloquear 2
    linhas de saída com `load_qx`/`chunk_dot_q` (16 acumuladores + 2 chunks)
    deu −28% no `moe_down`. Já em `moe_gate_up_situ` (2 linhas × gate/up = 4
    chunks vivos + 32 acumuladores) o kernel ficou 1,7–2,3× mais lento em
    ambos os tiles (8 e 4 jobs), e em `quant_matvec_list` (64 threads, 16
    acumuladores por linha, shared + barreiras) 2×16 e 2×8 também pioraram
    1,4–1,65× — o compilador passa a derramar registradores (spills do ACO não
    aparecem no `spirv-dis`). Regra prática: manter ≤ ~16 acumuladores + 2
    chunks por thread; acima disso só com WMMA. E atenção: `make` silencioso
    numa cadeia `a | tail -1 && b` pode mascarar um rebuild que não rodou —
    confira o timestamp do `.spv` (aconteceu: um teste passou com o binário
    antigo e falhou depois).

## 10. Limitações e próximos passos

O plano de trabalho detalhado (com checklist por fase) está na **§13**.

- **Prompt/session cache**: **F1 feito** (§6/§13). O cache do core está
  integrado (reuso de prefixo, checkpoints, `/slots`); cada checkpoint custa
  163,7 MiB (rings SWA 160 MiB + conv 3,7 MiB), então `--cache-size` limita
  quantos cabem. Falta só `known_tokens`/`text:` (tokenização incremental de
  prompt) e multi-slot (`resident_sessions > 1`, F7).
- **Performance**: prefill 245 tok/s e decode 25,9 tok/s no R9700 (IQ3_S).
  Os 13 tipos quantizados usam o caminho inteiro/dp4a com ativação Q8 por
  chunk de 32 colunas; o que resta de F3: WMMA/cooperative matrix (o ganho
  restante de 5–10× vem da decodificação do chunk de peso, ~40–90 instr por
  32 pesos), fusions para reduzir dispatches (`rmsnorm+quantize_x`, matvecs
  que compartilham x), atenção tiled para contexto longo e links device→device
  no decode. F16/BF16/IQ1_M/Q2_K/Q3_K ficam no caminho escalar.
- **Attention longa**: `attn_scores/attn_values` escalares por head (O(n_keys));
  otimizar para contextos longos (tiled/flash-like).
- **Fase 2**: DSpark (`dspark-Inkling-2-Mini-Q8_0.gguf`, `--dspark`/modo draft),
  visão (`mmproj-Inkling-2-Mini-BF16.gguf`, mtmd), KV Q8_0 + rotação Hadamard
  para 1M no R9700 (KV F16 máximo ~675k nele; 24 GiB ~413k).
- Testes de `engine_prompt_cache_test.rb` do Qwen4 continuam com falha
  pré-existente no branch (ver §8).
- `Inkling2` ainda não foi adicionado ao wiki/README principal do Citri; a
  seção local está em `README.md`.

## 11. Guia: adicionar um novo modelo a esta engine/repo

Fluxo usado com sucesso para o Inkling2 (adapte para outro GGUF):

1. **Branch e contrato**: crie `git switch -c <modelo>-engine`. Entry point
   `lib/citri/engine/<modelo>/engine.rb` definindo `Citri::Engine::<Modelo>`
   (no padrão atual o engine pode ser módulo/classe com `.new`/`.valid_options`,
   ou classe; o launcher `load_engine` faz `require
   "citri/engine/<modelo>/engine"` e `Engine.const_get("<Modelo>")`, com
   fallback para o layout antigo `<modelo>/<hardware>.rb`). Internos por
   hardware em `lib/citri/engine/<modelo>/rx7900xtx/*.rb`.
2. **Build nativo**: crie `ext/citri/engine/<modelo>/rx7900xtx/` com
   `bindings.c` (só `Init_citri_<modelo>_rx7900xtx`, chamando
   `citri_init_buffer/compute/weights/vocab/vision` com a classe Ruby da
   engine), `CMakeLists.txt` (copiar do inkling2: fontes de `ext/citri/common`
   + `src/*`, target `citri_<modelo>_rx7900xtx`, llama.cpp/mtmd/vulkan/OpenMP),
   `extconf.rb` (fetch de `submodules.pin`), `shaders.mk`; registre em
   `ENGINE_EXTS` no `Rakefile`, crie `<modelo>.gemspec` e
   `.gitignore` para `.../submodules.pin`. Adicione `-I lib`/require em
   `native.rb` apontando para `build/citri-native-<modelo>/...so`.
3. **GGUF/Modelo**: copie `rx7900xtx/gguf.rb` (TYPES ggml até Q2_0/F8_E4M3,
   keep_array para prefixos do modelo), crie `model.rb` validando
   `general.architecture` e metadados/tensores. `weights.rb` (`BLOCKS` com
   `[block_size, block_bytes]` de todos os tipos usados; `tensor_bytes`;
   `copy` em chunks; embedding CPU Q8_0/BF16). Atualize `Models` com repo HF,
   nomes exatos dos arquivos e presets (`HFCache.fetch`), mais `MMPROJ`/`DRAFT`
   da fase 2.
4. **Template/sampling**: portar o Jinja embutido para `chat.rb` (render +
   `parse_call` + `parse_output`), usar `template_json.rb` para JSON/python-float
   compatível com minja; criar generator de fixtures com `diagnostics/jinja-render.cpp`
   (ver §8) e `test/<modelo>_chat_test.rb` com 20–40 casos (tools, imagens,
   reasoning, erros, blocos). `Sampling`: efforts + defaults do GGUF +
   `sample_logits` (greedy/top-k/top-p/min-p/penalties/temperature override).
5. **Memória/grafo**: defina a decomposição em grupos respeitando `0xffffffff`
   por arena (pesos + KV F16 + conv state + scratch + IO); implemente
   `MemoryBudget` (weigths GPU, KV por token, SWA fixo, estado conv, reserva 1
   GiB, 4 GiB/arena) e valide no `MemoryBudget.resolve`. Monte `Graph` com
   `Group` (allocate pesos/tabelas/KV/estado/IO → `Schedule` builder puro →
   `create_context` → `upload` → `compact_staging` → `record_schedule` →
   `run_chain`), `reset_state!` por schedule `fill_zero`, e marks de captura.
6. **Kernels**: comece com kernels escalares simples por operador (matvec
   F32/quant, rmsnorm, l2clip, conv, attention scores/softmax/values, mix,
   router/MoE, etc.) e um checker/`diagnostics/<modelo>-logits` que compara
   camada/segmento contra `reference-logits` do llama.cpp (compile o build CPU
   de `deps/llama.cpp`, capture tensores nomeados com regex; use os `marks` +
   `CITRI_INK_CAPTURE` para comparar vetores intermediários). Valide cada tipo
   de quantização isoladamente contra `dequantize_row_*` do ggml
   (`quant-ref.cpp` + `test-quant.rb`); só depois otimize (tiled/dp4a, WMMA,
   prefill em lote). Use `shaders/<modelo>/quant_blocks.glsl` compartilhado se
   os tipos GGUF forem os mesmos.
7. **Integração/servidor**: implemente `prepare`/`complete` no contrato
   `Citri::OpenAI` (ver `open_ai.rb`: `properties`, `prepare`, `complete`,
   `prompt_cache`, `close`, timings, yields `:content/:reasoning_content/
   :tool_calls`), com `Citri::OpenAI::Output` para stops/UTF-8; adicione
   `test/<modelo>_generation_test.rb` com um `FakeGraph` (script de tokens e
   logits de tamanho vocab pequeno) cobrindo blocos, tools, limite e stops, e
   `test/launcher_test.rb` para o carregamento `-e <Modelo>`.
8. **Validação final e docs**: rode `reference-logits` vs seu `diagnostics`
   em um GGUF real (top-1, top-20, relL2), `bin/citri -e <Modelo>`, compile as
   gems (`rake gem`), atualize `README.md` com seção do motor e um documento
   como este em `INKLING2.md`/`<MODELO>.md`. Cuidado com escritas fora do
   projeto (regra do `AGENTS.md` do usuário): pedir autorização antes de mover
   modelos para `~/iaModels/...` ou apagar dumps.

## 12. Referências e fontes

- `https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`
- `https://huggingface.co/thinkingmachines/Inkling-2-Mini`
- `deps/llama.cpp/src/models/inkling2.cpp`, `inkling2-loop.cpp`,
  `deps/llama.cpp/common/parsers/inkling.cpp`,
  `deps/llama.cpp/models/templates/thinkingmachines-Inkling-2-Small.jinja`,
  `deps/llama.cpp/tests/test-chat.cpp` (testes Inkling), `ggml-common.h`/
  `ggml-quants.c` (layouts e dequantização), `ggml/src/ggml-vulkan`.
- PRs llama.cpp: #32217 (texto+visão), #32694 (`inkling2_loop`), #32704 (fix
  loop pass 2/3, b12611), #32218 (DSpark, b12720).
- Cross-refs no repo: `README.md` (seção Inkling2), `R9700-PLAN.md`,
  `rdna4-port-analysis.md`, `benchmark.md`, `deps/llama.cpp`, `ext/citri/common`,
  `lib/citri/engine/qwen4/` (outro motor como exemplo), `lib/citri/prompt_cache.rb`
  (base para a fase de cache de sessões do core).

## 13. Fases de evolução (checklist)

Plano de trabalho em fases fechadas, cada uma com validação própria. Marque as
tarefas conforme avançam e mantenha este documento sincronizado com o código
(cada fase termina com um commit que atualiza esta seção). Ordem e
dependências:

`F1 → F2 → F3 → F4 → F5 → F6 → F7`

- **F1** é contida e destrava o servidor (`/slots`, reuso de prefixo).
- **F2** é o maior ganho de UX (prefill) e a base do DSpark (F5).
- **F3** acelera tudo o que vem depois, inclusive o prefill em lote.
- **F4** libera VRAM (KV menor) para draft/visão e habilita 1M no R9700.
- **F5** depende de F2 (linhas em lote) e idealmente de F4.
- **F6** (visão) precisa de F2 para injetar embeddings no prefill.
- **F7** fecha o produto (multi-slot, docs, gem, ops — ops por último, a pedido).

### F1 — Prompt/session cache (core `Citri::PromptCache`) — concluída

Hoje: `@cache = nil` em `engine.rb`; `/slots` save/restore devolve 501 e cada
requisição reprocessa o prompt inteiro. O core `Citri::PromptCache` já existe
(usado pelo Qwen4); o alvo precisa expor `position`, `tokens`, `kv_bytes(n)`,
`transfer_kv(n, kv, stored_tokens = nil, from: 0)`, `state_bytes`, `snapshot`
e `rewind(position, state)`.

- [x] `Group`: registrar os ranges de estado (rings SWA + short-conv) e o
      scratch de K/V no `compact_staging` e gravar as schedules
      `STATE_OUT`/`STATE_IN` (`Compute.record_state_transfers`)
- [x] `Group`: `read_state`/`write_state` (ler/escrever os ranges de estado no
      staging mapeado)
- [x] `Graph`: `state_bytes` (163,7 MiB = rings SWA 160 MiB + conv 3,66 MiB),
      `snapshot_state`, `restore_state` (estado de short-conv dos 48 slots e
      rings SWA dos 40 slots)
- [x] `Graph`: `kv_bytes(n)` = 8 slots globais × n × 4096 B; `transfer_kv` com
      `from:` para RAM (array de 8 strings) e arquivo de sessão (fd/io), em
      chunks de 4 MiB pelo scratch do grupo
- [x] `Target` (novo `rx7900xtx/target.rb`): `position`, `tokens`, `step`,
      `prefill`, `snapshot`, `rewind` sobre o `Graph`
- [x] `PromptCache < Citri::PromptCache` (novo `rx7900xtx/prompt_cache.rb`):
      `bind`, `allocate`, `prefill_segment`, `decode`, `fingerprint`,
      `release_device` (o `Graph` fica carregado; estado zerado no próximo
      `bind`)
- [x] `engine.rb`: `@cache = PromptCache.new(...)` com `cache-sessions`,
      `cache-storage`, `cache-size`; `complete` via `@cache.generate`;
      `prompt_cache` devolve `@cache`; `close` fecha o cache
- [x] `Sampling`: `thinking`/`stream_temperature` — `reasoning_temperature`
      aplicada pelo `decode` enquanto o stream está em `<|content_thinking|>`
- [x] Testes: `test/inkling2_prompt_cache_test.rb` (6 runs/273 asserts: reuso de
      prefixo, troca de sessão, snapshot/rewind de conv, K/V em RAM e arquivo,
      `/slots`, estado limpo após `release_device`) e
      `test/inkling2_generation_test.rb` com o `PromptCache` real sobre um grafo
      falso
- [x] Validação no R9700 (`build/gen-cache-check{,2,3,4}.rb`): frio = direto,
      quente/irmão/park-resume idênticos, `/slots` save/restore 200 e
      `cache_n = 19/20` no request seguinte; `Graph` em `max_capacity=306171`
      cria em 6,7 s (ver §8)
- [ ] (extra) `known_tokens`/`text:`/`offset:` para tokenização incremental do
      prompt e `begin_snapshot` (snapshot assíncrono) — opcional, fica para F2/F7

### F2 — Prefill em lote — concluída (2,2× no IQ3_S; o resto do ganho é F3)

Implementado e validado no R9700 (detalhes em §6 e números em §8).

- [x] kernels de matvec em lote: `quant_matvec_tiled`/`f32matvec_tiled` com
      `batch` (tile de 16 linhas, layout `[rows × dim]`, `qx` por linha),
      `f32matmul` para F32 com > 512 linhas (F3: o limiar subiu para 4096 —
      o tiled é ~7× mais rápido em 2304×64; `f32matmul` só serve linhas
      gigantes)
- [x] `rmsnorm` (`out_stride`), `l2clip` (`wrows` + `tau` por linha), `conv`
      (`rows`), `sigmoid_mul`/`softcap`/`control_apply`/`add_scaled`
      (elementwise com `n = rows × dim`), `mix` (linhas), `router_topk` (1 WG
      por linha), `situ` (`rows`)
- [x] atenção em lote: `attn_rows.comp` (1 WG por linha×head, online softmax
      em blocos de 256 com sink 0; decode mantém as 3 kernels antigas) e
      `kv_store` com `rows`
- [x] MoE em lote: `moe_plan` (jobs por expert), `moe_gate_up_situ` e
      `moe_down` (1 WG por linha de saída, percorrem os experts, tiles de 8/16
      jobs, `qx` por token/job) e `moe_combine`
- [x] `Graph`/`Group`: modos `pass * 16 + log2(rows)` (`CITRI_SUBTYPES` 64),
      schedules por passe × largura (2..`batch`), `@temp_base` compartilhado
      com liberação por camada e arena pelo `peak`, links device→device
      (`b0`/`b6`/`b12`/`b18`/`bank`/`passout`/`hidden`/`pos`/`tau`), saída
      alternativa nos passes ímpares, `run_batch` em 5 submissões sem leitura
      ao host e `Graph#prefill` em potências de dois
- [x] `MemoryBudget.prefill_batch` (default 128, `CITRON_PREFILL_BATCH`,
      potência de dois ≤ 256), custo em VRAM/arena contabilizado
      (`6 MiB/linha`, `640 KiB/linha` no maior grupo) e ligado ao
      `PromptCache`/engine
- [x] paridade de logits: `qx` dos dois lados = ruído (3e-5); top-1/top-5
      iguais em 5 prompts (diferença ~2–4e-2 só por flips de roteamento do
      MoE); decode com top-1 idêntico ao `reference-logits` (relL2 1–3%).
      *Nota pós-F3*: a identidade bit-a-bit do decode com o baseline
      `das-actual.bin` deixou de valer depois das mudanças de ordem de soma do
      F3 (subgroup reduce em rmsnorm/mix/f32matvec e caminho inteiro): hoje o
      caminho inteiro dá relL2 0,5–2,6% e o escalar (`CITRON_SCALAR=1`)
      0,2–1,6% contra `das-actual.bin`, com os mesmos top-1/top-20.
- [x] benchmark (421 tokens, IQ3_S): decode 22,9 tok/s × lote 50 tok/s
      (~2,2×); arena +666 MiB em batch 128
- [x] (F3, feito em `320b4e9`) compartilhar a decodificação do bloco de peso
      entre as linhas do tile e caminho inteiro para os 12 tipos que eram
      escalares (`quant_int.glsl` + chunks de 32 colunas).
- [ ] (F3) o restante do ganho de 10–50× é WMMA/cooperative matrix (ver §13 F3)

### F3 — Otimização de kernels (decode + prefill) — concluída

Baseline (F2): decode 64,6 ms/token (15,5 tok/s), prefill 421 tokens 9,35 s
(50 tok/s), lote/WIDTH=16 417,6 ms, ~2200 dispatches/passe de 128 linhas e
~2500/token, 12 dos 14 tipos GGUF em caminho escalar F32.
Estado atual (ver §8): decode **19,9 ms/token (50 tok/s; ~15,5 ms de GPU +
4,4 ms de sampling)**, prefill ~450 tok/s, lote/WIDTH=16 ~96 ms,
lote/WIDTH=128 ~303 ms, **1339 dispatches/token**, contexto 2048/8192 no
decode a 19,5/23,0 ms, 13 tipos em caminho inteiro/dp4a
(`quant_int.glsl`), projeções de atenção fundidas (`quant_matvec_list`),
`CITRON_SCALAR=1`/`CITRON_NO_LIST=1`/`CITRON_NO_LINKS=1` para A/B; o lote ×
decode é bit-idêntico (relL2 = 0) e cada fusão foi validada contra o caminho
antigo (os logits deixaram de ser bit-idênticos ao baseline pré-F3 por causa
das mudanças de ordem de soma — lição 19).

- [x] **Perfilar por kernel antes de otimizar**: timestamps por dispatch
      (`Compute.begin_prompt`, `Group#op_names`/`#last_times`,
      `build/profile-ops.rb`) e `build/bench-kernels.rb` para kernels isolados.
- [x] caminho inteiro (`dotPacked4x8EXT`/`dp4a`) + ativação Q8 por chunk de 32
      colunas para Q8_0, IQ4_NL, Q2_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ1_S,
      IQ2_XXS/XS/S, IQ3_XXS/S (`quant_int.glsl`, registros Q8_0 de 10 words
      em `quantize_x`); validado em `build/test-quant-int.rb` (~5e-8 contra a
      referência desquantizada do ggml). F16/BF16/IQ1_M/Q2_K/Q3_K continuam
      escalares.
- [x] lote/decode: decodificar o chunk de peso uma vez por tile de linhas
      (16 no matvec, 8/16 no MoE) com paralelismo por chunk de 32 colunas.
- [x] reduzir dispatches/barreiras de graça nos kernels pequenos: `rmsnorm`,
      `mix`, `f32matvec_tiled` (256 threads + `subgroupClusteredAdd`; grade
      linhas × tiles), `router_topk` (subgroup max/min), MoE agrupado no
      decode (grade linha × slot, `ids` como ordem, sem `moe_plan`), F32
      2304×64 via tiled.
- [x] **WMMA/cooperative matrix (gfx11/gfx12) nos matvecs quantizados em
      lote** (`55edc8d`, `4ee7684`, `22fc245`): spike primeiro em
      `build/exp/wmma` (relL2 ~1,7e-7 e 3–5× contra o caminho por chunk na
      forma 3072×2304 batch 16/32/128) e depois 4 kernels:
      `quant_matvec_wmma` (matvec do attn_output), `quant_matvec_list_wmma`
      (projeções de atenção; jobs escalares F16/BF16 ficam no
      `quant_matvec_list`), `moe_gate_up_situ_wmma` e `moe_down_wmma`.
      Forma 16×16×16 int8 (a única do gfx12: K=16 = metade de 16 colunas do
      chunk, casando com `f.x`/`f.y`), workgroup de 256 threads (8 subgrupos
      wave32) = 64 linhas × 32 tokens, 2–4 chunks por estágio decodificados
      em shared com `load_chunk`, escala `dx*(f.x*lo + f.y*hi - m*bsum)` no
      epílogo (mesma aritmética do `chunk_dot`, todos os 13 tipos). Layout do
      acumulador por geração (`2*e + lane/16` gfx11, `e + 8*(lane/16)` gfx12
      via `-DRDNA4_ACC`), builds em `build/inkling2/` e
      `build/inkling2/rdna4/`, seleção por `Compute.probe_matrix_layout`
      (0/1/2); `CITRON_FORCE_SCALAR=1` força o caminho por chunk.
      Passe de 128 linhas: `moe_gate_up_situ` 110 → 44,9 ms; `moe_down`
      59 → 30,3 ms; `quant_matvec_list` 61 → 28 ms (+ 24 ms escalares);
      `quant_matvec_tiled` 17,7 → 7,9 ms; **total ~294 → ~188 ms**; prefill
      421 tokens 1,35 → **0,92–0,96 s (~440–458 tok/s)** (F2: 9,35 s).
- [x] medir por qtype (`build/bench-kernels.rb` `gemvtypes`/`moetypes`) e
      remover as barreiras por expert tile do MoE: workgroups de 1 wave (32
      threads) com `subgroupClusteredAdd` sobre o workgroup inteiro, sem shared
      nem `barrier()` (grade linha × slot no decode e tiles de jobs no lote).
      Passe de 128 linhas: moe_gate_up_situ 134 → 108 ms, moe_down 75 → 71 ms;
      bench: 8 jobs/expert 0,283 → 0,223 ms.
- [x] **LUTs de decodificação** (anexadas ao arena de tabelas em `graph.rb`):
      `IQ4_PAIR_LUT` (1 KiB, word 8448: byte → [level(lo nibble),
      level(hi nibble)]) troca os 8 `iq4_levels` por chunk (índice dinâmico em
      LUT const, ~350 ops) por 4 cargas; `Q2_0_LUT` (1 KiB, word 8704: byte →
      4 códigos Q2_0) troca a expansão SWAR (11 ops/4 elementos) por 1 carga.
      Validação: `test-quant-int` (tipos 20/23/42 ~5e-8) e logits idênticos
      (relL2 = 0). Ganho: `moe_down` 72,1 → 65,4 ms no passe de 128 linhas;
      decode `gen.rb` 37,8 → 36,1 ms/token (27,7 tok/s); prefill 1,56 s
      (270 tok/s).
- [x] **Decodificadores IQ restantes — avaliado e fechado sem mudança**:
      com tabelas reais e pesos aleatórios (`build/bench-iq-table.rb`) no
      formato real de 8 jobs/expert as buscas nas grades são só 17–28% do
      kernel MoE e as cargas de qx 21% (o resto é o par dp4a/float por job);
      um cache em shared de 512 words (2 KB: IQ2_XXS, IQ3_XXS, IQ3_S e as LUTs
      de IQ4_NL/Q2_0) só rendeu 3,5–7,8% nos tipos com tabela e perdeu em
      ocupação/overhead — não compensa. O ganho real veio do WMMA.
- [x] **multi-matvec das projeções de atenção** (`quant_matvec_list.comp`,
      `320b4e9`→ este commit): `attn_q/attn_rel/attn_gate/attn_sink_proj`
      (SWA: + `attn_k/attn_v`, todos com o mesmo `query`/`x`) vão num só
      dispatch; grade plana sobre a soma das linhas dos jobs, descritor
      estático de 5 words por job no arena (`[weight, rows, row_start, qtype,
      row_bytes]`, escrito em `load_weights`) e offsets de saída em push
      constants (até 8 jobs). Jobs quantizados usam `quant_int.glsl`; F16/BF16
      (rel/sink e k/v_conv_proj) e `qx == 0` usam a via escalar no mesmo
      kernel. `CITRON_NO_LIST=1` volta aos matvecs individuais (A/B).
      Decode: `quant_matvec_tiled` 353 → 49 + `quant_matvec_list` 64
      dispatches (6,2 → 4,5 ms/token); passe de 128 linhas: 121 → 16,8 + 55,6
      ms; prefill 421 tokens 1,63 → 1,59 s (264 tok/s); logits bit-idênticos ao
      caminho não fundido (`build/test-list.rb` valida o kernel).
- [x] **`rmsnorm` + `quantize_x`** (`rmsnorm_q.comp`): a norma escreve o F32 e
      os registros Q8_0 na mesma passada e registra `s.qx_cache[out]`; usada
      nas attn norms (SWA/global), `ffn_norm` e `output_norm` — remove ~153
      dispatches de `quantize_x` por token (249 → 96) e uma releitura da
      linha. Decode: 2404 → 2051 dispatches/token ao todo (incluindo o
      multi-matvec e a correção dos passes de loop, ver lição 19).
- [x] **`control` de loop em 3 dispatches** (`rmsnorm2.comp` +
      `control_gf.comp`): a norma dupla (cur/msg em `[rows][2·EMBED]`) num só
      kernel, o `down` no `f32matvec_tiled` e `gain`/`forget`/apply fundidos
      (1 WG por (linha, elemento de saída), 64 threads = um por j, redução
      idêntica ao `f32matvec_tiled`). 6 → 3 dispatches por controle: −288
      dispatches/token (2051 → 1763 no total), decode 26,4 → 24,9 ms/run,
      `gen.rb` 39,2 → 37,8 ms/token (26,5 tok/s), prefill 421 tokens
      batch=128 1,58 s (267 tok/s). `CITRON_OLD_CONTROL=1` mantém o caminho de
      6 dispatches para A/B (difere ~1–2 ulp no apply, 0,4% nos logits por
      flips de MoE; ver lição 19). Tentativa descartada: um único kernel com
      1 WG por linha lendo 1,2 MB de pesos F32 (0,6 ms/controle).
- [x] **`attn_rows` também no decode** + **`sigmoid_mul_q`**: o decode deixou
      de usar `attn_scores`/`attn_softmax`/`attn_values` (3 kernels + scores no
      scratch) e usa `attn_rows` (1 workgroup por head, online softmax),
      removendo também o `s.scratch` por grupo; `sigmoid_mul_q` funde o gated
      mul com a quantização Q8_0 do resultado (`s.qx_cache[gated]`). −144
      despachos/token (1763 → 1619); bônus: **prefill × decode agora
      bit-idênticos** (`gen-prefill-check5` relL2 = 0 em 5 prompts). Os shaders
      `attn_scores/attn_softmax/attn_values` foram removidos (28 shaders).
- [x] **atenção em splits no decode** (`attn_split` + `attn_combine`): o
      kernel de 1 WG por head tinha 24 WGs de 2 waves em 64 CUs e era limitado
      por latência (0,87 ms/dispatch com 1024 chaves, 1,7 ms com 2048 = ~70%
      do token a 2048). `attn_split` distribui os blocos de 256 chaves por
      `ATTN_SPLITS` (8 no decode, 1 no lote) gravando parciais `(m, l,
      acc[128])`; `attn_combine` faz o log-sum-exp, o gate e os registros Q8.
      Decode a 2048: **47,9 → 20,5 ms**; 8192: 24,1 ms. Com `n_blocks <=
      n_split` o resultado é bit-idêntico ao kernel anterior (prefill × decode
      exato até 1024 chaves); acima disso ~4e-6 na saída da atenção.
- [x] **atenção com K coalescido** (`75b4b5a`): o passe de scores lia os K com
      1 lane por chave (64 lanes → 64 linhas de cache por load). Agora são 8
      lanes por chave (8 chaves por rodada; cada load cobre 8 words
      consecutivas da chave) com `subgroupClusteredAdd(dot, 8)`; o rel bias
      (16 termos) também foi dividido nas 8 lanes (2 cada + clustered add) com
      o vetor do head em shared (`sh_r[16]`). Prefill de 2048 tokens: 10,2 →
      7,2 s; 8192: 60,7 → 30,3 s; `attn_split` no lote 21,5 → 6,6 ms/passe e no
      decode 0,024 → 0,016 ms/dispatch. O dot reagrupado custa ~1e-7 → ~0,6%
      nos logits por flips de MoE (top-1 preservado).
- [x] **`moe_down` com 2 linhas de saída por workgroup** (`5b230bd`, +
      `load_qx`/`chunk_dot_q` em `quant_int.glsl`): o registro Qx do chunk é
      lido 1× para os dois chunks de peso (16 acumuladores, mesmo orçamento de
      antes): moe_down 76 → 53 ms no passe de 128 linhas, logits bit-idênticos.
- [x] **bloqueio de 2 linhas nos demais matvecs de lote — descartado**: em
      `moe_gate_up_situ` (4 chunks + 32 acumuladores: 1,5 → 2,6/3,5 ms no bench
      com 8/4 jobs) e em `quant_matvec_list` (2×16 e 2×8 linhas: 61 → 101/85
      ms) o ACO derrama registradores; o ganho foi obtido com WMMA (acima).
- [x] **fusões de despacho no decode** (`57d243b`): `conv` absorve o
      `add_scaled` dos resíduos (−88), `attn_prep` funde 3 `l2clip` + `rmsnorm`
      do v + `kv_store` (−192), o gate + Q8 migrou para `attn_combine`
      (`sigmoid_mul`/`sigmoid_mul_q` e `attn_rows` removidos), `rmsnorm_q`
      quantiza com um bloco por cluster de 32 lanes (0,019 → 0,013 ms) e `mix`
      desenrolou o laço de elementos 2x (0,020 → 0,015 ms com 4 estados).
      1619 → 1291 → 1339 despachos/token; logits bit-idênticos em contexto
      curto (`build/gen-logits-dump.rb` + `cmp`), 24 shaders.
- [x] **`moe_plan` paralelo**: 1 workgroup de 1 wave (32 threads) por expert
      com `subgroupBallot` para o prefixo dentro de cada bloco de 32 jobs
      (ordem da lista idêntica à varredura sequencial; `build/test-moe-plan.rb`
      compara counts/order com o kernel antigo em rows 1/2/4/16/128 e mede 5,8×
      em isolamento). Passe de 128 linhas: `moe_plan` 15,2 → 4,8 ms
      (338,95 → 324,85 ms no total).
- [x] **links de dispositivo no decode** (24 submissões → 5: prelúdio, 3 passes
      do core, sufixo + head): `wire_links` (era `wire_batch_links`) vale
      também para rows==1 e liga o head; `Group` guarda um slot de saída por
      passe nos grupos de loop (`@output_slots`, 3 no `core_a3`/`core_b3`), de
      modo que os segmentos de cada passe ficam no staging e `@last_segments` é
      preservado (`read_output(pass:)`). `CITRON_NO_LINKS=1` volta ao caminho
      por grupo (logits bit-idênticos; `build/gen-links-check.rb`). Ganho:
      25,8 → 24,3 ms/token (as 19 submissões custavam só ~1,5 ms).
- [x] **`mix` e `quantize_x` sem arrays em Function storage** (eram os 2
      últimos dos 28 shaders com `Function__arr`): `mix` passou a ter o laço de
      elementos por fora com acumuladores nomeados por estado (9 rodadas de
      cargas independentes em vez de 45 seriais no decode; `coef[i] =
      (e_i/total)*scale` pré-computado mantém o produto bit-a-bit) e
      `quantize_x` lê o bloco de 32 floats duas vezes em vez de `vals[32]`.
      Bench: `mix` rows=1 0,027 → 0,018 ms, `quantize_x` 0,010 → 0,004 ms por
      dispatch; logits bit-idênticos.
- [x] **sampling sem trabalho por token do vocabulário** (gargalo de CPU fora
      dos kernels, 11,7 ms/token = 31% do decode em parede):
      `Sampling#sample_logits` agora usa `Array#max`/`index` no ganancioso
      (9,7 → 1,6 ms para 200k logits) e `Array#max(k)` + uma varredura `while`
      com ordenação determinística no top-k (20,6 → 7,3 ms); fallback
      com NaN via `rescue` mantém a semântica antiga. Medição:
      `build/bench-decode-split.rb` (decode_token / sample_logits / Vocab.piece).
      Decode `build/gen.rb` 37,7 → 21 ms/token.
- [x] reduzir as cópias host↔device por token (`bank`/`passout`/`hidden`):
      feito no decode (links de dispositivo, 5 submissões); no lote já era
      device→device.
- [x] **atenção: anel mascarado + soma de V em 2 acumuladores** (`762ea3a`):
      `% ring` → máscara (RING é potência de dois), dois acumuladores na soma
      de V e base invariante fora do laço de chaves: `lote/WIDTH=128`
      attn_split 6,6 → 2,7 ms; prefill 2048 tokens 7,2 → 6,3 s; decode a 2048
      chaves 19,5 → 15,2 ms.
- [x] **`conv` duplo (k/v) + `moe_combine` no conv do FFN** (`c105354`):
      `conv.comp` ganhou o par (segunda conv no mesmo slot de estado) e
      `combw` (soma dos 8 experts antes da conv): 1339 → 1243 despachos/token,
      `moe_combine` removido; decode 20,5 → 19,9 ms/run.
- [x] **F16/BF16 em pares de words** (`quant_blocks.glsl`): `f16_block`/
      `bf16_block` leem 2 elementos por `u32_at` (bit-idêntico).
- [x] perfil por op e ganho documentado no §8.

### F4 — KV Q8_0 + rotação Hadamard (1M no R9700)

Hoje: KV F16 (32 KiB/token nos 8 globais); máx. ~675k no R9700 32 GiB, ~413k
em 24 GiB, default 262k.

- [ ] `kv_store`/`attn_scores`/`attn_values` para KV Q8_0
- [ ] rotação (Hadamard) nas camadas globais para domar outliers
- [ ] `MemoryBudget` por tipo de KV + opção `--kv-type` (ou automático por VRAM)
- [ ] `transfer_kv`/`kv_bytes` cientes do tipo de KV (bytes por posição mudam)
- [ ] validação com `cp.type_k/v=Q8_0` do `reference-logits`

### F5 — DSpark (draft especulativo)

No llama.cpp é `common_speculative_impl_draft_dspark`: GGUF
`dspark-Inkling-2-Mini-Q8_0.gguf` (conversão de `mtp.safetensors` com
`--dspark`), variante DFLASH *anchor-first*, cabeça de confiança
(`--spec-draft-p-min`) e estado de contexto do alvo lido de `h_nextn`
(`dflash.has_markov_context`=true: estado `f_rnn` da última linha de cada
sequência, `ctx_rows = block_size + 1`).

- [ ] loader do GGUF DSpark (`metadados dflash.*`, `dspark-*.gguf`) em `Models`
- [ ] grafo do draft: bloco anchor-first, Markov head, cabeça de confiança
- [ ] captura dos estados do alvo por posição (o equivalente do `h_nextn`)
- [ ] verificação em lote no alvo (width 2/4/8) + aceite/rejeição
- [ ] opções `--draft`/`--disable-draft` e `Timings#record_drafts`

### F6 — Visão (`--mmproj`, mtmd)

Hoje: `properties.modalities.vision=false` e `prepare` rejeita imagens;
`ext/citri/common/vision.c` e `Models::MMPROJ` já existem.

- [ ] abrir o mmproj (`mmproj-Inkling-2-Mini-BF16.gguf`) e o encoder mtmd
- [ ] `prepare`: trocar `<|content_image|>` pelos embeddings/tokens da imagem
- [ ] injeção dos embeddings no prefill (depende de F2)
- [ ] `properties.modalities.vision`, `--mmproj`, respostas com imagem
- [ ] testes (chat com imagem, rejeição sem `--mmproj`)

### F7 — Multi-slot, docs, release e ops (ops por último)

- [ ] `resident_sessions > 1` (`slot:` em todas as chamadas, `parallel`)
- [ ] `Inkling2` no wiki/README principal do Citri
- [ ] `rake gem` e publicação da gem `citri-inkling2`
- [ ] corrigir/pular a falha pré-existente de `test/engine_prompt_cache_test.rb`
      (Qwen4) para o `rake test` voltar a passar
- [ ] `~/iaEngines/ops/citri-ops`: `serve-inkling2.sh`, `build-inkling2.sh`,
      `stop.sh`, `smoke.sh` (depende de autorização para escrever fora do repo)
