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
- **Validado** contra `reference-logits` do llama.cpp (CPU) em dois modelos:
  `ggml-org/Inkling-2-Mini-GGUF` (IQ4_NL local) e **DASLab IQ3_S** (preset
  default), com top-1 idêntico nos 5 tokens testados.
- Shaders ainda **escalares/otimização inicial**: no R9700 32 GiB, ~16–18
  tok/s decode e ~24–29 tok/s prefill (sem prefill em lote nem WMMA).
- Commits da sessão (branch `inkling2-engine`):
  1. `af2aad4` — layout `<modelo>/engine.rb`, gems escopadas, `ext/citri/common/`
  2. `5bd92bd` — Inkling2 M0: GGUF/model, tokenizer, template/parser (42 fixtures)
  3. `2e41a4d` — Inkling2 M1–M3: decode nativo ponta a ponta
  4. `60ece9e` — Inkling2 M4–M5: geração, F16 KV, auto-sizing, 14 quantizações
  5. `5c42038` — matvec tiled com dot inteiro, BF16/F16, router paralelo, README
  6. `6048016` — `INKLING2.md` com o contexto da sessão e o guia de novos modelos
  (F1) — prompt/session cache do core integrado (ver §13)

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
shaders/inkling2/                              # 20 shaders .comp + common.glsl + quant_blocks.glsl
diagnostics/jinja-render.cpp                   # renderer de template via minja (llama.cpp)
diagnostics/gen-inkling2-chat-fixtures.rb
diagnostics/inkling2-logits                    # MODEL.gguf TOKENS.bin > LOGITS.f32
test/launcher_test.rb                          # +Inkling2 e fallback
test/inkling2_{chat,generation,gguf,prompt_cache,sampling,tokenizer}_test.rb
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
- Scratch do `attn_scores`/etc. é compartilhado entre schedules de um grupo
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
- `quant_blocks.glsl`: decodificadores dos 14 tipos GGUF + F16/BF16 (usados por
  `quant_matvec` full-row e `quant_matvec_tiled`), helpers de grid/iq4/ksigns.
- `quantize_x.comp`: quantiza ativação F32 em blocos Q8_0 (d float + 8 words
  int8; 9 words/bloco).
- `quant_matvec.comp` (full-row: 1 thread/linha, para linhas >4096 como o head)
  e `quant_matvec_tiled.comp` (1 workgroup/linha, 64 threads dividem blocos,
  redução shared; para linhas ≤4096). Q8_0/IQ4_NL usam `dotPacked4x8EXT` com
  ativação Q8_0 quando `qx != 0`; os demais usam a via escalar F32 (validados
  contra ggml ~1e-7).
- `f32matvec.comp` / `f32matvec_tiled.comp` (F32; tiled para linhas ≤512, ex.:
  router 128×2304 e ctrl_down 64×4608).
- `rmsnorm.comp`, `l2clip.comp` (escala por canal + clip L2 + tau opcional),
  `conv.comp` (short-conv com taps dinâmicos + atualização do estado),
  `mix.comp` (atenção sobre blocos de residual/loop), `control_apply.comp`,
  `router_topk.comp` (sigmoid/bias, top-8 paralelo em 64 threads com seleção em
  rodadas, normalização ×8), `situ.comp`, `kv_store.comp` (F16),
  `attn_scores.comp` (viés relativo tabela [16,1024] e sink), `attn_softmax.comp`
  (sink logit zero no denominador), `attn_values.comp` (GQA, KV F16),
  `sigmoid_mul.comp`, `add_scaled.comp`, `softcap.comp`, `fill_zero.comp`.
- `quantize_x` é emitido sob demanda por `matvec`/`emit_expert` e cacheado por
  offset de x dentro de um schedule (nunca reutilizado para `act` do MoE, que
  muda por expert).
- `shaders/inkling2/shaders.mk` em `ext/citri/engine/inkling2/rx7900xtx/`
  compila tudo para `build/inkling2/*.spv` (dependência de `common.glsl` e
  `quant_blocks.glsl`).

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

## 7. Engine Ruby e contrato com o core

- `RX7900XTX#initialize`: opções (`-m/--model`, `--context-size`, `--gpu`,
  `--model-id`, `--max-output-tokens`, `--seed`, `--reasoning`, `--temperature`,
  `--reasoning-temperature`, `--top-p/k/min-p`, `--presence/repetition-penalty`,
  `--cache-*`), resolve preset via `Models.resolve` (HFCache; arquivos únicos,
  sem shard/ngram), valida `Model`, calcula contexto em `MemoryBudget.resolve`,
  abre `Vocab.open` (llama.cpp), guarda `@special_ids` e cria o
  `PromptCache` (`sessions`/`storage`/`ram_mib` de `--cache-*`).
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
  arquivo, `/slots`, estado limpo após `release_device`), gguf (sintético
  + real opcional), sampling, tokenizer (com `CITRI_INKLING2_MODEL`), launcher,
  native, server, etc.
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

## 10. Limitações e próximos passos

O plano de trabalho detalhado (com checklist por fase) está na **§13**.

- **Prompt/session cache**: **F1 feito** (§6/§13). O cache do core está
  integrado (reuso de prefixo, checkpoints, `/slots`); cada checkpoint custa
  163,7 MiB (rings SWA 160 MiB + conv 3,7 MiB), então `--cache-size` limita
  quantos cabem. Falta só `known_tokens`/`text:` (tokenização incremental de
  prompt) e multi-slot (`resident_sessions > 1`, F7).
- **Performance**: shaders escalares; alvo é reusar WMMA/cooperative matrix
  (RDNA3/RDNA4), batch de prefill (matmul em lote e atenção em lote) e fundir
  operações para reduzir ~3000 dispatches/token; quant types que não sejam
  Q8_0/IQ4_NL ainda usam ativação F32 e loop escalar (podem ganhar caminho
  inteiro/qx e kernels especializados).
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

### F2 — Prefill em lote

Hoje: `complete` processa o prompt token a token (`decode_token`), ~24–29 tok/s:
um prompt de 4k leva ~2,5 min. Alvo: 10–50× no prefill e base multi-linha para
a verificação do DSpark.

- [ ] kernels de matvec em lote (rows × pesos) reutilizando
      `quant_matvec_tiled`/`f32matvec_tiled` com stride de linha
- [ ] `rmsnorm`, `l2clip`, `conv`, `sigmoid_mul`, `softcap`, `mix`,
      `control_apply`, `router_topk`, `situ` em lote
- [ ] atenção em lote (`attn_scores`/`attn_softmax`/`attn_values`/`kv_store`):
      global sobre o prompt inteiro, SWA por linha, sink/rel-bias por linha
- [ ] `Graph`/`Group`: schedule `PREFILL` subtipo 2^n (`Compute::Mode.prefill(rows)`)
      e `Target#prefill` em lotes de `prefill_batch`
- [ ] `MemoryBudget.prefill_batch` (potência de dois, por VRAM) e
      `CITRI_PREFILL_BATCH` para respeitar o `queue_preemption_timeout_ms`
- [ ] paridade de logits lote × token a token (`reference-logits`) e benchmark

### F3 — Otimização de kernels (decode + prefill)

Hoje: ~16–18 tok/s, ~3000 dispatches/token, 12 dos 14 tipos GGUF ainda em
caminho escalar F32, ~9 KiB copiados host↔device por grupo × 12 × 5.

- [ ] caminho inteiro (`dotPacked4x8`/`dp4a`) + ativação Q8_0 para IQ1/IQ2/IQ3/
      Q2_0/Q4_K/Q5_K/Q6_K/IQ4_XS
- [ ] cooperative matrix/WMMA (gfx11/gfx12) para `quant_matvec(_tiled)` e
      `f32matvec(_tiled)` (reusar padrão `build/rdna4/` e `CITRON_FORCE_SCALAR`)
- [ ] fusões para cortar dispatches (`rmsnorm+matvec`, `add_scaled`,
      `sigmoid_mul+quantize_x`, `router_topk+situ`, ...)
- [ ] atenção tiled/flash-like para contexto longo (hoje O(n_keys) por head)
- [ ] reduzir as cópias host↔device por token (`bank`/`passout`/`hidden`),
      encadeando grupos com `Compute.link` onde o layout permitir
- [ ] perfil por op (`build/bench-ops.rb`) e ganho documentado no §8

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
