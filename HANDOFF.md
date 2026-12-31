# Handoff — Inkling2 (documento para compactação de contexto)

Documento de passagem de turno escrito em 30/12/2026 no branch
`inkling2-engine` de `/home/deck/iaEngines/citri`. Contexto principal está em
`INKLING2.md` (arquitetura, decisões, lições 1–18, checklist de fases §13).
Este arquivo resume o estado exato do trabalho, o que foi medido, o que falta
e como reproduzir tudo. **Depois de qualquer compactação: reler `HANDOFF.md`
(este arquivo) e as seções §8, §9, §13 do `INKLING2.md`.**

## 1. Estado do repositório

- Branch `inkling2-engine`, árvore limpa exceto `.agents/` (não versionado) e
  scripts de apoio em `build/` (gitignored). Todos os binários nativos e
  SPIR-V (`build/citri-native-inkling2/*.so`, `build/inkling2/*.spv`, 26
  shaders) estão recompilados com o estado atual.
- Commits da sessão (do mais antigo ao HEAD):
  1. `af2aad4` … `6048016` — sessão anterior (motor Inkling2 M0–M5, `INKLING2.md`).
  2. `ab66247` — **F1**: prompt/session cache (`PromptCache` do core).
  3. `96d07ea` — **F2**: prefill em lote (potências de dois até 128 linhas).
  4. `b920868` — infraestrutura de profiling por kernel + este `HANDOFF.md`.
  5. `320b4e9` — **F3**: caminho inteiro (`dp4a`) + ativação Q8 por chunk de 32
     colunas para os 13 tipos quantizados (`shaders/inkling2/quant_int.glsl`,
     `quantize_x` com registros de 10 words); head via `quant_matvec_tiled`;
     `fast_quant?` = `INT_TYPES` (13) com `CITRON_SCALAR=1` para rollback.
  6. `8b18b96` — **F3**: `rmsnorm`/`mix`/`f32matvec_tiled` com 256 threads +
     `subgroupClusteredAdd`; F32 2304×64 (controles de loop) via tiled.
  7. `d4ea844` — **F3**: MoE agrupado no decode (grade linha × slot, `ids` no
     lugar de `order`, sem `moe_plan`) + redução por subgroup nos dois MoE.
  8. `d827af8` — **F3**: `router_topk` com `subgroupClusteredMax/Min`;
     `f32matvec_tiled` com grade `rows × ceil(batch/16)`.
  9. `30e6d08` — **F3**: kernels MoE com workgroups de 1 wave (32 threads, sem
     shared nem `barrier()`; `bench-kernels.rb` ganhou
     `gemvtypes`/`moetypes`/`moesweep`).
  10. `925227a` — docs: auditoria da F2.
  11. `d51d3a5` — **F3**: multi-matvec das projeções de atenção
      (`quant_matvec_list.comp` + descritor estático no arena + `CITRON_NO_LIST`);
      `build/test-list.rb` / `test-list-bf16.rb`.
  12. `d44fcb3` — **F3**: corrige as entradas q/k/v nos passes de loop (bug:
      `swa_loop`/`global` usam inputs[0..2] distintos), redução em árvore no
      `quant_matvec_list` (bit-idêntico ao caminho não fundido) e `rmsnorm_q`
      (norma + registros Q8_0 na mesma passada; −153 dispatches/token).
  13. `e4a73da` — docs da F3 (lição 19).
  14. `06319f4` — **F3**: `control` do loop em 3 dispatches
      (`rmsnorm2.comp` + `control_gf.comp`; `CITRON_OLD_CONTROL=1` para A/B):
      2051 → 1763 dispatches/token.
  15. `2350831` — **F3**: LUTs de decodificação (`IQ4_PAIR_LUT` +
      `Q2_0_LUT` anexadas ao arena de tabelas em `graph.rb`): moe_down
      −9%, decode 36,1 ms/token (27,7 tok/s), prefill 1,56 s (270 tok/s).
  16. *(este commit)* — **F3**: `attn_rows` no decode (remove
      attn_scores/softmax/values + `s.scratch`) e `sigmoid_mul_q` (gated mul +
      quantização Q8_0): 1763 → 1619 despachos/token; prefill × decode
      bit-idênticos (relL2 = 0).

## 2. Fases: o que está pronto e o que não está

### F1 (concluída, `ab66247`) — prompt/session cache
- `Graph`: `state_bytes` = 163,7 MiB por checkpoint (rings SWA 40×1024×4 KiB =
  160 MiB + short-conv 48 slots × 3 × 6656 × 4 B); `snapshot_state`/
  `restore_state` (schedules `STATE_OUT`/`STATE_IN`), `kv_bytes(n) = 8·n·4096`
  (32 KiB/token), `transfer_kv(n, kv, stored_tokens, from:)` para RAM (array de
  8 strings) e arquivo de sessão, chunks de 4 MiB por `kv_scratch`.
- `Target` (`rx7900xtx/target.rb`): `tokens`, `position`, `step`, `prefill`
  (delega a `Graph#prefill`), `snapshot`, `rewind`.
- `PromptCache < Citri::PromptCache` (`rx7900xtx/prompt_cache.rb`):
  `fingerprint` (modelo + `state #{state_bytes}`), `allocate`, `bind`,
  `prefill_segment`, `decode`, `release_device`, `close`.
- `engine.rb`: `@cache = PromptCache.new(...)`; `complete` delega a
  `@cache.generate`; `prompt_cache = @cache`.
- Validação: `build/gen-cache-check{,2,3,4}.rb`; decode bit-idêntico ao
  `build/inkling2-ref/das-actual.bin` (antes de F3 — ver §3 a mudança de
  numérica esperada).

### F2 (concluída, `96d07ea`) — prefill em lote
- Modos `Compute::Mode.pass(pass, rows)` = subtipo `pass*16 + log2(rows)`;
  `CITRI_SUBTYPES` 64 em `src/compute.h` (Qwen4 mantém 13 em
  `qwen4/rx7900xtx/{compute.rb,qwen4.rb,qwen4_prompt_graph.rb}`).
- Kernels multi-linha (`batch`), `@temp_base` com release por camada e arena
  pelo `peak`, `alt_output` em `core_a3`/`core_b3`, `wire_batch_links` +
  `Compute.link` (só `pre_a` recebe host), `run_batch` em 5 submissões,
  `Graph#prefill` em potências de dois; `MemoryBudget.prefill_batch` (default
  128, `CITRON_PREFILL_BATCH`).
- Validação: `build/gen-prefill-check{,2,3,4,5}.rb`,
  `build/gen-prefill-cache-check.rb`, `build/gen-prefill-bench.rb`,
  `build/gen-arena-size.rb`; testes `test/inkling2_{prefill,prompt_cache,
  generation}_test.rb`.

### F3 (em andamento, `320b4e9`…`d827af8`) — otimização de kernels
Feito:
- **Profiling por kernel**: `build/profile-ops.rb` (`PROFILE=decode|batch`,
  `WIDTH`, `N`) e `build/bench-kernels.rb` (kernels isolados, 200 repetições,
  wall/N). `CITRI_PROFILE_PROMPT=1` / `CITRI_PROFILE=1` ligam os timestamps por
  dispatch (`Compute.begin_prompt`, `Group#op_names`/`#last_times`).
- **Caminho inteiro (dp4a) para todos os tipos quantizados** (`quant_int.glsl`):
  `load_chunk(qtype, base, c, ch)` decodifica um chunk de 32 elementos em 8
  words int8 + multiplicadores (`f`, `m`); `chunk_dot(ch, qxbase)` faz 8
  `dotPacked4x8EXT` contra o registro Q8_0 de ativação (`[d][8 words][bsum]`,
  10 words por 32 colunas, escrito por `quantize_x`).
  Tipos: Q8_0, IQ4_NL, Q2_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ1_S, IQ2_XXS/XS/S,
  IQ3_XXS/S. F16/BF16/IQ1_M/Q2_K/Q3_K ficam escalares.
- **Paralelismo por chunk** nos matvecs: `quant_matvec_tiled`, `moe_gate_up_situ`,
  `moe_down` distribuem `cols/32` chunks pelos 64 threads (antes só `cols/256`
  blocos — 9 threads úteis em 2304 colunas) e decodificam o chunk de peso 1×
  por tile de linhas (16 no matvec, 8/16 no MoE). Caminho escalar F32 mantido
  como fallback (`qx == 0`).
- **Head**: com `qx != 0` usa `quant_matvec_tiled` (201k workgroups); o kernel
  full-row é 4,6× mais lento no caminho inteiro.
- **MoE no decode**: `moe_batch` também para rows == 1 (grade linha × slot,
  `ids` como ordem, sem `moe_plan`); 32 → 5 dispatches por execução de camada.
- **MoE sem barreiras**: `moe_gate_up_situ`/`moe_down` usam 1 wave (32
  threads) por workgroup e `subgroupClusteredAdd` sobre o workgroup inteiro
  (nenhum `barrier()`, nenhum shared); tokens/jobs do tile em registradores
  (`LOAD_TOK`/`LOAD_JOB`). Passe de 128 linhas: 407 → 377 ms
  (moe_gate_up_situ 134 → 108, moe_down 75 → 71).
- **Multi-matvec das projeções de atenção** (`quant_matvec_list.comp`):
  `ATTN_JOBS` em `graph.rb` funde as projeções que leem a mesma linha de
  ativação num dispatch com grade plana sobre a soma das linhas, descritor
  estático de 5 words por job (`[weight, rows, row_start, qtype, row_bytes]`,
  alocado antes de `@temp_base` e escrito em `load_weights`) e até 8 offsets de
  saída nos push constants. Variantes `swa` (não-loop: 6 jobs em inputs[0]),
  `swa_loop` e `global` (q/rel/gate/sink → inputs[0], k(+conv) → inputs[1],
  v(+conv) → inputs[2]). `CITRON_NO_LIST=1` força os matvecs individuais e
  reproduz bit-a-bit o baseline; a fusão também é bit-idêntica (redução em
  árvore igual a `quant_matvec_tiled`). Medido (sem carga externa): decode
  quant_matvec 353 → 153 dispatches (6,2 → 4,5 ms/token), passe de 128 linhas
  377 → 344 ms, prefill 421 tokens 1,59 s (264 tok/s). Tentativa descartada:
  kernel `control` fundido em 1 WG por linha (0,6 ms/controle: 1 WG lendo
  1,2 MB de pesos F32 = sem paralelismo); manter o controle em 2-3 dispatches
  com grade por linha de saída.
- **`rmsnorm_q.comp`**: rmsnorm + registros Q8_0 na mesma passada
  (`s.qx_cache[out] = qx`), usada nas attn norms, `ffn_norm` e `output_norm`;
  remove ~153 dispatches de `quantize_x` por token. Decode: 2404 → 2051
  dispatches/token no total.
- **`control` do loop em 3 dispatches** (`rmsnorm2.comp` + `control_gf.comp`):
  6 → 3 despachos por controle (96 controles/token): 2051 → 1763
  dispatches/token; decode 26,4 → 24,9 ms/run, gen.rb 37,8 ms/token
  (26,5 tok/s), prefill 1,58 s (267 tok/s). `CITRON_OLD_CONTROL=1` reproduz o
  caminho antigo byte a byte (o fundido difere ~1–2 ulp no apply → 0,4% nos
  logits por flips de MoE).
- **Atenção unificada**: `attn_rows` atende decode e lote (o decode deixou de
  usar `attn_scores/attn_softmax/attn_values`, removidos; `s.scratch` não é
  mais alocado). `sigmoid_mul_q.comp` funde o gated mul com a quantização
  Q8_0 do resultado. Prefill × decode bit-idênticos.
- **LUTs de decodificação** (`graph.rb` anexa 2 KiB ao arena de tabelas:
  `IQ4_PAIR_LUT` em word 8448 e `Q2_0_LUT` em word 8704; constantes
  `T_IQ4PAIR`/`T_Q2_0_LUT` em `quant_int.glsl`; os scripts de teste que
  carregam `iq-tables.bin` precisam anexar as mesmas LUTs): substitui os 8
  `iq4_levels` (~350 ops/chunk) por 4 cargas e a expansão SWAR do Q2_0 por
  cargas; logits bit-idênticos. moe_down 72,1 → 65,4 ms/passe; decode
  36,1 ms/token (27,7 tok/s); prefill 1,56 s (270 tok/s).
- **Kernels pequenos**: `rmsnorm`, `mix`, `f32matvec_tiled` com 256 threads e
  `subgroupClusteredAdd` (1 barreira em vez de 6–7);
  `router_topk` com `subgroupClusteredMax`+`Min`;
  `f32matvec_tiled` com grade `rows × ceil(batch/16)`.
- **Validação**: `build/quant-int-ref.cpp` + `build/test-quant-int.rb` (13
  tipos × batch 1/2/full-row, rel ~5e-8 contra a referência desquantizada do
  ggml), `build/test-quant-batch.rb` (escalar, 16 tipos, ~1e-7), logits
  (top-1 igual ao `reference-logits` e ao caminho escalar; relL2 0,4–3% por
  flips de MoE), paridade de prefill em 5 prompts (`gen-prefill-check5.rb`),
  `CITRON_SCALAR=1` reproduz o baseline escalar (relL2 ≤2e-5, top-1 igual).

Restante de F3 (ver §5):
- WMMA/cooperative matrix (gfx11/gfx12) para os matvecs quantizados — o ganho
  restante de 5–10× está na decodificação do chunk de peso (~40–90 instr por
  32 pesos) e no dp4a. Antes disso, barato: tabelas de grid em shared ou
  leitura de 64 bits do par de words (IQ1_S 124 GB/s vs Q6_K 553 GB/s).
- Fusions para cortar dispatches (~2200 por passe de 128 linhas, ~2500/token,
  ~5 µs de barreira por dispatch): `rmsnorm+quantize_x`, `sigmoid_mul+
  quantize_x`, matvecs de atenção que compartilham o mesmo `qx` (q/k/v/gate/
  rel/sink em um dispatch), `router_topk+situ`.
- Atenção para contexto longo (`attn_rows` é O(n_keys) por linha×head; falta
  perfil com N=2048+).
- Links device→device no decode (hoje 24 submissões + cópias host/token).
- Otimizações locais ainda abertas: `moe_gate_up_situ`/`moe_down` já estão sem
  barreiras (1 wave/WG), mas ainda a ~50–70 GB/s de banda efetiva — o
  decodificador IQ (tabelas de grid com thrash de L1) é o limitante; Q2_0 usa
  expansão SWAR (11 ops/4 elementos) e poderia usar uma LUT (256×4 B) anexada
  a `build/iq-tables.bin` (ganho pequeno: o bench por tipo mostrou Q2_0 já
  entre os mais rápidos).

## 3. Profiling por kernel — números atuais

Comandos:
```sh
cd /home/deck/iaEngines/citri
RUBYLIB=lib PROFILE=decode N=5 ruby build/profile-ops.rb
RUBYLIB=lib PROFILE=batch WIDTH=16 N=80 ruby build/profile-ops.rb
RUBYLIB=lib PROFILE=batch WIDTH=128 N=130 ruby build/profile-ops.rb   # um passe de 128 linhas
RUBYLIB=lib ruby build/bench-kernels.rb [rmsnorm mix f32matmul f32matvec_tiled gemv topk moe overhead]
```
- `CITRI_PROFILE_PROMPT=1` faz `record_schedule` chamar
  `Compute.begin_prompt(ctx, mode)` (em vez de `begin_extra`) e `create_context`
  passa `profile_decode=1`. `citri_begin_prompt` (modo 0 = decode) só ajusta o
  `profile_mode`/zera contador/reseta o pool. `timed_dispatches` é zerado por
  schedule cronometrado e `citri_last_times` lê `capacity` queries — passe
  exatamente `op_names(mode).size` do schedule recém-executado.
- `WIDTH=128` funciona para orçamento de timestamps porque o pool é resetado
  por schedule (mesmo assim `pre_a` tem 168 ops × 21 schedules; se algum
  schedule passar de 4096 dispatches, use WIDTH=16).
- Atenção ao ler os números: os timestamps não incluem os gaps entre
  `run_chain` (o passe real de 128 linhas é ~520 ms medido na parede, o
  somatório do perfil dá ~407 ms); use `gen-prefill-bench.rb` para o número
  final.

### R9700, IQ3_S — perfil decode (1763 dispatches/token, 24,9 ms/run)
```
rmsnorm_q            12,4%  (153× 0,020 ms)
quant_matvec_list    11,2%  (104× 0,027 ms)
moe_down             10,9%  (48× 0,057 ms)
mix                  10,5%  (120× 0,022 ms)
moe_gate_up_situ     ~10%   (48× 0,054 ms)
f32matvec_tiled      ~7%    (240× 0,007 ms)  <- down+router (gain/forget fundidos)
quant_matvec_tiled   ~7%    (49× 0,039 ms)
add_scaled/conv/quantize_x/l2clip/attn_*/control_gf ~1-4% cada
por grupo (ms/run): pre_a 2,16 pre_b 0,45 core_a1 4,64 core_a2 3,12 core_a3 1,72
core_b1 4,71 core_b2 3,20 core_b3 1,63 suffix1..3 ~0,80 head 0,86
```
Despachos por token (`/tmp/hist3.rb`, 1763): rmsnorm 240 + rmsnorm_q 153,
f32matvec_tiled 240, conv 192, l2clip 144, mix 120, quant_matvec_list 104,
quantize_x 96, add_scaled 88, control_gf 96, rmsnorm2 96, quant_matvec_tiled 49,
MoE 48×3+48, attn_* 144. (Eram 2404 no início da rodada.)
(baseline F2: 68,0 ms/run; quant_matvec_tiled 22,8, rmsnorm 10,5, router_topk 3,1,
mix 8,2, f32matvec_tiled 5,5.)

### R9700, IQ3_S — perfil lote WIDTH=16 (96,4 ms/run para 16 linhas)
```
moe_gate_up_situ  28,0%  (48× 0,562 ms)
quant_matvec_tiled 20,2% (352× 0,055 ms)
moe_down          18,1%  (48× 0,363 ms)
f32matvec_tiled   10,0%  (336× 0,029 ms)
rmsnorm            9,0%  (392× 0,022 ms)
router_topk 3,2% · mix 2,2% · attn_rows 2,2% · kv_store 1,9% · conv 1,7% · quantize_x 1,5%
```
(baseline F2: 417,6 ms/run; moe_gate_up_situ 132, quant_matvec_tiled 120,
moe_down 34, f32matvec_tiled 37,6, f32matmul 31, rmsnorm 34,7.)

### R9700, IQ3_S — perfil lote WIDTH=128 (344 ms por passe de 128 linhas)
```
moe_gate_up_situ  32,1%  (48× 2,30 ms)
moe_down          21,2%  (48× 1,52 ms)
quant_matvec_list 16,1%  (64× 0,869 ms)
f32matvec_tiled    7,1%  (336× 0,073 ms)
attn_rows          6,4%  (48× 0,46 ms)
quant_matvec_tiled 4,9%  (48× 0,35 ms)
moe_plan           3,8%  (48× 0,27 ms)
```
(baseline F2 neste modo: 506 ms.)

### Bench por qtype (`build/bench-kernels.rb gemvtypes` / `moetypes`)
```
quant_matvec_tiled 3072x2304: batch 1 0,016–0,029 ms; batch 16 0,071–0,084 ms
  (uniforme entre os 13 tipos — a decodificação não domina este kernel)
moe_gate_up_situ (16 experts, 1/8 jobs por expert) banda efetiva da 1 job:
  Q6_K 553 GB/s · Q8_0 465 · IQ3_S 245 · IQ4_NL 235 · IQ4_XS 215 · Q2_0 213
  · IQ3_XXS 204 · Q5_K 201 · Q4_K 200 · IQ2_S 192 · IQ2_XS 184 · IQ2_XXS 166
  · IQ1_S 124  (gargalo: tabelas de grid 2–16 KB com thrash de L1)
moesweep IQ1_S gate_up (16 experts, per = 1/2/4/8): 0,121 / 0,134 / 0,165 / 0,223 ms
```

### Benchmarks isolados (`build/bench-kernels.rb`, ms por dispatch)
```
fill_zero (overhead de dispatch)  0,005
rmsnorm       rows 1/16/128       0,013 (era 0,041)
mix           rows 1/16           0,035 (era 0,165)
router_topk   rows 1/16, n_used 8 0,019 (era 0,157)
f32matvec_tiled 64x4608 batch 16  0,097 (era 0,283)
f32matvec_tiled 128x2304 batch 16 0,038 (era 0,121)
f32matvec_tiled 2304x64 batch 16  0,025 (era 0,034; f32matmul era 0,235)
f32matmul     2304x64 batch 16    0,235  (só p/ comparar: não é mais emitido)
quant_matvec_tiled 3072x2304 Q4_K batch 1/16  0,027 / 0,082
moe_gate_up_situ 128 experts, 1 job/expert    0,897  (132 MB de pesos)
moe_gate_up_situ 128 experts, 8 jobs/expert   1,883
moe_down         128 experts, 1 job/expert    0,489
```

## 4. Build, testes e validação (comandos)

```sh
cd /home/deck/iaEngines/citri
# C (shared): recompilar AMBOS quando mexer em src/ ou ext/citri/common/
cmake --build build/citri-native-inkling2 --parallel 8 --target citri_inkling2_rx7900xtx
cmake --build build/citri-native          --parallel 8 --target citri_qwen4_rx7900xtx
# shaders Inkling2 (26 .comp; quant_int.glsl entra como dependência)
make -f ext/citri/engine/inkling2/rx7900xtx/shaders.mk -j 8 all
# checagem rápida de regressão de codegen (lição 18): deve dar 0
spirv-dis build/inkling2/quant_matvec_tiled.spv | grep -c Function__arr

# testes (sem modelo):
for f in test/inkling2_*_test.rb test/launcher_test.rb; do RUBYLIB=lib ruby "$f"; done
RUBYLIB=lib ruby test/prompt_cache_test.rb   # core, 48 runs ok
RUBYLIB=lib ruby test/memory_budget_test.rb test/open_ai_test.rb test/server_test.rb test/native_test.rb
# com modelo (tokenizer/gguf reais):
CITRI_INKLING2_MODEL=~/iaModels/citron/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf RUBYLIB=lib ruby test/inkling2_tokenizer_test.rb
# pré-existente (Qwen4, não é regressão): test/engine_prompt_cache_test.rb 2F+3E
```
Modelo local: `~/iaModels/citron/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (9,77 GiB,
preset default). IQ4_NL local em
`~/iaModels/llama.cpp/models--ggml-org--Inkling-2-Mini-GGUF/snapshots/e8a2cecf0e78914f07cc27b9be711a9b2c7561d9/Inkling-2-Mini-IQ4_NL.gguf`.

Scripts em `build/` (gitignored, recriáveis):
- `quant-int-ref.cpp` (compilar com `g++ -O2 -I deps/llama.cpp/ggml/include
  build/quant-int-ref.cpp -L build/llama-cpu/bin -lggml -lggml-base
  -Wl,-rpath,$PWD/build/llama-cpu/bin -o build/quant-int-ref`) gera
  `build/inkling2-ref/quant-int/q<type>.bin` (cols, rows, x F32, ref, peso
  bruto, registros qx de 10 words); `test-quant-int.rb` valida `quantize_x` +
  `quant_matvec_tiled` (batch 1 e 2) + `quant_matvec`.
- `test-quant-batch.rb` (escalar, 16 tipos, refs em
  `build/inkling2-ref/quant/q*.bin`), `test-quant.rb` (F32, 14 tipos + F16/BF16).
- `bench-kernels.rb` (kernels isolados), `profile-ops.rb` (perfil por op).
- `gen-cache-check{,2,3,4}.rb`, `gen-prefill-check{,2,3,4,5}.rb`,
  `gen-prefill-cache-check.rb`, `gen-prefill-bench.rb` (`BATCH=N`),
  `gen-prefill-decode-bench.rb`, `gen-arena-size.rb`, `gen.rb` (decode + toks),
  `gen-dump-ops.rb`, `gen-prefill-dump.rb`.
- `diagnostics/inkling2-logits` + `build/inkling2-ref/das-tokens.bin` e
  `das-ref.bin`:
  ```sh
  M=~/iaModels/citron/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf
  RUBYLIB=lib ruby -Ilib diagnostics/inkling2-logits "$M" build/inkling2-ref/das-tokens.bin > /tmp/a.bin 2>/dev/null
  ruby diagnostics/compare-logits 200058 build/inkling2-ref/das-ref.bin /tmp/a.bin
  CITRON_SCALAR=1 RUBYLIB=lib ruby -Ilib diagnostics/inkling2-logits "$M" build/inkling2-ref/das-tokens.bin > /tmp/s.bin 2>/dev/null
  ruby diagnostics/compare-logits 200058 /tmp/s.bin /tmp/a.bin    # int × escalar
  ```
  Resultado atual: top-1 igual ao `reference-logits` nos 5 tokens; int × escalar
  top-1 igual com relL2 0,4–3% (flips de MoE).
- Geração ponta a ponta:
  ```sh
  RUBYLIB=lib ruby build/gen.rb "$M"            # timings de prompt/decode (18 tokens)
  echo "The capital of France is" | RUBYLIB=lib ruby -Ilib bin/citri -e Inkling2 \
    -m "$M" --context-size 256 --reasoning low --temperature 0 --max-output-tokens 16
  ```
- Servidor `/slots`: `--listen 127.0.0.1:PORT --slot-save-path build/slots`;
  `POST /slots/0?action=save|restore` com `{"filename":"s.bin"}` (arquivo
  ~375 MB com 1 checkpoint).

## 5. Próximos passos sugeridos (ordem)

1. **Fusions para cortar dispatches** (decode: ~2500/token, ~5 µs de barreira
   cada; lote 128: ~2200/passe):
   - `rmsnorm` + `quantize_x` num só kernel (norma + registros Q8 na mesma
     passada; a ativação normada só é usada pelo matvec e pelo `l2clip`/`conv`
     em alguns pontos — ver `graph.rb` `rmsnorm`/`quantize_input`), elimina
     ~200 dispatches/passe e uma releitura da linha;
   - matvecs de atenção que compartilham o mesmo `qx` (q/k/v/rel/gate/sink):
     um kernel com tabela de descritores no arena (ou `grid.y` = job) corta
     6–7 dispatches por camada;
   - `sigmoid_mul+quantize_x`, `router_topk+situ`.
2. **WMMA/cooperative matrix** (gfx11/gfx12) para `quant_matvec_tiled` e os
   MoE (reusar o padrão `qwen4_*_wmma`/`tile_dot.glsl`; medir cada tipo antes:
   lição 17/18). Antes disso, o ganho mais barato é reduzir as instruções por
   chunk nos decodificadores: Q2_0 com LUT (anexar 1 KB a
   `build/iq-tables.bin` em `graph.rb`), IQ4_NL/IQ4_XS com LUT de byte→word.
3. **MoE no lote**: investigar latência (1–2 chunks em voo por thread);
   candidatos: 128 threads por workgroup, pré-carregar o próximo chunk
   (software pipelining), ou agrupar 2 experts por tile quando `cnt` é 1.
4. **Atenção longa**: perfil com prompt N=2048+ (`build/profile-ops.rb` com
   `N=2048`); `attn_rows` é O(n_keys) por linha×head (3,4% num passe curto).
5. **Decode device links** (24 submissões → 5): reusar `wire_batch_links` para
   `rows == 1` quando `CITRI_INK_CAPTURE` não estiver setado; preservar
   `@last_segments`.
6. Depois: F4 (KV Q8_0 + Hadamard → 1M), F5 (DSpark), F6 (visão), F7
   (multi-slot/docs/gem/ops). Ops em `~/iaEngines/ops/citri-ops` só com
   autorização explícita (regra do AGENTS.md do usuário).

## 6. Pontos de atenção / armadilhas conhecidas

- **Nunca escrever fora do repo sem autorização** (AGENTS.md global do
  usuário). `build/` é o lugar dos scripts/rascunhos.
- **Arrays locais em shaders** (lição 18): qualquer `uint x[8]`/`float acc[16]`
  indexado por variável (ou dentro de laço que o glslc não desenrola) vira
  `Function` storage — 10× mais lento. Use escalares nomeados com `#define`
  (`a##t`) para acumuladores por linha do tile e confira com
  `spirv-dis ... | grep Function__arr`. Estruturas retornadas por `out`
  (`struct Chunk { uint c0..c7; vec2 f; float m; }`) só ficam em registradores
  se os campos forem escalares nomeados (não arrays).
- **Macros de 16 cópias inlined** (scalar fallback) incham o SPIR-V (~1 MB) e
  deixam a compilação do pipeline lenta; o fallback escalar deve ser um laço
  por linha com uma única instância de `scalar_block_dot`.
- **Normais de redução**: com 64 threads (2 waves) use
  `subgroupClusteredAdd/Max/Min(x, 32)` + `shared` de 2–8 parciais e UMA
  barreira; wave do cluster = `tid >> 5` (0,1). O Qwen4 usa o mesmo padrão
  (`GL_KHR_shader_subgroup_clustered`).
- **`CITRON_SCALAR=1`**: desliga o caminho inteiro (`fast_quant?` falso → qx=0)
  e reproduz o baseline escalar (útil para A/B e validação).
- **`qx` (ativação Q8)**: 10 words por 32 colunas `[d][8 words][bsum]`, `bsum`
  = soma assinada dos 32 quants (termo de mínimo/delta em Q2_0, Q4_K, Q5_K,
  IQ1_S); `quantize_x` escreve, `chunk_dot` lê. O `d` do `quantize_x` difere
  1 ulp do C++ de referência (`amax/127`) — irrelevante.
- **Tabelas de grid** (byte offsets em `quant_int.glsl`): iq2xxs @0 (256×8),
  iq3s @2048 (**512×4**, não ×8!), iq3xxs @4096 (256×4), iq2s @5120 (1024×8),
  iq2xs @13312 (512×8), iq1s @17408 (2048×8). `p.tables` é word offset no arena.
- **`row_bytes` nem sempre é múltiplo de 4** (Q6_K 1890, IQ2_XXS 594, ...): use
  `u32_at(byteoff)` (lê 2 words quando desalinhado) — `byte_at`/`u16_at` para o
  resto.
- **`p.batch`/`p.stride`**: no `quant_matvec_tiled` `p.batch` é o número de
  linhas do schedule (tiles de 16 no shader); no MoE `p.stride` = `rows` do
  schedule (1 no decode → grade linha × slot e `ids` no lugar de `order`).
  `quant_matvec_tiled` agora serve também o head (rows 201k) quando `qx != 0`.
- **Timestamps** (`last_times`): passe exatamente `op_names(mode).size`;
  limite de 4096 dispatches cronometrados por contexto (MAX_TIMESTAMPS=8192).
- **`CITRI_INK_CAPTURE`**: desliga a reutilização de temporárias e a
  orquestração host de decode é necessária para as capturas; não usar batch.
- **Paridade**: comparações lote×decode com MoE variam ~1e-2–4e-2 por flips de
  top-8 (esperado; valide top-1/top-5 e use `CITRON_SCALAR=1` nos dois lados
  para checar 1e-5).
- **GPU hangs**: submissão longa pode estourar `queue_preemption_timeout_ms`
  (9 s) e derrubar o contexto; ao investigar kernel lento, use N pequeno e
  batch pequeno antes de rodar prompt grande.
- **`Schedule#release`** com `peak`: o tamanho do arena é o pico, não o
  `words` final.
- **`prepare!`/`upload!`/`record!`** separados: links precisam dos
  `local_buffer` de todos os grupos antes de gravar schedules.
- **`f32matmul`** só para linhas > 4096 (o tiled é ~7× mais rápido em 2304×64);
  **`f32matvec_tiled`** tem grade `rows × ceil(batch/16)` (o `emit` em
  `graph.rb` precisa multiplicar as linhas).
- **C `src/compute.h`** (`CITRI_SUBTYPES` 64): qualquer rebuild recompila os
  dois `.so`; Qwen4 tem limites próprios (13).
