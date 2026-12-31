# Handoff — Inkling2 (documento para compactação de contexto)

Documento de passagem de turno escrito em 30/12/2026 (atualizado ao fim da
rodada de F3) no branch `inkling2-engine` de `/home/deck/iaEngines/citri`.
Contexto principal está em `INKLING2.md` (arquitetura, decisões, lições 1–19,
checklist de fases §13). Este arquivo resume o estado exato do trabalho, o que
foi medido, o que falta e como reproduzir tudo. **Depois de qualquer
compactação: reler `HANDOFF.md` (este arquivo) e as seções §8, §9, §13 do
`INKLING2.md`.**

## 1. Estado do repositório

- Branch `inkling2-engine`, árvore limpa exceto `.agents/` (não versionado) e
  scripts de apoio em `build/` (gitignored). Todos os binários nativos
  (`build/citri-native-inkling2/*.so`, `build/citri-native/*.so`) e **28
  SPIR-V** (`build/inkling2/*.spv`) recompilados com o estado atual.
- Commits da sessão (do mais antigo ao HEAD):
  1. `af2aad4` … `6048016` — sessão anterior (motor Inkling2 M0–M5, `INKLING2.md`).
  2. `ab66247` — **F1**: prompt/session cache (`PromptCache` do core).
  3. `96d07ea` — **F2**: prefill em lote (potências de dois até 128 linhas).
  4. `b920868` — infraestrutura de profiling por kernel.
  5. `320b4e9` — **F3**: caminho inteiro (`dp4a`) + ativação Q8 por chunk de 32
     colunas para os 13 tipos quantizados (`shaders/inkling2/quant_int.glsl`,
     registros Q8_0 de 10 words); head via `quant_matvec_tiled`;
     `fast_quant?` = `INT_TYPES` (13) com `CITRON_SCALAR=1` para rollback.
  6. `8b18b96` — **F3**: `rmsnorm`/`mix`/`f32matvec_tiled` em 256 threads +
     `subgroupClusteredAdd`; F32 2304×64 (controles de loop) via tiled.
  7. `d4ea844` — **F3**: MoE agrupado no decode (grade linha × slot, `ids` no
     lugar de `order`, sem `moe_plan`); redução por subgroup nos dois MoE.
  8. `d827af8` — **F3**: `router_topk` com `subgroupClusteredMax/Min`;
     `f32matvec_tiled` com grade `rows × ceil(batch/16)`.
  9. `30e6d08` — **F3**: MoE com workgroups de 1 wave (32 threads, sem shared
     nem `barrier()`); `bench-kernels.rb` ganhou `gemvtypes`/`moetypes`/`moesweep`.
  10. `925227a` — docs: auditoria da F2 (limiar do `f32matmul`, nota da
      paridade bit-a-bit, item `(F3)` da F2 marcado como feito em `320b4e9`).
  11. `d51d3a5` — **F3**: multi-matvec das projeções de atenção
      (`quant_matvec_list.comp` + descritor estático no arena + `CITRON_NO_LIST`).
  12. `d44fcb3` — **F3**: corrige as entradas q/k/v nos passes de loop (bug:
      `swa_loop`/`global` usam `inputs[0..2]` distintos), redução em árvore no
      `quant_matvec_list` (bit-idêntico ao caminho não fundido) e `rmsnorm_q`
      (norma + registros Q8_0 na mesma passada).
  13. `e4a73da` — docs da F3 (lição 19).
  14. `06319f4` — **F3**: `control` do loop em 3 dispatches (`rmsnorm2.comp` +
      `control_gf.comp`; `CITRON_OLD_CONTROL=1` para A/B): 2051 → 1763
      dispatches/token.
  15. `2350831` — **F3**: LUTs de decodificação (`IQ4_PAIR_LUT` + `Q2_0_LUT`
      anexadas ao arena de tabelas em `graph.rb`): moe_down −9%.
  16. `9d81f95` — **F3**: `attn_rows` no decode (remove `attn_scores`/
      `attn_softmax`/`attn_values` e o `s.scratch`) + `sigmoid_mul_q`
      (gated mul + quantização Q8_0): 1763 → 1619 despachos/token; prefill ×
      decode **bit-idênticos** (`gen-prefill-check5` relL2 = 0).

### Shaders atuais (`shaders/inkling2/` — 28 `.spv`)

Novos nesta sessão de F3: `quant_int.glsl` (decodificadores inteiros por
chunk), `quant_matvec_list.comp` (multi-matvec fundido),
`rmsnorm_q.comp` (norma + Q8), `rmsnorm2.comp` (norma dupla cur/msg),
`control_gf.comp` (gain/forget/apply fundidos), `sigmoid_mul_q.comp`
(gated mul + Q8).
Removidos: `attn_scores.comp`, `attn_softmax.comp`, `attn_values.comp`
(o decode usa `attn_rows`).
`shaders/inkling2/quant_blocks.glsl` continua sendo o caminho escalar F32
(fallback: `qx == 0`, F16/BF16/IQ1_M/Q2_K/Q3_K e `CITRON_SCALAR=1`).

### Arena de tabelas (`graph.rb`)

`@tables = File.binread('build/iq-tables.bin') + IQ4_PAIR_LUT + Q2_0_LUT`
(o arquivo tem 33792 B; as LUTs somam 2 KiB):
- word **8448** (byte 33792): `IQ4_PAIR_LUT`, 256 words — byte →
  `[level(lo nibble), level(hi nibble), 0, 0]`; usada por `iq4_pair()` em
  `quant_int.glsl` para IQ4_NL (20) e IQ4_XS (23). Constante `T_IQ4PAIR`.
- word **8704** (byte 34816): `Q2_0_LUT`, 256 words — byte → 4 códigos Q2_0
  (2 bits cada). Constante `T_Q2_0_LUT`.
- **Importante**: scripts que rodam shaders isolados carregando
  `build/iq-tables.bin` precisam anexar as mesmas LUTs
  (`build/test-quant-int.rb` e `build/test-quant-batch.rb` já fazem isso;
  `build/bench-kernels.rb` não precisa para timing).

### Flags de ambiente úteis

- `CITRON_SCALAR=1` — desliga o caminho inteiro (`fast_quant?` falso → todas as
  ativações vão em F32, caminho escalar). Reproduz o baseline escalar.
- `CITRON_NO_LIST=1` — desliga o multi-matvec fundido (matvecs individuais).
  Reproduz o caminho não fundido byte a byte.
- `CITRON_OLD_CONTROL=1` — `control` do loop no formato antigo (6 dispatches).
  Reproduz o caminho antigo byte a byte.
- `CITRI_PROFILE=1` / `CITRI_PROFILE_PROMPT=1` — liga timestamps por dispatch
  (usado por `build/profile-ops.rb`).
- `CITRI_INK_CAPTURE=nome1,nome2` — marcas de captura (desliga reutilização de
  temporárias; não usar com batch).
- `CITRON_PREFILL_BATCH` — largura do lote de prefill (potência de dois ≤ 256;
  default 128).
- `CITRI_INKLING2_MODEL` — modelo para os testes.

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
- Validação: `build/gen-cache-check{,2,3,4}.rb` (na época do F1; a
  identidade bit-a-bit com `das-actual.bin` foi perdida depois das mudanças de
  ordem de soma da F3 — ver §3/§4).

### F2 (concluída, `96d07ea`; auditada em `925227a`) — prefill em lote
- Modos `Compute::Mode.pass(pass, rows)` = subtipo `pass*16 + log2(rows)`;
  `CITRI_SUBTYPES` 64 em `src/compute.h` (Qwen4 mantém 13 em
  `qwen4/rx7900xtx/{compute.rb,qwen4.rb,qwen4_prompt_graph.rb}`).
- Kernels multi-linha (`batch`), `@temp_base` com release por camada e arena
  pelo `peak`, `alt_output` em `core_a3`/`core_b3`, `wire_batch_links` +
  `Compute.link` (só `pre_a` recebe host), `run_batch` em 5 submissões,
  `Graph#prefill` em potências de dois; `MemoryBudget.prefill_batch` (default
  128, `CITRON_PREFILL_BATCH`, `BATCH_GROUP_PER_ROW = 640 KiB`, 6 MiB/linha).
- Auditoria de `925227a`: todos os itens da F2 implementados; duas notas:
  limiar do `f32matmul` subiu de >512 para >4096 (F3 — o tiled é ~7× mais
  rápido em 2304×64) e a paridade bit-a-bit com `das-actual.bin` deixou de
  valer depois da F3 (top-1/top-20 continuam iguais; ver §4).
- Validação: `build/gen-prefill-check{,2,3,4,5}.rb`,
  `build/gen-prefill-cache-check.rb`, `build/gen-prefill-bench.rb`,
  `build/gen-arena-size.rb`; testes `test/inkling2_{prefill,prompt_cache,
  generation}_test.rb`.

### F3 (em andamento, `320b4e9` … `9d81f95`) — otimização de kernels

**Feito (tudo validado e commitado):**
1. **Profiling por kernel**: `build/profile-ops.rb` (`PROFILE=decode|batch`,
   `WIDTH`, `N`, `PROMPT`) e `build/bench-kernels.rb` (kernels isolados: 200
   repetições, warmup + mínimo de 3 execuções; casos `rmsnorm`, `mix`,
   `f32matmul`, `f32matvec_tiled`, `gemv`, `topk`, `moe`, `overhead`,
   `gemvtypes`, `moetypes`, `moesweep`, `control`).
   `build/hist-dispatches.rb` conta os despachos por token.
2. **Caminho inteiro (dp4a) para os 13 tipos quantizados** (`quant_int.glsl`):
   `load_chunk(qtype, base, c, ch)` decodifica um chunk de 32 elementos em 8
   words int8 + multiplicadores (`f`, `m`); `chunk_dot(ch, qxbase)` faz 8
   `dotPacked4x8EXT` contra o registro Q8_0 de ativação (`[d][8 words][bsum]`,
   10 words por 32 colunas, escrito por `quantize_x`/`rmsnorm_q`/
   `sigmoid_mul_q`). Tipos: Q8_0, IQ4_NL, Q2_0, Q4_K, Q5_K, Q6_K, IQ4_XS,
   IQ1_S, IQ2_XXS/XS/S, IQ3_XXS/S. F16/BF16/IQ1_M/Q2_K/Q3_K ficam escalares.
3. **Paralelismo por chunk de 32 colunas** nos matvecs: `quant_matvec_tiled`,
   `quant_matvec_list`, `moe_gate_up_situ`, `moe_down` distribuem `cols/32`
   chunks pelos 64 (ou 32) threads e decodificam o chunk de peso 1× por tile
   de linhas (16 no matvec, 8/16 no MoE).
4. **Head** (201k linhas): com `qx != 0` usa `quant_matvec_tiled` (o kernel
   full-row `quant_matvec` ficou só como fallback escalar).
5. **MoE**: `moe_batch` serve decode e lote; no decode a grade é linha × slot
   (`ids` no lugar de `order`, sem `moe_plan`); os dois kernels usam **1 wave
   (32 threads) por workgroup** com `subgroupClusteredAdd` sobre o WG inteiro
   (sem shared nem `barrier()`).
6. **Kernels pequenos**: `rmsnorm`, `mix`, `f32matvec_tiled` com 256 threads +
   `subgroupClusteredAdd`; `f32matvec_tiled` com grade `rows × ceil(batch/16)`;
   `router_topk` com `subgroupClusteredMax` + `subgroupClusteredMin`.
7. **Multi-matvec das projeções de atenção** (`quant_matvec_list.comp`):
   `ATTN_JOBS` em `graph.rb` (variantes `swa`, `swa_loop`, `global`) funde em
   1 dispatch as projeções que leem a mesma linha de ativação; descritor
   estático de 5 words por job no arena (`[weight, rows, row_start, qtype,
   row_bytes]`, `@desc_offset`/`@fusion`, escrito em `load_weights`); até 8
   offsets de saída em push constants; grade plana sobre Σ linhas. Redução em
   árvore igual a `quant_matvec_tiled` (bit-idêntico ao caminho não fundido).
8. **`rmsnorm_q.comp`**: norma + registros Q8_0 na mesma passada
   (`s.qx_cache[out] = qx`), nas attn norms (SWA/global), `ffn_norm` e
   `output_norm` (−153 `quantize_x`/token).
9. **`control` do loop em 3 dispatches** (`rmsnorm2.comp` + `control_gf.comp`):
   6 → 3 por controle (−288 despachos/token). `rmsnorm2` é bit-idêntico ao
   `rmsnorm`; `control_gf` difere ~1–2 ulp do par antigo (apply) → ~0,4% nos
   logits por flips de MoE (`CITRON_OLD_CONTROL=1` reproduz o antigo).
10. **LUTs de decodificação**: `iq4_pair()` (4 cargas) substitui 8
    `iq4_levels` (~350 ops) por chunk em IQ4_NL/IQ4_XS; `Q2_0_LUT` substitui a
    expansão SWAR. Valores idênticos (test-quant-int 5e-8; logits relL2 = 0).
11. **`attn_rows` no decode** (remove `attn_scores`/`attn_softmax`/
    `attn_values` + `s.scratch`; prefill × decode agora bit-idênticos) e
    **`sigmoid_mul_q`** (gated mul + Q8 do `gated` → o matvec `attn_output` usa
    o cache).

**Restante de F3 (ver §5 para ordem e detalhes):**
- **WMMA/cooperative matrix** (gfx11/gfx12) para os matvecs quantizados — o
  ganho restante de 5–10×; hoje `moe_gate_up_situ` + `moe_down` +
  `quant_matvec_list` = ~70% do passe de 128 linhas.
- Decodificadores IQ1_S/IQ2 (tabelas de grid 2–16 KB com thrash de L1:
  IQ1_S 124 GB/s, IQ2_XXS 166, IQ2_XS 184 vs Q6_K 553, Q8_0 465).
- `mix` no decode (2,8 ms/token, 120 despachos com 1–4 WGs cada = latência).
- `moe_plan` no lote (15 ms no passe 128: 1 WG de 128 threads varrendo
  `rows*8` jobs; paralelizar).
- Atenção tiled/flash para contexto longo (perfil com prompt N=2048+).
- Device links no decode (24 submissões → 5; preservar `@last_segments`).
- Opcional: `quantize_x` restante (48/token, `act` do MoE).

## 3. Profiling — números atuais (R9700, IQ3_S, GPU livre)

Comandos:
```sh
cd /home/deck/iaEngines/citri
RUBYLIB=lib ruby build/hist-dispatches.rb                              # contagem por token
RUBYLIB=lib PROFILE=decode N=5 ruby build/profile-ops.rb
RUBYLIB=lib PROFILE=batch WIDTH=16 N=80 ruby build/profile-ops.rb
RUBYLIB=lib PROFILE=batch WIDTH=128 N=130 ruby build/profile-ops.rb   # um passe de 128 linhas
RUBYLIB=lib ruby build/bench-kernels.rb [rmsnorm mix f32matmul f32matvec_tiled gemv topk moe overhead gemvtypes moetypes moesweep control]
```
- `CITRI_PROFILE_PROMPT=1` faz `record_schedule` chamar
  `Compute.begin_prompt(ctx, mode)` (em vez de `begin_extra`) e `create_context`
  passa `profile_decode=1`. `citri_begin_prompt` (modo 0 = decode) só ajusta
  `profile_mode`/zera contador/reseta o pool. `timed_dispatches` é zerado por
  schedule cronometrado e `citri_last_times` lê `capacity` queries — passe
  exatamente `op_names(mode).size` do schedule recém-executado.
- `WIDTH=128` funciona porque o pool de timestamps é resetado por schedule
  (limite 4096 despachos cronometrados por contexto, `MAX_TIMESTAMPS=8192`).
- Atenção ao ler os números: os timestamps não incluem os gaps entre
  `run_chain` (o passe real de 128 linhas é ~520 ms medido na parede, o
  somatório do perfil dá ~339 ms); para o número final use
  `gen-prefill-bench.rb`/`gen.rb`. **Cuidado com carga externa na GPU** (outro
  app usando RADV infla tudo ~1,25×; confira `uptime`) — medições sob carga
  mudam todos os números.

### Benchmarks ponta a ponta (R9700, IQ3_S)
- `build/gen-prefill-bench.rb` (421 tokens, top=1377, `finite=0`):
  `BATCH=128` **1,56 s (269,7 tok/s)**; `BATCH=64` 1,65 s (255,7 tok/s);
  `BATCH=16` 2,53 s (166,2 tok/s). Baseline F2: 9,35 s (50 tok/s) → **6,0×**.
- `build/gen.rb` (prompt 18 tokens, 18 de saída, temp 0):
  **36,4 ms/token (27,4 tok/s)**; `CITRON_SCALAR=1` (rollback): 50,5 ms/token
  (19,8 tok/s). Baseline F2: 64,6 ms/token (15,5 tok/s) → **1,77×**.
- Arena (`build/gen-arena-size.rb`): batch=1 **10 314,3 MiB**; batch=128
  **10 943,6 MiB** (era 10 999,7 no F2; −56 MiB pelo `@scratch_offset`).

### Perfil decode (~1619 despachos/token, 24,98 ms/run)
```
rmsnorm_q            13,0%  (153× 0,021 ms)
quant_matvec_list    11,4%  (104× 0,027 ms)   <- projeções de atenção fundidas
mix                  11,1%  (120× 0,023 ms)
moe_gate_up_situ     10,2%  (48× 0,053 ms)    <- IQ1_S/IQ2/IQ3
quant_matvec_tiled    7,4%  (49× 0,038 ms)    <- head (201k) + outros
moe_down              7,3%  (48× 0,038 ms)    <- IQ4_NL/Q2_0 (LUTs)
f32matvec_tiled       6,2%  (144× 0,011 ms)   <- down/router
rmsnorm2              4,8%  (96× 0,012 ms)
control_gf            4,8%  (96× 0,012 ms)
add_scaled 4,1% · attn_rows 4,1% (48×) · conv 3,5% (192×) · kv_store 2,7%
quantize_x ~2% (48×) · l2clip/router_topk/kv_store/sigmoid_mul_q ~1-2% cada
por grupo (ms/run): pre_a 2,33 pre_b 0,55 core_a1 4,64 core_a2 3,09 core_a3 1,62
core_b1 4,74 core_b2 3,10 core_b3 1,60 suffix1..3 ~0,78 head 0,95
```
Despachos por token (`build/hist-dispatches.rb`, 1619): conv 192, rmsnorm_q
153, f32matvec_tiled 144, l2clip 144, mix 120, quant_matvec_list 104,
control_gf 96, rmsnorm2 96, add_scaled 88, quant_matvec_tiled 49,
sigmoid_mul_q 48, attn_rows 48, router_topk 48, moe_gate_up_situ 48,
quantize_x 48, moe_down 48, moe_combine 48, kv_store 48, rmsnorm 48, softcap 1.

### Perfil lote WIDTH=16 (~84,4 ms/run para 16 linhas)
```
moe_gate_up_situ  26,6%  (48× 0,468 ms)
moe_down          17,3%  (48× 0,304 ms)
quant_matvec_list 13,6%  (104× 0,111 ms)
f32matvec_tiled    7,9%  (144× 0,046 ms)
rmsnorm2           5,9%  (96× 0,052 ms)
rmsnorm_q          5,0%  (152× 0,028 ms)
quant_matvec_tiled 3,5% · mix 3,3% · attn_rows 3,2% · control_gf 2,6%
```
(baseline F2: 417,6 ms/run.)

### Perfil lote WIDTH=128 (338,95 ms por passe de 128 linhas)
```
moe_gate_up_situ  32,2%  (48× 2,274 ms)
moe_down          19,3%  (48× 1,363 ms)
quant_matvec_list 18,3%  (104× 0,596 ms)
attn_rows          6,7%  (48× 0,474 ms)
quant_matvec_tiled 4,9%  (48× 0,346 ms)
moe_plan           4,5%  (48× 0,317 ms)   <- 1 WG varrendo rows*8 jobs (alvo fácil)
control_gf         3,1%  (96× 0,109 ms)
f32matvec_tiled    2,4%  (144× 0,056 ms)
conv               2,3%  (192× 0,040 ms)
router_topk        1,4%  (48× 0,096 ms)
```
(baseline F2 neste modo: 506 ms.)

### Bench por qtype (`build/bench-kernels.rb gemvtypes` / `moetypes` / `moesweep`)
```
quant_matvec_tiled 3072x2304: batch 1 0,016–0,029 ms; batch 16 0,071–0,084 ms
  (uniforme entre os 13 tipos — a decodificação não domina este kernel)
moe_gate_up_situ (16 experts, 1 job/expert), banda efetiva:
  Q6_K 553 GB/s · Q8_0 465 · IQ3_S 245 · IQ4_NL 235 · IQ4_XS 215 · Q2_0 213
  · IQ3_XXS 204 · Q5_K 201 · Q4_K 200 · IQ2_S 192 · IQ2_XS 184 · IQ2_XXS 166
  · IQ1_S 124  (gargalo: tabelas de grid 2–16 KB com thrash de L1)
moesweep IQ1_S gate_up (16 experts, per = 1/2/4/8): 0,121 / 0,134 / 0,165 / 0,223 ms
```
Outros isolados (ms por dispatch): `fill_zero` (overhead) 0,005 · `rmsnorm`
rows 1/16/128 0,013 · `mix` rows 1/16 0,035 · `router_topk` n_used 8 0,019 ·
`f32matvec_tiled` 64×4608 batch16 0,097, 128×2304 batch16 0,038, 2304×64
batch16 0,025 · `f32matmul` 2304×64 batch16 0,235 (não é mais emitido) ·
`quant_matvec_tiled` 3072×2304 Q4_K batch 1/16 0,027 / 0,082 ·
`moe_gate_up_situ` 128 experts 1/8 jobs 0,897 / 1,883 ms · `moe_down` 1/8 jobs
0,489 / 1,120 ms.

## 4. Build, testes e validação (comandos)

```sh
cd /home/deck/iaEngines/citri
# C (shared): recompilar AMBOS quando mexer em src/ ou ext/citri/common/
cmake --build build/citri-native-inkling2 --parallel 8 --target citri_inkling2_rx7900xtx
cmake --build build/citri-native          --parallel 8 --target citri_qwen4_rx7900xtx
# shaders Inkling2 (28 .comp; quant_int.glsl/quant_blocks.glsl/common.glsl são dependências)
make -f ext/citri/engine/inkling2/rx7900xtx/shaders.mk -j 8 all
# checagem rápida de regressão de codegen (lição 18/19): deve dar 0
spirv-dis build/inkling2/quant_matvec_tiled.spv | grep -c Function__arr

# testes (sem modelo):
for f in test/inkling2_*_test.rb test/launcher_test.rb; do RUBYLIB=lib ruby "$f"; done
RUBYLIB=lib ruby test/prompt_cache_test.rb   # core, 48 runs ok
RUBYLIB=lib ruby test/memory_budget_test.rb test/open_ai_test.rb test/server_test.rb test/native_test.rb
# com modelo (tokenizer/gguf reais):
CITRI_INKLING2_MODEL=~/iaModels/citron/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf RUBYLIB=lib ruby test/inkling2_tokenizer_test.rb
# pré-existente (Qwen4, não é regressão): test/engine_prompt_cache_test.rb 2F+3E
```
Estado atual: **todos passam** (chat 88 asserts, generation 26, gguf 28 (com
modelo), prefill 24, prompt_cache 273, sampling 45, tokenizer 25, launcher 11,
prompt_cache 48 runs/385 855 asserts, memory_budget 28, open_ai 243,
native 8; server só skips).

Modelo local: `~/iaModels/citron/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (9,77 GiB,
preset default). IQ4_NL local em
`~/iaModels/llama.cpp/models--ggml-org--Inkling-2-Mini-GGUF/snapshots/e8a2cecf0e78914f07cc27b9be711a9b2c7561d9/Inkling-2-Mini-IQ4_NL.gguf`.

Scripts em `build/` (gitignored, recriáveis):
- **Novos**: `quant-int-ref.cpp` (compilar com `g++ -O2 -I deps/llama.cpp/ggml/include
  build/quant-int-ref.cpp -L build/llama-cpu/bin -lggml -lggml-base
  -Wl,-rpath,$PWD/build/llama-cpu/bin -o build/quant-int-ref`) gera
  `build/inkling2-ref/quant-int/q<type>.bin` (cols, rows, x F32, ref, peso
  bruto, registros qx de 10 words); `test-quant-int.rb` valida `quantize_x` +
  `quant_matvec_tiled` (batch 1 e 2) + `quant_matvec` nos 13 tipos (erro
  relativo ~5e-8; anexa `IQ4_PAIR_LUT`+`Q2_0_LUT` às tabelas);
  `test-quant-batch.rb` (escalar, 16 tipos, ~1e-7; também anexa as LUTs);
  `test-list.rb` (quant_matvec_list: 2 jobs, batch 1/2, ~5e-8);
  `test-list-bf16.rb` (via escalar do list kernel); `bench-kernels.rb`;
  `hist-dispatches.rb`; `profile-ops.rb`.
- F1/F2: `gen-cache-check{,2,3,4}.rb`, `gen-prefill-check{,2,3,4,5}.rb`,
  `gen-prefill-cache-check.rb`, `gen-prefill-bench.rb` (`BATCH=N`),
  `gen-prefill-decode-bench.rb`, `gen-arena-size.rb`, `gen.rb`, `gen-dump-ops.rb`,
  `gen-prefill-dump.rb`.
- Logits (referência llama.cpp CPU em `build/inkling2-ref/das-ref.bin`,
  tokens em `das-tokens.bin`):
  ```sh
  M=~/iaModels/citron/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf
  RUBYLIB=lib ruby -Ilib diagnostics/inkling2-logits "$M" build/inkling2-ref/das-tokens.bin > /tmp/a.bin 2>/dev/null
  ruby diagnostics/compare-logits 200058 build/inkling2-ref/das-ref.bin /tmp/a.bin
  ```
  Estado atual: **top-1 igual ao `reference-logits` nos 5 tokens**, top-20
  overlap 19–20, relL2 1,3–3,2% (explicado pela ativação Q8_0 do matvec da CPU
  do llama.cpp; lição 4). `das-actual.bin` é o baseline F2 (pré-F3): os logits
  de hoje diferem ~1–3% dele por flips de MoE (lição 16/19); `CITRON_SCALAR=1`
  / `CITRON_NO_LIST=1` / `CITRON_OLD_CONTROL=1` servem para A/B bit-exato entre
  caminhos.
- Paridade prefill × decode: `build/gen-prefill-check5.rb` (5 prompts):
  **relL2 = 0 (bit-idêntico)**, top-1 MATCH, overlap5 4–5/5.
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

1. **`moe_plan` no lote** (barato, 15 ms no passe de 128 = 4,5%): hoje é 1 WG
   de 128 threads varrendo `rows*8` (1024) jobs por expert; paralelizar (ex.:
   uma WG por bloco de experts ou uma passada por job com atomic por expert).
2. **`mix` no decode** (2,8 ms/token, 120 despachos com 1–4 WGs cada):
   investigar latência (256 threads/WG em 1–3 WGs, reduções e 2 barreiras);
   opções: 1 WG por (query × estado) com redução em 2 estágios, ou fundir as
   duas normas/dots por estado; também medir em `bench-kernels.rb`.
3. **Decodificadores IQ1_S/IQ2** (moE gate_up = 110 ms/passe): tabelas de grid
   com thrash de L1 (IQ1_S 16 KB @ 124 GB/s). Candidatos: ler o par de words
   do grid com uma carga de 64 bits, reduzir `ksigns`/`negate_bytes`, tabela em
   shared (só vale para o caminho em lote, onde cada WG faz milhares de
   lookups).
4. **WMMA/cooperative matrix** (gfx11/gfx12) para `quant_matvec_tiled`/MoE — o
   ganho restante de 5–10×. Começar com um spike em 1 kernel (ex.: IQ4_NL/Q8_0,
   seguindo `qwen4_iq4_matrix_prompt.comp`/`tile_dot.glsl`), medindo contra o
   caminho por chunk antes de generalizar; atenção ao layout: o Inkling2 lê os
   blocos GGUF crus (o Qwen4 repacka os pesos em tiles no load).
5. **Atenção para contexto longo**: perfil com prompt N=2048+
   (`build/profile-ops.rb` com `PROMPT=...`) para medir `attn_rows` (3,3% no
   passe curto, cresce O(n_keys)); depois tiled/flash-like (blocos de 256 já
   existem em `attn_rows`).
6. **Device links no decode** (24 submissões → 5): reusar `wire_batch_links`
   para `rows == 1` quando `CITRI_INK_CAPTURE` não estiver setado; preservar
   `@last_segments` (ler outputs dos grupos no staging após as chains, com
   `alt_output` nos passes ímpares).
7. Opcional: `quantize_x` restante (48/token, `act` do MoE), `conv` 192
   despachos/token.
8. Depois: F4 (KV Q8_0 + Hadamard → 1M), F5 (DSpark), F6 (visão), F7
   (multi-slot/docs/gem/ops). Ops em `~/iaEngines/ops/citri-ops` só com
   autorização explícita (regra do AGENTS.md do usuário).

## 6. Pontos de atenção / armadilhas conhecidas

- **Nunca escrever fora do repo sem autorização** (AGENTS.md global do
  usuário). `build/` é o lugar dos scripts/rascunhos.
- **Arrays locais em shaders** (lição 18): qualquer `uint x[8]`/`float acc[16]`
  indexado por variável (ou dentro de laço que o glslc não desenrola) vira
  `Function` storage — 10× mais lento. Use escalares nomeados com `#define`
  (`a##t`) e confira com `spirv-dis ... | grep Function__arr`. Estruturas
  retornadas por `out` (`struct Chunk { uint c0..c7; vec2 f; float m; }`) só
  ficam em registradores se os campos forem escalares nomeados.
- **Macros de 16 cópias inlined** incham o SPIR-V e deixam a compilação do
  pipeline lenta; o fallback escalar deve ser um laço por linha (1 instância de
  `scalar_block_dot`).
- **Reduções**: com 64 threads (2 waves) use `subgroupClusteredAdd/Max/Min(x,
  32)` + `shared` de 2–8 parciais e UMA barreira; wave = `tid >> 5` (0,1).
  Para kernel muito pequeno (1–4 WGs) prefira 256 threads (8 waves) por WG. O
  Qwen4 usa o mesmo padrão (`GL_KHR_shader_subgroup_clustered`).
- **Fusões e identidade numérica** (lição 19): valide com `compare-logits`
  (relL2 = 0) contra o caminho antigo, não só top-1 — o bug dos passes de loop
  (k/v lendo `inputs[0]` em vez de `inputs[1..2]` no `swa_loop`) mudava 1–10%
  os logits sem mudar o top-1. Iguale a ordem de redução (subgroup vs árvore dá
  ~1e-7 → 1–2% nos logits por flips de MoE). `CITRON_NO_LIST=1` e
  `CITRON_OLD_CONTROL=1` existem para esse A/B. O par `control_gf` ×
  `control_apply`+2 matvecs difere ~1–2 ulp no apply (documentado; `precise`
  muda o codegen e não ajuda a igualar ao caminho antigo).
- **`CITRON_SCALAR=1`**: desliga o caminho inteiro (`fast_quant?` falso → qx=0,
  caminho escalar F32).
- **`qx` (ativação Q8)**: 10 words por 32 colunas `[d][8 words][bsum]`, `bsum`
  = soma assinada dos 32 quants (termo de mínimo/delta em Q2_0, Q4_K, Q5_K,
  IQ1_S); escrito por `quantize_x`/`rmsnorm_q`/`sigmoid_mul_q`, lido por
  `chunk_dot`. `s.qx_cache[out] = qx` evita o `quantize_x` seguinte.
- **Tabelas**: byte offsets em `quant_int.glsl`: iq2xxs @0 (256×8), iq3s @2048
  (**512×4**, não ×8), iq3xxs @4096 (256×4), iq2s @5120 (1024×8), iq2xs
  @13312 (512×8), iq1s @17408 (2048×8); LUTs novas em **word 8448**
  (`IQ4_PAIR_LUT`) e **word 8704** (`Q2_0_LUT`) — anexadas em `graph.rb`
  (`@tables`); scripts de teste que carregam `iq-tables.bin` precisam anexar as
  mesmas LUTs. `p.tables` é word offset no arena.
- **`row_bytes` nem sempre é múltiplo de 4** (Q6_K 1890, IQ2_XXS 594, ...): use
  `u32_at(byteoff)` (lê 2 words quando desalinhado) — `byte_at`/`u16_at` para o
  resto.
- **`p.batch`/`p.stride`**: no `quant_matvec_tiled`/list `p.batch` é o número
  de linhas do schedule (tiles de 16 no shader, clamp `min(base+t, batch-1)`);
  no MoE `p.stride` = `rows` do schedule (1 no decode → grade linha × slot e
  `ids` no lugar de `order`). `f32matvec_tiled` tem grade `rows ×
  ceil(batch/16)` (o `emit` em `graph.rb` multiplica as linhas).
- **`quant_matvec_list`**: descritor estático de 5 words por job
  (`[weight, rows, row_start, qtype, row_bytes]`); `ATTN_JOBS` tem `swa`
  (todos em `inputs[0]`), `swa_loop` e `global` (q/rel/gate/sink →
  `inputs[0]`, k(+conv) → `inputs[1]`, v(+conv) → `inputs[2]`); os outs são
  alocados na ordem original das projeções para não deslocar o layout.
- **`attn_rows`** atende decode e lote (1 WG por (linha, head), online softmax
  em blocos de 256 com sink 0); `attn_scores/attn_softmax/attn_values` foram
  removidos junto com `@scratch_offset`/`s.scratch`.
- **Timestamps** (`last_times`): passe exatamente `op_names(mode).size`;
  limite de 4096 despachos cronometrados por contexto (MAX_TIMESTAMPS=8192);
  perfilar lote com `WIDTH=16` (ou 128 com 1 passe).
- **Carga externa na GPU**: outro app (ex.: emulador) usando RADV infla as
  medições ~1,25×; confira `uptime`/`ps` antes de concluir que algo regrediu.
- **`CITRI_INK_CAPTURE`**: desliga a reutilização de temporárias e a
  orquestração host de decode é necessária para as capturas; não usar batch.
- **GPU hangs**: submissão longa pode estourar `queue_preemption_timeout_ms`
  (9 s) e derrubar o contexto; ao investigar kernel lento, use N pequeno e
  batch pequeno antes de rodar prompt grande.
- **`Schedule#release`** com `peak`: o tamanho do arena é o pico, não o
  `words` final.
- **`prepare!`/`upload!`/`record!`** separados: links precisam dos
  `local_buffer` de todos os grupos antes de gravar schedules.
- **`f32matmul`** só para linhas > 4096 (o tiled é ~7× mais rápido em 2304×64).
- **C `src/compute.h`** (`CITRI_SUBTYPES` 64): qualquer rebuild recompila os
  dois `.so`; Qwen4 tem limites próprios (13).
