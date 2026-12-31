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
  17. `ffaa89c` — docs: `HANDOFF.md` reconstruído + §6 do `INKLING2.md` com a
      lista atual de shaders.
  18. `a5a7672` — **F3**: `moe_plan` paralelo (1 workgroup de 1 wave por
      expert + `subgroupBallot`; ordem idêntica à sequencial). Passe de 128
      linhas: `moe_plan` 15,2 → 4,8 ms; **338,95 → 324,85 ms**.
  19. `e5bccaf` — **F3**: links de dispositivo no decode (24 submissões → 5;
      `wire_links` vale para rows==1 e liga o head; `@output_slots` com um slot
      por passe; `CITRON_NO_LINKS=1` para A/B, logits bit-idênticos).
      Decode 25,8 → 24,3 ms/token.
  20. `6d974e6` — **engine**: `Sampling#sample_logits` sem bloco por token do
      vocabulário (`Array#max`/`index` no ganancioso, `Array#max(k)` + uma
      varredura no top-k): sampling 11,7 → 4,4 ms/token, `gen.rb` 37,7 →
      **21 ms/token (45–48 tok/s)**.
  21. `12650f2` — **F3**: `mix` e `quantize_x` sem arrays em Function storage
      (eram os 2 últimos shaders com `Function__arr`): `mix` rows=1 0,027 →
      0,018 ms, `quantize_x` 0,010 → 0,004 ms; logits bit-idênticos.
  23. `75b4b5a` — **F3**: atenção com K coalescido (8 lanes por chave +
      `subgroupClusteredAdd(dot, 8)`, rel bias nas 8 lanes, `sh_r[16]`):
      prefill 2048 tokens 10,2 → 7,2 s e 8192 60,7 → 30,3 s; `attn_split` no
      lote 21,5 → 6,6 ms/passe.
  24. `5b230bd` — **F3**: `moe_down` com 2 linhas de saída por workgroup
      (`load_qx`/`chunk_dot_q` em `quant_int.glsl`): 76 → 53 ms no passe de
      128 linhas, logits bit-idênticos. Tentativas de 2 linhas em
      `moe_gate_up_situ` e `quant_matvec_list` descartadas (spills, lição 23).
  25. `c105354` — **F3**: `conv` duplo (k/v) + `moe_combine` fundido no conv
      do FFN (`combw`): 1339 → 1243 despachos/token, `moe_combine` removido.
  26. `762ea3a` — **F3**: atenção com anel mascarado e soma de V em 2
      acumuladores: lote/WIDTH=128 attn_split 6,6 → 2,7 ms; prefill 2048
      tokens 7,2 → 6,3 s; decode a 2048 chaves 19,5 → 15,2 ms.
  27. `55edc8d` — **F3 WMMA**: `quant_matvec_wmma.comp` (matvec quantizado em
      lote, 64 linhas × 32 tokens por WG de 256 threads), spike +
      `Compute.probe_matrix_layout`/`add_matrix_kernel`/variante rdna4:
      quant_matvec_tiled 17,7 → 8,1 ms.
  28. `4ee7684` — **F3 WMMA**: `moe_gate_up_situ_wmma.comp` +
      `moe_down_wmma.comp`: gate_up 110 → 46,8 ms, down 59 → 31,9 ms; prefill
      421 tokens 1,29 → 1,02 s.
  29. `22fc245` — **F3 WMMA**: `quant_matvec_list_wmma.comp` (jobs inteiros;
      escalares F16/BF16 no quant_matvec_list), segunda metade de jobs ociosa
      pulada nos MoE, `f16/bf16_block` em pares de words: list 61 → 28 ms +
      24 ms escalares; prefill 421 tokens 0,92–0,96 s (~440–458 tok/s).
  22. `57d243b` — **F3**: fusões de despacho no decode (`conv` + add residual,
      `attn_prep` = 3 l2clips + vnorm + `kv_store`, `attn_split` +
      `attn_combine` com o gate/Q8, `rmsnorm_q` por cluster de 32 lanes, `mix`
      desenrolado) e **atenção em splits**: 1619 → **1291 → 1339**
      despachos/token; decode curto 23,1 → 21,1 ms/run; **contexto 2048:
      47,9 → 20,5 ms**, 8192: 24,1 ms; prefill/lote 322,7 ms/passe; 24
      shaders.

### Shaders atuais (`shaders/inkling2/` — 28 `.spv`; 4 com variante rdna4)

Novos nesta sessão de F3: `quant_int.glsl` (decodificadores inteiros por
chunk), `quant_matvec_list.comp` (multi-matvec fundido),
`rmsnorm_q.comp` (norma + Q8, quantização por cluster de 32 lanes),
`rmsnorm2.comp` (norma dupla cur/msg), `control_gf.comp`
(gain/forget/apply fundidos), `attn_prep.comp` (clips q/k/r + vnorm +
gravação do anel K/V F16), `attn_split.comp` + `attn_combine.comp`
(atenção em splits + gate/Q8), e os 4 de **WMMA** (cooperative matrix
16x16x16 int8): `quant_matvec_wmma.comp`, `quant_matvec_list_wmma.comp`,
`moe_gate_up_situ_wmma.comp`, `moe_down_wmma.comp` (variantes `-DRDNA4_ACC` em
`build/inkling2/rdna4/`, selecionadas por `Compute.probe_matrix_layout`:
0 nenhum, 1 RDNA3, 2 RDNA4; `CITRON_FORCE_SCALAR=1` força o caminho por
chunk; os kernels WMMA são registrados com `Compute.add_matrix_kernel`).
Removidos: `attn_scores.comp`, `attn_softmax.comp`, `attn_values.comp`,
`l2clip.comp`, `kv_store.comp`, `sigmoid_mul.comp`, `sigmoid_mul_q.comp`,
`add_scaled.comp`, `attn_rows.comp` (→ `attn_split` + `attn_combine`) e
`moe_combine.comp` (→ `combw` do `conv`).
Reescritos para eliminar Function storage: `mix.comp` (laço de elementos por
fora com acumuladores nomeados por estado, desenrolado 2x), `quantize_x.comp`
(lê o bloco de 32 floats duas vezes em vez de `vals[32]`), `moe_plan.comp`
(1 WG de 32 threads por expert com ballot; grid = 128). Nenhum dos 28
shaders tem `Function__arr` (`spirv-dis ... | grep -c Function__arr` = 0).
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
- `CITRON_NO_LINKS=1` — decode no caminho antigo por grupo (submissão +
  escrita/leitura de host por grupo). Logits bit-idênticos ao caminho com
  links (`build/gen-links-check.rb` + `cmp`).
- `CITRON_FORCE_SCALAR=1` — desliga o WMMA (`probe_matrix_layout` = 0): o
  lote volta aos kernels por chunk (`quant_matvec_tiled`/`list`/
  `moe_gate_up_situ`/`moe_down`). Rollback do caminho cooperative matrix.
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
12. **`moe_plan` paralelo** (`a5a7672`): 1 workgroup de 1 wave (32 threads)
    por expert com `subgroupBallot` para o prefixo dentro de cada bloco de 32
    jobs → ordem idêntica à varredura sequencial. Passe de 128 linhas:
    `moe_plan` 15,2 → 4,8 ms (338,95 → 324,85 ms no total). Validado com
    `build/test-moe-plan.rb` (counts/order iguais nos 5 `rows`, 5,8× em
    isolamento).
13. **Links de dispositivo no decode** (`e5bccaf`): 24 submissões → 5
    (prelúdio, 3 passes do core, sufixo + head). `wire_links` (era
    `wire_batch_links`) vale também para rows==1 e liga o head; os grupos de
    loop guardam um slot de saída por passe (`@output_slots`) para os
    segmentos de `@last_segments` ficarem no staging (`read_output(pass:)`).
    `CITRON_NO_LINKS=1` volta ao caminho antigo byte a byte
    (`build/gen-links-check.rb` + `cmp`). Ganho: 25,8 → 24,3 ms/token (as 19
    submissões custavam só ~1,5 ms).
14. **`mix`/`quantize_x` sem Function storage** (`12650f2`): eram os 2 últimos
    shaders com `Function__arr`. `mix` com o laço de elementos por fora e um
    par de acumuladores nomeado por estado (9 rodadas de cargas independentes
    em vez de 45 seriais no decode); `quantize_x` lê o bloco de 32 floats duas
    vezes. `mix` rows=1 0,027 → 0,018 ms; `quantize_x` 0,010 → 0,004 ms;
    logits bit-idênticos.
15. **Sampling sem bloco por token do vocabulário** (`6d974e6`, engine, fora
    dos kernels): `sample_logits` gastava 11,7 ms/token (31% do decode em
    parede): `Array#max`/`index` no ganancioso (9,7 → 1,6 ms), `Array#max(k)` +
    varredura `while` no top-k (20,6 → 7,3 ms), fallback com NaN via `rescue`.
    Sampling 4,4 ms/token; `gen.rb` 37,7 → **20,9–22,3 ms/token (45–48 tok/s)**.
16. **Fusões de despacho no decode** (`57d243b`):
    - `conv` absorveu o `add_scaled` dos resíduos de atenção e FFN (`addv`);
      `attn_prep` fundiu os 3 `l2clip` + `rmsnorm` do v + `kv_store` (grade
      linhas × 64 tarefas, 256 threads para as reduções saírem idênticas);
      `attn_rows` + `sigmoid_mul_q` viraram `attn_split` + `attn_combine`
      (gate e Q8 no combine); `rmsnorm_q` quantiza com um bloco por cluster de
      32 lanes (0,019 → 0,013 ms; 153/token); `mix` desenrolado 2x (4 estados
      rows=1: 0,020 → 0,015 ms). 1619 → 1291 despachos/token, logits
      bit-idênticos ao HEAD anterior em contexto curto.
17. **Atenção em splits** (`57d243b`): 1 WG por (linha, head) tinha 24 WGs de
    2 waves em 64 CUs → latência: 0,87 ms por dispatch com 1024 chaves e
    1,7 ms com 2048 (~70% do token a 2048). `attn_split` distribui os blocos
    de 256 chaves por `ATTN_SPLITS` (8 no decode, 1 no lote) e grava parciais
    (m, l, acc[128]); `attn_combine` junta por log-sum-exp, aplica o gate e
    escreve os registros Q8. **Contexto 2048: 47,9 → 20,5 ms; 8192: 24,1 ms**;
    decode curto 21,1 ms/run (1339 despachos); lote 322,7 ms/passe de 128
    linhas. n_blocks ≤ n_split (contexto ≤ 1024 chaves) → prefill × decode
    ainda bit-idêntico; acima disso a saída da atenção difere ~4e-6 (MoE
    amplifica para ~10% nos logits, top-1/top-5 preservados — lição 22).
18. **Atenção com K coalescido** (`75b4b5a`): 8 lanes por chave no passe de
    scores (8 chaves por rodada, cada load cobre 8 words consecutivas da chave)
    com `subgroupClusteredAdd(dot, 8)`; rel bias dividido nas 8 lanes + vetor
    do head em shared. Prefill 2048 tokens 10,2 → 7,2 s; **8192 tokens 60,7 →
    30,3 s**; `attn_split` no lote 21,5 → 6,6 ms; decode 0,024 → 0,016 ms.
    O dot reagrupado muda ~1e-7 (~0,6% nos logits por flips de MoE).
19. **`moe_down` com 2 linhas de saída por workgroup** (`5b230bd`): `Qx` /
    `load_qx` / `chunk_dot_q` em `quant_int.glsl` (o registro de 10 words é
    lido 1× e usado contra 2 chunks de peso); 16 acumuladores nomeados, mesmo
    orçamento de registradores: moe_down 76 → 53 ms no passe de 128 linhas;
    logits bit-idênticos. Em `moe_gate_up_situ` (4 chunks + 32 acc) e em
    `quant_matvec_list` (2×16 e 2×8) o mesmo bloqueio **piorou** (spills do
    ACO; lição 23 do INKLING2.md) — não repetir sem WMMA.
20. **`conv` duplo + `moe_combine` no conv do FFN** (`c105354`): `conv.comp`
    ganhou `pair` (segunda conv no mesmo slot de estado em ch_offset+channels:
    k_conv+v_conv numa submissão) e `combw` (soma dos 8 experts ponderada por
    `weights` antes da conv do FFN: remove o dispatch `moe_combine` e o buffer
    `moe`; a marca `ffn_moe_out` deixa de existir). 1339 → 1243 despachos/token;
    perfil decode 20,5 → 19,9 ms/run; lote ~303 → ~294 ms.
21. **Atenção: anel mascarado + V em 2 acumuladores** (`762ea3a`): índice do
    anel por máscara (RING é potência de dois) em vez de `%`, dois acumuladores
    na soma de V, base invariante fora do laço: lote attn_split 6,6 → 2,7 ms;
    prefill 2048 tokens 7,2 → 6,3 s; decode 2048 chaves 19,5 → 15,2 ms.
22. **WMMA no matvec quantizado em lote** (`55edc8d`): spike em
    `build/exp/wmma` (relL2 1,7e-7, 3–5×) e `quant_matvec_wmma.comp`:
    WG de 256 threads (8 subgrupos wave32) = 64 linhas × 32 tokens; 2
    `coopMatMulAdd` por chunk (K=16 = colunas baixas/altas, casando com
    f.x/f.y) e `dx*(f.x*lo + f.y*hi - m*bsum)` no epílogo (13 tipos);
    layout do acumulador por geração (`-DRDNA4_ACC`), variante em
    `build/inkling2/rdna4/`, `Compute.probe_matrix_layout`;
    `add_matrix_kernel` (wave32). quant_matvec_tiled 17,7 → 7,9 ms.
23. **WMMA nos MoE em lote** (`4ee7684` + `22fc245`):
    `moe_gate_up_situ_wmma.comp`/`moe_down_wmma.comp`, WG = 64 linhas × 32
    jobs (2 metades de 16; a segunda pula o trabalho de matriz quando o expert
    tem ≤ 16 jobs — a média é 8 no lote 128), 2 chunks por estágio, grade
    (linhas/64) × 128 experts: gate_up 110 → 44,9 ms, down 59 → 30,3 ms.
24. **WMMA na lista de projeções** (`22fc245`): `quant_matvec_list_wmma.comp`
    para os jobs inteiros (descritor com tile_start de 64 linhas, grade
    achatada); jobs F16/BF16 seguem no `quant_matvec_list` (escalar) numa
    submissão própria (`allocate_fusion_desc` gera 3 tabelas: todos/inteiros/
    escalares). Lista 61 → 28 ms + 24 ms escalares; `f16_block`/`bf16_block`
    leem 2 elementos por `u32_at` (bit-idêntico).

**F3 concluída.** Todos os itens do checklist (§13 do INKLING2.md) estão
fechados; os dois avaliados sem mudança (decodificadores IQ e bloqueio de
2 linhas nos matvecs) estão documentados com as medições. O próximo grande
passo é a **F4** (KV Q8_0 + rotação Hadamard → 1M no R9700).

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
- `build/gen-prefill-bench.rb` (421 tokens, top=1377, `finite=0`, GPU livre):
  `BATCH=128` **0,92–0,96 s (437–458 tok/s)**; `BATCH=16` 2,52 s (167 tok/s).
  Baseline F2: 9,35 s (50 tok/s) → **~10×**. (Medições com outro app na GPU
  dão ~1,1 s — confira `uptime`.)
- `build/gen.rb` (prompt 18 tokens, 18 de saída, temp 0, GPU livre):
  **19,9 ms/token (50,2 tok/s)** = `decode_token` ~15,5 ms + sampling 4,4 ms +
  ~1 ms de engine (`build/bench-decode-split.rb`); com `CITRON_SCALAR=1`
  (rollback) 50,5 ms/token (19,8 tok/s). Baseline F2: 64,6 ms/token
  (15,5 tok/s) → **~3,2×**.
- Arena (`build/gen-arena-size.rb`): batch=1 **10 315,0 MiB**; batch=128
  **10 908,9 MiB** (era 10 999,7 no F2).

### Perfil decode (~1243 despachos/token, 19,7–19,9 ms/run em contexto curto)
```
quant_matvec_list    13,4%  (104× 0,026 ms)   <- projeções de atenção (decodifica por chunk)
moe_gate_up_situ     12,3%  (48× 0,052 ms)
mix                  10,2%  (120× 0,017 ms)
rmsnorm_q             9,8%  (153× 0,013 ms)
quant_matvec_tiled    8,9%  (49× 0,036 ms)    <- head (201k) + outros
moe_down              8,8%  (48× 0,037 ms)
f32matvec_tiled       7,6%  (144× 0,011 ms)
conv                  6,4%  (144× 0,009 ms)   <- k/v num dispatch + add + combine
rmsnorm2              5,8%  (96× 0,012 ms)
control_gf            4,5%  (96× 0,009 ms)
attn_split            3,6%  (48× 0,015 ms)
attn_combine          3,1%  (48× 0,013 ms)
router_topk 2,7% · attn_prep 1,7% · quantize_x 1,1% · softcap 0,0%
por grupo (ms/run): pre_a 1,8 pre_b 0,36 core_a1 4,1 core_a2 2,8 core_a3 1,4
core_b1 4,3 core_b2 2,8 core_b3 1,5 suffix1..3 ~0,7 head 1,1 (sob carga)
```
Despachos por token (`build/hist-dispatches.rb`, 1243): conv 144, rmsnorm_q
153, f32matvec_tiled 144, mix 120, quant_matvec_list 104, rmsnorm2 96,
control_gf 96, quant_matvec_tiled 49, attn_prep 48, attn_split 48,
attn_combine 48, router_topk 48, moe_gate_up_situ 48, quantize_x 48, moe_down
48, softcap 1.

### Contexto longo (`build/bench-long-ctx.rb`, `CTX=N`)
```
decode: pos=2048 15,3 ms · 4096 16,0 ms · 8192 17,2 ms
        (sem splits: 47,9 ms a 2048; com splits sem K coalescido: 20,5/24,1)
prefill 2048 tokens ~4,2 s · 8192 tokens 18,6 s
        (início da F3: 10,2 s / 60,7 s)
```
- `build/bench-attn.rb` / `bench-attn2.rb` medem `attn_rows`/`attn_split`
  isolados (grade 24 WGs no decode): 1024 chaves 0,87 ms e 2048 1,7 ms antes
  dos splits (24 WGs de 2 waves em 64 CUs = latência, não banda).
- `build/test-attn-split.rb`: `attn_combine` com nsplit 1/2/4/8/16 → saída
  `gated` idêntica em n_blocks ≤ nsplit e ~4e-6 acima (reagrupamento do online
  softmax); `build/check-attn-splits.rb` mostra os logits de decode a pos 1024
  com splits 1 vs 8 (~10% de relL2 **por flips de MoE**, top-1/top-5 iguais).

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

### Perfil lote WIDTH=128 (~188 ms por passe de 128 linhas)
```
moe_gate_up_situ_wmma  44,9 ms (48× 0,94 ms)  <- era 110 (chunk)
moe_down_wmma          30,3 ms (48× 0,63 ms)  <- era 76 no início da F3
quant_matvec_list_wmma 28,3 ms (104× 0,27 ms) <- jobs inteiros
quant_matvec_list      23,6 ms (64× 0,37 ms)  <- jobs F16/BF16 (escalar)
control_gf             10,0 ms (96× 0,10 ms)
conv                   10,1 ms (144× 0,07 ms)
quant_matvec_wmma       7,9 ms (48× 0,16 ms)  <- era 17,7 (tiled)
f32matvec_tiled         8,0 ms (144× 0,056 ms)
attn_combine            5,2 ms (48× 0,11 ms)
attn_split              2,7 ms (48× 0,057 ms)
moe_plan                0,5 ms
```
(baseline F2 neste modo: 506 ms; número ponta a ponta: `gen-prefill-bench`
0,92–0,96 s para 421 tokens.)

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
rows 1/16/128 0,013 · `mix` rows 1/16 **0,018**/0,017 (era 0,027/0,035) ·
`router_topk` n_used 8 0,019 · `moe_plan` rows 128 0,015 (era 0,088) ·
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
  `hist-dispatches.rb`; `profile-ops.rb`; `test-moe-plan.rb` (counts/order do
  `moe_plan` novo × o antigo em `build/moe_plan_old.spv`, gerado com
  `git show <rev>:shaders/inkling2/moe_plan.comp > build/moe_plan_old.comp &&
  glslc --target-env=vulkan1.3 -O -I shaders/inkling2 build/moe_plan_old.comp -o build/moe_plan_old.spv`);
  `gen-links-check.rb` (grava os logits de 5 tokens de decode; rodar com e sem
  `CITRON_NO_LINKS=1` e comparar com `cmp`); `bench-decode-split.rb` (tempos
  por token de `decode_token`/`sample_logits`/`Vocab.piece` via wrapper);
  `gen-logits-dump.rb <out>` (logits de 3 tokens de decode, para A/B bit-exato
  entre commits com `cmp`); `bench-iq-table.rb [label path.spv ...]` (MoE
  gate/up com tabelas IQ reais e pesos aleatórios);
  `bench-long-ctx.rb` (`CTX=N`: prefill em lote + decode a várias posições);
  `profile-long.rb`; `bench-attn.rb`/`bench-attn2.rb` (attn isolado, decode e
  lote); `test-attn-split.rb` (attn_split+combine, nsplit 1..16);
  `check-attn-splits.rb <out> <splits> <pos>` (força o `ATTN_SPLITS`);
  `exp/wmma/bench-wmma.rb` + `bench-wmma-lib.rb` (spike WMMA contra
  `quant_matvec_tiled` no mesmo arena; usar `add_matrix_kernel` para o kernel
  WMMA, senão o ctx pega wave64).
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
  / `CITRON_NO_LIST=1` / `CITRON_OLD_CONTROL=1` / `CITRON_NO_LINKS=1` servem
  para A/B bit-exato entre caminhos (os dois últimos têm par bit-idêntico; o
  par `control_gf` difere ~1–2 ulp).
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

**F3 concluída.** Próximo: **F4** (KV Q8_0 + rotação Hadamard → 1M no R9700),
depois F5 (DSpark), F6 (visão), F7 (multi-slot/docs/gem/ops). Sugestões
pontuais que sobraram desta fase (opcionais, fora do checklist):
1. Jobs escalares F16/BF16 do `quant_matvec_list` (23,6 ms no passe de 128 =
   12%): usar a forma f16×f16→f32 do cooperative matrix (BF16→f16 exato;
   ativação F32→f16 perde para 11 bits de mantissa, validar contra
   `compare-logits`) ou 2 linhas por WG reusando as ativações.
2. Epilogo dos kernels WMMA (6 leituras de shared por elemento por chunk):
   pré-combinar `dx*lo`/`dx*hi` uma vez por lane e testar se o kernel MoE é
   epílogo ou decode de peso (hoje ~0,94 ms por dispatch de gate_up).
3. Decode: fusões restantes (`rmsnorm_q` 153, `f32matvec_tiled` 144, `mix`
   120, `control_gf`+`rmsnorm2` 96 cada, `router_topk` 48) e sampling em C
   (4,4 ms/token em Ruby).
6. Depois: F4 (KV Q8_0 + Hadamard → 1M), F5 (DSpark), F6 (visão), F7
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
- **Atenção em splits (`attn_split` + `attn_combine`)**: `attn_split` tem grade
  `rows * N_HEAD * n_split` e grava parciais `[m][l][acc[head_dim]]` em
  `partials`; o decode usa `n_split = ATTN_SPLITS` (8) e o lote 1. Com
  `n_blocks <= n_split` os splits ociosos têm `l=0, m=-3.4e38` e o combine é a
  identidade → mesmo resultado bit a bit do kernel antigo (prefill × decode
  exato até 1024 chaves); acima disso a saída difere ~4e-6 (MoE amplifica para
  ~10% nos logits, top-1/top-5 preservados). O gate + Q8 moram no
  `attn_combine` (`sigmoid_mul`, `sigmoid_mul_q`, `l2clip`, `kv_store`,
  `add_scaled` e `attn_rows` foram removidos).
- **Marcas de captura**: `attn_out-<slot>` e `ffn_out-<slot>` agora são os
  valores **pós-soma do residual** (o add está dentro do `conv`), e
  `CITRI_INK_CAPTURE` deixa de ver o antigo buffer intermediário.
- **WMMA/cooperative matrix** (lição 24): kernels WMMA precisam de
  `Compute.add_matrix_kernel(ctx, code, len, 0)` (wave32 obrigatório — o
  primeiro shader do contexto entra por `citri_create` sem subgroup size e cai
  em wave64, com 4 elementos por lane no acumulador); layout do acumulador por
  geração (`ACC_ROW`: `2*e + lane/16` gfx11, `e + 8*(lane/16)` gfx12 via
  `-DRDNA4_ACC`); builds rdna4 em `build/inkling2/rdna4/`; seleção por
  `Compute.probe_matrix_layout(gpu_index)` (chamado no `prepare!` de cada
  Group, cacheado por gpu_index); `CITRON_FORCE_SCALAR=1` desliga; em harness
  de teste o WMMA precisa ser kernel índice >= 1 via `add_matrix_kernel`.
  Tile de tokens é 16 (N da matriz): 32 jobs por WG = 2 metades, a segunda
  pula o trabalho quando vazia; 128 threads por WG (4 subgrupos) foi 25% mais
  lento que 256 (o decode dos pesos perde metade das threads).
- **Bloqueio de linhas em registradores** (lição 23): 2 linhas de saída por WG
  só compensam com ≤ ~16 acumuladores + 2 chunks (funcionou no `moe_down`);
  em `moe_gate_up_situ` (4 chunks + 32 acc) e `quant_matvec_list` (2×16 / 2×8)
  o ACO derrama registradores e o kernel fica 1,4–2,3× mais lento (o spill não
  aparece no `spirv-dis`). Confira também o timestamp do `.spv` depois de
  `make` — um rebuild que não rodou já fez um teste passar com o binário velho.
- **Medições de kernel isolado**: dados de preenchimento com 0x11 geram NaN/Inf
  em half e desviam o resultado (use padrões finitos); `build/bench-kernels.rb`
  não carrega `build/iq-tables.bin` (as tabelas ficam zeradas → todos os lanes
  leem a mesma entrada da grade; use `build/bench-iq-table.rb` para os tipos IQ).
  GPUs com só 24 WGs (decode) medem latência; compare variantes sempre em
  sequência (A/B no mesmo processo) porque a carga externa varia.
- **Links de dispositivo e slots de saída**: `@output_slots` guarda um slot por
  passe nos grupos de loop (`@alt_output` agora vale também para rows==1);
  `output_offset_for(pass)` indexa esses slots e os links com delta (`-1` para
  `bank`/`passout`, `+2` para `b12`/`b18` no sufixo/head) leem `pass+delta`.
  `read_output(rows, pass:)` lê o slot daquele passe do staging. Decode com
  links = 5 submissões (prelúdio, 3 passes do core, sufixo+head) e só
  embedding/pos/tau/logits cruzam o host; `CITRON_NO_LINKS=1` volta ao caminho
  por grupo (A/B bit-idêntico).
- **Ranges sem fim em Ruby**: `(1...nil)` (ivar ainda não inicializado como
  limite) itera para sempre e alloca até OOM — aconteceu com `(1...@modes)`
  antes de `@modes = @pass_slots.size` em `Group#allocate_io` (RSS > 50 GB).
- **Sampling**: `Sampling#sample_logits` custa 4,4 ms/token (era 11,7) com
  `Array#max`/`index` e `Array#max(k)` + varredura; `top_candidates` não pode
  se chamar `top_k` (colide com o `attr_reader`). Meça com
  `build/bench-decode-split.rb` antes de atribuir ao GPU o tempo do decode.
- **C `src/compute.h`** (`CITRI_SUBTYPES` 64): qualquer rebuild recompila os
  dois `.so`; Qwen4 tem limites próprios (13).
