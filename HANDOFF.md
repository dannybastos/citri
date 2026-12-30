# Handoff — Inkling2 (documento para compactação de contexto)

Documento de passagem de turno escrito em 30/12/2026 no branch
`inkling2-engine` de `/home/deck/iaEngines/citri`. Contexto principal está em
`INKLING2.md` (arquitetura, decisões, lições 1–17, checklist de fases §13).
Este arquivo resume o estado exato do trabalho, o que foi medido, o que falta
e como reproduzir tudo. **Depois de qualquer compactação: reler `HANDOFF.md`
(este arquivo) e as seções §8, §9, §13 do `INKLING2.md`.**

## 1. Estado do repositório

- Branch `inkling2-engine`, árvore limpa exceto `.agents/` (não versionado)
  e scripts de apoio em `build/` (gitignored).
- Commits desta sessão (do mais antigo ao HEAD):
  1. `af2aad4` … `6048016` — sessão anterior (motor Inkling2 M0–M5, `INKLING2.md`).
  2. `ab66247` — **F1**: prompt/session cache (`PromptCache` do core).
  3. `96d07ea` — **F2**: prefill em lote (potências de dois até 128 linhas).
  4. `baaeb13` — docs: lição 17 (tentativa de tile escalar regrediu).
  5. `b319f92` — docs: lição 17 ampliada (especialização por tipo regrediu em
     `moe_gate_up_situ`) + plano de profiling/WMMA.
  6. *(não commitado ainda no momento em que este arquivo foi escrito)* —
     infraestrutura de profiling por kernel: `src/compute.c`
     (`citri_begin_prompt` aceita modo 0, `citri_last_times` lê `capacity`
     timestamps, `timed_dispatches` zera a cada schedule cronometrado),
     `Group#op_names/#last_times`, `record_schedule` usa `begin_prompt`,
     `build/profile-ops.rb`. **Verifique com `git log --oneline -3` e
     `git status`; se ainda não commitado, commitar antes de anything.**
- Binários nativos (`build/citri-native-inkling2/*.so`,
  `build/citri-native/*.so`) e SPIR-V (`build/inkling2/*.spv`, 26 shaders)
  recompilados localmente com as mudanças de `src/compute.c` e shaders do F2.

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
  `fingerprint` (modelo + `state #{state_bytes}`), `allocate`, `bind`
  (Graph preguiçoso; `restore_state(nil)` zera a cada novo `Target`),
  `prefill_segment`, `decode` (sampling com `Sampling#stream_temperature`),
  `release_device` (descarta `@target`, mantém pesos), `close`.
- `engine.rb`: `@cache = PromptCache.new(...)`; `complete` delega a
  `@cache.generate` e mantém a máquina de tokens; `prompt_cache = @cache`.
- Validação: `build/gen-cache-check{,2,3,4}.rb` (frio = direto; quente/irmão/
  park-resume idênticos; arquivo `/slots` 375 MB; `cache_n=19/20`); decode
  bit-idêntico ao `build/inkling2-ref/das-actual.bin` e `reference-logits`.

### F2 (concluída, `96d07ea`) — prefill em lote
- Modos: `Compute::Mode.pass(pass, rows)` = subtipo `pass*16 + log2(rows)` do
  kind `PREFILL` (`CITRI_SUBTYPES` 64 em `src/compute.h`; Qwen4 mantém 13 em
  `qwen4/rx7900xtx/{compute.rb, qwen4.rb, qwen4_prompt_graph.rb}`); reset = 63.
- Kernels por linha: `quant_matvec_tiled`/`f32matvec_tiled` (`batch`, tiles de
  16), `f32matmul`, `quantize_x` (`rows` + `qx` por linha via `block_dot_at`),
  `rmsnorm` (`out_stride`), `l2clip` (`wrows` + `tau` por linha), `conv`
  (`rows`), `mix`, `router_topk` (1 WG/linha), `situ` (`rows`), `kv_store`
  (`rows`), `attn_rows` (online softmax por linha×head), MoE agrupado
  (`moe_plan`, `moe_gate_up_situ`, `moe_down`, `moe_combine`).
- `Graph`/`Group`: `prepare!` cria schedules + arena + contexto; `upload!` e
  `record!` em fases (links precisam de todos os `local_buffer`); temporárias
  da mesma base `@temp_base` com `release` por camada e arena pelo `peak`
  (`CITRI_INK_CAPTURE` desliga a reutilização); `alt_output` em `core_a3`/
  `core_b3` (saída alternativa nos passes ímpares); `wire_batch_links` +
  `Compute.link` (só `pre_a` recebe host: `hidden`=emb, `pos`, `tau`);
  `run_batch` = 5 submissões (prelude, 3 passes×6 core, sufixo), sem leitura
  ao host; `Graph#prefill(ids, pos)` em potências de dois (1 restante →
  `decode_token` descartando logits); `Max capacity` 299 397 com batch 128
  (default 262 144 cabe).
- `MemoryBudget.prefill_batch` (default 128, `CITRON_PREFILL_BATCH` potência de
  dois ≤ 256), custo `6 MiB/linha` VRAM + `640 KiB/linha` no maior grupo.
- Validação: `build/gen-prefill-check{,2,3,4,5}.rb`,
  `build/gen-prefill-cache-check.rb`, `build/gen-prefill-bench.rb`,
  `build/gen-arena-size.rb`; testes `test/inkling2_prefill_test.rb`,
  `test/inkling2_prompt_cache_test.rb` (grafo falso com `prefill`),
  `test/inkling2_generation_test.rb` (grafo falso com `prefill`).
- Números (R9700, IQ3_S): 421 tokens → decode token a token 18,4 s
  (22,9 tok/s) vs lote 9,35 s (~50 tok/s); ponta a ponta `bin/citri` 434
  tokens `prefill 434 tokens (44,4 tok/s)`; lote × decode: top-1 igual em 5
  prompts, `relL2` 1–4e-2 por flips de MoE (com `qx` dos dois lados e caminho
  F32 dos dois lados a diferença é 3e-5; lote 2 = lote 4 bit a bit).

### F3 (em andamento) — otimização de kernels
Feito até agora:
- **Profiling por kernel** (novo, ver §3): `build/profile-ops.rb` mede ms por
  op no decode e no lote via status de timestamps.
- Tentativas que **regrediram e foram revertidas** (lição 17 do `INKLING2.md`):
  1. `block_dot_tile` genérico (decodifica 1 peso para até 16 linhas com
     `xb[16]`/`acc[16]`): correto (16 tipos validados em
     `build/test-quant-batch.rb`, rel ~1e-7) mas 50 → 19–26 tok/s (arrays
     locais + switch no codegen).
  2. Especialização `layout(constant_id=0) const uint QTYPE` +
     `Compute.add_variant` por tipo: `quant_matvec*` sem ganho; `moe_down`
     ok; `moe_gate_up_situ` **4× mais lento** (inlining duplo do decoder
     estoura registradores). Revertido.
- **Conclusão do perfil (nova)**: ver §3 — o maior alvo no lote é
  `moe_gate_up_situ` (31,6%), seguido de `quant_matvec_tiled` (28,7%) e das
  ops F32 do loop control (16,4%). No decode: `quant_matvec_tiled` (40,8%),
  `mix` (13,4%), head `quant_matvec` (12,7%), `rmsnorm` (6,9%).

Restante de F3 (ver §5):
- caminho inteiro (`dp4a`/Q8 ativ.) para os tipos não-Q8_0/IQ4_NL — evidência
  forte: `moe_down` (IQ4_NL, qx) custa 0,71 ms vs `moe_gate_up_situ` (tipo
  escalar) 2,76 ms no mesmo tamanho; `quant_matvec_tiled` escalar ~0,34 ms.
- matvec do head (200 058×2304) = 3,7 ms/token no decode (12,7%) → WMMA/tiled
  melhor ou dividir em mais workgroups.
- `mix` 82 µs cada (48/token = 13,4% decode): kernel de 5 estados × n_embd com
  reduções shared; candidato a otimizar/fundir.
- `rmsnorm` 6,9% decode / 8,3% lote (81/392 dispatches/token): fundir com
  `quantize_x` (padrão Qwen4 `qwen4_norm_prepare`) e/ou com o matvec.
- `f32matvec_tiled`/`f32matmul` 16,4% no lote (loop controls): `f32matmul`
  0,16 ms para 2304×64 é lento (threads leem x repetidamente / baixa
  ocupância) — inspects/otimizar.
- links device→device para o decode (hoje 24 submissões + cópias host/token =
  ~1,5 k dispatches/token; usar os mesmos links do lote quando
  `CITRI_INK_CAPTURE` não estiver setado; preservar `@last_segments` se der).
- atenção para contexto longo (hoje `attn_rows`/`attn_*` escalares; só ~1% em
  contexto curto, mas cresce O(n_keys); perfil com prompt longo `N=2048+`).
- perfil de ops com prompt longo/lote 128 (o profile atual usa WIDTH=16 por
  causa do limite MAX_TIMESTAMPS=8192 = 4096 dispatches por contexto; com
  batch maior, os schedules gravados depois passam do limite e não são
  cronometrados).

## 3. Profiling por kernel (novo)

Comandos:
```sh
cd /home/deck/iaEngines/citri
RUBYLIB=lib PROFILE=decode N=5 ruby build/profile-ops.rb
RUBYLIB=lib PROFILE=batch WIDTH=16 N=80 ruby build/profile-ops.rb
```
- Env `CITRI_PROFILE_PROMPT=1` faz `record_schedule` chamar
  `Compute.begin_prompt(ctx, mode)` (em vez de `begin_extra`) e `create_context`
  passa `profile_decode=1` (timers); `begin_prompt` nomeia o schedule para
  `c->profile_mode`, então **todos** os schedules de todos os grupos gravam
  timestamps. (Sem `CITRI_PROFILE_PROMPT`, `begin_prompt` = `begin_extra` e
  nada muda.)
- Mudanças no C (shared com Qwen4, revisadas):
  - `citri_begin_prompt`: modo 0 (decode, cmd buffer inicial) só ajusta
    `profile_mode`/zera contador/reseta pool e retorna OK (não chama
    `begin_extra`).
  - `citri_begin_extra`/`citri_begin_prompt` (reset cronometrado):
    `c->timed_dispatches = 0` (contagem por schedule; era cumulativa e
    desalinhava os índices do pool após o reset).
  - `citri_last_times`: lê exatamente `capacity` queries (o pool foi resetado
    pelo último schedule; não usa mais `timed_dispatches > capacity`).
  - `Compute.last_ticks` (Qwen4) inalterado exceto por `timed_dispatches`
    agora ser por schedule — para o Qwen4 (um schedule cronometrado por
    contexto) o comportamento é o mesmo; `test/engine_prompt_cache_test.rb`
    continua com as 2 falhas + 3 erros pré-existentes (ver §4).
- Ruby: `Group#op_names(mode)`, `Group#last_times(count)`;
  `build/profile-ops.rb` executa decode manualmente (usa `run_group` via
  `send`, orquestração host: só vale para `rows == 1`) ou as 5 chains do lote
  e agrega ms por op.

Resultados atuais (R9700, IQ3_S, prompt curto, 5 runs decode / 4 runs lote
WIDTH=16 — com overhead de timestamps):

Decode (29,2 ms/run; 1476 dispatches/token):
```
quant_matvec_tiled  40,8%  (560× 0,021 ms)
mix                 13,4%  (48× 0,082 ms)
quant_matvec        12,7%  (1× 3,714 ms)   <- head output.weight
rmsnorm              6,9%  (81× 0,025 ms)
f32matvec_tiled      5,5%  (24× 0,066 ms)
router_topk          5,4%  (24× 0,066 ms)
add_scaled           5,2%  (44× 0,034 ms)
situ                 2,3%  (192× 0,003 ms)
quantize_x           2,0%  (179× 0,003 ms)
conv                 1,9%  (96× 0,006 ms)
attn_scores 1,1% · l2clip 1,1% · kv_store 0,8% · attn_softmax/values 0,4%
por grupo (ms/run): pre_a 5,25 pre_b 1,02 core_a1 3,07 core_a2 2,10
core_a3 1,10 core_b1 3,24 core_b2 2,22 core_b3 1,20 suffix1..3 ~2,0 head 3,85
```
Lote WIDTH=16 (418,9 ms/run para 16 linhas = 26,2 ms/linha):
```
moe_gate_up_situ  31,6%  (48× 2,762 ms)  <- tipo escalar (não-qx)
quant_matvec_tiled 28,7% (352× 0,341 ms)
f32matvec_tiled   9,0%   (144× 0,261 ms)
rmsnorm           8,3%   (392× 0,088 ms)
moe_down          8,1%   (48× 0,709 ms)  <- IQ4_NL com qx (4× mais rápido que gate_up)
f32matmul         7,4%   (192× 0,162 ms) <- gain/forget 2304×64
mix 2,4% · router_topk 0,9% · add_scaled 0,8% · kv_store 0,6% · attn_rows 0,6%
conv 0,5% · control_apply 0,4% · l2clip 0,2% · moe_plan 0,2%
```
(números com overhead de timestamps; sem profiling: decode ~22,9 tok/s,
lote ~45–50 tok/s.)

## 4. Build, testes e validação (comandos)

```sh
cd /home/deck/iaEngines/citri
# C (shared): recompilar AMBOS quando mexer em src/ ou ext/citri/common/
cmake --build build/citri-native-inkling2 --parallel 8 --target citri_inkling2_rx7900xtx
cmake --build build/citri-native          --parallel 8 --target citri_qwen4_rx7900xtx
# shaders Inkling2 (26 .comp)
make -f ext/citri/engine/inkling2/rx7900xtx/shaders.mk -j 8 all
# (rake native / rake shaders / rake compile fazem tudo)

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
- `gen-cache-check{,2,3,4}.rb` — validação F1 (cache/sessões/arquivo/arena).
- `gen-prefill-check.rb` (paridade lote×decode 2 prompts),
  `gen-prefill-check2/3/4.rb` (qx isolado, subconjuntos),
  `gen-prefill-check5.rb` (5 prompts top-1/top-5), `gen-prefill-cache-check.rb`
  (cache+lote), `gen-prefill-bench.rb` (N=421), `gen-prefill-decode-bench.rb`,
  `gen-arena-size.rb`, `gen-dump-ops.rb`, `gen-prefill-dump.rb` (logits p/
  comparar antes/depois), `test-quant-batch.rb` (16 tipos × tile; precisa
  `add_variant` se o shader for especializado — hoje não é),
  `profile-ops.rb` (novo, profiling).
- `diagnostics/inkling2-logits` + `build/inkling2-ref/das-tokens.bin` e
  `das-actual.bin` (decode bit-idêntico ao baseline validado):
  ```sh
  M=~/iaModels/citron/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf
  RUBYLIB=lib ruby -Ilib diagnostics/inkling2-logits "$M" build/inkling2-ref/das-tokens.bin > /tmp/a.bin 2>/dev/null
  cmp /tmp/a.bin build/inkling2-ref/das-actual.bin && echo decode-ok
  ruby diagnostics/compare-logits 200058 build/inkling2-ref/das-ref.bin /tmp/a.bin
  ```
- Geração ponta a ponta:
  ```sh
  echo "The capital of France is" | RUBYLIB=lib ruby -Ilib bin/citri -e Inkling2 \
    -m ~/iaModels/citron/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf --context-size 256 \
    --reasoning low --temperature 0 --max-output-tokens 16
  ```
- Servidor `/slots`: `--listen 127.0.0.1:PORT --slot-save-path build/slots`;
  `POST /slots/0?action=save|restore` com `{"filename":"s.bin"}` (arquivo
  ~375 MB com 1 checkpoint).

## 5. Próximos passos sugeridos (ordem)

1. **Atacar `moe_gate_up_situ` no lote** (31,6%): é tipo escalar (não-qx).
   Opções: (a) implementar decodificador inteiro/Q8 para os tipos IQ/Q_K
   (porta de `ggml_vec_dot_iq*_q8_K`/tabelas) para virar o caminho rápido como
   IQ4_NL; (b) WMMA/cooperative matrix por tipo (padrão Qwen4
   `qwen4_*_wmma`/`tile_dot.glsl` + `add_variant` com `QTYPE`, mas SEM inlinar
   duas vezes: manter uma chamada por bloco e medir antes/depois); (c) medir
   antes/depois com `build/profile-ops.rb PROFILE=batch` (lembre do limite
   4096 dispatches por contexto → use WIDTH=16 para perfilar lote).
2. **`quant_matvec_tiled` (28,7% lote / 40,8% decode)**: mesmo caminho (int/Q8
   ou WMMA) e/ou reduzir dispatches: no decode são 560 dispatches × 21 µs;
   fundir matvecs que compartilham o mesmo x (q/k/v/rel/gate/sink em um só
   kernel?) e/ou fusão `rmsnorm+quantize_x`.
3. **Head `quant_matvec` 3,7 ms/token (12,7% decode)**: kernel full-row
   (200 058 linhas, 1 thread/linha) → tiled/WMMA ou mais threads por linha.
4. **`mix` (13,4% decode, 82 µs)**: reduções shared de 5 estados × n_embd;
   otimizar (menos barreiras, cooperativo por estado) e/ou fundir com
   `add_scaled`/norm do bloco.
5. **Loop control F32 (16,4% lote)**: `f32matmul` 0,16 ms p/ 2304×64 está
   lento; investigar (coalescing de x / ocupância) ou fundir
   gain/forget/down.
6. **Decode device links** (só 24 submissões → 5): reusar `wire_batch_links`
   para `rows == 1` quando não houver `CITRI_INK_CAPTURE`; preservar
   `@last_segments` (ler outputs dos grupos no staging após as chains, com
   `alt_output` nos passes ímpares).
7. **Perfil com prompt longo** (N=2048) para dimensionar atenção
   (`attn_rows`/`attn_*` escalares) e então tiled/flash.
8. Depois: F4 (KV Q8_0 + Hadamard → 1M), F5 (DSpark), F6 (visão), F7
   (multi-slot/docs/gem/ops). Ops em `~/iaEngines/ops/citri-ops` só com
   autorização explícita (regra do AGENTS.md do usuário).

## 6. Pontos de atenção / armadilhas conhecidas

- **Nunca escrever fora do repo sem autorização** (AGENTS.md global do
  usuário). `build/` é o lugar dos scripts/rascunhos.
- C `src/compute.h` mudou (`CITRI_SUBTYPES` 64): qualquer rebuild precisa
  recompilar os dois `.so`; Qwen4 tem limites próprios (13) em
  `qwen4/rx7900xtx/compute.rb` (`Mode.exponent`), `qwen4.rb` (`largest = 1<<12`)
  e `qwen4_prompt_graph.rb` (`1..12`).
- **Timestamps** (`last_times`): cada schedule cronometrado reseta o pool e
  numera do zero; `citri_last_times` lê `capacity` queries — passe exatamente
  `op_names(mode).size` do schedule recém-executado. Limite de 4096 dispatches
  cronometrados por contexto (MAX_TIMESTAMPS=8192): em lote grande os
  schedules gravados depois dos 4096 não são cronometrados; perfilar lote com
  WIDTH=16.
- **`CITRI_INK_CAPTURE`**: desliga a reutilização de temporárias (marcas de
  diagnóstico únicas) e a orquestração host de decode é necessária para as
  capturas; não usar batch nesse modo.
- **Paridade**: comparações lote×decode com MoE variam ~1e-2–4e-2 por flips de
  top-8 (esperado; valide top-1/top-5 e use `qx` dos dois lados, ou
  `fast_quant? = false` nos dois, para checar 1e-5).
- **GPU hangs**: submissão longa pode estourar `queue_preemption_timeout_ms`
  (9 s) e derrubar o contexto (`radv ... hard recovery`); ao investigar kernel
  lento, use N pequeno e batch pequeno antes de rodar prompt grande. Vários
  hangs seguidos deixam o driver lento por alguns segundos.
- **`Schedule#release`** com `peak`: o tamanho do arena é o pico, não o
  `words` final (senão offsets fora do buffer → zeros/NaN).
- **`prepare!`/`upload!`/`record!`** separados: links precisam dos
  `local_buffer` de todos os grupos antes de gravar schedules.
- **Não** reintroduzir `block_dot_tile` com arrays locais nem especializar
  `moe_gate_up_situ` sem medir (lição 17).
