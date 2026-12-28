# Análise do porte para RDNA4 — Radeon AI PRO R9700

Documento vivo do porte (roteiro em `R9700-PLAN.md`). Fatos medidos nesta máquina em
2026-12-26; nada aqui é suposição quando houver forma de medir.

## 1. Ficha do hardware (medida)

| Item | Valor | Fonte |
| --- | --- | --- |
| GPU | `0000:0d:00.0` — AMD/ATI Navi 48 [Radeon AI PRO R9700] `1002:7551` (rev c0) | `lspci -nn` |
| Nome Vulkan | `AMD Radeon AI PRO R9700 (RADV GFX1201)` | `vulkaninfo` |
| Driver | Mesa 26.3.2-1 (Arch, pacote `mesa 1:26.3.2-1`) | `pacman -Q mesa` |
| API Vulkan | dispositivo 1.4.363, loader/instância 1.4.370 | `vulkaninfo` |
| VRAM | 34 208 743 424 B = **31,86 GiB** (total) | sysfs `card1/mem_info_vram_total` |
| VRAM em uso no levantamento | 24 993 972 224 B = **23,28 GiB** ocupados pela sessão do usuário | sysfs `mem_info_vram_used` |
| RAM | 62 GiB total, ~34 GiB disponíveis no levantamento | `free -h` |
| Disco | 512 GB livres em `/` (`/dev/nvme0n1p2`) | `df -h` |
| TDP | 300 W (configuração padrão do produto; não verificada por software aqui) | — |

Consequência operacional: os testes reais de VRAM exigem liberar a placa — a ocupação
atual (~23 GiB de apps do desktop/sessão) não deixa folga para o orçamento da Fase 4.

## 2. Capacidade de matriz e subgrupos (medida)

Fonte: `diagnostics/coopmat-info.c` → `build/coopmat-info` (usa `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`).

- `VK_KHR_cooperative_matrix` **rev 2 presente**; `VK_EXT_cooperative_matrix_maintenance1` presente; `VK_EXT_subgroup_size_control` **rev 2 presente**.
- `VkPhysicalDeviceVulkan13Properties`: `minSubgroupSize = 32`, `maxSubgroupSize = 64`, `requiredSubgroupSizeStages = fragment,compute,task,mesh` → **wave32 elegível**; a checagem de `c->wave32` em `src/compute.c` passa sem mudança (subgroup núcleo reporta `size=64`, mas o *required* de 32 é aceito pela criação de pipeline, ver §2b).
- `cooperativeMatrixSupportedStages = SHADER_STAGE_COMPUTE_BIT` (compute apenas — todos os kernels do Citron são compute).
- `features`: `cooperativeMatrix=1 shaderFloat16=1 shaderInt8=1 storageBuffer16BitAccess=1 subgroupSizeControl=1 shaderIntegerDotProduct=1 robustBufferAccess=1`.
- `maxStorageBufferRange = 4294967295` (4 GiB − 1), `maxPushConstantsSize = 256` — mesmas amarras do RDNA3.
- **Shapes de cooperative matrix: 20, todos 16×16×16** (não existe nenhum K=32 no gfx1201):
  - `f16×f16→f16`, `f16×f16→f32`, `bf16×bf16→bf16`, `bf16×bf16→f32`
  - `s8×s8→{s32,u32}` (com `saturating` 0 e 1), `u8×u8→{u32,s32}`, `u8×s8`, `s8×u8`
  - `e4m3/e5m2 × e4m3/e5m2 → f32` (todas as 4 combinações fp8)
- **Consequência para o plano**: a hipótese da Fase 3 ("esperado 16×16×32 para int8, senão desligar `qwen4_iq4_matrix_prompt`/`qwen4_q8_matrix_prompt`") **não se confirma** — `coopmat<int8_t,16,16,16>` existe no gfx1201 com K=16, igual ao RDNA3. Os kernels int8 permanecem ligáveis; não há migração para K=32 a considerar.

## 2b. Layout de fragmento de cooperative matrix (medida)

Fonte: `diagnostics/shaders/wmma_layout_probe.comp` + `diagnostics/wmma-layout-probe.c` (dispatch de uma wave com operandos posicionais `code=row*16+col`, despeja os elementos do fragmento por lane; bijeção confirmada 256/256 em todas as formas).

Citron pinna **wave32** (`citron_add_matrix_kernel` → `requiredSubgroupSize=32`), então o layout relevante é o de wave32, com **8 elementos por lane** (mesmo count do gfx11). O `col` é idêntico ao RDNA3; só muda o `row`:

| Fragmento (wave32) | RDNA3 / gfx11 (atual) | RDNA4 / gfx1201 (medido) |
| --- | --- | --- |
| A (row-major) | `col = 2*e + lane/16` (espelhado do acc) | `row = lane%16`, `col = e + 8*(lane/16)` |
| B (col-major) | `row = 2*e + lane/16`, `col = lane%16` | `row = e + 8*(lane/16)`, `col = lane%16` |
| C (acumulador) | `row = 2*e + lane/16`, `col = lane%16` | `row = e + 8*(lane/16)`, `col = lane%16` |

- Idêntico para `f16→f32` e `s8→s32` (mesma forma de fragmento por tipo).
- A mudança efetiva no **acumulador** é `2*e + lane/16` → `e + 8*(lane/16)`; a coluna (`lane%16`) não muda. Implementado como `ACC_ROW_RDNA4(e,lane)` em `shaders/wmma_layout.glsl`, usado só sob `-DRDNA4_ACC`; o `#else` mantém o texto gfx11 verbatim (binários byte-identicos).
- Fragmentos de **operando**: gfx11 monta A/B por lane com 16 elementos (meias-waves duplicadas, como descrevem os comentários de `qwen4_sparse_matrix`); o gfx12 medido usa 8 elementos/lane sem duplicação. Kernels que só usam `coopMatLoad`/`coopMatStore` (`prompt_attention`, `qwen4_delta_wave`, operandos de `dense`/`routed`/`iq4`) são imunes a essa diferença — o driver faz o mapeamento.
- wave64 também foi medida (registrada em `build/layout-probe.txt`) mas **não é usada** pelo Citron, que força wave32; layout de wave64 tem ordem de lane não-contígua e seria trabalho extra se um dia fosse pedir 64.

## 3. Impacto nos portões do código

- Gate atual: `rdna3()` em `src/compute.c:163` casa `RX 7` / `PRO W7` / `NAVI3` / `GFX11` no `deviceName`; `select_gpu()` (`src/compute.c:173`) rejeita todo o resto com "Citron requires an RDNA3 Radeon".
- O nome real medido é `AMD Radeon AI PRO R9700 (RADV GFX1201)`. Padrões do plano que **casam**: `R9`, `R9700`, `GFX12`. Padrões que **não casam** neste nome: `RX 9` (RADV não usa o nome de marketing com espaço nesse formato) e `NAVI4` (o RADV grafa `GFX1201`, não `NAVI4x`). Classificar por família com esses dois conjuntos cobre a placa; manter `NAVI4` como pata-nostra não custa.
- A ativação da feature (`VkPhysicalDeviceCooperativeMatrixFeaturesKHR` em `src/compute.c:266`) já existe e independe do gate; o trabalho da Fase 1 é expor as **properties** (shapes) ao Ruby via `Compute.matrix_layout`.

## 4. Cadeia de build (estado desta máquina)

| Componente | Estado |
| --- | --- |
| gcc 16.2.1, cmake, make, pkg-config | OK |
| Headers/loader Vulkan (1.4.370), `glslc`, `vulkaninfo` | OK |
| **Ruby/rake/gem** | **Ausentes** — sem eles não há `rake compile`, `rake test` nem os scripts de `diagnostics/` (todos `#!/usr/bin/env ruby`). `sudo` exige senha; instalação pendente de autorização. |
| Submódulos `deps/llama.cpp`, `deps/qwen4-langfix` | Vazios (não inicializados) — `git submodule update --init` pendente de autorização (rede → GitHub) |
| Modelos GSQ-RCO / mmproj / drafter | Não baixados — ~38 GB, pendentes de autorização e destino (rede → Hugging Face) |

## 5. Orçamento de VRAM esperado (Fase 4)

Números de referência medidos em 7900 XTX (`benchmark.md`), a validar localmente:

- Alvo IQ3_XXS em 262 144 tokens: ~17,0–17,6 GiB de arenas (13,06 GiB de pesos).
- Drafter DFlash2 Q8_0: +0,29 GiB. mmproj: mapeado do host (CPU via mtmd), ~0 GiB fixos.
- Total esperado ≈ 17,3–17,9 GiB em 31,86 GiB → folga ≈ 14 GiB, **desde que a sessão atual libere a placa** (ver §1).

## 6. Registro de fases

- Fase 0 (análise + pré-requisitos): **concluída**. Ruby 4.0.10 via asdf (+ `webrick`, `minitest` 5 para o suite), submódulos inicializados (`.pt` via CDN do LFS), `rake compile` e `rake test` verdes no baseline (8 arquivos, 0 falhas, 2 skips). Os 4 GGUF baixados inteiros em `~/iaModels/citron/` (15 537 914 144 + 21 760 487 616 + 902 822 048 + 801 484 032 bytes; Drafter BF16 são 0,8 GB, não ~13 GB como orçado no plano).
- Fase 1 (aceitação do dispositivo + capacidade): medição concluída (`diagnostics/coopmat-info.c`, §2/§2b); código de gate + `Compute.matrix_layout` em andamento.
- Fase 2 (caminho escalar): não iniciada.
- Fase 3 (layout de fragmento no gfx12): **validada** (ver §8: equivalência byte-identical 128/256/512; routed coberta em 512; WMMA RDNA4 default). Pendência de escopo: operandos de `scores_matrix`/`sparse_*` (ficam no escalar no gfx12; gfx11 inalterado). `shaders/wmma_layout.glsl` (`ACC_ROW_RDNA4`) + `#ifdef RDNA4_ACC`/`#else` verbatim em `qwen4_dense_wmma` (cobre `_small`/`_backbone`/`_hc`), `qwen4_routed_wmma` e `qwen4_iq4_matrix_prompt` (cobre `_q8`); `ext/citron/shaders.mk` gera as 7 variantes em `build/rdna4/` e `build/workspace/rdna4/` (o padrão `build/workspace/%` cobre o transform). Evidências CPU: 165/165 binários gfx11 **byte-identicos** ao pré-mudança; 7/7 variantes RDNA4 diferem dos originais; `rake test` verde. `qwen4_scores_matrix`/`qwen4_sparse_*` **não entraram**: eles montam os fragmentos A/B manualmente (gfx11 = 16 elementos/lane duplicados por meia-wave; gfx12 medido = 8/lane), port maior que a troca de row — ficam no scalar até validação própria. O caminho WMMA RDNA4 só é selecionado com `CITRON_RDNA4_WMMA=1` (default: scalar, que já é o verificado); a equivaência WMMA×scalar num prompt que exercite dense/routed/iq4 é o próximo passo com GPU.
- Fase 4 (configuração de referência): **validada** (ver §8). IQ3_XXS em 262 144 roda na R9700 pelo caminho WMMA default com DFlash2; pico 18,1 GiB (limite 31,86). Visão via `--mmproj` confirma (`image_url` → "Red"). `UD-Q4_K_XL` não existe em `~/iaModels` — caso secundário pendente de download (não autorizado).

## 7. Fatos de build desta máquina

- Ruby asdf: 4.0.10 (`~/.asdf`), PATH via `~/.asdf/shims`; suite exige `minitest ~>5` (o padrão da 6 removeu `Object#stub`); sem Gemfile no repo — mantido por gem user-level.
- `rake test` baseline: verde (2 skips em `native_test`).
- `diagnostics/coopmat-info` builda com `cc -O2 diagnostics/coopmat-info.c -o build/coopmat-info -lvulkan` sem Ruby.
- `diagnostics/wmma-layout-probe`: `glslc --target-env=vulkan1.3 -O -DEMAX=<256/size> [-DI8] diagnostics/shaders/wmma_layout_probe.comp -o build/wmma_probe_<f16|i8>_<size>.spv` + `cc -O2 diagnostics/wmma-layout-probe.c -o build/wmma-layout-probe -lvulkan -lm`; `PROBE_SPV=build build/wmma-layout-probe` imprime as tabelas.
- LFS: `git-lfs` ausente na máquina; `deps/qwen4-langfix/*.pt` obtidos via `https://media.githubusercontent.com/media/yi-sudo/qwen4-langfix/main/<file>` (comando documentado).

## 8. Diário de medições

- 2026-12-26: levantamento inicial de hardware/Vulkan; `coopmat-info` (20 shapes 16×16×16); `wmma-layout-probe` (tabela de fragmento wave32/wave64; arquivo bruto `build/layout-probe.txt`, 12 bijeções "yes").
- 2026-12-26 (Fase 2 validada): `CITRON_FORCE_SCALAR=1 bin/citron --model ~/iaModels/citron/Qwen4-...-00001-of-00002.gguf --context-size 4096 --max-output-tokens 32` → resposta coerente ("The capital of France is Paris."), decode ~28,5 tok/s, 355 tokens de prefill ok. O plano citava `--limit 32`; a flag real é `--max-output-tokens`. Atenção: um `--prefill-batch 128` forçado na sessão derrubou o contexto Vulkan (hard recovery) com a sessão do usuário ocupando ~23 GiB — antes do batch largo, liberar VRAM.
- 2026-12-26 (Fase 3 código): md5 165/165 gfx11 inalterados; variantes `build/rdna4/` + `build/workspace/rdna4/` (7 cada) compiladas; `rake test` 8/8 verde após os gates `@matrix_cores`/`@matrix_operands`.
- 2026-12-26 (Fase 3 validada na placa): **equivalência gulosa WMMA(RDNA4_ACC) × escalar byte-identical** em `--prefill-batch 128/256/512` (40/40/32 tokens, `--reasoning off --temperature 0`, prompt de 355–459 tokens; cobre dense/small/backbone/hc + iq4/q8 em 128/256 e routed em 512 via `segmented`). `diagnostics/check-prompt-cycle --prefill-batch 128`: L2 ≤ 0.0032 em 2047/2053/4101. WMMA do gfx12 promovido a default (`@matrix_cores = layout != 0`); `CITRON_FORCE_SCALAR=1` permanece o rollback. `check-temporary-aliasing` 64/128/256: 0 conflitos.
- 2026-12-27 (Fase 4 — config de referência): `llama-quantize` (build `build/llama-vulkan`, alvo só `llama-quantize`) → drafter Q8_0 `--tensor-type 'selector_.*=bf16'` (515 MiB, 10,93 BPW) → `diagnostics/prepare-dflash2` → `Qwen4-35B-A3B-DFlash2-Q8_0-citron.gguf` (1,99 GB, injeta `token_embd`/`output` do alvo). DFlash2 roda: prompt estável → draft(w2/4/8) == ordinary == "The capital of France is Paris."; prompt RFC complexo → diverge em token de fronteira, **também em escalar puro** (não é do port WMMA); `--profile` sem kernel faltando, 3,9 tok/rodada em batch 32. WMMA default + draft em **262 144**: `RUN=0`, préfill 1113 tok/s, texto coerente.
- 2026-12-27 (orçamento de VRAM, sysfs `mem_info_vram_used`, R9700 31,86 GiB): 262 144 **escalar** + draft = pico **17,98 GiB**; 262 144 **WMMA default** + draft + prefill 128 = pico **18,10 GiB**. Folga ~13,8 GiB, bate a estimativa do plano (17,0–17,9).
- 2026-12-27 (visão): `bin/citron --listen --mmproj mmproj-Qwen4-35B-A3B-BF16.gguf` + `POST /v1/chat/completions` com `image_url` (PNG 32×32 vermelho em data-URL) → modelo respondeu **"Red"**. Codificação no CPU (mtmd), projetor mapeado do arquivo; sem VRAM extra além do observado. Nota: o `--listen` do repo exige um `build/citron-ui/dist/index.html` existir (pré-existente); criei um placeholder em `build/` (gitignored) só para a API subir — a UI real do navegador continua fora de escopo.
- 2026-12-26 (bug latente corrigido no caminho sem WMMA): o produtor de `@prefill_mix` (`qwen4.rb`, ramo `@batch >= 128` de `schedule_hyperconnection`) registrava a chave mesmo com o consumidor `qwen4_hc_wmma` gateado; `schedule_projection` então **pulava** o dispatch ordinário (`return if (@batch%128).zero? && @prefill_mix.key?`) e o prefill largo deixava estado não-escrito (primeiro decode `0xFFFFFFFF`/NaN). Reproduzia em qualquer GPU com WMMA desligado — o gate agora cobre produtor e consumidor juntos. Regressão: `check-prompt-cycle 128` passou de NaN a verde com o fix.

## 9. Pendências para fechar o plano

1. **Feito com a janela de GPU autorizada (2026-12-27):**
   - Equivalência WMMA×scalar no RDNA4: **byte-identical** em `--prefill-batch 128/256/512` (§8). WMMA RDNA4 é default; `CITRON_FORCE_SCALAR=1` é o rollback.
   - DFlash2: quantize (`llama-quantize --tensor-type 'selector_.*=bf16'`) + `prepare-dflash2` + `--draft` OK; gulosa idêntica ao ordinary em prompt estável, divergência de fronteira (reprodutível em escalar) documentada; `--profile` sem kernel faltando.
   - Visão: `--mmproj` + `image_url` → "Red".
   - Orçamento 262 144 com drafter: pico 18,1 GiB / 31,86 (§8).
2. Port dos kernels de operandos (`scores_matrix`, `sparse_matrix`/`_gated`) para 8-elementos/lane — hoje caem no escalar no gfx12 (`@matrix_operands = layout==1`); habilitar no RDNA4 após verificação.
3. `UD-Q4_K_XL` local (secundário 65 536/98 304): ausente em `~/iaModels`; exige download (~20 GB) não autorizado.
4. Regressão RDNA3: só documental aqui (sem 7900 XTX); byte-identity dos 165 binários gfx11 + gate por nome + `rake test` 8/8 cobrem o essencial. Um `rake test`/smoke numa 7900 XTX fecha a confirmação.

## 10. Branch e reprodutibilidade

- Originalmente na branch `rdna4-port` (a partir de `main` 4c3325f); portado para a árvore atual do `main` (layout `citri`) na branch `rdna4-rx7800xt-port`, junto com o orçamento de VRAM e o suporte a 16 GiB. Commits: docs (fase 0), diagnostics, compute (fases 1–2), shaders (fase 3 código), qwen4 (fase 3 validação + fix do produtor), fase 4.
- Build: `rake compile` (gera `build/rdna4/` e `build/workspace/rdna4/` p/ kernels de acumulador; gfx11 inalterado). DFlash2: `cmake --build build/llama-vulkan --target llama-quantize` → `llama-quantize --tensor-type 'selector_.*=bf16' <BF16> <q8> q8_0` → `diagnostics/prepare-dflash2 <q8> <alvo-shard1> <out>`.
- Ruby via asdf (user-level, sem sudo); modelos em `~/iaModels/citron/`; artefatos em `build/` (gitignored).

## 11. Incidente: servidor trava a GPU com prompt grande do OpenCode (resolvido)

Sintoma: apontando o OpenCode (agente) para o endpoint, cada request rebentava o
`ring gfx_0` (`Vulkan returned -4`), em loop (retry do cliente). Acontecia também com
`CITRON_FORCE_SCALAR=1` e sem `--draft`.

Investigação (reprodução controlada com watcher de `journalctl`, instância única):
- O request real do OpenCode renderiza **7176 tokens** (system 17.6 KB + 12 `tools`),
  capturado via `CITRON_LOG_REQUESTS`. Meus testes anteriores eram ≤459 tokens.
- Não é o WMMA (recruta em escalar), nem `candidates` (recruta guloso), nem duas
  instâncias. `run-once` (Generation#ordinary) com os mesmos 7176 tokens a 262144
  batch 768 = 4–5 s, **0 TDR**. O que trava é só o caminho do **servidor**
  (`prompt_cache.rb` → `Qwen4Verifier#prefill` → `run_target`): a replay do prompt
  graph largo cabe numa submissão de anel que excede `queue_preemption_timeout_ms`
  (~9 s) do amdgpu numa placa que também segura o desktop → reset.

Fix: cap `CITRON_PREFILL_BATCH` (teto, só baixa) na largura do pré-fill gravado.
Validado ao vivo, 0 TDR com a request real:
- escalar + cap 256: req1 200/9.8 s, req2 200/0.08 s (cache), 0 resets
- **WMMA default + cap 256**: req1 200/10 s, 0 resets

Default no launcher `citron-ops/serve-qwen4.sh`: `PREFILL_BATCH=256` (0=auto).
Mitigação de raiz alternativa (placa de desktop+inferência): subir
`/sys/module/amdgpu/parameters/queue_preemption_timeout_ms` (gravável sem reboot).
Nota de honestidade: o `--listen` e a validação de carga real não estavam no escopo
dos testes das Fases 2–4; a equivalência WMMA×scalar (≤512 batch) mantém-se, mas a
carga de agente motivou este fix adicional.
