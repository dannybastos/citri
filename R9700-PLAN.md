# Portar o Citron para RDNA4 (Radeon AI PRO R9700, 32 GiB)

## Goal

Fazer o Citron rodar o Qwen4-35B-A3B (GSQ-RCO IQ3_XXS, 262 144 tokens de contexto) nesta máquina — Radeon AI PRO R9700 (Navi 48, RDNA4/gfx1201, 32 GiB) com RADV/Mesa 26.2.7 — reproduzindo o caminho completo do README: geração ordinária, DFlash2 especulativo e entrada de imagens, sem quebrar o caminho RDNA3 existente. Entregável adicional: `rdna4-port-analysis.md` na raiz do repositório com o diagnóstico (fatos do hardware, bloqueios, orçamento de VRAM) para consulta futura.

## Non-Goals

- Não alterar o caminho RDNA3 nem o comportamento em RX 7900 XTX: qualquer desvio de RDNA4 fica atrás de detecção de dispositivo.
- Não construir o chat UI do navegador (`rake chat_ui`, que baixa assets do HF); `--listen` (endpoint OpenAI) entra, o UI não.
- Não reescrever os kernels de matriz para as formas "ótimas" do gfx12 (ex. 16×16×32) — só o necessário para funcionar e ser validado por digest.
- Não suportar CUDA/HIP nem outras GPUs; não perseguir números do 7900 XTX (a meta é correção e depois performance medida, não paridade).

## Changes

### 0. Análise persistida e pré-requisitos de build
- Criar `rdna4-port-analysis.md` na raiz (ao lado de `benchmark.md`) com: ficha do hardware (`1002:7551` = Navi 48 [Radeon AI PRO R9700], 31,86 GiB de VRAM, 300/330 W, 64 GiB de RAM, RADV 26.2.7), mapa dos bloqueios (gate RDNA3, layout de fragmento coopmat, shapes int8, orçamento de VRAM) e o roteiro deste plano. Atualizar a cada fase concluída.
- Instalar o que falta no Arch: pacote `ruby` (inclui rake) e a gem `webrick`; rodar `git submodule update --init` (hoje `deps/llama.cpp` e `deps/qwen4-langfix` estão vazios); compilar com `rake compile` (não usar `rake` puro, que dispara `chat_ui`).
- Conferir espaço livre em disco antes dos downloads: 15,5 GB + 21,8 GB (modelo), ~0,9 GB (mmproj) e o drafter BF16.

### 1. Aceitação do dispositivo e capacidade de matriz (C + Ruby)
- `src/compute.c`: substituir a checagem nominal `rdna3()` por classificação de família (`rdna3` / `rdna4`) a partir de `deviceName` (padrões atuais `RX 7`, `PRO W7`, `NAVI3`, `GFX11` + novos `RX 9`, `R9`, `R9700`, `NAVI4`, `GFX12`), mantendo `vendorID == 0x1002`. Aceitar RDNA4 em `select_gpu()` preservando a ordem de preferência atual (7900 XTX, depois discreta, depois integrada) e a mensagem de erro por índice.
- Expor a capacidade ao Ruby: novo campo/enum em `Compute` (`0` = sem coopmat, `1` = layout RDNA3, `2` = layout RDNA4) devolvido por uma função nova em `src/compute.c` + `ext/citron/bindings.c` + `lib/citron/compute.rb` (ex. `Compute.matrix_layout(ctx)`), decidido após consultar `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` (shapes/tipos suportados) e `VkPhysicalDeviceSubgroupSizeControlProperties`.
- Diagnosticável: novo utilitário em `diagnostics/` que imprime `deviceName`, `min/maxSubgroupSize`, `requiredSubgroupSizeStages`, `maxStorageBufferRange`, lista de `(M,N,K, A/B/C type)` de cooperative matrix e `subgroupSizeControl`; usar isso (e não suposição) como fonte dos fatos no `rdna4-port-analysis.md`.

### 2. Caminho escalar funcionando antes de qualquer WMMA
- `lib/citron/graph.rb` / `graph_prefill.rb`: novo flag de grafo (`@matrix_cores`, derivado de `Compute.matrix_layout`) e helper único de decisão; todas as escolhas de kernel WMMA passam a depender dele — `qwen4.rb` (`qwen4_hc_wmma` L332, `qwen4_scores_matrix` L375, `qwen4_small_wmma` L632, `qwen4_dense_wmma` L640, `qwen4_backbone_wmma` L645, `qwen4_iq4_matrix_prompt`/`qwen4_q8_matrix_prompt` L660-661, `qwen4_routed_wmma` L712) e `prompt_attention` em `graph_prefill.rb` L108.
- Fallback já existente a usar quando o flag estiver desligado: `qwen4_projection_prompt`/`qwen4_projection32_prompt`, `qwen4_panel*_prompt`, `qwen4_routed_prompt`/`qwen4_segment_prompt`, `tile_prompt`, `qwen4_scores_short`, `qwen4_sparse_qk` + `qwen4_sparse_value`, `qwen4_norm_prepare`/`qwen4_combine_norm`, `qwen4_mix_q8`. Onde não houver fallback (ex. `prompt_attention` no caminho denso), manter o kernel mas tratá-lo como "layout-agnóstico" (ele só usa `coopMatLoad`/`coopMatStore`) e validar.
- Override de ambiente (`CITRON_FORCE_SCALAR=1`) para forçar o caminho sem matriz em qualquer GPU, inclusive para depuração.
- Validar wave32 no caminho escalar: kernels de decode já usam `sum64` e `lane = gl_LocalInvocationIndex`/`gl_SubgroupID*gl_SubgroupSize + ...`, mas revisar os usos de `subgroupAdd`/`subgroupMax` de workgroup inteiro (`qwen4_ops.glsl` L206/253/256, `qwen4_select.comp` L40, `qwen4_sparse_value.comp` L18-21) contra um dispositivo que reporte `gl_SubgroupSize == 32`, ajustando só onde a contagem de subgrupos mudar.

### 3. Layout de fragmento de cooperative matrix no gfx12
- Novo diagnóstico `diagnostics/check-wmma-layout` (+ shader em `diagnostics/shaders/`): monta `A` com índices de linha e `B` com índices de coluna, executa `coopmat` 16×16×16 (f16→f32 e, se suportado, i8→i32) em wave32 e despeja os 8 elementos de acumulador por lane; o host deriva `row(lane,e)`/`col(lane,e)`. Resultado vai para o `rdna4-port-analysis.md`.
- Criar `shaders/wmma_layout.glsl` com macros de índice (`ACC_ROW(lane,e)`, `ACC_COL(lane,e)`) selecionadas por `#ifdef RDNA4_ACC`; manter os valores atuais do gfx11 idênticos byte a byte. Aplicar nos shaders com indexação manual do acumulador: `qwen4_dense_wmma.comp` (cobre `_small`, `_backbone`, `_hc`), `qwen4_routed_wmma.comp`, `qwen4_iq4_matrix_prompt.comp` (cobre `q8`), `qwen4_sparse_matrix.comp` (cobre `_gated`, `_end`), `qwen4_scores_matrix.comp`. Comentário do layout em `qwen4_iq4_matrix_prompt.comp` (linhas 23-25) atualizado.
- `ext/citron/shaders.mk`: variantes RDNA4 compiladas com `-DRDNA4_ACC` (sem duplicar arquivos-fonte). Como `build/workspace/*.spv` são gerados por `ext/citron/workspace-shader.rb` (dis/assemble SPIR-V), confirmar que a transformação continua válida nos binários novos via `test/workspace_shader_test.rb`.
- Se `coopmat<int8_t,16,16,16>` não existir no gfx12 (esperado 16×16×32 para int8): manter `qwen4_iq4_matrix_prompt`/`qwen4_q8_matrix_prompt` desligados pelo flag de capacidade e usar `qwen4_projection_prompt` nesses casos; só considerar migrar para K=32 se as medições justificarem.
- Validação por equivalência: cada kernel WMMA RDNA4 comparado ao caminho escalar pelo mesmo mecanismo dos diagnósticos existentes (`check-projection`, `check-tile-matvec`, `check-prompt-cycle`, `check-qwen4-selection`, `check-temporary-aliasing`) e por digest de saída, como já é feito em `benchmark.md`.

### 4. Configuração de referência: IQ3_XXS, 262 144 tokens, DFlash2 e visão
- Baixar os dois arquivos GSQ-RCO do ISTA-DASLab com os nomes exatos do README (`...IQ3_XXS-00001-of-00002.gguf` e `...-00002-of-00002.gguf` para a tabela n-gram Q8_0), porque `Qwen4Embedding` localiza o shard 2 por substituição de nome (`lib/citron/qwen4.rb` L1115-1118) e exige `split.no == 1`.
- A tabela PLE de 21,8 GB permanece mapeada do arquivo no host (`Weights::MappedRows`, só 16 linhas por posição) — nada a mudar; validar que a RAM de 64 GiB aguenta o page cache durante um prefill longo.
- DFlash2: compilar as ferramentas do fork (`rake reference` → `llama-quantize`) e quantizar o drafter BF16 para Q8_0 preservando os tensores `selector_*` em BF16 (comando do README), depois `diagnostics/prepare-dflash2`.
- Visão: baixar `mmproj-Qwen4-35B-A3B-BF16.gguf` e confirmar `--mmproj` (encode no CPU via mtmd, `ext/citron/vision.c`) sem VRAM extra além do projetor mapeado.
- Orçamento de VRAM esperado em 262 144: ~17,0-17,6 GiB de arenas do alvo (13,06 GiB de pesos) + 0,29 GiB do drafter Q8 — folga grande em 31,86 GiB. Manter o `UD-Q4_K_XL` local como caso secundário, só com `--context-size` reduzido (65 536/98 304).

## Rollback / Recovery

- Trigger: qualquer fase que faça `rake test` falhar, ou que produza saída gulosa divergente do caminho escalar, ou `vkCreateComputePipelines`/`vkCreateDevice` falhando no RDNA4.
- Recovery: `CITRON_FORCE_SCALAR=1` (ou reverter o `#ifdef RDNA4_ACC` e o flag de capacidade) restaura o último caminho válido; o gate de dispositivo e os shaders RDNA3 são independentes do caminho novo. Nenhuma migração de dados — os arquivos baixados podem ficar em disco.
- Recovery check: `bin/citron --model <shard1> --context-size 4096 --limit 32` volta a emitir a mesma sequência gulosa e `rake test` passa.

## Verification

- `rake test`: todos os testes Ruby passam (inclui `workspace_shader_test.rb`, `prompt_cache_test.rb`, `server_test.rb`).
- `vulkaninfo --summary` + novo diagnóstico de capacidade: dispositivo listado como Radeon AI PRO R9700, `minSubgroupSize`/`maxSubgroupSize` e shapes de cooperative matrix registrados no `rdna4-port-analysis.md`; `Compute.device_name` imprime o nome da R9700 (em vez de "Citron requires an RDNA3 Radeon").
- Caminho escalar: `bin/citron --model ... --context-size 4096 --limit 32` completa, e `CITRON_FORCE_SCALAR=1` produz a mesma sequência em qualquer configuração de batch.
- Equivalência WMMA × escalar: mesma saída gulosa byte a byte nos prompts de `examples/` e nos digests dos diagnósticos de projeção/atenção, nos dois sentidos (flag ligado/desligado).
- DFlash2: saída gulosa idêntica à da decodificação ordinária (invariante do próprio repositório) e `--profile` sem kernels faltando.
- Orçamento: `bin/citron-bench ... --vram` (ou amostragem de `mem_info_vram_used`) fica abaixo de 31,86 GiB em 262 144 tokens, com e sem drafter; mmproj aceita uma imagem via `image_url`.
- Regressão RDNA3: nenhuma mudança observável — os shaders e o gate antigos continuam selecionados por nome de dispositivo.

## Assumptions

- RADV/Mesa 26.2.7 expõe `VK_KHR_cooperative_matrix` e `VK_EXT_subgroup_size_control` para gfx1201; se não expuser, a Fase 2 já entrega geração funcional (só mais lenta no prefill) e a Fase 3 fica bloqueada até uma atualização do Mesa.
- Ruby será instalado via `pacman` (fora do escopo de escrita do projeto, portanto com sua autorização no momento da execução); `webrick` só é necessário para `--listen`.
- O repositório kazuho/llama.cpp do submódulo compila em Arch com GCC 16/CMake 4.5 e é a fonte das ferramentas de referência (`llama-quantize`) e do mtmd da visão.
- Os números de VRAM/tempo citados vêm de `benchmark.md` medidos em 7900 XTX e servem como estimativa de ordem de grandeza até as medições locais.
