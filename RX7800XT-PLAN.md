# Ajustar o Citron para uma Radeon RX 7800 XT (Navi 32, gfx1101, 16 GiB)

## Diagnóstico (o que muda em relação ao alvo original)

A RX 7800 XT é `1002:747e` = **Navi 32 [Radeon RX 7700 XT / 7800 XT]**, RDNA3/gfx1101: 60 CUs (30 WGPs), 16 GiB GDDR6, ~624 GB/s, 64 MB de Infinity Cache. Em RADV o nome é "AMD Radeon RX 7800 XT".

O que **já funciona sem tocar em nada**:
- `src/compute.c:rdna3()` aceita o nome por conter `RX 7`; `select_gpu()` cai no rank 1 (discreta). Nada de gate novo.
- gfx1101 é a mesma família ISA do gfx1100: mesmo layout de fragmento de `coopmat` em wave32, mesmos shapes, `VK_EXT_subgroup_size_control`, `VK_KHR_cooperative_matrix`, `maxStorageBufferRange` de 4 GiB. **Nenhum shader precisa mudar** — isto é o oposto do caso RDNA4 (descrito em `R9700-PLAN.md`).
- Caminho de decode/prefill é dirigido por dados; nenhum kernel depende do número de CUs.

O que **quebra** (e é o escopo deste plano):
1. **VRAM de 16 GiB é o gargalo.** Com IQ3_XXS os pesos residentes são 13,06 GiB e as arenas somam 16,695 GiB em 262 144 tokens (14,468 GiB em 65 536). O padrão `--context-size 262144` (`bin/citron:8`, `lib/citron/generation.rb:14`) não cabe; `Qwen4.prefill_batch` (`lib/citron/qwen4.rb:20-39`) devolve 4096 fixo para esse checkpoint, largura pensada nos 24 GiB do 7900 XTX. Nada no código consulta a VRAM do dispositivo.
2. **Ferramentas e diagnósticos com o 7900 XTX cravado**: `bin/citron-bench` (`--vram` procura o PCI `0x744c` e aborta), `diagnostics/check-qwen4-selection:18`, `check-projection:38`, `check-tile-matvec:30`, `bench-qwen4-expert-prefill:103`, `qwen4_ffn.rb:52`, `bench-matvec.cpp:19`, `reference-logits.cpp:61`. Sem isso não há como validar numéricamente a placa nova.
3. **Curvas de performance calibradas para 96 CUs / 960 GB/s / 48 WGPs**, inclusive a tabela `AdaptiveWindow::RELATIVE_COST` do DFlash2 (`lib/citron/dflash2.rb:11`, "seeded from the 7900 XTX").

Orçamento medido (números do `benchmark.md`, válidos como ordem de grandeza): `arena(C) ≈ 13,73 GiB + C × 11,86 KiB`. Em 15,98 GiB utilizáveis, com ~1,2 GiB de desktop: 32 768 tokens ≈ 14,1 GiB (folgado), 65 536 ≈ 14,5 GiB (limite), 98 304+ estoura. DFlash2 acrescenta ~0,47 GiB (layout do verificador) + 0,29 GiB (drafter Q8), logo cabe até ~32 768 com o desktop aberto.

## Goal

Fazer o Citron dimensionar-se sozinho para uma GPU de 16 GiB: escolher contexto e largura de prefill que caibam na VRAM real, falhar cedo e com mensagem clara quando não couberem, destravar os diagnósticos e o medidor de VRAM para a RX 7800 XT e recalibrar as constantes de performance — mantendo o comportamento atual byte a byte numa RX 7900 XTX. Entregável de documentação: `7800XT-PLAN.md` na raiz, complementando `R9700-PLAN.md` e `benchmark.md`.

## Non-Goals

- Não mexer em shaders, no layout de cooperative matrix nem no gate `rdna3()`: gfx1101 é RDNA3 e já é aceito.
- Não portar para RDNA4 nem reabrir o trabalho de `R9700-PLAN.md`.
- Não trocar o quant do modelo nem implementar offload/hospedagem parcial de pesos em RAM.
- Não prometer os tokens/s do 7900 XTX: o alvo é medir e registrar os números desta placa.

## Changes

### 1. Orçamento de VRAM visível ao Ruby (base de tudo)
- `src/compute.c`: nova função `citron_device_vram(Compute *)` somando os heaps `VK_MEMORY_HEAP_DEVICE_LOCAL_BIT` de `vkGetPhysicalDeviceMemoryProperties`, exposta por `ext/citron/bindings.c` e `lib/citron/compute.rb` como `Compute.device_vram(ctx)`; override opcional por `CITRON_VRAM_BUDGET` (bytes) para depuração.
- `lib/citron/generation.rb` / `lib/citron/server.rb`: antes de construir os grafos, estimar `pesos + KV(capacidade) + scratch mínimo` a partir dos tensores do GGUF (soma de `row_size × linhas`, o mesmo cálculo de `resident_weight_bytes`) e da taxa de 11,86 KiB/token; aplicar a política: **capacidade explícita que não cabe → abortar com a conta na mensagem** ("13,06 GiB de pesos + 2,66 GiB de KV excedem 15,98 GiB; use --context-size 32768"); **capacidade não informada → escolher a maior da lista suportada que caiba**, deixando 1,0 GiB de reserva e avisando o valor escolhido em stderr.
- `Qwen4.prefill_batch` (`lib/citron/qwen4.rb:20-39`): passa a receber o orçamento e a devolver a **maior** largura suportada cujo layout caiba; os atalhos por modelo (4096 para o GSQ-RCO, 4096 para o Q5_K_M) viram teto, não resposta final. Alvo medido: 256–768 em 16 GiB em vez de 4096.
- Mesma política para o `--draft`: com DFlash2 o layout do verificador e o drafter consomem ~0,76 GiB a mais, então a capacidade automática cai (esperado: 32 768 no lugar de 65 536). O drafter continua opcional e cabe.

### 2. Destravar as ferramentas de validação
- Helper único de identificação de família (ex. `Citron::Compute.rdna3?(device_name)`) com a mesma lista de nomes de `src/compute.c:164`; usar nos diagnósticos que hoje exigem `'7900 XTX'` (`check-qwen4-selection`, `check-projection`, `check-tile-matvec`, `bench-qwen4-expert-prefill`, `qwen4_ffn.rb`), mantendo o `--bench` desses scripts restrito à placa de referência onde o número é comparável.
- `diagnostics/bench-matvec.cpp:19` e `reference-logits.cpp:61`: trocar a exigência nominal por "qualquer RDNA3" para permitir a referência cruzada com llama.cpp nesta placa.
- `bin/citron-bench`: localizar a placa por `vendor == 0x1002` em `/sys/class/drm/card*/device/vendor` (em vez do PCI `0x744c`) e imprimir o nome/VRAM total lidos dali; a mensagem deixa de citar 7900 XTX.
- `bin/citron:38` e o comentário de `src/compute.c:171`: texto de ajuda passa a "qualquer Radeon RDNA3".

### 3. Recalibrar performance para 60 CUs / 624 GB/s / 64 MB de cache
- Rodar a bateria do `benchmark.md` nesta placa e registrar os resultados em `7800XT-PLAN.md`: `diagnostics/bench-read-bandwidth` (banda efetiva de leitura), `bin/citron-bench` com `--vram`, os sweeps de largura de prefill (`--prefill-batch`), o `CITRON_ATTN_SPLIT` do `qwen4_sparse_tiles` e o `--profile` por estágio.
- Ajustar apenas constantes derivadas dessas medições: `Qwen4.prefill_batch` (fallbacks 768/512), `dflash2.rb:11` (`RELATIVE_COST`, hoje copiada do 7900 XTX) e, se o profiling mostrar subocupação, os tamanhos de tile/grupos por especialista — lembrando que a colocação de workgroups ocorre por WGP e esta placa tem 30 deles em vez de 48.
- Expectativa a confirmar: decode ~178 × 624/960 ≈ 116 tok/s (IQ3_XXS, 65k) e prefill na casa de 2 800–4 500 tok/s conforme o quanto for compute-bound.

### 4. Documentação e higiene do checkout
- `7800XT-PLAN.md`: ficha da placa (`1002:747e`, Navi 32/gfx1101, 16 GiB, 60 CUs, 624 GB/s, 64 MB), a tabela de orçamento acima, a decisão de "não há trabalho de shader", os números medidos e o comando reproduzível de cada medição.
- `README.md`: nota curta de que em placas de 16 GiB o contexto é dimensionado automaticamente e que 262 144 tokens exigem as GPUs de 24 GiB ou mais.
- Aviso de dependências (inalterado do plano anterior): falta `ruby` no sistema, a gem `webrick` para `--listen`, e os submódulos `deps/llama.cpp` e `deps/qwen4-langfix` estão vazios; compilar com `rake compile`.

## Rollback / Recovery

- Trigger: qualquer divergência de saída gulosa em relação ao caminho atual, ou `rake test` vermelho, ou regressão medida numa 7900 XTX.
- Recovery: as mudanças de orçamento são aditivas — passar `--context-size` e/ou `--prefill-batch` explícitos, ou `CITRON_VRAM_BUDGET=<bytes>`, reproduz exatamente o comportamento anterior; os ajustes de constante de performance ficam isolados em `prefill_batch`, `dflash2.rb` e nos tetos de tile.
- Recovery check: `bin/citron --model <shard1> --context-size 4096 --limit 32` devolve a mesma sequência de antes e `rake test` passa.

## Verification

- `rake test`: todos os testes Ruby passam.
- Orçamento: `bin/citron --model <IQ3_XXS> --limit 32` sem `--context-size` escolhe ≤ 65 536 e termina; `--context-size 262144` aborta com a conta de GiB na mensagem, sem erro opaco de Vulkan.
- VRAM real: pico amostrado por `bin/citron-bench --vram` (já sem o PCI fixo) fica abaixo de 15,98 GiB, com e sem `--draft`.
- Correção numérica: `diagnostics/check-projection`, `check-tile-matvec`, `check-prompt-cycle`, `check-qwen4-selection`, `check-temporary-aliasing` rodam na 7800 XT e batem com as referências escalares; `reference-logits` cruza contra o llama.cpp Vulkan.
- Performance registrada: banda de leitura, prefill e decode medidos e anotados em `7800XT-PLAN.md`, com o comando de reprodução de cada linha.
- Não regressão em 24 GiB: com `--context-size` explícito e `CITRON_VRAM_BUDGET` ausente, as decisões (capacidade, batch, tabela do DFlash2) permanecem as mesmas de hoje numa 7900 XTX.

## Assumptions

- O modelo alvo segue o já decidido: GSQ-RCO IQ3_XXS (13,06 GiB de pesos) com a tabela PLE de 21,8 GB mapeada do arquivo no host, mais DFlash2 e visão; a visão não consome VRAM (o mmproj é mapeado do arquivo e codificado no CPU).
- A estimativa `arena(C) ≈ 13,73 GiB + C × 11,86 KiB` vem de medições no 7900 XTX; será substituída pelos números medidos nesta placa antes de fechar a política de capacidade.
- 15,98 GiB é a VRAM utilizável reportada pelo driver (mesma convenção dos 23,984 GiB do 7900 XTX no `benchmark.md`); assume-se ~1,2 GiB de desktop, 1,0 GiB de reserva e que a sessão gráfica pode ser fechada quando se quiser o contexto máximo.
- Não há necessidade de nenhum requisito de driver além do já instalado (RADV/Mesa, `glslc`, `spirv-tools`).
