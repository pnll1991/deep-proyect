<div align="center">

# `pproyecto inkling mini`

### Motor de inferencia CUDA de alto rendimiento para **Inkling 2 Mini (26B Looped MoE)** en una sola GPU de 24 GB

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-sm__80%2B%20%7C%20RTX%203090%20tuned-76B900.svg)](#inicio-rápido)
[![Context](https://img.shields.io/badge/Context-131K%20--%20344K-informational.svg)](#rendimiento-medido-antes-vs-después-rtx-3090)
[![Parity](https://img.shields.io/badge/KL%20Parity-0.0%20%2F%200.0%20%2F%200.0-brightgreen.svg)](#verificación-de-paridad-determinismo-y-pruebas)
[![Register Spills](https://img.shields.io/badge/Hot%20Kernels-82%2F82%20%7C%200%20spills-brightgreen.svg)](#auditoría-de-kernels-y-registros)

**Fork optimizado de [Project Maya](https://github.com/mw00/project-maya) / [pnll1991/maya-inkling-mini](https://github.com/pnll1991/maya-inkling-mini) (`maya-ik2`)**, enfocado en **velocidad**, **paridad numérica exacta (0.0 KL / 512/512 greedy)** y **eficiencia energética y de VRAM** en GPUs Ampere (`sm_86`, RTX 3090 24 GB) sin salir del motor nativo C++/CUDA.

[Rendimiento Antes vs Después](#-rendimiento-medido-antes-vs-después-rtx-3090) ·
[Arquitectura](#-arquitectura) ·
[Optimizaciones](#-qué-cambia-en-pproyect) ·
[Paridad y Pruebas](#-verificación-de-paridad-determinismo-y-pruebas) ·
[Inicio Rápido](#-inicio-rápido) ·
[Servicio y Pi](#-servicio-systemd-y-conexión-con-pi)

</div>

---

## Resumen ejecutivo

`pproyect` ejecuta el modelo completo **Inkling 2 Mini** (26B MoE en bucle: 24 capas con capas 6–17 iteradas 3 veces = 48 visitas por token, 128 expertos NVFP4/Q8_0, atención híbrida sliding-window + global con sesgo relativo y convoluciones cortas) junto con el drafter especulativo oficial **DSpark** (`mtp.safetensors`) íntegramente en **24 GB de VRAM**, exponiendo APIs compatibles con **OpenAI** y **Anthropic** en `/v1`.

Frente al commit base de partida (`2ae5a75`), tras **5 rondas iterativas de ingeniería CUDA y auditoría independiente de un Consejo de Revisión**:

- **+57.0% en Flash Attention FP8 a 131K:** de `44.4` a **`69.7 TFLOPS`** (`18.53 → 11.81 ms`), con **0 spills** en `82/82` kernels calientes.
- **+78.8% en decodificación a 55K de contexto:** **`251.7 tok/s`** sostenidos (`264.1 tok/s` pico, `687` tokens JSON+needle válidos, `1.226 J/tok`).
- **+18.9% a 130K de contexto (`92.0 tok/s`)** con bypass automático exacto (`spec == plain == --parallel 2`, SHA256 idéntico).
- **−82.7% de consumo en reposo con el modelo cargado:** de `165.64 W` a **`28.65 W`** en estado real **P8** (`210/405 MHz`).
- **+1,183 MiB de VRAM libre** con el modelo y drafter residentes (`1,069 → 2,252 MiB` libres en 24 GB).
- **−45.0% en arranque en frío** (`4.54 → 2.50 s`).
- **Paridad numérica intacta:** `KL = 0.0 / 0.0 / 0.0` (128 / 16K / 65K), `512/512` greedy `plain == spec`, `6/6` cargas HTTP 100% deterministas en `5/5` repeticiones y **0 regresiones** en toda la suite de tests.

---

## Rendimiento medido: Antes vs Después (RTX 3090)

Hardware de prueba: **1× NVIDIA RTX 3090 (24 GB GDDR6X, `sm_86`, límite de potencia 310 W, PCIe Gen3 x16)**, pesos `Inkling-2-Mini-Maya-L-NVFP4.gguf` + drafter `mtp.safetensors`, KV cache en **FP8**, prompt frío en cada corrida (`IK2_SLOT_KEEP=0`, mediana de 5 repeticiones en R4/R5, integración trapezoidal NVML).

### Kernels, arranque, energía en reposo y VRAM

| Métrica | Base (`2ae5a75` / R0) | `pproyect` (R4 idle / R5) | Mejora |
|---|---:|---:|---:|
| **FP8 Flash Attention (131K)** | `44.4 TFLOPS` (`18.53 ms`) | **`69.7 TFLOPS`** (`11.81 ms`, R5) | **+57.0%** |
| **NVFP4 MoE Prefill (`k23`)** | `9.115 ms` | **`7.350 ms`** (R4 idle; `7.306 ms` mín.) | **−19.4%** |
| **Arranque en frío HTTP** | `4.543 s` | **`2.497 s`** (R4 idle, CV 1.7%) | **−45.0%** |
| **Consumo en reposo cargado (P8)** | `165.64 W` | **`28.65 W`** (`210/405 MHz`, R4) / **`+0.04 W`** delta en R5 | **−82.7%** |
| **VRAM libre (modelo + drafter)** | `1,069 MiB` | **`2,252 MiB`** (R5, −51.2 MiB extra con `fold_w_q8`) | **+1,183 MiB** |
| **Spills en kernels calientes (`cuobjdump`)** | Sí (múltiples) | **`0` spills en `82 / 82` kernels** | **100% limpio** |

### Cargas End-to-End sobre HTTP (`/v1/chat/completions`, `temperature=0`)

| Carga de trabajo | Base R0 (tok/s) | R4 (GPU inactiva, 5x med.) | R5 (oficial 5x bajo VNC\*) | R5 preview sin VNC (`n=1`) | Mejor ganancia vs R0 |
|---|---:|---:|---:|---:|---:|
| **`structured_json`** (12 GPUs, schema valid) | `242.1` | **`272.0`** (`1.136 J/tok`) | `266.3` (`1.158 J/tok`) | **`284.2`** (`1.084 J/tok`) | **+12.4% (+17.4% preview)** |
| **`long_ctx_55k`** (needle + JSON 16 nodos, `c=687`) | `140.8` | `244.1` (`c=34`) | **`251.7`** (`264.1` pico, `1.226 J/tok`) | — | **+78.8%** |
| **`code_python`** (módulo + 4 tests pytest, `c=1190`) | `219.8` (`c=900`) | **`229.8`** (`1.345 J/tok`) | `229.3` (`233.5` pico, `1.340 J/tok`) | **`235.4`** (`1.249 J/tok`) | **+4.5% (+7.1% preview)** |
| **`code_python_900`** (`c=900`, paridad R0) | `219.8` | — | **`224.4`** (`231.9` pico, `1.374 J/tok`) | — | **+2.1% (bajo VNC)** |
| **`prose_spanish`** (prosa libre, `c=333`) | `112.0` | **`123.4`** (`2.493 J/tok`) | `118.9` (`2.585 J/tok`) | **`124.8`** (`2.460 J/tok`) | **+10.2% (+11.4% preview)** |
| **`ctx_130k`** (needle + reporte, `p=130K, c=262`) | `77.4` | **`92.0`** (`3.340 J/tok`) | `89.2` (`plain: 87.8`, `par2: 87.7`) | **`92.0`** (`3.336 J/tok`) | **+18.9%** |

### Velocidad de Prefill (TTFT)

| Carga | Base R0 | `pproyect` (R4 / R5) | Mejora |
|---|---:|---:|---:|
| **Prefill corto (`code_python`, 107 tok)** | `532.8 tok/s` | **`865.2 tok/s`** (`0.12 s` TTFT) | **+62.4%** |
| **Prefill corto (`structured_json`, 127 tok)** | `765.3 tok/s` | **`996.2 tok/s`** (`0.12 s` TTFT) | **+30.2%** |
| **Prefill medio (`long_ctx_55k`, 54.7K tok)** | `3,418.2 tok/s` | **`3,865.5 tok/s`** (`3,760` bajo VNC) | **+13.1%** |
| **Prefill profundo (`ctx_130k`, 130.3K tok)** | `2,645.9 tok/s` (`49.26 s`) | **`3,197.0 tok/s`** (`40.76 s`, −8.5 s) | **+20.8%** |

> **Nota transparente de telemetría (\*):** R4 se midió con la GPU completamente inactiva (`27.53 W` vacío → `28.65 W` cargado en P8). La corrida oficial de 5 pasadas de R5 se ejecutó con una sesión activa de escritorio remoto (`wayvnc` + `Hyprland` + `Electron`, `42.26 W` vacío → `42.30 W` cargado, **+0.04 W** de sobrecarga real de `pproyect`), lo que desplazó uniformemente ~4–5% los workloads bound por memoria (confirmado porque `ctx_130k_plain` sin cambios bajó de `92.0` a `87.8 tok/s` y `decode+cuBLAS` en `ik2_pf_bench` pasó de `11.92` a `13.93 ms`). Aun así, R5 marcó nuevos récords en **FP8 Flash 131K (`69.7 TFLOPS`)**, **`long_ctx_55k` (`251.7 tok/s`, `c=687`, 58 muestras NVML)** y **VRAM libre (`2,252 MiB`)**.

---

## Arquitectura

```mermaid
flowchart TD
    Client["Clientes (Pi, OpenAI SDK, Anthropic SDK, curl)"] --> HTTP["serve/server.py (/v1/chat/completions, /v1/messages)"]
    HTTP --> Tel["serve/telemetry.py (P8-safe, IDLE_S=10s, shutdown API)"]
    HTTP --> Engine["build/maya-ik2 (--serve / --parallel N)"]

    Engine --> PF["Prefill por chunks (chunk=4096)"]
    PF --> FA["attn_flash FP8 (swizzled reg unpack + e4m3x4_h4_s8, 69.7T)"]
    PF --> K23["experts_pf_nvfp4 k23 (tiles 128, NVFP4 -> Tensor Cores)"]

    Engine --> CTL{"SpecCtl (P < draft_max_p & determinista si temp<=0)"}
    CTL -->|"B = 1 (plain o P >= 65K)"| FT["fast_token (CUDA Graph, 0 host sync)"]
    CTL -->|"B = 2..8 (speculative)"| DR["DSpark Drafter (propose & write_context CUDA Graphs)"]

    FT --> FTK["attn_decode_mma FP8 (REG:96) + experts_down_mma_combine_conv + mv_q8p"]
    DR --> DRK["fold_w_q8 INT8 (-51.2 MiB) + q8_tile + draft_mv_bf16_bf16 + RoPE FP64"]
    DRK --> FB["fast_block (CUDA Graph verify B tokens)"]
    FB --> FBK["mv_q8p_block<4,2,T> (REG:64, 0.0 ULP) + rms_multi(T) + attn_block_mma"]
```

---

## Qué cambia en `pproyect`

Todas las modificaciones están contenidas en 8 archivos fuente dentro del motor (`src/ik2/`, `serve/`, `tests/`), sin dependencias externas ni cambios de formato de pesos:

### 1. Kernels CUDA de atención y proyección (`src/ik2/ik2_kernels.cu`, `src/ik2/ik2_kernels.cuh`)
- **Flash Attention FP8 (`sm_86`, 69.7 TFLOPS a 131K):** desempaquetado FP8→FP16 directo desde memoria compartida swizzled a registros con `e4m3x4_h4_s8`, ocultamiento de latencia HMMA intercalando los 8 acumuladores y ajuste de ocupación a 2 CTAs/SM con **0 spills**.
- **Atención de decodificación FP8 (`attn_decode_mma_kernel<uint8_t>`):** streaming en 4 registros `ka[4]` + `__launch_bounds__(kWaNW * 32, sizeof(KVT) == 1 ? 5 : 4)`, reduciendo presión de **`REG:128 → REG:96, STACK:0`** (+25% ocupación de SMs: 5 bloques/SM en FP8; FP16 en `REG:128, STACK:0`).
- **Bloques Q8 bit-exactos (`mv_q8p_block_kernel<4, 2/4, T>` + `i8x4_to_f32_exact`):** conversión `int8→fp32` bit-exacta mediante `PRMT + FADD` (cero `I2F`), carga en mitades de 4 tokens sin memoria compartida ni barreras: **`REG:118 → REG:64, STACK:0`** para `T=8`, ahorrando **`−0.94 ms`** por ventana de verificación `B=8` con **0.0 ULP** respecto a `T=1 mv_q8p_kernel`. `i8x4_to_f32_exact` también acelera `mv_q8p_kernel` (`REG:39`) y `argmax_gemv_q8_part_kernel` (`REG:40`).
- **Fusión `experts_down_mma_combine_conv` (`REG:56, STACK:0`):** tail atómico auto-reseteado de 144 slots sobre `W.sync_d + 64` que fusiona proyección *down* NVFP4 + combinación MoE + convolución corta + suma residual en un único lanzamiento (`−0.12 ms` por token en `fast_token`).
- **`rms_multi(..., int T)` multi-token:** fusiona 3 llamadas `k::rms` en 1 lanzamiento por cada una de las 24 visitas en `fast_block` (`−48` lanzamientos por paso de verificación).
- **`mv_f16` para filas angostas (`N <= 256`):** usa `WARPS=2` (`64` CTAs en 82 SMs) + `__ldg`.

### 2. Drafter DSpark y ahorro de VRAM (`src/ik2/ik2_draft.cu`, `src/ik2/ik2_draft.hpp`)
- **Cuantización simétrica INT8 por fila de la matriz Markov (`fold_w_q8` + `fold_scale`):** generada en carga con `quantize_f16_rows_q8_kernel` (`REG:30, STACK:0`), libera la matriz FP16 temporal ahorrando **51.2 MiB de VRAM** y reduciendo a la mitad la lectura DRAM de la cabeza Markov vía `k::argmax_gemv_q8`.
- **Grafos CUDA completos para `propose()` y `write_context()`:** captura el drafter completo en grafo con calentamiento único de cuBLAS y metadatos en memoria fijada (`cudaHostAlloc`).
- **Aceleración del paso `propose(7)` a `~2.52 ms`:** `k::q8_tile` (1-limb FP16 Tensor Core) exclusivo del drafter + `k::draft_mv_bf16_bf16` (`REG:39, STACK:0`) reemplazando 7 llamadas `cublasGemmEx(T=1)` en la RNN Markov + `k::draft_mv_bf16_block` (`T=1..4`) en `write_context`.
- **Corrección de deriva RoPE a 130K (`draft_ctx_kv_store_kernel`, `REG:22, STACK:0`):** nuestros tests unitarios a `pos0=130014` detectaron una deriva de `0.004` por usar `__expf`; se reemplazó por exponenciación binaria en FP64 (6 bits) + reducción de rango en FP64 (`~1e-11 rad` en argumento, `~1e-6 rad` vía `__sincosf`).

### 3. Controlador especulativo, multi-slot y bugs corregidos (`src/ik2/ik2_main.cu`)
- **Determinismo exacto en modo greedy (`SpecCtl`):** detectamos que alimentar el controlador con tiempos de reloj de pared (`now() - ts`) durante `temperature=0` hacía variar la secuencia de anchos `B` entre corridas y generaba empates de 1 ULP en prosa a 55K. Ahora `begin_request(P, temp <= 0)` mantiene decisiones 100% deterministas en greedy (reportando igualmente tiempos reales medidos en `IK2_STATS`), y conserva adaptación dinámica en vivo para muestreo (`temp > 0`).
- **Bypass completo `draft_max_p` (≥65K) en todas las rutas:** aplicado en single-slot, CLI y **`serve_multi` (`--parallel > 1`)** tanto en prefill (`want_draft`) como en decodificación plana, eliminando la sincronización redundante tras `spec_step`. A 130K, `spec`, `plain` y `--parallel 2` producen salida **bit a bit idéntica** (`SHA 726c4fda441d2224`).
- **Correcciones de contrato heredadas de R0:** rollback exacto del ring KV y `f_rnn` del drafter en single-slot; aplicación correcta de penalizaciones (`penalty_repeat`/`freq`/`present`) del `loop_guard` en modo `--serve`; y telemetría real en la línea `DONE`.

### 4. Eficiencia en reposo P8 y apagado limpio (`serve/telemetry.py`, `serve/server.py`)
- **Estado P8 real al quedar ocioso (`28.65 W` vs `165.64 W`):** `IDLE_S = 10.0` y `start_watched=False` en el servidor permiten que la RTX 3090 baje de P2 a P8 (`210/405 MHz`) sin polls frecuentes que impidan el downclock, preservando `start_watched=True` por defecto para compatibilidad total con tests.
- **API explícita de apagado (`Telemetry.shutdown()` / `reset_shutdown()` / `Monitor.shutdown()`):** reemplaza el monkey-patch `_SHUTTING_DOWN` por eventos `threading.Event` propios por instancia y de módulo, logrando paradas limpias ante `SIGTERM` (`~0.6–1.5 s`, `rc=0`, cero tracebacks).

---

## Verificación de paridad, determinismo y pruebas

### Auditoría de kernels y registros
- **`cuobjdump -res-usage`:** **`82 / 82`** kernels calientes con **`STACK:0` y `LOCAL:0` (`all_zero_spill=True`)**.
  - `mv_q8p_block_kernel<4,2,8>`: `REG:64, STACK:0`
  - `attn_decode_mma_kernel<uint8_t>`: `REG:96, STACK:0` (`<uint16_t>`: `REG:128, STACK:0`)
  - `experts_down_mma_combine_conv`: `REG:56, STACK:0`
  - `argmax_gemv_q8_part_kernel`: `REG:40, STACK:0`
  - `draft_mv_bf16_bf16_kernel`: `REG:39, STACK:0`
  - `quantize_f16_rows_q8_kernel`: `REG:30, STACK:0`
  - `draft_ctx_kv_store_kernel`: `REG:22, STACK:0`

### Matriz de pruebas verificadas

| Prueba | Resultado | Cobertura |
|---|---|---|
| `kl_128` / `kl_16k` / `kl_65k` | **`max_kl = 0.0` / `0.0` / `0.0`** (`top1 16/16, 8/8, 8/8`) | Paridad exacta de logits en contexto corto, medio y profundo |
| `greedy_512` | **`512 / 512` `plain == spec`** (`64/64` vs R0) | Equivalencia exacta entre ruta plana y bloque especulativo |
| `serve_contract` | **`PASS`** (`quit_s=0.666s`) | Telemetría `DONE`, penalizaciones activas, rollback exacto y `QUIT` limpio |
| `ctx_130k` vs `plain` vs `--parallel 2` | **`SHA 726c4fda441d2224` idéntico** | Equivalencia exacta en 130K entre single-slot, sin drafter y multi-slot |
| Determinismo HTTP (6 cargas × 5 corridas) | **`6 / 6` 100% deterministas y válidas** | `code_python`, `code_python_900`, `structured_json`, `prose_spanish`, `long_ctx_55k`, `ctx_130k` |
| `./build/ik2_kernels_test` | **`all passed`** (`37.55 s`) | Incluye `q8_tile_f32` `T=1..8`, `argmax_gemv_q8`, `experts_down_mma_combine_conv` (2 pasos), `draft_mv_bf16_*`, `draft_ctx_kv_store` (wrap `pos0=13` y `130014`), `rms_multi(T=8)` |
| `unittest serve/test_telemetry.py serve/test_loop_guard.py` | **`95 / 95 OK`** (`29 + 66`) | Contrato de telemetría P8/shutdown y guardas de bucle |
| Tests generados en `code_python.txt` | **`4 / 4 PASS`** | Ejecución real del módulo TTL LRU Cache generado por el modelo |

### Evolución del Consejo de Revisión (R0 → R5)

| Ronda | Juez A — Opus 5.5 (Sistemas y CUDA) | Juez B (Calidad, Paridad y Eficiencia) | Hito principal |
|---|---:|---:|---|
| **R0** (`2ae5a75`) | `6.40` (`6.8 / 6.4 / 6.0`) | `6.17` (`6.5 / 6.2 / 5.8`) | Línea base y auditoría inicial |
| **R1** | `7.27` (`7.6 / 6.9 / 7.3`) | `6.73` (`7.3 / 6.2 / 6.7`) | FP8 flash +36%, `k23`, −711 MiB VRAM, 4 bugs de contrato corregidos |
| **R2** | `8.17` (`8.1 / 8.5 / 7.9`) | `8.23` (`8.1 / 8.6 / 8.0`) | Paridad KL `0.0` restaurada, cierre limpio, prefill 16K +55% |
| **R3** | `8.43` (`7.9 / 9.1 / 8.3`) | `8.20` (`8.2 / 8.7 / 7.7`) | Flash 131K 69.4T (2 CTAs/SM, 0 spills), arranque `2.44 s` |
| **R4** | `8.90` (`8.6 / 9.2 / 8.9`) | **`9.63` (`9.5 / 9.8 / 9.6`) ✓** | Reposo P8 `28.7 W`, grafos drafter, bypass 130K (`92.0 tok/s`), `mv_q8p_block` |
| **R5** | `8.93` (`8.6 / 9.3 / 8.9`) | *(API 404 en subagente)* | `fold_w_q8` (−51 MiB), `mv_q8p_block` `REG:64`, `attn_decode` `REG:96`, RoPE 130K FP64, `serve_multi` 130K, `SpecCtl` determinista, suite de tests ampliada |

> **Por qué la prosa libre se estaciona en ~124–128 tok/s en RTX 3090:** el barrido empírico `B=1..8` en español muestra que el drafter preentrenado `mtp.safetensors` acepta solo el **28.4%** en el paso 1 (`plain: 127.9`, `SpecCtl: 123–125`, `B=2: 103.7`, `B=4: 86.1`, `B=8: 61.8 tok/s`). `SpecCtl` duplica la velocidad frente a especulación fija y opera cerca del techo de ancho de banda de decodificación plana de la RTX 3090 sin reentrenar pesos ni sacrificar el `0.0` de KL.

---

## Inicio rápido

### Requisitos
- **Linux** o **Windows (MSVC)**, CMake `>= 3.24`, Ninja y Python `>= 3.10`.
- **NVIDIA CUDA** `12.8+ / 13.x`, GPU `sm_80+` (24 GB para modelo residente completo, o 8 GB+ con `docs/inkling2-mini/ik2-mini-8gb.json`) **o AMD ROCm/HIP**.

### 1. Clonar e instalar dependencias Python

```bash
git clone <TU_URL_DE_PPROYECT> pproyect && cd pproyect
python3 -m venv .venv && source .venv/bin/activate
pip install numpy jinja2 regex pyyaml tqdm requests pillow psutil "jsonschema>=4.18,<5" huggingface_hub
```

### 2. Compilar el motor (CUDA)

Ajusta `CMAKE_CUDA_ARCHITECTURES` a tu GPU (`86` para RTX 3090, `89` para RTX 4090, `120` para RTX 5090):

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_BUILD_TESTS=ON

cmake --build build -j "$(nproc)" --target pproyect ik2_kernels_test
```

*(Para AMD HIP: `-DSTRATA_ENABLE_HIP=ON -DSTRATA_HIP_IK2_SPIKE=ON -DSTRATA_PREFILL_MMQ=ON` con tu `AMDGPU_TARGETS`.)*

### 3. Pesos y tokenizador

```bash
# Pesos GGUF + drafter oficial DSpark
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_XL.gguf --local-dir models
hf download thinkingmachines/Inkling-2-Mini mtp.safetensors --local-dir models

# Generar tokenizador local
python tools/strata_tokenizer.py \
  --gguf models/Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --out ik2 \
  --chat-template tools/ik2/chat_template.jinja \
  --check
```

> Si usas los pesos NVFP4 de `Maya-L` (`models/Maya-L/Inkling-2-Mini-Maya-L-NVFP4.gguf`), usa directamente [`docs/inkling2-mini/pproyect.json`](docs/inkling2-mini/pproyect.json). Si descargaste `UD-Q4_K_XL.gguf`, actualiza la ruta `--model` en el JSON o utiliza [`docs/inkling2-mini/ik2-mini.json`](docs/inkling2-mini/ik2-mini.json).

### 4. Ejecutar servidor y pruebas

```bash
# Arrancar servidor OpenAI/Anthropic en http://127.0.0.1:18000/v1
./pproyect.sh

# Verificar salud
curl -s http://127.0.0.1:18000/health

# Correr tests CUDA + tests Python de telemetría y loop_guard
./build/ik2_kernels_test
python -m unittest serve/test_telemetry.py serve/test_loop_guard.py
```

---

## Servicio `systemd` y conexión con `Pi`

Ejemplo de unidad de usuario en `~/.config/systemd/user/maya-inkling.service`:

```ini
[Unit]
Description=pproyect (maya-ik2 fork) - Inkling 2 Mini local OpenAI/Anthropic server
After=network.target

[Service]
Type=simple
WorkingDirectory=/home/paolozky/Projects/pproyect
Environment=PATH=/opt/cuda/bin:/usr/local/bin:/usr/bin:/bin
Environment=LD_LIBRARY_PATH=/opt/cuda/lib64
ExecStart=/home/paolozky/bench-inkling/.venv/bin/python serve/server.py --engine maya --config docs/inkling2-mini/pproyect.json --host 127.0.0.1 --port 18000
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
```

```bash
systemctl --user daemon-reload
systemctl --user enable --now maya-inkling.service
```

En **`Pi`** (`~/.pi/agent/models.json`), apunta tu proveedor local a `http://127.0.0.1:18000/v1` con modelo `inkling-2-mini` y `contextWindow: 131072`.

---

## Variables de entorno clave (`IK2_*`)

| Variable | Valor recomendado (`pproyect.json`) | Descripción |
|---|---|---|
| `IK2_KV` | `fp8` | Caché KV en FP8 E4M3 (mitad de ancho de banda y VRAM en contextos largos) |
| `IK2_FA_FAST` | `1` | Ruta rápida FP8 Flash Attention (`e4m3x4_h4_s8`, 69.7 TFLOPS a 131K) |
| `IK2_FA_BIAS` | `1` | Sesgo relativo fusionado en la atención de prefill |
| `IK2_PF_NVFP4` | `1` | Kernels `experts_pf_nvfp4` (`k23`) para expertos NVFP4 en prefill |
| `IK2_BATCH_PREFILL` | `1` | Prefill por lotes completo |
| `IK2_DRAFT_CTX` | `65536` | Capacidad de contexto global del drafter DSpark |
| `IK2_DRAFT_MAX_P` | `65536` *(default)* | Umbral de contexto a partir del cual se desactiva especulación (bypass exacto en 130K) |
| `IK2_SLOT_KEEP` | `8` *(default)* | Caché de conversaciones en RAM de host para cambio rápido entre chats (`--parallel 1`) |
| `IK2_GATE_TILE` / `IK2_GATE_BF16` | `64` / `1` | Tiling y pesos compactos BF16 para loop gates |
| `IK2_Q8_UNROLL` / `IK2_PROJ_SPLIT` | `1` / `1` | Desenrollado de proyecciones Q8 y división óptima de proyecciones |

---

## Límites conocidos

- `--parallel N` (batching continuo de 2 a 8 peticiones concurrentes) soporta 1 GPU con KV paginado; el drafter especulativo se activa automáticamente cuando decodifica 1 slot y con `P < draft_max_p`.
- `IK2_SLOT_KEEP` aplica al modo `--parallel 1`.
- Soporta pesos `Maya-L-NVFP4` y `UD-Q4_K_XL` (no `UD-Q8_K_XL` con capas finales en BF16).
- El throughput de decodificación baja con la profundidad de contexto porque 8 de las 48 visitas atienden sobre todo el prefijo global.

---

## Origen, créditos y licencia

`pproyect` es un fork derivado de:
- **[Project Maya](https://github.com/mw00/project-maya)** (`v1.1.70`) por Peasant Smith ([@mw00](https://github.com/mw00)) y colaboradores.
- **[Strata](https://github.com/Niko1221/Strata)** por [@Niko1221](https://github.com/Niko1221).
- **[pnll1991/maya-inkling-mini](https://github.com/pnll1991/maya-inkling-mini)** (rama `ik2-prefill-nvfp4`, commit base `2ae5a75`) y colaboradores comunitarios de `maya-inkling-mini` (`@cobra91`, `@PrasoonPratham`, `@ImagineNotChetng`, `@joeldeteves`, `@DeseretSaint`, `@mkultraware`).
- Modelo y drafter **[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** por Thinking Machines; cuantizaciones GGUF por **[Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)**.

El código se distribuye bajo licencia **MIT** ([LICENSE](LICENSE)). Los pesos del modelo están bajo licencia **Apache 2.0**.
