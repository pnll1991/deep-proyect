<div align="center">

# `deep-proyect`

### Motor CUDA de alto rendimiento + Escalado Test-Time **DeepConf** para **Inkling 2 Mini (26B Looped MoE)** en una sola GPU de 24 GB

🌐 [**English (`README.md`)**](README.md) · **Español**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-sm__80%2B%20%7C%20RTX%203090%20tuned-76B900.svg)](#inicio-rápido)
[![MMLU-Pro](https://img.shields.io/badge/MMLU--Pro-74.3%25%20%E2%86%92%2081.4%25%2B-8A2BE2.svg)](#escalado-de-inteligencia-inkling-2-mini-deep--deepconf)
[![DeepConf](https://img.shields.io/badge/DeepConf%20v3-5%2F5%20splits%20%7C%20--33.5%25%20tokens-00B894.svg)](#2-v3-cuda-top-k-logprobs--deepconf-resultados-ab-en-preguntas-divididas)
[![Context](https://img.shields.io/badge/Context-131K%20--%20344K-informational.svg)](#rendimiento-cuda-en-rtx-3090-antes-vs-después)
[![Parity](https://img.shields.io/badge/KL%20Parity-0.0%20%2F%200.0%20%2F%200.0-brightgreen.svg)](#verificación-de-paridad-determinismo-y-pruebas)
[![Hot Kernels](https://img.shields.io/badge/Hot%20Kernels-82%2F82%20%7C%200%20spills-brightgreen.svg)](#auditoría-de-kernels-y-registros)
[![Tests](https://img.shields.io/badge/Unit%20Tests-124%2F124%20%2B%20CUDA%20OK-brightgreen.svg)](#matriz-de-pruebas-verificadas)

**Evolución directa de `pproyect` y [pnll1991/maya-inkling-mini](https://github.com/pnll1991/maya-inkling-mini) (`maya-ik2`, derivado de [Project Maya](https://github.com/mw00/project-maya))**: combina **kernels CUDA afinados al registro para Ampere (`sm_86`)** con **`top-k logprobs` nativo en GPU** y **DeepConf (ICLR 2026) + Verificador adversarial** para multiplicar la inteligencia del modelo en tiempo de inferencia reduciendo simultáneamente los tokens desperdiciados.

[DeepConf & MMLU-Pro](#escalado-de-inteligencia-inkling-2-mini-deep--deepconf) ·
[Arquitectura](#arquitectura-de-dos-capas) ·
[Rendimiento CUDA RTX 3090](#rendimiento-cuda-en-rtx-3090-antes-vs-después) ·
[API y Uso](#uso-de-la-api-openai--anthropic) ·
[Paridad y Tests](#verificación-de-paridad-determinismo-y-pruebas) ·
[Inicio Rápido](#inicio-rápido)

</div>

---

## Resumen ejecutivo

`deep-proyect` ejecuta **Inkling 2 Mini** completo (`26.4B` MoE en bucle: 24 capas con el núcleo 6–17 iterado 3 veces = **48 visitas por token**, 128 expertos NVFP4/Q8_0, atención híbrida sliding-window + global) junto con el drafter especulativo **DSpark** (`mtp.safetensors`) íntegramente en **24 GB de VRAM**, sirviendo dos modelos en paralelo sobre el mismo motor en `/v1`:

1. **`inkling-2-mini` (modo directo ultrarrápido, 0% overhead):**
   - **69.7 TFLOPS** en Flash Attention FP8 a 131K (**+57.0%** vs base), **251.7 tok/s** a 55K de contexto (**+78.8%**), **92.0 tok/s** a 130K (**+18.9%**), **28.65 W** en reposo real **P8** (**−82.7%**), **+1,183 MiB** de VRAM libre y **0 spills** en `82/82` kernels calientes.
   - Nuevo soporte nativo OpenAI `logprobs` / `top_logprobs` (`0..20`) calculado en GPU sobre los **200,064** tokens del vocabulario en **~25 µs**, manteniendo **~159 tok/s** con decodificación especulativa activa y **paridad bit-exacta (`0.0 KL`)**.
2. **`inkling-2-mini-deep` (modo Test-Time Compute con CUDA + DeepConf v3):**
   - Eleva el razonamiento en **MMLU-Pro** de **`74.29%` (greedy)** a **`81.43%` (+7.14 pts)** mediante muestreo oficial sobre caché KV caliente, voto ponderado por confianza interna (*DeepConf*), poda en línea de espirales de baja confianza (`STOP/DONE`) y un Verificador adversarial selectivo.
   - En las **5 preguntas divididas más difíciles** de MMLU-Pro, **v3 CUDA + DeepConf** sube de **`4/5` (80%) a `5/5` (100%)** gastando **−33.5% menos tokens y tiempo real** (`64,959 → 43,175` tokens) frente al loop `deep` v1 sin `logprobs`.

<p align="center">
  <img src="docs/assets/hero-deepconf-es.svg" alt="Escalado de Inteligencia Test-Time y Ahorro DeepConf" width="100%">
</p>

---

## Escalado de inteligencia: `inkling-2-mini-deep` + DeepConf

### 1. Progresión empírica en MMLU-Pro (RTX 3090 · NVFP4 + KV FP8)

Evaluación reproducible con [`lm-eval 0.4.13`](benchmarks/deepconf/run_deepconf_ab.py) (`280` preguntas estratificadas = `74.64% ± 2.52%`, con **100% Física**, **90% Salud**, **85% Matemática / Biología / Química / Psicología**) y A/B pareado exacto sobre las mismas `N = 70` preguntas (`5` por materia, resúmenes completos en [`benchmarks/deepconf/results/`](benchmarks/deepconf/results/)):

| Modo / Estrategia | MMLU-Pro (`N=70`) | Delta vs Greedy | Hallazgo empírico |
|---|---:|---:|---|
| **`inkling-2-mini` Greedy (`temp=0.0`, 1 pase)** | `52 / 70` (**74.29%**) | — | Idéntico con KV FP8, KV FP16 y pesos Oficiales vs Uncensored (`52/70` en los 3) |
| **Sampling oficial (`temp=1.0, top_p=1.0`, media 5 pases)** | **76.29%** | `+2.00 pts` | Reduce bloqueos en `<think>` y habilita exploración real |
| **Best-of-3 Majority Vote (`temp=1.0`)** | `55 / 70` (**78.57%**) | `+4.28 pts` | Satura igual que Best-of-5 (`55/70 = 78.57%`) a menor costo |
| **`inkling-2-mini-deep` v1 (Best-of-3 + Verificador)** | `57 / 70` (**81.43%**) | **`+7.14 pts`** | `83%` unánime 3/3 (0 costo extra de juez); Verificador solo en el `17%` |
| **Prototipo Tool-Integrated (`deep` + `run_python` REPL)** | `59 / 70` (**84.29%** proy.) | **`+10.00 pts`** | Rescata problemas numéricos/financieros (`Oracle pass@5+REPL = 87.1%`) |

### 2. v3 CUDA `top-k logprobs` + DeepConf: Resultados A/B en preguntas divididas

Al dotar al motor CUDA `maya-ik2` de `logprobs` exactos en GPU e integrar **DeepConf** (Fu et al., Meta AI / UCSD, ICLR 2026) en [`serve/deep_loop.py`](serve/deep_loop.py), re-evaluamos en vivo las preguntas más disputadas donde v1 requería arbitraje ([`v3_deepconf_5split_ab.json`](benchmarks/deepconf/results/v3_deepconf_5split_ab.json)):

| Pregunta MMLU-Pro | Gold | v1 (Voto ciego + Verif.) | Tokens v1 | v3 (CUDA + DeepConf) | Tokens v3 | Ahorro v3 |
|---|:---:|:---:|---:|:---:|---:|---:|
| `physics:0` | `I` | OK | `11,013` | **OK (`I`)** | `9,558` | **−13.2%** |
| `philosophy:16` | `I` | OK | `7,987` | **OK (`I`)** | `7,943` | **−0.6%** |
| `law:16` | `G` | OK | `12,425` | **OK (`G`)** | `11,879` | **−4.4%** |
| `health:16` | `A` | **FALLÓ** | `11,084` | **OK (`A`)** | `3,712` | **−66.5%** |
| `economics:16` | `E` | OK | `22,450` | **OK (`E`)** | `10,083` | **−55.1%** |
| **Total (5 splits)** | — | **`4 / 5` (80%)** | **`64,959`** | **`5 / 5` (100%)** | **`43,175`** | **−33.5%** |

> En preguntas adicionales de razonamiento largo (`biology:12`, `business:16`), v3 redujo los tokens generados en **−35.6%** (`24,214 → 15,594`) y **−25.0%** (`32,768 → 24,576`). Consulta el análisis técnico completo en [`docs/DEEPCONF_RESEARCH.md`](docs/DEEPCONF_RESEARCH.md) ([English](docs/DEEPCONF_RESEARCH.en.md)).

### 3. Evolución v4 y v5: Speculative Sampling Lossless (`temp > 0`), `--parallel 3` con `logprobs`, Cierre de `<think>` y `run_python` Sandboxed

- **CUDA Lossless Speculative Sampling (`temp > 0`):** reemplazamos la aceptación punto de masa (`q=1`) en `spec_step` por rechazo exacto de Leviathan et al. (2023) (`min(1, p(d)/q(d))` + residual `norm(max(0, p - q))`) con el kernel in-place `gemv_q8_softcap_logits` (`REG:40, STACK:0, LOCAL:0`, 0 VRAM extra). Medido en RTX 3090: `temp=1.0` subió **`131.0 → 154.0 tok/s` (+17.6%, aceptación `44.8% → 49.3%`)**, manteniendo `temp=0.0` **100% bit-exacto (`0.0 KL`)**.
- **Cierre nativo de `<think>` en Inkling-2 + Verificador con KV Prefix + Early-Exit `2/2`:** cerrar el segmento nativo `<|end_message|><|message_model|><|content_text|>` al 75% del presupuesto eliminó el **100% de truncamientos vacíos de 8K** (`6/18 → 0/18` pasadas) y rescató `business:16` (`None → F OK`, −43.2% tokens) y `law:4` (`G → E OK`) en [`v4_deepconf_ab_6q.json`](benchmarks/deepconf/results/v4_deepconf_ab_6q.json).
- **v5 `--parallel 3` con `logprobs` en `serve_multi` + Sandbox `run_python` (`serve/py_sandbox.py`):** cableamos `logprobs` en batch (`LP <rid>`) dentro de `serve_multi` (`131K` ctx + `--parallel 3` + drafter en `22.97 / 24.58 GiB` VRAM, `1.20 GiB` libres), elevando el throughput agregado de `-deep` de `129.3 → 167.4 tok/s` punta a punta (**+29.5%**, pico `185–205 tok/s` en 3 slots, ruta solo intacta con drafter lossless) junto a verificación Python aislada con `bwrap --unshare-all` ([`v5_deepconf_ab_8q.json`](benchmarks/deepconf/results/v5_deepconf_ab_8q.json)).

---

## Arquitectura de dos capas

### Capa 1 · Orquestador Test-Time Compute (`serve/deep_loop.py`)

```mermaid
flowchart TD
    Req["Petición /v1/chat/completions o /v1/messages (model: inkling-2-mini-deep)"] --> PassLoop["N=3 pasadas secuenciales (temp=1.0, KV prefix cache caliente >3800 tok/s)"]
    PassLoop --> GPU_LP["maya-ik2 CUDA: ik2_logprob_rows_kernel (top_logprobs=5 en ~25 µs)"]
    GPU_LP --> Conf["ConfidenceTracker O(1): c_t = -mean(top5_lp), ventana deslizante W=128 -> min_group_conf"]
    Conf --> Abort{"¿c_ventana < 0.78 * ref_conf tras warmup (512 tok)?"}
    Abort -->|"Sí (espiral / baja certeza)"| Stop["Early Abort en vivo: STOP -> drenaje limpio DONE"]
    Abort -->|"No (traza sólida)"| Quorum["Quórum limpio (excluye pasadas abortadas o truncadas vacías)"]
    Quorum --> ToolFast{"¿Tool calls 2/2 idénticas?"}
    ToolFast -->|"Sí"| Emit["Emite respuesta limpia (logprobs internos ocultos salvo que el cliente los pida)"]
    ToolFast -->|"No"| Unan{"¿Unanimidad en quórum sobreviviente?"}
    Unan -->|"Sí (0 costo de Verificador)"| PickBest["Elige candidato de mayor min_group_conf"]
    PickBest --> Emit
    Unan -->|"Desacuerdo real (>=2 candidatos útiles)"| Verifier["Verificador adversarial (temp=0.3, candidatos limpios ordenados por confianza)"]
    Verifier --> SafeFallback["Respuesta verificada (o fallback al ganador ponderado DeepConf si trunca)"]
    SafeFallback --> Emit
```

### Capa 2 · Motor nativo CUDA `maya-ik2` (`src/ik2/`)

```mermaid
flowchart TD
    Engine["build/maya-ik2 (--serve, INFO logprobs=20)"] --> PF["Prefill por chunks (chunk=4096)"]
    PF --> FA["attn_flash FP8 (swizzled reg unpack + e4m3x4_h4_s8, 69.7 TFLOPS)"]
    PF --> K23["experts_pf_nvfp4 k23 (tiles 128, NVFP4 -> Tensor Cores)"]

    Engine --> CTL{"SpecCtl (P < draft_max_p & determinista si temp<=0)"}
    CTL -->|"B = 1 (plain o P >= 65K)"| FT["fast_token (CUDA Graph, REG:96 attn + fused MoE down/conv)"]
    CTL -->|"B = 2..8 (speculative)"| DR["DSpark Drafter (fold_w_q8 INT8 -51 MiB + CUDA Graphs)"]
    DR --> FB["fast_block (verifica B tokens en 1 grafo, mv_q8p_block REG:64, 0.0 ULP)"]

    FT --> LPCheck{"¿GEN pide logprobs=k?"}
    FB --> LPCheck
    LPCheck -->|"No (0.0 overhead)"| OutT["Emite T <id>"]
    LPCheck -->|"Sí (0..20)"| LPK["ik2_logprob_rows_kernel<<<m, 256>>> sobre [m][200,064] FP32"]
    LPK --> OutTLP["Emite T <id> + LP <id> <lp> <top0>:<lp0> ..."]
```

### Cómo funciona la integración CUDA + DeepConf bajo el capó

1. **Log-probabilidades exactas en GPU sin frenar `spec_step` ([`src/ik2/ik2_main.cu`](src/ik2/ik2_main.cu)):**
   - `ik2_logprob_rows_kernel` reutiliza la aritmética verificada de `strata::ds4::LpStride` (`log-sum-exp` online por hilo + `top-k` con desempate determinista por menor ID) sobre filas con stride `c.n_rows` y vocabulario válido `c.n_vocab = 200,064`, dejando **intactos los 82 kernels calientes** de `ik2_kernels.cu`.
   - En decodificación especulativa (`spec_step`), `fast_block` ya deja las `m` filas aceptadas con `softcap` en `dev_work(0).logits`; un único lanzamiento `<<<m, 256>>>` antes de `block_rollback` calcula las `m` distribuciones completas en ~25 µs. En rutas greedy (`OutMode::kArgmax`, que omite `softcap` por monotonicidad), aplica `k::softcap` justo antes del kernel solo cuando `logprobs >= 0`.
2. **Confianza de ventana deslizante (*Lowest Group Confidence*):**
   - Para cada token $t$, $c_t = -\frac{1}{5}\sum_{j=1}^5 \max(-20, \log P(v_j))$. Valores altos (`5–11`) reflejan pasos firmes; caídas sostenidas (`< 3.6`) en una ventana de $W = 128$ tokens delatan bucles dubitativos antes de que contaminen la respuesta.
3. **Poda en línea (`_LinkedEvent` + `STOP/DONE`) y Quórum limpio:**
   - Si una pasada cae por debajo de `0.78 × ref_conf` tras `512` tokens de calentamiento, `deep_loop` cancela únicamente esa pasada, drena `maya-ik2` hasta `DONE` y conserva las pasadas sanas.
   - Las pasadas podadas o truncadas en blanco no rompen la unanimidad de las pasadas válidas ni ensucian el contexto del Verificador.

---

## Rendimiento CUDA en RTX 3090: Antes vs Después

<p align="center">
  <img src="docs/assets/hero-cuda-es.svg" alt="Motor CUDA maya-ik2 en 1x RTX 3090: Línea Base vs deep-proyect" width="100%">
</p>

Hardware de referencia: **1× NVIDIA RTX 3090 (24 GB GDDR6X, `sm_86`, 310 W, PCIe Gen3 x16)**, `Inkling-2-Mini-Maya-L-NVFP4.gguf` + `mtp.safetensors`, `IK2_KV=fp8`.

### Cargas End-to-End sobre HTTP (`/v1/chat/completions`, `temperature=0`)

| Carga de trabajo | Base R0 (tok/s) | Mediana 5x (GPU idle) | Pico sin VNC | Ganancia vs R0 |
|---|---:|---:|---:|---:|
| **`structured_json`** (schema valid) | `242.1` | **`272.0`** (`1.136 J/tok`) | **`284.2`** (`1.084 J/tok`) | **+12.4% (+17.4% pico)** |
| **`long_ctx_55k`** (needle + JSON, `c=687`) | `140.8` | **`251.7`** (`1.226 J/tok`) | **`264.1`** | **+78.8%** |
| **`code_python`** (módulo + pytest, `c=1190`) | `219.8` | **`229.8`** (`1.345 J/tok`) | **`235.4`** (`1.249 J/tok`) | **+4.5% (+7.1% pico)** |
| **`prose_spanish`** (prosa libre, `c=333`) | `112.0` | **`123.4`** (`2.493 J/tok`) | **`124.8`** (`2.460 J/tok`) | **+10.2% (+11.4% pico)** |
| **`ctx_130k`** (`p=130K, c=262`) | `77.4` | **`92.0`** (`3.340 J/tok`) | **`92.0`** | **+18.9%** |
| **Prefill profundo `130.3K` (TTFT)** | `2,645.9` (`49.3 s`) | **`3,197.0`** (`40.8 s`, −8.5 s) | **`3,865.5`** (@ 55K) | **+20.8%** |

---

## Uso de la API (OpenAI & Anthropic)

Con `"deep_alias": true` en [`docs/inkling2-mini/deep-proyect.json`](docs/inkling2-mini/deep-proyect.json), `GET /v1/models` publica automáticamente **`inkling-2-mini`** e **`inkling-2-mini-deep`**.

### 1. Razonamiento profundo con DeepConf (`inkling-2-mini-deep`)

```bash
curl -s http://127.0.0.1:18000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini-deep",
    "messages": [
      {"role": "user", "content": "Demuestra por qué existen infinitos números primos de la forma 4k + 3."}
    ],
    "max_tokens": 4096
  }'
```

En los logs del servidor verás la telemetría DeepConf en tiempo real (`*` indica una pasada podada tempranamente por baja confianza):

```text
[maya] deep_loop: n=3/3 mode=unanimous conf=[8.40,8.98,10.92] aborted=0 tokens=137 (1.2s)
[maya] deep_loop: n=3/3 mode=deepconf-vote conf=[4.25,3.97*,3.95*] aborted=2 tokens=856 (7.1s)
```

### 2. Ajuste fino por petición (`deep_loop` opcional)

```json
{
  "model": "inkling-2-mini-deep",
  "messages": [{"role": "user", "content": "..."}],
  "deep_loop": {
    "n": 3,
    "temperature": 1.0,
    "verifier": true,
    "verifier_temperature": 0.3,
    "confidence": true,
    "top_logprobs": 5,
    "window": 128,
    "abort_warmup": 512,
    "abort_ratio": 0.78
  }
}
```

### 3. `logprobs` nativo de OpenAI y `/v1/messages` de Anthropic

```bash
# top-k logprobs nativo en GPU sobre /v1/chat/completions
curl -s http://127.0.0.1:18000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini",
    "messages": [{"role": "user", "content": "¿Cuánto es 17 * 23 + 19?"}],
    "temperature": 0.0,
    "logprobs": true,
    "top_logprobs": 5,
    "max_tokens": 256
  }'

# API nativa de Anthropic con DeepConf
curl -s http://127.0.0.1:18000/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini-deep",
    "max_tokens": 2048,
    "messages": [{"role": "user", "content": "Audita posibles condiciones de carrera en este diseño..."}]
  }'
```

---

## Verificación de paridad, determinismo y pruebas

### Auditoría de kernels y registros
- **`cuobjdump -res-usage`:** **`82 / 82`** kernels calientes en `ik2_kernels.cu` con **`STACK:0` y `LOCAL:0`** (`mv_q8p_block_kernel<4,2,8>` `REG:64`, `attn_decode_mma_kernel<uint8_t>` `REG:96`, `experts_down_mma_combine_conv` `REG:56`, `argmax_gemv_q8_part_kernel` `REG:40`, `draft_ctx_kv_store_kernel` `REG:22`).

### Matriz de pruebas verificadas

| Suite / Prueba | Resultado | Qué valida |
|---|---|---|
| `./build/ik2_kernels_test` | **`all passed`** | Paridad FP8 Flash, `q8_tile_f32` `T=1..8`, `argmax_gemv_q8`, MoE fusionado, drafter RoPE FP64 a `pos=130014`, `rms_multi` |
| `serve.test_deep_loop` | **`10 / 10 OK`** | Confianza `c_t`, ventana deslizante, voto ponderado sobre mayoría dudosa, poda temprana online, quórum con truncados, no-fuga de `logprobs` |
| `serve.test_logprobs` | **`19 / 19 OK`** | Contrato `GEN logprobs=<k>` / `LP`, streaming SSE, JSON mode, Responses API, multi-conversación |
| `serve.test_telemetry` + `serve.test_loop_guard` | **`95 / 95 OK`** | Reposo GPU P8, apagado limpio `SIGTERM`, detección y corte de bucles |
| Paridad greedy `logprobs=false` vs `logprobs=true` | **`Bit-exacto`** | `0.0 KL`, `top-1 == token elegido` en 100% de posiciones, `sum(exp(top_lp)) <= 1.0` |
| `kl_128` / `kl_16k` / `kl_65k` & `greedy_512` | **`0.0 KL` · `512/512`** | Equivalencia exacta entre ruta plana, especulativa y `--parallel 2` hasta 130K |

---

## Inicio rápido

### Requisitos
- **Linux** o **Windows (MSVC)**, CMake `>= 3.24`, Ninja y Python `>= 3.10`.
- **NVIDIA CUDA** `12.8+ / 13.x`, GPU `sm_80+` (24 GB para modelo + drafter 100% residentes en VRAM, o 8 GB+ con `docs/inkling2-mini/ik2-mini-8gb.json`).

### 1. Clonar e instalar entorno Python

```bash
git clone https://github.com/pnll1991/deep-proyect.git
cd deep-proyect
python3 -m venv .venv && source .venv/bin/activate
pip install numpy jinja2 regex pyyaml tqdm requests pillow psutil "jsonschema>=4.18,<5" huggingface_hub
```

### 2. Compilar el motor CUDA y los tests

Ajusta `CMAKE_CUDA_ARCHITECTURES` a tu GPU (`86` RTX 3090, `89` RTX 4090, `120` RTX 5090):

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_BUILD_TESTS=ON

cmake --build build -j "$(nproc)" --target deep-proyect ik2_kernels_test
```

### 3. Descargar pesos y generar tokenizador

```bash
# Pesos GGUF + drafter especulativo oficial DSpark
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_XL.gguf --local-dir models
hf download thinkingmachines/Inkling-2-Mini mtp.safetensors --local-dir models

# Generar tokenizador local
python tools/strata_tokenizer.py \
  --gguf models/Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --out ik2 \
  --chat-template tools/ik2/chat_template.jinja \
  --check
```

> Si utilizas pesos NVFP4 (`Maya-L`), [`docs/inkling2-mini/deep-proyect.json`](docs/inkling2-mini/deep-proyect.json) está listo para usar. Con `UD-Q4_K_XL.gguf`, actualiza la ruta `--model` en el JSON o pasa `DEEP_PROYECT_CONFIG=docs/inkling2-mini/ik2-mini.json`.

### 4. Lanzar el servidor y ejecutar la suite de verificación

```bash
# Levantar servidor OpenAI + Anthropic en http://127.0.0.1:18000/v1
./deep-proyect.sh

# Verificar modelos publicados (inkling-2-mini + inkling-2-mini-deep)
curl -s http://127.0.0.1:18000/v1/models | python3 -m json.tool

# Ejecutar suite completa de tests CUDA + Python (124 tests)
./build/ik2_kernels_test
python -m unittest serve.test_deep_loop serve.test_logprobs serve.test_telemetry serve.test_loop_guard
```

---

## Estructura de archivos clave

| Ruta | Descripción |
|---|---|
| [`src/ik2/ik2_main.cu`](src/ik2/ik2_main.cu) | Motor residente/paginado `maya-ik2`, `SpecCtl`, `ik2_logprob_rows_kernel` y protocolo `LP` |
| [`src/ik2/ik2_kernels.cu`](src/ik2/ik2_kernels.cu) | `82` kernels CUDA calientes sin spills (Flash Attention FP8, MoE NVFP4/Q8, atención MMA, bloques Q8 bit-exactos) |
| [`src/ik2/ik2_draft.cu`](src/ik2/ik2_draft.cu) | Drafter especulativo DSpark con `fold_w_q8` INT8, grafos CUDA y RoPE FP64 |
| [`serve/deep_loop.py`](serve/deep_loop.py) | Loop Test-Time Compute v3: `ConfidenceTracker`, poda temprana online, voto ponderado DeepConf y Verificador |
| [`serve/server.py`](serve/server.py) | Servidor HTTP OpenAI (`/v1/chat/completions`, `/v1/responses`) + Anthropic (`/v1/messages`) + alias `-deep` |
| [`serve/test_deep_loop.py`](serve/test_deep_loop.py) | Suite unitaria de DeepConf, poda temprana, quórum y preservación/aislamiento de `logprobs` |
| [`docs/DEEPCONF_RESEARCH.md`](docs/DEEPCONF_RESEARCH.md) | Monografía técnica con ablaciones empíricas y calibración matemática en RTX 3090 ([English](docs/DEEPCONF_RESEARCH.en.md)) |
| [`benchmarks/deepconf/`](benchmarks/deepconf/) | Evaluador A/B reproducible para MMLU-Pro y resúmenes JSON experimentales |
| [`tools/gen_readme_charts.py`](tools/gen_readme_charts.py) | Generador determinista de gráficos SVG validados por XML (EN/ES) |

---

## Origen, referencias y licencia

`deep-proyect` se construye sobre el trabajo de:
- **[Project Maya](https://github.com/mw00/project-maya)** (`v1.1.70`) por Peasant Smith ([@mw00](https://github.com/mw00)) y colaboradores, y **[Strata](https://github.com/Niko1221/Strata)** por [@Niko1221](https://github.com/Niko1221).
- **[pnll1991/maya-inkling-mini](https://github.com/pnll1991/maya-inkling-mini)** y las rondas de optimización Ampere (`pproyect`).
- **[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** por Thinking Machines Lab y cuantizaciones GGUF por **[Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)**.
- **Deep Think with Confidence (DeepConf)** — Yichao Fu et al., Meta AI & UCSD (ICLR 2026, `arXiv:2508.15260`).

Distribuido bajo licencia **MIT** ([LICENSE](LICENSE)). Los pesos del modelo se rigen por su licencia **Apache 2.0**.
