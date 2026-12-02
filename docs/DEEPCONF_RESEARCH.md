# Investigación Empírica y Diseño de `deep-proyect`: Escalado de Inteligencia con CUDA `logprobs` + DeepConf en RTX 3090

🌐 [**English (`DEEPCONF_RESEARCH.en.md`)**](DEEPCONF_RESEARCH.en.md) · **Español**

Este documento resume los hallazgos experimentales obtenidos sobre **Inkling 2 Mini** (`26.4B` totales / `3.4B` activos en 3 bucles = 48 visitas lógicas por token) corriendo 100% local en una **NVIDIA RTX 3090 (24 GB GDDR6X)** y la evolución desde el motor base hasta **`inkling-2-mini-deep` v3 (CUDA `top-k logprobs` + Meta AI DeepConf + Verificador)**.

---

## 1. Primeros principios sobre la arquitectura de Inkling 2 Mini

1. **NVFP4 es entrenamiento nativo, no cuantización post-hoc:**
   - Thinking Machines entrenó Inkling 2 Mini *end-to-end* con pesos expertos en **NVFP4** y capas finales en **MXFP8**.
   - Nuestra ablación empírica pareada (`N = 70` en MMLU-Pro, [`checkpoint_kv_ab_summary.json`](../benchmarks/deepconf/results/checkpoint_kv_ab_summary.json)) demostró **exactamente `52/70 = 74.29%`** en las tres configuraciones:
     - `Uncensored NVFP4 + KV FP8 (131K)` → **74.29%**
     - `Oficial NVFP4 + KV FP8 (131K)` → **74.29%** (`148.1 tok/s`)
     - `Oficial NVFP4 + KV FP16 (32K)` → **74.29%** (`145.2 tok/s`)
   - **Conclusión:** ni `KV FP8` ni el LoRA `Uncensored` degradan 1 solo punto de razonamiento.

2. **Los 3 bucles compran profundidad algorítmica, no memoria enciclopédica:**
   - En MMLU-Pro estratificado (`280` preguntas, 20 por cada una de las 14 materias): **74.64% ± 2.52%**, alcanzando **100% en Física**, **90% en Salud** y **85% en Matemática / Biología / Química / Psicología**, frente a 50–55% en Historia / Derecho / Filosofía.
   - Al ser un motor de 1 slot residente en VRAM, lanzar peticiones concurrentes provoca *thrashing* de la caché KV (5.7× más lento); en cambio, ejecutar pasadas **secuenciales** reutiliza el prefijo en caché KV a **>3,800 tok/s** con costo de prefill casi nulo a partir de la 2ª pasada.

---

## 2. Progresión empírica en MMLU-Pro (A/B pareado exacto)

| Configuración | Precisión (`N=70`) | Ganancia vs Greedy | Observación clave |
|---|---:|---:|---|
| **Baseline Greedy (`temp=0.0`, 1 pase)** | `52/70` (**74.29%**) | — | 7 respuestas truncadas en bucle de `<think>` |
| **Sampling oficial (`temp=1.0`, media 5 pases)** | **76.29%** | `+2.00 pts` | Desbloquea exploración real del modelo |
| **Best-of-3 Majority Vote (`temp=1.0`)** | `55/70` (**78.57%**) | `+4.28 pts` | Satura igual que Best-of-5 (`55/70 = 78.57%`) |
| **v1: Best-of-3 + Verificador en desacuerdos** | `57/70` (**81.43%**) | **`+7.14 pts`** | `58/70` (83%) son unánimes 3/3; el juez solo corre en el 17% |
| **Prototipo Tool-Integrated (`run_python` + Juez)** | `59/70` (**84.29%** proy.) | **`+10.00 pts`** | Rescata errores algebraicos/financieros (`Oracle = 87.1%`) |

### Por qué Best-of-5 + Verificador cayó a `80.00%`
En [`best_of_5_70q_summary.json`](../benchmarks/deepconf/results/best_of_5_70q_summary.json), pasar 5 candidatos largos al Verificador saturó la ventana de salida de 8K y provocó truncamientos del juez. **N = 3** resultó ser el punto óptimo de Pareto entre diversidad, longitud de prompt de verificación y latencia.

---

## 3. El salto a v3: Kernel CUDA `logprobs` + DeepConf (Meta AI / UCSD, ICLR 2026)

### Problema de v1
En v1 el servidor votaba **a ciegas**:
1. Dos candidatos dubitativos (`E, E`) derrotaban a un candidato sólido (`G`) o forzaban un 4º pase Verificador de hasta 8,192 tokens.
2. Si un candidato entraba en espiral de baja confianza, el motor seguía quemando miles de tokens hasta `max_tokens`.
3. Si 2 pasadas coincidían (`E, E`) y la 3ª se truncaba vacía (`finish="length"`), v1 no detectaba unanimidad y disparaba un Verificador innecesario de 8,192 tokens.

### Solución implementada en `deep-proyect`

1. **Kernel CUDA `ik2_logprob_rows_kernel` en [`src/ik2/ik2_main.cu`](../src/ik2/ik2_main.cu):**
   - Calcula el `log-sum-exp` exacto y el `top-k` (`k <= 20`) sobre las **200,064 columnas** de vocabulario en FP32 directamente en GPU (`256` hilos/bloque, reducción warp `__shfl_xor_sync` + memoria compartida, **0 cambios** en los 82 kernels calientes de `ik2_kernels.cu`).
   - En decodificación especulativa (`spec_step`, ventana `B=2..8`), evalúa las `m` filas aceptadas en **un único lanzamiento por lote** (`~25 µs`) antes de `block_rollback`, manteniendo **~159 tok/s** reales con `top_logprobs=5` y **0.0 overhead** cuando el cliente no pide `logprobs`.
   - Paridad greedy verificada en vivo: salida **bit a bit idéntica** con y sin `logprobs=true`.

2. **Métrica DeepConf en tiempo real en [`serve/deep_loop.py`](../serve/deep_loop.py):**
   - Para cada token generado (tanto `<think>` como respuesta final), se calcula la confianza de distribución:
     $$c_t = -\frac{1}{k}\sum_{j=1}^{k} \max(-20, \log P(v_j)), \quad k = 5$$
   - Un `ConfidenceTracker` $O(1)$ mantiene una ventana deslizante de $W = 128$ tokens y registra **`min_group_conf`** (*Lowest Group Confidence*).
   - Calibración empírica sobre Inkling 2 Mini (`softcap = 30`):
     - Trazas limpias y correctas: `min_group_conf ≈ 4.0 – 9.2`
     - Trazas en espiral / confusas / truncadas: `min_group_conf ≈ 2.9 – 3.7`

3. **Poda temprana en línea (*Online Early Abort*) + Drenaje limpio `STOP/DONE`:**
   - Una vez que una pasada previa completa limpiamente con `ref_conf`, cualquier pasada posterior que tras el calentamiento (`512` tokens) caiga por debajo de `0.78 × ref_conf` activa un `_LinkedEvent` local por pasada.
   - `StrataEngine` envía `STOP\n` a `maya-ik2` y drena hasta `DONE` en milisegundos sin afectar la conexión del cliente ni contaminar el siguiente turno.

4. **Voto ponderado por confianza + Quórum de candidatos útiles:**
   - Los candidatos abortados o truncados vacíos se excluyen del quórum cuando existen candidatos válidos.
   - Si los candidatos útiles sobrevivientes son unánimes (ej. `[E, E, truncado]` o `[G, G, abortado*]`), retorna de inmediato sin invocar al Verificador.
   - En desacuerdos reales entre 2+ respuestas distintas, pondera por `min_group_conf` y entrega al Verificador únicamente las trazas limpias ordenadas de mayor a menor confianza.

### Resultado A/B pareado en las 5 preguntas divididas más duras ([`v3_deepconf_5split_ab.json`](../benchmarks/deepconf/results/v3_deepconf_5split_ab.json))

| Pregunta | Respuesta correcta | v1 (Best-of-3 + Verif.) | Tokens v1 | v3 (CUDA + DeepConf) | Tokens v3 | Delta tokens |
|---|:---:|:---:|---:|:---:|---:|---:|
| `physics:0` | `I` | OK | `11,013` | **OK (`I`)** | `9,558` | **−13.2%** |
| `philosophy:16` | `I` | OK | `7,987` | **OK (`I`)** | `7,943` | **−0.6%** |
| `law:16` | `G` | OK | `12,425` | **OK (`G`)** | `11,879` | **−4.4%** |
| `health:16` | `A` | **FALLÓ** | `11,084` | **OK (`A`)** | `3,712` | **−66.5%** |
| `economics:16` | `E` | OK | `22,450` | **OK (`E`)** | `10,083` | **−55.1%** |
| **TOTAL (5 splits)** | — | **`4 / 5` (80%)** | **`64,959`** | **`5 / 5` (100%)** | **`43,175`** | **−33.5%** |

*(Adicionalmente, en preguntas con truncamiento extremo como `biology:12` y `business:16`, v3 redujo el consumo de tokens en **−35.6%** y **−25.0%** respectivamente).*

---

## 4. Evolución v4 y v5: Speculative Sampling Lossless (`temp > 0`), `--parallel 3` y `run_python` Sandboxed

1. **Lossless Speculative Sampling a `temp > 0` (`src/ik2/ik2_kernels.cu`, `ik2_draft.cu`, `ik2_main.cu`):**
   - `gemv_q8_softcap_logits` (`REG:40, STACK:0, LOCAL:0`, 0 VRAM extra) escribe los logits del drafter in-place en `d->base` y extrae top-64 candidatos (`cand_topk`) para muestrear `d ~ q` y verificar con `min(1, p(d)/q(d))` + residual `norm(max(0, p - q))`.
   - En RTX 3090: `temp=1.0` pasó de `131.03 → 154.03 tok/s` (**+17.6%**, aceptación `44.8% → 49.3%`), manteniendo `temp=0.0` bit-exacto (`0.0 KL`).
2. **Budget-forcing nativo + Verificador KV-prefix + Early-Exit `2/2` (`serve/deep_loop.py` v4/v5):**
   - Inyectar el cierre nativo de Inkling-2 (`<|end_message|><|message_model|><|content_text|>`) al 75% de `max_tokens` eliminó el 100% de truncamientos vacíos (`6/18 → 0/18` en [`v4_deepconf_ab_6q.json`](../benchmarks/deepconf/results/v4_deepconf_ab_6q.json)), rescatando `business:16` (`None → F OK`, `−43.2%` tokens) y `law:4` (`G → E OK`).
   - `build_verifier_messages` preserva `messages` intacto para reutilizar 100% del KV cache caliente e incluye `Reasoning excerpt` de cada candidato.
3. **Multi-slot `--parallel 3` + `logprobs` en `serve_multi` + Sandbox `run_python` (`serve/py_sandbox.py`):**
   - `131K` contexto + `--parallel 3` + drafter caben 100% residentes en `22,974 / 24,576 MiB` VRAM (`1,196 MiB` libres).
   - En [`v5_deepconf_ab_8q.json`](../benchmarks/deepconf/results/v5_deepconf_ab_8q.json), el throughput agregado end-to-end de `-deep` subió de `129.3 → 167.4 tok/s` (**+29.5%**, pico `185–205 tok/s` en 3 slots con cancelación individual `STOP <rid>`), mientras `run_python` corre aislado en `bwrap --unshare-all --clearenv` sin red, sin `/home`, sin `/etc/passwd` y con `rlimit` estricto de CPU/RAM/procs.
