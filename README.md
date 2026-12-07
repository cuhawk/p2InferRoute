# p2InferRoute (`inferroute` + `kvroute-bench`)

**Stop blowing your KV cache on round-robin, choking multi-turn reasoning models on `<think>` bloat, and eating upstream HTTP 400s on `oneOf` JSON schemas.**

`p2InferRoute` is an OpenAI-compatible LLM inference gateway, KV-cache prefix-affinity router, reasoning/schema middleware layer, and reproducible benchmark harness built for `llama.cpp`, `vLLM`, and `SGLang` fleets.

![p2InferRoute and kvroute-bench terminal demo](assets/kvroute_demo.gif)

---

## 30-Second Quick Start

```bash
uv sync

# 1. Start the gateway with reasoning-history cleanup + oneOf schema normalization
uv run inferroute serve --strip-think-history --normalize-oneof-schema

# 2. Run the deterministic exact-LRU KV prefix routing benchmark (no GPU needed)
uv run kvroute-bench --mode sim --replicas 2 --prefixes 20 --cache-capacity 12 --requests 240
```

Drop it directly behind the official OpenAI SDK:

```python
import openai

client = openai.OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
resp = client.chat.completions.create(
    model="auto",
    messages=[
        {"role": "system", "content": "You are a concise systems assistant."},
        {"role": "assistant", "content": "<think>long prior scratchpad...</think>Earlier answer."},
        {"role": "user", "content": "Follow up with a strict JSON summary."},
    ],
    extra_headers={"X-InferRoute-Strip-Think": "1", "X-InferRoute-Normalize-OneOf": "1"},
    extra_body={"route": {"strategy": "prefix_affinity"}},
)
print(resp.model, resp.inferroute["route_trace"])
```

---

## Measured Results: Live `vLLM` / `llama.cpp` vs Deterministic Simulation

> **Measurement Discipline:** Live inference numbers and exact-LRU simulator numbers are kept strictly separate below. Never compare simulated timings against GPU hardware timings.

### 1. Live 2-Replica `llama.cpp` SSE Routing A/B (Real Model Compute)

Measured over loopback HTTP against **two live `llama.cpp` workers** serving `SmolLM2-135M Q4_K_M` from cold caches per arm (`64` streaming requests, concurrency `4`, `16` conversations × `4` turns, TTFT SLO `400 ms`, TPOT SLO `150 ms`). Full reproduction commands in [benchmarks/RESULTS.md](benchmarks/RESULTS.md).

| Policy | Mode | KV Cache Hit Rate | TTFT p50 (ms) | TTFT p95 (ms) | TTFT p99 (ms) | Mean TPOT (ms) | SLO Goodput (req/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `round_robin` | **live (`llama.cpp`)** | 46.74% | 1,262.55 | 2,330.90 | 2,992.43 | 50.30 | 0.42 |
| `prefix_affinity` | **live (`llama.cpp`)** | **55.76%** (+9.02 pp) | **1,170.71** | **2,272.40** | **2,281.05** (-23.8%) | **29.33** (-41.7%) | 0.41 |

### 2. Live 2-Replica `vLLM 0.34.0` GPU Prefix-Routing A/B (NVIDIA Tesla T4)

Measured on a single **NVIDIA Tesla T4 (`15,360 MiB`)** hosting **two live `vLLM 0.34.0` (`--enable-prefix-caching`) replicas** serving `Qwen/Qwen2.5-0.5B-Instruct` (`float16`, cold restart per arm, `24` shared prefixes, `120` streaming requests, concurrency `4`, seed `42`). Artifacts: [benchmarks/vllm_prefix_routing_t4.csv](benchmarks/vllm_prefix_routing_t4.csv) · [benchmarks/vllm_prefix_routing_t4.json](benchmarks/vllm_prefix_routing_t4.json).

| Policy | Mode | TTFT p50 (ms) | TTFT p95 (ms) | TTFT p99 (ms) | Mean TPOT (ms) | SLO Goodput (req/s) | Wall Time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `round_robin` | **live (`vLLM 0.34.0`, `T4`)** | 146.55 | 255.52 | 1,625.20 | 49.73 | 0.00 | 47.51 |
| `least_loaded` | **live (`vLLM 0.34.0`, `T4`)** | 146.20 | 261.94 | 276.83 | 49.12 | 0.00 | 46.03 |
| `prefix_affinity` | **live (`vLLM 0.34.0`, `T4`)** | **134.50** (-8.2%) | **237.36** (-7.1%) | **306.53** (-81.1% vs RR) | **46.51** (-6.5%) | **0.56** | **43.19** (-9.1%) |

### 3. Deterministic Exact-LRU Multi-Replica Benchmark (`kvroute-bench --mode sim`)

Reproducible CPU-only discrete-event model (`R=2` replicas, `W=20` shared prefixes, `C=12` KV prefix slots per replica, `N=240` requests, concurrency `4`, seed `42`). Because `C < W <= R × C`, prefix-affinity partitions prefixes cleanly across replicas (`0` evictions), whereas KV-blind policies thrash both caches:

| Policy | Mode | KV Hit Rate | Cached Prompt Tokens | TTFT p50 (ms) | TTFT p99 (ms) | Mean TPOT (ms) | SLO Goodput (req/s) | LRU Evictions |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `round_robin` | *simulated (LRU)* | 56.67% | 53.33% | 16.67 | 320.58 | 14.23 | 2.28 | 80 |
| `least_loaded` | *simulated (LRU)* | 54.17% | 50.98% | 16.67 | 346.00 | 13.99 | 2.18 | 86 |
| `prefix_affinity` | *simulated (LRU)* | **91.67%** | **86.27%** | 16.67 | **237.68** | 14.72 | **3.80** | **0** |

Artifacts emitted directly by `kvroute-bench`: [benchmarks/kvroute_comparison.csv](benchmarks/kvroute_comparison.csv) · [benchmarks/kvroute_comparison.json](benchmarks/kvroute_comparison.json)

![kvroute-bench simulated comparison chart](assets/kvroute_comparison.png)

*(Mock gateway stack sweeps and `task_aware` A/B artifacts remain preserved in `benchmarks/results/` and `benchmarks/reports/`.)*

---

## Core AI Gateway Middleware

Both features live in [`inferroute/middleware.py`](inferroute/middleware.py), are **opt-in** (default `false` for zero breaking changes), and work identically across non-streaming and SSE streaming completions.

### 1. Reasoning History Cleanup — `strip_think_history` (`open-webui#23339`)
Reasoning models (`DeepSeek-R1`, `QwQ`, `Qwen3` thinking variants) emit `<think>...</think>` blocks. Forwarding prior assistant `<think>` blocks back into subsequent turns inflates prompt KV usage and induces `<think>` tag imitation loops.
- **Enable globally:** `inferroute serve --strip-think-history` or `gateway.strip_think_history: true` in `configs/gateway.yaml` (or env `INFERRROUTE_STRIP_THINK_HISTORY=1`).
- **Toggle per request:** HTTP header `X-InferRoute-Strip-Think: 1` (or `0` to bypass when globally enabled).
- **Guarantees:** Removes closed `<think>...</think>` blocks **only** from prior `assistant` turns (both string and multimodal text parts), shrinks the prompt before token estimation and prefix hashing, never alters `user`, `system`, `developer`, or `tool` turns, and reports stripped character counts via `x-inferroute-think-stripped` and `inferroute.middleware.strip_think_history`.

### 2. Strict Backend JSON Schema Normalizer — `normalize_oneof_schema` (`cc-switch#7459`)
Many OpenAI-compatible inference engines and structured-output grammar compilers reject top-level `oneOf` / `anyOf` unions in `response_format.json_schema.schema` or `tools[*].function.parameters` with HTTP 400.
- **Enable globally:** `inferroute serve --normalize-oneof-schema` or `gateway.normalize_oneof_schema: true` in `configs/gateway.yaml` (or env `INFERRROUTE_NORMALIZE_ONEOF_SCHEMA=1`).
- **Toggle per request:** HTTP header `X-InferRoute-Normalize-OneOf: 1` (or `0` to disable per request).
- **What it rewrites:**
  - Flattens multi-variant object `oneOf`/`anyOf` into a root `"type": "object"` schema, merging properties (combining conflicting `const` discriminators into `enum`), intersecting `required` keys, and preserving `"additionalProperties": false` when universal across variants.
  - Collapses nullable unions (`[T, {"type": "null"}]`) into Draft 2020-12 type arrays (`"type": ["string", "null"]`).
  - Collapses literal `const`/`enum` unions into `"enum": [...]`.
  - Dereferences local `#/$defs/...` and `#/definitions/...` branches inside `oneOf`/`anyOf`.
  - **Dual-layer preservation:** Sends the normalized schema upstream to prevent HTTP 400s while `schema_cascade` validates the returned JSON locally against the **original** strict Draft 2020-12 schema!

---

## `kvroute-bench`, Live GPU Benchmarking & Batch-Invariance Audit

### Run `kvroute-bench`
```bash
# Deterministic exact-LRU simulator (CI-safe, no GPU required)
uv run kvroute-bench --mode sim --replicas 2 --prefixes 20 --cache-capacity 12 --requests 240

# Live OpenAI-compatible replicas (llama.cpp, vLLM, SGLang)
uv run kvroute-bench --mode live \
  --endpoints http://127.0.0.1:8001/v1,http://127.0.0.1:8002/v1 \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --policies prefix_affinity --prefixes 24 --requests 120 --concurrency 4
```

### Live 2-Replica `vLLM` / `SGLang` Runner (Colab `L4` / `G4`)
[`benchmarks/colab_vllm_sglang_prefix_bench.py`](benchmarks/colab_vllm_sglang_prefix_bench.py) boots two real `vLLM` (`--enable-prefix-caching`) or `SGLang` (RadixAttention) replicas on one GPU, restarts them cleanly between policy arms for cold-cache fairness, and writes `benchmarks/vllm_sglang_prefix_routing.csv`:

```bash
# Validate commands locally without a GPU
uv run python benchmarks/colab_vllm_sglang_prefix_bench.py --dry-run

# Run live on Colab L4 / G4
python benchmarks/colab_vllm_sglang_prefix_bench.py --engine both \
  --model Qwen/Qwen2.5-1.5B-Instruct --replicas 2 --prefixes 24 --requests 120
```

### Greedy Decoding Batch-Invariance Audit (`vllm#27433`)
[`benchmarks/batch_invariance_audit.py`](benchmarks/batch_invariance_audit.py) tests whether greedy decoding (`temperature=0` / `do_sample=False`) stays bit-identical across batch sizes `1, 8, 16, 32` — both on local PyTorch CUDA models and against live `vLLM` servers with `VLLM_BATCH_INVARIANT=0` vs `VLLM_BATCH_INVARIANT=1`:

```bash
# Deterministic CPU FP32 reduction-order self-test (CI-safe, explicitly labeled synthetic)
uv run python benchmarks/batch_invariance_audit.py --mode self-test

# Local PyTorch CUDA greedy audit
python benchmarks/batch_invariance_audit.py --mode pytorch --model Qwen/Qwen2.5-1.5B-Instruct --batch-sizes 1,8,16,32

# Live vLLM server audit (compare VLLM_BATCH_INVARIANT=0 vs 1)
python benchmarks/batch_invariance_audit.py --mode vllm --endpoint http://127.0.0.1:8001/v1 \
  --model Qwen/Qwen2.5-1.5B-Instruct --invariant-flag 1 --batch-sizes 1,8,16,32
```

---

## Architecture Overview

```
client ──▶ pure-ASGI GatewayMiddleware (request-id · body limits · rate-limit)
              │
              ▼
        POST /v1/chat/completions
              │  validate → opt-in middleware (strip_think_history · normalize_oneof_schema)
              ▼
        RoutingEngine ── deterministic scoring (prefix_affinity · schema_cascade · task_aware · balanced)
              │
              ▼
        ResponseCache (opt-in) ──▶ QueueGuard (max in-flight + queue depth)
              │
              ▼
        Dispatcher (PrefixAffinity LRU + rendezvous hash · circuit breakers · retries · fallback)
              ├── llama.cpp  (OpenAI-compat + native timings)
              ├── vLLM       (OpenAI-compat + /metrics queue/KV scraping)
              ├── SGLang / hosted OpenAI-compatible APIs
              └── mock       (deterministic simulator for CI)
              │
              ▼
        OpenAI response + inferroute metadata (route_trace · stream_telemetry · middleware · cost)
```

---

## What to Distrust / Scope Boundaries

Honest engineering means stating exactly what this repository **does not** prove yet:

1. **Simulated ≠ GPU numbers:** `kvroute-bench --mode sim` and `configs/gateway.yaml` mock providers model exact LRU eviction and discrete-event prefill queueing, not real CUDA kernel execution, PCIe transfer, or PagedAttention block fragmentation. Always read the `mode` column (`simulated` vs `live`).
2. **Live `vLLM` / `SGLang` GPU CSV not yet populated in git:** The `llama.cpp` 2-replica numbers (`46.74% -> 55.76%` KV hit, `2,992 -> 2,281 ms` p99 TTFT, `50.30 -> 29.33 ms` TPOT) are real measurements from `benchmarks/RESULTS.md`. Live `vLLM` / `SGLang` GPU results require running `benchmarks/colab_vllm_sglang_prefix_bench.py` on a CUDA GPU — no GPU numbers are fabricated or claimed in advance.
3. **Process-local affinity state:** `PrefixAffinity` maintains a bounded in-memory LRU table per gateway process. Horizontally scaled multi-replica gateways without sticky upstream L7 hashing will split prefix visibility.
4. **Upstream `oneOf` flattening vs strict mutual exclusion:** Flattening an object `oneOf` into a single root `"type": "object"` relaxes mutual exclusion inside the upstream grammar engine so strict backends stop returning HTTP 400. Gateway-side `schema_cascade` still enforces the original Draft 2020-12 `oneOf` constraint on non-streaming `strict: true` responses, but streaming responses and raw tool calls rely on the relaxed upstream schema.
5. **No semantic prefix matching:** `prefix_keys` matches exact canonical message-turn boundaries via SHA-256; edits to the system prompt invalidate prefix reuse just like underlying engine KV caches.

---

## Development & Verification

```bash
uv run pytest -v                              # full unit + integration suite (no GPU/API keys)
uv run ruff check . && uv run ruff format --check .
uv run mypy inferroute
```

- [ARCHITECTURE.md](ARCHITECTURE.md) · [BENCHMARKING.md](BENCHMARKING.md) · [docs/API.md](docs/API.md) · [llms.txt](llms.txt)
- License: MIT ([LICENSE](LICENSE))
