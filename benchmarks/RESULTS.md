# Wave 5 SSE benchmark

Measured over loopback HTTP in Codexenv on an AMD EPYC 9V74 with a two-CPU quota. Two independent llama.cpp workers served SmolLM2-135M Q4_K_M from cold caches for each policy. Each arm sent 64 requests at concurrency 4 across 16 conversations with four turns. Round-robin used a random starting replica. Both arms used the same shuffled workload and generated up to eight tokens per request.

KV cache hit rate is backend-reported cached prompt tokens divided by total prompt tokens. TTFT is measured from client request start to the first content delta. TPOT is the time from first to last content delta divided by reported output tokens minus one. A one-token response has zero TPOT. Goodput counts completed requests with measurable TTFT and TPOT that both meet the configured limits of 400 ms and 150 ms, divided by the measured run duration.

| Policy | KV cache hit rate | TTFT p50 (ms) | TTFT p95 (ms) | TTFT p99 (ms) | Mean TPOT (ms) | SLO goodput (req/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| round_robin | 46.74% | 1262.55 | 2330.90 | 2992.43 | 50.30 | 0.42 |
| prefix_affinity | 55.76% | 1170.71 | 2272.40 | 2281.05 | 29.33 | 0.41 |

## Reproduce

Start two llama.cpp servers on host ports 18081 and 18082 with the same GGUF weights and the model alias `smollm2`. This run used llama.cpp revision `d3c3e242c16b8cbf51400fad410cd69b22d64f35` with `--threads 1 --threads-batch 1 --parallel 2 --ctx-size 4096 --cache-ram 256`. Restart both workers between policy runs.

```sh
uv run python benchmarks/sse_affinity.py --config benchmarks/scenarios/sse_llamacpp.yaml \
  --policy round_robin --concurrency 4 --rounds 4 --conversations 16
uv run python benchmarks/sse_affinity.py --config benchmarks/scenarios/sse_llamacpp.yaml \
  --policy prefix_affinity --concurrency 4 --rounds 4 --conversations 16
```

---

# Live 2-Replica `vLLM 0.34.0` GPU Prefix-Routing Benchmark (NVIDIA Tesla T4)

Measured over loopback HTTP/SSE on a single **NVIDIA Tesla T4 (`15,360 MiB` VRAM, driver `580.82.07`)** running **two live `vLLM 0.34.0` OpenAI-compatible replicas** serving `Qwen/Qwen2.5-0.5B-Instruct` (`float16`, `--enable-prefix-caching --enforce-eager --max-model-len 2048 --gpu-memory-utilization 0.42 --max-num-seqs 16 --max-num-batched-tokens 2048`). Replicas were restarted cleanly between policy arms for cold-cache fairness (`24` shared prefixes, `120` streaming requests, concurrency `4`, `32` output tokens, seed `42`).

Raw machine-generated artifacts: [`benchmarks/vllm_prefix_routing_t4.csv`](vllm_prefix_routing_t4.csv) · [`benchmarks/vllm_prefix_routing_t4.json`](vllm_prefix_routing_t4.json)

| Policy | Mode | TTFT p50 (ms) | TTFT p95 (ms) | TTFT p99 (ms) | Mean TPOT (ms) | SLO Goodput (req/s) | Wall Time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `round_robin` | live (`vLLM 0.34.0`, `T4`) | 146.55 | 255.52 | 1,625.20 | 49.73 | 0.00 | 47.51 |
| `least_loaded` | live (`vLLM 0.34.0`, `T4`) | 146.20 | 261.94 | 276.83 | 49.12 | 0.00 | 46.03 |
| `prefix_affinity` | live (`vLLM 0.34.0`, `T4`) | **134.50** (-8.2%) | **237.36** (-7.1%) | **306.53** (-81.1% vs RR) | **46.51** (-6.5%) | **0.56** | **43.19** (-9.1%) |

*(Note: `vLLM 0.34.0` OpenAI SSE usage frames in this configuration did not emit `prompt_tokens_details.cached_tokens`, so prefix reuse is measured end-to-end via TTFT/TPOT/SLO goodput/wall-time deltas. Paired 2-replica `SGLang 1.0` requires >=24 GB VRAM such as `L4`/`A100` because a single `SGLang 1.0` replica's static minimum on `T4` is ~35.3% VRAM before KV cache allocation.)*

## Reproduce (Single NVIDIA T4 / L4 GPU)

```sh
python benchmarks/colab_vllm_sglang_prefix_bench.py --engine vllm \
  --model Qwen/Qwen2.5-0.5B-Instruct --replicas 2 --mem-fraction 0.42 \
  --max-model-len 2048 --dtype float16 --prefixes 24 --requests 120 \
  --concurrency 4 --output-tokens 32 --output benchmarks/vllm_prefix_routing_t4.csv
```
