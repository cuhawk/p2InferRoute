"""Batch-invariance audit for greedy LLM decoding (vllm#27433).

Measures whether greedy decoding (``temperature=0`` / ``do_sample=False``)
produces bit-identical token sequences and logits as active batch size varies
across ``1, 8, 16, 32`` — the exact nondeterminism bug tracked in
``vllm#27433`` (caused by batch-dependent GPU reduction order in GEMM/RMSNorm/
attention kernels) and addressed by ``VLLM_BATCH_INVARIANT=1``.

Modes
-----
* ``--mode pytorch``   — Runs a local HuggingFace CausalLM on CUDA (or CPU with
  explicit warning) at batch sizes ``1, 8, 16, 32``, recording exact token match
  rate, first diverging token index, and max absolute logit drift vs batch=1.
* ``--mode vllm``      — Sends identical greedy prompts (``temperature=0``,
  ``seed=42``, ``logprobs=True``) concurrently at batch levels ``1, 8, 16, 32``
  against a live vLLM OpenAI-compatible server (run once with
  ``VLLM_BATCH_INVARIANT=0`` and once with ``VLLM_BATCH_INVARIANT=1``).
* ``--mode self-test`` — Deterministic CPU floating-point reduction-order
  demonstration (explicitly labeled ``synthetic_fp32_demo`` — NOT live GPU LLM
  measurements) for CI verification of the audit schema and CSV/JSON writers.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx


@dataclass(slots=True)
class BatchAuditRow:
    mode: str  # "pytorch_cuda" | "pytorch_cpu" | "vllm_live" | "synthetic_fp32_demo"
    model: str
    batch_invariant_flag: str
    batch_size: int
    prompts_tested: int
    exact_match_rate: float
    diverged_count: int
    first_divergence_pos_min: int | None
    max_logit_or_logprob_delta: float
    mean_latency_ms: float
    note: str


DEFAULT_PROMPTS: list[str] = [
    "Explain why floating-point addition is not strictly associative in three concise sentences.",
    "Write a Python function merge_intervals(intervals) that merges overlapping integer intervals.",
    "Compute 17 * 23 + 41 and show each arithmetic step clearly.",
    "Summarize the difference between paged KV caching and radix prefix caching.",
]


def _parse_batch_sizes(spec: str) -> list[int]:
    sizes = [int(x.strip()) for x in spec.split(",") if x.strip()]
    if not sizes or any(s < 1 for s in sizes):
        raise ValueError("batch sizes must be positive integers")
    if 1 not in sizes:
        sizes = [1, *sizes]
    return sizes


# --------------------------------------------------------------------------- Mode 1: PyTorch


def run_pytorch_audit(
    model_name: str,
    batch_sizes: list[int],
    max_new_tokens: int,
    dtype_name: str,
) -> list[BatchAuditRow]:
    """Audit greedy decoding invariance across batch sizes on a local PyTorch model."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mode_label = "pytorch_cuda" if device == "cuda" else "pytorch_cpu"
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    dtype = dtype_map.get(dtype_name, torch.float16 if device == "cuda" else torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)
    model.eval()

    prompts = DEFAULT_PROMPTS
    baseline_tokens: dict[int, list[int]] = {}
    baseline_logits: dict[int, Any] = {}
    rows: list[BatchAuditRow] = []

    for bsz in batch_sizes:
        exact_matches = 0
        diverged = 0
        first_div_positions: list[int] = []
        max_logit_delta = 0.0
        latencies: list[float] = []

        for p_idx, prompt in enumerate(prompts):
            # Pad the batch with distinct neighbor prompts so batch kernels hit realistic shapes.
            batch_texts = [prompt] + [
                f"{DEFAULT_PROMPTS[(p_idx + j) % len(DEFAULT_PROMPTS)]} [ctx={j}]"
                for j in range(1, bsz)
            ]
            encoded = tokenizer(batch_texts, return_tensors="pt", padding=True).to(device)
            prompt_len = encoded["input_ids"].shape[1]

            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                out = model.generate(
                    **encoded,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
            if device == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)

            gen_ids = out.sequences[0, prompt_len:].tolist()
            step0_logits = out.scores[0][0].detach().float().cpu() if out.scores else None

            if bsz == 1:
                baseline_tokens[p_idx] = gen_ids
                baseline_logits[p_idx] = step0_logits
                exact_matches += 1
            else:
                ref_ids = baseline_tokens[p_idx]
                if gen_ids == ref_ids:
                    exact_matches += 1
                else:
                    diverged += 1
                    div_pos = next(
                        (
                            i
                            for i, (a, b) in enumerate(zip(ref_ids, gen_ids, strict=False))
                            if a != b
                        ),
                        min(len(ref_ids), len(gen_ids)),
                    )
                    first_div_positions.append(div_pos)
                if step0_logits is not None and baseline_logits[p_idx] is not None:
                    delta = float((step0_logits - baseline_logits[p_idx]).abs().max().item())
                    max_logit_delta = max(max_logit_delta, delta)

        rows.append(
            BatchAuditRow(
                mode=mode_label,
                model=model_name,
                batch_invariant_flag=os.environ.get("VLLM_BATCH_INVARIANT", "n/a"),
                batch_size=bsz,
                prompts_tested=len(prompts),
                exact_match_rate=round(exact_matches / len(prompts), 4),
                diverged_count=diverged,
                first_divergence_pos_min=min(first_div_positions) if first_div_positions else None,
                max_logit_or_logprob_delta=round(max_logit_delta, 6),
                mean_latency_ms=round(sum(latencies) / max(len(latencies), 1), 2),
                note=f"Live PyTorch greedy decode on {device} ({dtype_name})",
            )
        )
    return rows


# --------------------------------------------------------------------------- Mode 2: vLLM live


async def _vllm_greedy_call(
    client: httpx.AsyncClient,
    endpoint: str,
    model: str,
    prompt: str,
    max_tokens: int,
    seed: int,
) -> tuple[str, list[float], float]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": seed,
        "max_tokens": max_tokens,
        "logprobs": True,
        "top_logprobs": 1,
    }
    t0 = time.perf_counter()
    resp = await client.post(f"{endpoint.rstrip('/')}/chat/completions", json=body)
    resp.raise_for_status()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    payload = resp.json()
    choice = payload["choices"][0]
    text = str(choice["message"].get("content") or "")
    lp_content = (choice.get("logprobs") or {}).get("content") or []
    logprobs = [float(tok.get("logprob", 0.0)) for tok in lp_content if isinstance(tok, dict)]
    return text, logprobs, elapsed_ms


async def run_vllm_audit(
    endpoint: str,
    model: str,
    batch_sizes: list[int],
    max_tokens: int,
    seed: int,
    invariant_label: str,
    api_key: str | None = None,
) -> list[BatchAuditRow]:
    """Send concurrent greedy requests at batch sizes 1,8,16,32 against live vLLM."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    prompts = DEFAULT_PROMPTS
    baseline_text: dict[int, str] = {}
    baseline_lps: dict[int, list[float]] = {}
    rows: list[BatchAuditRow] = []

    async with httpx.AsyncClient(headers=headers, timeout=180.0, trust_env=False) as client:
        for bsz in batch_sizes:
            exact_matches = 0
            diverged = 0
            first_div: list[int] = []
            max_lp_delta = 0.0
            latencies: list[float] = []

            for p_idx, prompt in enumerate(prompts):
                # Dispatch target prompt concurrently alongside (bsz - 1) filler prompts
                # so vLLM's continuous batcher packs a batch of size `bsz`.
                coros = [_vllm_greedy_call(client, endpoint, model, prompt, max_tokens, seed)] + [
                    _vllm_greedy_call(
                        client,
                        endpoint,
                        model,
                        f"{DEFAULT_PROMPTS[(p_idx + j) % len(DEFAULT_PROMPTS)]} [slot={j}]",
                        max_tokens,
                        seed + j,
                    )
                    for j in range(1, bsz)
                ]
                results = await asyncio.gather(*coros)
                target_text, target_lps, elapsed_ms = results[0]
                latencies.append(elapsed_ms)

                if bsz == 1:
                    baseline_text[p_idx] = target_text
                    baseline_lps[p_idx] = target_lps
                    exact_matches += 1
                else:
                    ref = baseline_text[p_idx]
                    if target_text == ref:
                        exact_matches += 1
                    else:
                        diverged += 1
                        pos = next(
                            (
                                i
                                for i, (a, b) in enumerate(zip(ref, target_text, strict=False))
                                if a != b
                            ),
                            min(len(ref), len(target_text)),
                        )
                        first_div.append(pos)
                    for a, b in zip(baseline_lps[p_idx], target_lps, strict=False):
                        max_lp_delta = max(max_lp_delta, abs(a - b))

            rows.append(
                BatchAuditRow(
                    mode="vllm_live",
                    model=model,
                    batch_invariant_flag=invariant_label,
                    batch_size=bsz,
                    prompts_tested=len(prompts),
                    exact_match_rate=round(exact_matches / len(prompts), 4),
                    diverged_count=diverged,
                    first_divergence_pos_min=min(first_div) if first_div else None,
                    max_logit_or_logprob_delta=round(max_lp_delta, 6),
                    mean_latency_ms=round(sum(latencies) / max(len(latencies), 1), 2),
                    note=f"Live vLLM endpoint {endpoint} (VLLM_BATCH_INVARIANT={invariant_label})",
                )
            )
    return rows


# --------------------------------------------------------------------------- Mode 3: Self-test


def _fp32_round(x: float) -> float:
    """Round a Python float to IEEE-754 binary32 precision via struct pack/unpack."""
    import struct

    return float(struct.unpack("<f", struct.pack("<f", x))[0])


def _dot_with_tile(a: list[float], b: list[float], tile_size: int) -> float:
    """Simulate batch-dependent tiled GEMM reduction order in IEEE-754 float32."""
    partials: list[float] = []
    for start in range(0, len(a), tile_size):
        acc = 0.0
        for x, y in zip(a[start : start + tile_size], b[start : start + tile_size], strict=True):
            acc = _fp32_round(acc + _fp32_round(x * y))
        partials.append(acc)
    total = 0.0
    for p in partials:
        total = _fp32_round(total + p)
    return total


def run_selftest_audit(batch_sizes: list[int], seed: int = 42) -> list[BatchAuditRow]:
    """Deterministic CPU FP32 reduction-order audit for CI (NOT live GPU results)."""
    rng = random.Random(seed)
    dim = 128
    vocab = 16
    weights = [[_fp32_round(rng.uniform(-0.5, 0.5)) for _ in range(dim)] for _ in range(vocab)]
    hidden_vecs = [[_fp32_round(rng.uniform(-1.0, 1.0)) for _ in range(dim)] for _ in range(8)]
    # Tile size shifts with batch size to reproduce split-K / Warp-tile reduction drift.
    tile_by_bsz = {1: 128, 8: 32, 16: 16, 32: 8}

    base_logits = [[_dot_with_tile(h, w, tile_by_bsz[1]) for w in weights] for h in hidden_vecs]
    base_argmax = [max(range(vocab), key=lambda k: logits[k]) for logits in base_logits]

    rows: list[BatchAuditRow] = []
    for bsz in batch_sizes:
        tile = tile_by_bsz.get(bsz, max(4, 128 // max(bsz, 1)))
        t0 = time.perf_counter()
        exact = 0
        diverged = 0
        max_delta = 0.0
        for idx, h in enumerate(hidden_vecs):
            logits = [_dot_with_tile(h, w, tile) for w in weights]
            pred = max(range(vocab), key=lambda k: logits[k])
            if pred == base_argmax[idx]:
                exact += 1
            else:
                diverged += 1
            for a, b in zip(base_logits[idx], logits, strict=True):
                if math.isfinite(a) and math.isfinite(b):
                    max_delta = max(max_delta, abs(a - b))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rows.append(
            BatchAuditRow(
                mode="synthetic_fp32_demo",
                model="synthetic-fp32-linear",
                batch_invariant_flag="0 (split-K tile varies by batch size)",
                batch_size=bsz,
                prompts_tested=len(hidden_vecs),
                exact_match_rate=round(exact / len(hidden_vecs), 4),
                diverged_count=diverged,
                first_divergence_pos_min=0 if diverged else None,
                max_logit_or_logprob_delta=round(max_delta, 8),
                mean_latency_ms=round(elapsed_ms / len(hidden_vecs), 4),
                note="SYNTHETIC CPU FP32 reduction-order demo for CI; NOT live GPU LLM output",
            )
        )
    return rows


def write_audit(rows: list[BatchAuditRow], out_json: Path | None, out_csv: Path | None) -> None:
    dicts = [asdict(r) for r in rows]
    if out_csv is not None and dicts:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(dicts[0].keys()))
            writer.writeheader()
            writer.writerows(dicts)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps({"results": dicts}, indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["pytorch", "vllm", "self-test"], default="self-test")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--batch-sizes", default="1,8,16,32")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8001/v1")
    parser.add_argument(
        "--invariant-flag",
        default=os.environ.get("VLLM_BATCH_INVARIANT", "0"),
        help="label recording VLLM_BATCH_INVARIANT setting of the target vLLM server",
    )
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", default="", help="optional output JSON path")
    parser.add_argument("--csv", default="", help="optional output CSV path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    batch_sizes = _parse_batch_sizes(args.batch_sizes)

    if args.mode == "pytorch":
        rows = run_pytorch_audit(args.model, batch_sizes, args.max_new_tokens, args.dtype)
    elif args.mode == "vllm":
        rows = asyncio.run(
            run_vllm_audit(
                args.endpoint,
                args.model,
                batch_sizes,
                args.max_new_tokens,
                args.seed,
                args.invariant_flag,
                api_key=args.api_key,
            )
        )
    else:
        rows = run_selftest_audit(batch_sizes, seed=args.seed)

    write_audit(
        rows,
        Path(args.json) if args.json else None,
        Path(args.csv) if args.csv else None,
    )

    print(
        "| Mode | Batch | VLLM_BATCH_INVARIANT | Exact Match | Diverged | Max Delta | Mean Latency (ms) |"
    )
    print("| --- | ---: | --- | ---: | ---: | ---: | ---: |")
    for r in rows:
        print(
            f"| {r.mode} | {r.batch_size} | {r.batch_invariant_flag} | "
            f"{r.exact_match_rate:.2%} | {r.diverged_count} | "
            f"{r.max_logit_or_logprob_delta:.6g} | {r.mean_latency_ms:.2f} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
