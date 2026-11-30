"""Colab L4/G4 live 2-replica vLLM & SGLang KV prefix-routing benchmark.

Designed for headless Colab CLI / ``gpuq`` execution on a single NVIDIA L4 (24 GB)
or G4 (96 GB) GPU. Launches two real OpenAI-compatible replicas side-by-side
(splitting GPU memory via ``--gpu-memory-utilization`` / ``--mem-fraction-static``),
routes multi-turn shared-prefix SSE workloads through ``p2InferRoute`` under
``round_robin``, ``least_loaded``, and ``prefix_affinity``, restarts replicas
between arms for cold-cache fairness, and writes
``benchmarks/vllm_sglang_prefix_routing.csv`` + ``.json``.

Usage (on Colab L4/G4):
    python benchmarks/colab_vllm_sglang_prefix_bench.py --engine vllm \\
        --model Qwen/Qwen2.5-1.5B-Instruct --replicas 2 --prefixes 24 --requests 120

Dry-run validation (CPU / CI — no GPU required):
    python benchmarks/colab_vllm_sglang_prefix_bench.py --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from inferroute.kvroute_bench import POLICIES, PolicyBenchmarkResult, run_live_policy


@dataclass(slots=True)
class EngineSpec:
    engine: str  # "vllm" | "sglang"
    model: str
    replicas: int
    base_port: int
    mem_fraction: float
    max_model_len: int
    dtype: str


def detect_gpu_info() -> dict[str, Any]:
    """Query local NVIDIA GPU name and total VRAM via nvidia-smi if present."""
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return {"available": False, "gpu_name": "none", "vram_mb": 0}
    try:
        out = subprocess.check_output(
            [nvsmi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip()
        first = out.splitlines()[0]
        name, mem = [x.strip() for x in first.split(",", 1)]
        return {"available": True, "gpu_name": name, "vram_mb": int(float(mem))}
    except Exception as exc:
        return {"available": False, "gpu_name": f"error: {exc}", "vram_mb": 0}


def build_replica_command(spec: EngineSpec, replica_idx: int) -> list[str]:
    """Construct the launch command for replica ``replica_idx`` of vLLM or SGLang."""
    port = spec.base_port + replica_idx
    if spec.engine == "vllm":
        return [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            spec.model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--dtype",
            spec.dtype,
            "--max-model-len",
            str(spec.max_model_len),
            "--gpu-memory-utilization",
            f"{spec.mem_fraction:.2f}",
            "--enable-prefix-caching",
            "--served-model-name",
            spec.model,
        ]
    if spec.engine == "sglang":
        return [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            spec.model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--dtype",
            spec.dtype,
            "--context-length",
            str(spec.max_model_len),
            "--mem-fraction-static",
            f"{spec.mem_fraction:.2f}",
            "--served-model-name",
            spec.model,
        ]
    raise ValueError(f"unsupported engine: {spec.engine!r}")


async def wait_for_replicas(endpoints: list[str], timeout_s: float = 300.0) -> None:
    """Poll each replica's ``/health`` (fallback ``/v1/models``) until ready."""
    deadline = time.perf_counter() + timeout_s
    async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
        for ep in endpoints:
            root = ep.rstrip("/")
            if root.endswith("/v1"):
                root = root[:-3]
            ready = False
            while time.perf_counter() < deadline:
                for path in ("/health", "/v1/models"):
                    try:
                        resp = await client.get(f"{root}{path}")
                        if resp.status_code == 200:
                            ready = True
                            break
                    except httpx.HTTPError:
                        pass
                if ready:
                    break
                await asyncio.sleep(2.0)
            if not ready:
                raise TimeoutError(
                    f"replica at {ep} did not become healthy within {timeout_s:.0f}s"
                )


def _spawn_replica(cmd: list[str], env: dict[str, str]) -> subprocess.Popen[bytes]:
    return subprocess.Popen(cmd, env=env)


def terminate_processes(procs: list[subprocess.Popen[bytes]]) -> None:
    """Gracefully terminate spawned inference replica processes."""
    for p in procs:
        if p.poll() is None:
            p.terminate()
    deadline = time.perf_counter() + 15.0
    for p in procs:
        remaining = max(0.1, deadline - time.perf_counter())
        try:
            p.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=5.0)


async def benchmark_engine(
    spec: EngineSpec,
    *,
    policies: tuple[str, ...],
    prefixes: int,
    requests: int,
    concurrency: int,
    output_tokens: int,
    slo_ttft_ms: float,
    slo_tpot_ms: float,
    seed: int,
    startup_timeout_s: float,
    gpu_info: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run cold-cache isolated policy arms against freshly booted GPU replicas."""
    rows: list[dict[str, Any]] = []
    endpoints = [f"http://127.0.0.1:{spec.base_port + i}/v1" for i in range(spec.replicas)]

    for policy in policies:
        print(
            f"[colab-bench] engine={spec.engine} policy={policy} "
            f"booting {spec.replicas} replica(s) for {spec.model} ...",
            flush=True,
        )
        procs: list[subprocess.Popen[bytes]] = []
        env = dict(os.environ)
        env.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
        try:
            for idx in range(spec.replicas):
                cmd = build_replica_command(spec, idx)
                procs.append(await asyncio.to_thread(_spawn_replica, cmd, env))
            await wait_for_replicas(endpoints, timeout_s=startup_timeout_s)
            res: PolicyBenchmarkResult = await run_live_policy(
                policy,
                endpoints,
                spec.model,
                prefixes=prefixes,
                requests=requests,
                concurrency=concurrency,
                output_tokens=output_tokens,
                slo_ttft_ms=slo_ttft_ms,
                slo_tpot_ms=slo_tpot_ms,
                seed=seed,
            )
            row = asdict(res)
            row["engine"] = spec.engine
            row["model"] = spec.model
            row["gpu_name"] = gpu_info.get("gpu_name", "unknown")
            row["gpu_vram_mb"] = gpu_info.get("vram_mb", 0)
            rows.append(row)
            print(
                f"[colab-bench] done engine={spec.engine} policy={policy} "
                f"kv_hit={res.kv_cache_hit_rate:.2%} cached_tok={res.cached_token_ratio:.2%} "
                f"ttft_p50={res.ttft_p50_ms:.1f}ms ttft_p99={res.ttft_p99_ms:.1f}ms "
                f"tpot={res.mean_tpot_ms:.2f}ms",
                flush=True,
            )
        finally:
            terminate_processes(procs)
            await asyncio.sleep(3.0)
    return rows


def write_outputs(rows: list[dict[str, Any]], csv_path: Path, json_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps({"mode": "live", "results": rows}, indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["vllm", "sglang", "both"], default="vllm")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--replicas", type=int, default=2)
    parser.add_argument("--base-port", type=int, default=18001)
    parser.add_argument("--mem-fraction", type=float, default=0.40)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--policies", default="round_robin,least_loaded,prefix_affinity")
    parser.add_argument("--prefixes", type=int, default=24)
    parser.add_argument("--requests", type=int, default=120)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--slo-ttft-ms", type=float, default=250.0)
    parser.add_argument("--slo-tpot-ms", type=float, default=40.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--startup-timeout-s", type=float, default=300.0)
    parser.add_argument("--output", default="benchmarks/vllm_sglang_prefix_routing.csv")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print generated replica launch commands and GPU status without booting servers",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    policies = tuple(p.strip() for p in args.policies.split(",") if p.strip())
    for p in policies:
        if p not in POLICIES:
            raise SystemExit(f"unknown policy {p!r}; valid: {POLICIES}")

    engines = ["vllm", "sglang"] if args.engine == "both" else [args.engine]
    gpu_info = detect_gpu_info()
    specs = [
        EngineSpec(
            engine=eng,
            model=args.model,
            replicas=args.replicas,
            base_port=args.base_port + idx * 10,
            mem_fraction=args.mem_fraction,
            max_model_len=args.max_model_len,
            dtype=args.dtype,
        )
        for idx, eng in enumerate(engines)
    ]

    if args.dry_run:
        plan = {
            "dry_run": True,
            "gpu": gpu_info,
            "policies": list(policies),
            "commands": {
                spec.engine: [build_replica_command(spec, i) for i in range(spec.replicas)]
                for spec in specs
            },
            "output_csv": args.output,
        }
        print(json.dumps(plan, indent=2))
        return 0

    if not gpu_info["available"]:
        print(
            "ERROR: No CUDA GPU detected via nvidia-smi. Run this script on Colab L4/G4 "
            "or pass --dry-run to inspect the launch plan.",
            file=sys.stderr,
        )
        return 1

    all_rows: list[dict[str, Any]] = []
    for spec in specs:
        all_rows.extend(
            asyncio.run(
                benchmark_engine(
                    spec,
                    policies=policies,
                    prefixes=args.prefixes,
                    requests=args.requests,
                    concurrency=args.concurrency,
                    output_tokens=args.output_tokens,
                    slo_ttft_ms=args.slo_ttft_ms,
                    slo_tpot_ms=args.slo_tpot_ms,
                    seed=args.seed,
                    startup_timeout_s=args.startup_timeout_s,
                    gpu_info=gpu_info,
                )
            )
        )

    csv_path = Path(args.output)
    json_path = csv_path.with_suffix(".json")
    write_outputs(all_rows, csv_path, json_path)
    print(f"Wrote live GPU results to {csv_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
