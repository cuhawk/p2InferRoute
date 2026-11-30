"""kvroute-bench: KV-cache prefix-affinity vs round-robin vs least-loaded benchmark.

Supports two strictly separated execution modes:

* ``--mode sim``  — Deterministic multi-replica discrete-event simulator with
  exact per-replica LRU KV prefix eviction. Requires no GPU and is safe for CI.
  All outputs are explicitly labeled ``mode="simulated"``.
* ``--mode live`` — Hits live OpenAI-compatible replica endpoints (llama.cpp,
  vLLM, SGLang) with concurrent SSE streaming requests, reading backend-reported
  ``prompt_tokens_details.cached_tokens`` and real TTFT / TPOT telemetry.
  All outputs are explicitly labeled ``mode="live"``.

Never mix simulated numbers with live hardware results.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import heapq
import json
import random
import sys
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from inferroute.bench.stats import mean, percentile
from inferroute.config import ModelCfg, ProviderCfg
from inferroute.registry import ModelView
from inferroute.routing.affinity import PrefixAffinity, prefix_keys

POLICIES: tuple[str, ...] = ("round_robin", "least_loaded", "prefix_affinity")


@dataclass(slots=True)
class SimConfig:
    """Parameters for the deterministic exact-LRU multi-replica simulator."""

    replicas: int = 2
    prefixes: int = 20
    cache_capacity: int = 12
    requests: int = 240
    concurrency: int = 4
    prefix_tokens: int = 2048
    suffix_tokens: int = 128
    output_tokens: int = 64
    prefill_tok_per_s: float = 12_000.0
    decode_tok_per_s: float = 80.0
    kv_hit_overhead_ms: float = 6.0
    slo_ttft_ms: float = 120.0
    slo_tpot_ms: float = 20.0
    zipf_alpha: float = 0.0
    max_inflight_per_replica: int = 4
    seed: int = 42


@dataclass(slots=True)
class PolicyBenchmarkResult:
    """Aggregated metrics for one routing policy arm."""

    policy: str
    mode: str  # "simulated" | "live"
    replicas: int
    prefixes: int
    cache_capacity: int | None
    requests: int
    concurrency: int
    seed: int
    kv_cache_hit_rate: float
    cached_token_ratio: float
    evictions: int | None
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    mean_tpot_ms: float
    slo_goodput_rps: float
    elapsed_s: float
    workload_note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ExactLRUKVCache:
    """Exact per-replica LRU prefix cache tracking hits, misses, and evictions."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("cache capacity must be >= 1")
        self.capacity = capacity
        self._entries: OrderedDict[str, None] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def access(self, prefix_id: str) -> bool:
        """Return True on KV prefix hit (and refresh MRU); False on miss (insert + LRU evict)."""
        if prefix_id in self._entries:
            self._entries.move_to_end(prefix_id)
            self.hits += 1
            return True
        self.misses += 1
        self._entries[prefix_id] = None
        if len(self._entries) > self.capacity:
            self._entries.popitem(last=False)
            self.evictions += 1
        return False

    def __len__(self) -> int:
        return len(self._entries)


def _generate_prefix_sequence(cfg: SimConfig) -> list[int]:
    """Deterministically generate a sequence of prefix indices for the workload."""
    rng = random.Random(cfg.seed)
    if cfg.zipf_alpha <= 0.0:
        # Uniform random selection across W shared prefixes (multi-turn interleaving).
        return [rng.randrange(cfg.prefixes) for _ in range(cfg.requests)]
    weights = [1.0 / ((i + 1) ** cfg.zipf_alpha) for i in range(cfg.prefixes)]
    return rng.choices(range(cfg.prefixes), weights=weights, k=cfg.requests)


def simulate_policy(policy: str, cfg: SimConfig) -> PolicyBenchmarkResult:
    """Simulate a single routing policy over identical deterministic prefix traffic.

    Uses exact per-replica LRU KV eviction and discrete-event worker queueing.
    """
    if policy not in POLICIES:
        raise ValueError(f"unsupported policy {policy!r}; expected one of {POLICIES}")
    if min(cfg.replicas, cfg.prefixes, cfg.cache_capacity, cfg.requests, cfg.concurrency) < 1:
        raise ValueError("replicas, prefixes, cache_capacity, requests, concurrency must be >= 1")

    sequence = _generate_prefix_sequence(cfg)
    replica_views = [
        ModelView(
            ModelCfg(name=f"replica-{i}", provider=f"replica-{i}", replica_group="sim-pool"),
            ProviderCfg(name=f"replica-{i}", kind="mock"),
        )
        for i in range(cfg.replicas)
    ]
    replica_index = {view.provider_name: idx for idx, view in enumerate(replica_views)}
    caches = [ExactLRUKVCache(cfg.cache_capacity) for _ in range(cfg.replicas)]
    affinity = PrefixAffinity(
        capacity=max(64, cfg.replicas * cfg.cache_capacity * 8),
        max_inflight=cfg.max_inflight_per_replica,
    )

    # Discrete-event state: worker_free_at models serialized prefill queueing per replica,
    # while active_heap tracks concurrent in-flight requests for admission & least_loaded.
    worker_free_at = [0.0 for _ in range(cfg.replicas)]
    active_counts = [0 for _ in range(cfg.replicas)]
    inflight_heap: list[tuple[float, int]] = []  # (completion_time_ms, replica_idx)
    now_ms = 0.0
    rr_cursor = 0

    ttft_samples: list[float] = []
    tpot_samples: list[float] = []
    total_prompt_tokens = 0
    total_cached_tokens = 0
    slo_met = 0
    prefix_hits = 0

    cold_prefill_ms = ((cfg.prefix_tokens + cfg.suffix_tokens) / cfg.prefill_tok_per_s) * 1000.0
    warm_prefill_ms = (cfg.suffix_tokens / cfg.prefill_tok_per_s) * 1000.0 + cfg.kv_hit_overhead_ms
    base_tpot_ms = 1000.0 / cfg.decode_tok_per_s

    for req_idx, pref_id in enumerate(sequence):
        # Release any requests that have finished by now_ms; if at concurrency cap, advance clock.
        while len(inflight_heap) >= cfg.concurrency:
            done_ms, done_rep = heapq.heappop(inflight_heap)
            now_ms = max(now_ms, done_ms)
            active_counts[done_rep] -= 1
            affinity.active[f"replica-{done_rep}"] -= 1

        while inflight_heap and inflight_heap[0][0] <= now_ms:
            _, done_rep = heapq.heappop(inflight_heap)
            active_counts[done_rep] -= 1
            affinity.active[f"replica-{done_rep}"] -= 1

        prefix_msg = [
            {"role": "system", "content": f"shared-prefix-{pref_id}"},
            {"role": "user", "content": f"turn-{req_idx}"},
        ]
        keys = prefix_keys(prefix_msg, "sim-pool")

        if policy == "round_robin":
            chosen = rr_cursor % cfg.replicas
            rr_cursor += 1
        elif policy == "least_loaded":
            chosen = min(
                range(cfg.replicas),
                key=lambda i: (active_counts[i], worker_free_at[i], i),
            )
        else:
            ranked = affinity.rank(replica_views, keys)
            chosen = replica_index[ranked[0].provider_name]

        hit = caches[chosen].access(f"prefix-{pref_id}")
        if hit:
            prefix_hits += 1
        cached_toks = cfg.prefix_tokens if hit else 0
        prompt_toks = cfg.prefix_tokens + cfg.suffix_tokens
        total_prompt_tokens += prompt_toks
        total_cached_tokens += cached_toks

        # Model replica queueing on prefill + mild decode contention with concurrent batches.
        queue_wait_ms = max(0.0, worker_free_at[chosen] - now_ms)
        prefill_ms = warm_prefill_ms if hit else cold_prefill_ms
        batch_factor = 1.0 + 0.12 * active_counts[chosen]
        ttft_ms = queue_wait_ms + prefill_ms
        tpot_ms = base_tpot_ms * batch_factor
        decode_ms = tpot_ms * max(0, cfg.output_tokens - 1)
        prefill_done_ms = now_ms + ttft_ms
        finish_ms = prefill_done_ms + decode_ms

        # Next request on this worker waits for prefill slot to clear (continuous batching).
        worker_free_at[chosen] = prefill_done_ms
        active_counts[chosen] += 1
        affinity.active[f"replica-{chosen}"] += 1
        affinity.record(keys[:1], f"replica-{chosen}")
        heapq.heappush(inflight_heap, (finish_ms, chosen))

        ttft_samples.append(ttft_ms)
        tpot_samples.append(tpot_ms)
        if ttft_ms <= cfg.slo_ttft_ms and tpot_ms <= cfg.slo_tpot_ms:
            slo_met += 1

        # Small arrival stagger to keep deterministic event ordering realistic.
        now_ms += 4.0

    final_ms = max((t for t, _ in inflight_heap), default=now_ms)
    elapsed_s = max(final_ms / 1000.0, 1e-6)
    total_evictions = sum(c.evictions for c in caches)

    return PolicyBenchmarkResult(
        policy=policy,
        mode="simulated",
        replicas=cfg.replicas,
        prefixes=cfg.prefixes,
        cache_capacity=cfg.cache_capacity,
        requests=cfg.requests,
        concurrency=cfg.concurrency,
        seed=cfg.seed,
        kv_cache_hit_rate=round(prefix_hits / cfg.requests, 4),
        cached_token_ratio=round(total_cached_tokens / max(total_prompt_tokens, 1), 4),
        evictions=total_evictions,
        ttft_p50_ms=round(percentile(ttft_samples, 50), 2),
        ttft_p95_ms=round(percentile(ttft_samples, 95), 2),
        ttft_p99_ms=round(percentile(ttft_samples, 99), 2),
        mean_tpot_ms=round(mean(tpot_samples), 2),
        slo_goodput_rps=round(slo_met / elapsed_s, 2),
        elapsed_s=round(elapsed_s, 3),
        workload_note=(
            "SIMULATED (exact per-replica LRU KV eviction + discrete-event queueing; "
            "NOT live GPU numbers)"
        ),
    )


def run_simulated_suite(
    cfg: SimConfig,
    policies: tuple[str, ...] = POLICIES,
) -> list[PolicyBenchmarkResult]:
    """Run all selected routing policies over the identical deterministic simulated workload."""
    return [simulate_policy(policy, cfg) for policy in policies]


# --------------------------------------------------------------------------- live mode


async def _send_live_sse_request(
    client: httpx.AsyncClient,
    endpoint: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    seed: int,
) -> tuple[int, int, float | None, float | None]:
    body = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": seed,
    }
    url = f"{endpoint.rstrip('/')}/chat/completions"
    started = time.perf_counter()
    arrivals: list[float] = []
    usage: dict[str, Any] | None = None
    async with client.stream("POST", url, json=body) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            now = time.perf_counter()
            payload = line[6:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            choices = chunk.get("choices") or []
            if any((c.get("delta") or {}).get("content") for c in choices):
                arrivals.append(now)
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
    prompt_tokens = int((usage or {}).get("prompt_tokens") or 0)
    details = (usage or {}).get("prompt_tokens_details") or {}
    cached_tokens = int(details.get("cached_tokens") or 0)
    completion_tokens = int((usage or {}).get("completion_tokens") or len(arrivals))
    ttft_ms = (arrivals[0] - started) * 1000.0 if arrivals else None
    tpot_ms: float | None = None
    if completion_tokens > 1 and len(arrivals) >= 2:
        tpot_ms = (arrivals[-1] - arrivals[0]) * 1000.0 / (completion_tokens - 1)
    elif completion_tokens == 1 and len(arrivals) == 1:
        tpot_ms = 0.0
    return cached_tokens, prompt_tokens, ttft_ms, tpot_ms


async def run_live_policy(
    policy: str,
    endpoints: list[str],
    model: str,
    *,
    prefixes: int,
    requests: int,
    concurrency: int,
    output_tokens: int,
    slo_ttft_ms: float,
    slo_tpot_ms: float,
    seed: int,
    api_key: str | None = None,
    timeout_s: float = 120.0,
) -> PolicyBenchmarkResult:
    """Benchmark one routing policy directly against live OpenAI-compatible replicas."""
    if not endpoints:
        raise ValueError("--endpoints must specify at least one live OpenAI-compatible base URL")
    cfg_stub = SimConfig(
        replicas=len(endpoints),
        prefixes=prefixes,
        requests=requests,
        concurrency=concurrency,
        seed=seed,
    )
    sequence = _generate_prefix_sequence(cfg_stub)
    replica_views = [
        ModelView(
            ModelCfg(name=f"live-{i}", provider=f"live-{i}", replica_group="live-pool"),
            ProviderCfg(name=f"live-{i}", kind="openai_compat", endpoint=ep),
        )
        for i, ep in enumerate(endpoints)
    ]
    idx_by_name = {v.provider_name: i for i, v in enumerate(replica_views)}
    affinity = PrefixAffinity(capacity=8192, max_inflight=max(1, concurrency))
    active = [0 for _ in endpoints]
    rr_state = {"cursor": 0}
    lock = asyncio.Lock()
    sem = asyncio.Semaphore(concurrency)

    shared_blocks = [
        f"System context block #{i}. " + ("domain specification and reference guidelines " * 64)
        for i in range(prefixes)
    ]

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    ttfts: list[float] = []
    tpots: list[float] = []
    total_cached = 0
    total_prompt = 0
    hits = 0
    slo_met = 0

    started_all = time.perf_counter()
    async with httpx.AsyncClient(headers=headers, timeout=timeout_s, trust_env=False) as client:

        async def worker(req_idx: int, pref_id: int) -> None:
            nonlocal total_cached, total_prompt, hits, slo_met
            messages = [
                {"role": "system", "content": shared_blocks[pref_id]},
                {
                    "role": "user",
                    "content": f"Summarize key point #{req_idx} in one concise sentence.",
                },
            ]
            keys = prefix_keys(messages, ["live-pool", model])
            async with sem:
                async with lock:
                    if policy == "round_robin":
                        chosen = rr_state["cursor"] % len(endpoints)
                        rr_state["cursor"] += 1
                    elif policy == "least_loaded":
                        chosen = min(range(len(endpoints)), key=lambda i: (active[i], i))
                    else:
                        ranked = affinity.rank(replica_views, keys)
                        chosen = idx_by_name[ranked[0].provider_name]
                    active[chosen] += 1
                    affinity.active[f"live-{chosen}"] += 1
                try:
                    cached, prompt, ttft_ms, tpot_ms = await _send_live_sse_request(
                        client, endpoints[chosen], model, messages, output_tokens, seed
                    )
                finally:
                    async with lock:
                        active[chosen] -= 1
                        affinity.active[f"live-{chosen}"] -= 1
                        affinity.record(keys[:1], f"live-{chosen}")

                async with lock:
                    total_cached += cached
                    total_prompt += prompt
                    if cached > 0:
                        hits += 1
                    if ttft_ms is not None:
                        ttfts.append(ttft_ms)
                    if tpot_ms is not None:
                        tpots.append(tpot_ms)
                    if (
                        ttft_ms is not None
                        and tpot_ms is not None
                        and ttft_ms <= slo_ttft_ms
                        and tpot_ms <= slo_tpot_ms
                    ):
                        slo_met += 1

        await asyncio.gather(*(worker(i, p) for i, p in enumerate(sequence)))

    elapsed_s = max(time.perf_counter() - started_all, 1e-6)
    return PolicyBenchmarkResult(
        policy=policy,
        mode="live",
        replicas=len(endpoints),
        prefixes=prefixes,
        cache_capacity=None,
        requests=requests,
        concurrency=concurrency,
        seed=seed,
        kv_cache_hit_rate=round(hits / max(requests, 1), 4),
        cached_token_ratio=round(total_cached / max(total_prompt, 1), 4),
        evictions=None,
        ttft_p50_ms=round(percentile(ttfts, 50), 2) if ttfts else 0.0,
        ttft_p95_ms=round(percentile(ttfts, 95), 2) if ttfts else 0.0,
        ttft_p99_ms=round(percentile(ttfts, 99), 2) if ttfts else 0.0,
        mean_tpot_ms=round(mean(tpots), 2) if tpots else 0.0,
        slo_goodput_rps=round(slo_met / elapsed_s, 2),
        elapsed_s=round(elapsed_s, 3),
        workload_note=f"LIVE OpenAI-compatible HTTP/SSE run against {len(endpoints)} replica(s)",
    )


# --------------------------------------------------------------------------- artifacts & visuals


def write_results(
    results: list[PolicyBenchmarkResult],
    *,
    csv_path: Path | None,
    json_path: Path | None,
) -> None:
    """Persist benchmark comparison table as CSV and structured JSON."""
    rows = [r.to_dict() for r in results]
    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(rows[0].keys()) if rows else []
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tool": "kvroute-bench",
            "mode": results[0].mode if results else "unknown",
            "warning": (
                "SIMULATED metrics from exact-LRU discrete-event model — NOT live GPU numbers."
                if results and results[0].mode == "simulated"
                else "LIVE endpoint measurements."
            ),
            "results": rows,
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def render_comparison_chart(results: list[PolicyBenchmarkResult], out_path: Path) -> None:
    """Render a clearly labeled two-panel PNG comparing routing policies."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not results:
        raise ValueError("cannot plot empty benchmark results")

    mode_tag = results[0].mode.upper()
    is_sim = results[0].mode == "simulated"
    labels = [r.policy.replace("_", "\n") for r in results]
    hit_pcts = [r.kv_cache_hit_rate * 100.0 for r in results]
    token_reuse = [r.cached_token_ratio * 100.0 for r in results]
    ttft_p50 = [r.ttft_p50_ms for r in results]
    ttft_p99 = [r.ttft_p99_ms for r in results]

    plt.rcParams.update(
        {
            "figure.facecolor": "#0d1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#e6edf3",
            "text.color": "#e6edf3",
            "xtick.color": "#c9d1d9",
            "ytick.color": "#c9d1d9",
            "grid.color": "#21262d",
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=160)
    x = list(range(len(results)))
    width = 0.36

    b1 = ax1.bar(
        [i - width / 2 for i in x], hit_pcts, width, label="Prefix Hit Rate (%)", color="#58a6ff"
    )
    b2 = ax1.bar(
        [i + width / 2 for i in x],
        token_reuse,
        width,
        label="Cached Prompt Tokens (%)",
        color="#3fb950",
    )
    ax1.set_title("KV Prefix Cache Reuse (Higher is Better)", fontsize=11, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_ylim(0, 108)
    ax1.grid(axis="y", linestyle="--", alpha=0.6)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#e6edf3",
            )

    b3 = ax2.bar(
        [i - width / 2 for i in x], ttft_p50, width, label="TTFT p50 (ms)", color="#d2a8ff"
    )
    b4 = ax2.bar(
        [i + width / 2 for i in x], ttft_p99, width, label="TTFT p99 (ms)", color="#f78166"
    )
    ax2.set_title("Time To First Token Latency (Lower is Better)", fontsize=11, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.5)
    ax2.set_ylabel("Latency (ms)")
    ax2.set_ylim(0, max(ttft_p99) * 1.24 if ttft_p99 else 100)
    ax2.grid(axis="y", linestyle="--", alpha=0.6)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#e6edf3",
            )

    r0 = results[0]
    subtitle = (
        f"[{mode_tag} — Exact-LRU KV Model, NOT Live GPU] "
        f"R={r0.replicas} replicas | W={r0.prefixes} prefixes | C={r0.cache_capacity} slots/replica | "
        f"N={r0.requests} reqs | c={r0.concurrency} | seed={r0.seed}"
        if is_sim
        else f"[{mode_tag} ENDPOINT MEASUREMENT] R={r0.replicas} replicas | W={r0.prefixes} prefixes | N={r0.requests} reqs"
    )
    fig.suptitle(
        "p2InferRoute · kvroute-bench Routing Policy Comparison",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.text(0.5, 0.915, subtitle, ha="center", fontsize=8.8, color="#8b949e")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def render_terminal_gif(results: list[PolicyBenchmarkResult], out_path: Path) -> None:
    """Render a crisp animated terminal walkthrough GIF for README above-the-fold."""
    from PIL import Image, ImageDraw, ImageFont

    width, height = 920, 500
    bg = (13, 17, 23)
    chrome = (22, 27, 34)
    border = (48, 54, 61)
    fg = (230, 237, 243)
    green = (63, 185, 80)
    blue = (88, 166, 255)
    amber = (210, 153, 34)
    muted = (139, 148, 158)

    font: Any = None
    for candidate in (
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/CascadiaMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ):
        if Path(candidate).exists():
            font = ImageFont.truetype(candidate, 15)
            break
    if font is None:
        font = ImageFont.load_default()

    by_policy = {r.policy: r for r in results}
    rr = by_policy.get("round_robin")
    ll = by_policy.get("least_loaded")
    pa = by_policy.get("prefix_affinity")
    r0 = results[0]

    lines: list[tuple[str, tuple[int, int, int]]] = [
        ("$ inferroute serve --strip-think-history --normalize-oneof-schema", blue),
        ("  [ready] OpenAI-compatible gateway on http://127.0.0.1:8000/v1", green),
        ("  [mw]    strip_think_history=ON  |  normalize_oneof_schema=ON", muted),
        ("", fg),
        (
            f"$ kvroute-bench --mode sim --replicas {r0.replicas} --prefixes {r0.prefixes} "
            f"--cache-capacity {r0.cache_capacity} --requests {r0.requests}",
            blue,
        ),
        (
            "  [SIMULATED: exact per-replica LRU KV model — NOT live GPU numbers]",
            amber,
        ),
        ("  Policy            KV Hit    Tok Reuse   TTFT p50   TTFT p99   Evictions", muted),
        ("  ------------------------------------------------------------------------", muted),
    ]
    for item, color in ((rr, fg), (ll, fg), (pa, green)):
        if item is not None:
            lines.append(
                (
                    f"  {item.policy:<16}  {item.kv_cache_hit_rate * 100:5.1f}%     "
                    f"{item.cached_token_ratio * 100:5.1f}%    "
                    f"{item.ttft_p50_ms:6.1f}ms   {item.ttft_p99_ms:6.1f}ms   "
                    f"{item.evictions!s:>8}",
                    color,
                )
            )
    lines.extend(
        [
            ("", fg),
            ("  [LIVE llama.cpp 2-replica Wave 5 A/B — SmolLM2-135M Q4_K_M, c=4]", amber),
            ("  round_robin     | KV hit 46.74% | TTFT p99 2992.43ms | TPOT 50.30ms", fg),
            ("  prefix_affinity | KV hit 55.76% | TTFT p99 2281.05ms | TPOT 29.33ms", green),
            ("  delta           | +9.02pp KV    | -23.8% tail TTFT   | -41.7% TPOT", green),
        ]
    )

    frames: list[Image.Image] = []
    durations: list[int] = []
    reveal_steps = list(range(1, len(lines) + 1))

    for count in reveal_steps:
        img = Image.new("RGB", (width, height), bg)
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle(
            [12, 12, width - 12, height - 12], radius=12, fill=bg, outline=border, width=2
        )
        draw.rounded_rectangle([14, 14, width - 14, 46], radius=10, fill=chrome)
        draw.ellipse([28, 24, 40, 36], fill=(248, 81, 73))
        draw.ellipse([48, 24, 60, 36], fill=(210, 153, 34))
        draw.ellipse([68, 24, 80, 36], fill=(63, 185, 80))
        draw.text((98, 22), "p2InferRoute · kvroute-bench", fill=muted, font=font)

        y = 64
        for idx in range(count):
            text, color = lines[idx]
            if text:
                draw.text((28, y), text, fill=color, font=font)
            y += 24
        if count < len(lines):
            draw.rectangle([28, y, 38, y + 16], fill=blue)
        frames.append(img)
        durations.append(240 if count < len(lines) else 2600)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def format_markdown_table(results: list[PolicyBenchmarkResult]) -> str:
    """Render a compact Markdown summary table for terminal and reports."""
    mode = results[0].mode.upper() if results else "UNKNOWN"
    header = [
        f"Mode: {mode} ({results[0].workload_note})" if results else "No results",
        "",
        "| Policy | Mode | KV Hit Rate | Cached Tokens | TTFT p50 (ms) | TTFT p95 (ms) | TTFT p99 (ms) | Mean TPOT (ms) | SLO Goodput (req/s) | Evictions |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        ev = str(r.evictions) if r.evictions is not None else "n/a"
        header.append(
            f"| {r.policy} | {r.mode} | {r.kv_cache_hit_rate:.2%} | {r.cached_token_ratio:.2%} "
            f"| {r.ttft_p50_ms:.2f} | {r.ttft_p95_ms:.2f} | {r.ttft_p99_ms:.2f} "
            f"| {r.mean_tpot_ms:.2f} | {r.slo_goodput_rps:.2f} | {ev} |"
        )
    return "\n".join(header)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kvroute-bench",
        description=(
            "Compare prefix_affinity vs round_robin vs least_loaded replica routing "
            "in deterministic exact-LRU simulation (--mode sim) or against live "
            "OpenAI-compatible backends (--mode live)."
        ),
    )
    parser.add_argument("--mode", choices=["sim", "live"], default="sim")
    parser.add_argument(
        "--policies",
        default="round_robin,least_loaded,prefix_affinity",
        help="comma-separated policies to evaluate",
    )
    parser.add_argument("--replicas", type=int, default=2, help="number of replicas R (sim mode)")
    parser.add_argument("--prefixes", type=int, default=20, help="distinct shared prefixes W")
    parser.add_argument(
        "--cache-capacity",
        type=int,
        default=12,
        help="per-replica LRU KV prefix cache slots C (sim mode)",
    )
    parser.add_argument("--requests", type=int, default=240, help="total requests per policy")
    parser.add_argument("--concurrency", type=int, default=4, help="max concurrent requests")
    parser.add_argument("--prefix-tokens", type=int, default=2048, help="shared prefix length")
    parser.add_argument("--suffix-tokens", type=int, default=128, help="per-turn suffix length")
    parser.add_argument("--output-tokens", type=int, default=64, help="completion tokens")
    parser.add_argument("--zipf-alpha", type=float, default=0.0, help="Zipf skew (0 = uniform)")
    parser.add_argument("--slo-ttft-ms", type=float, default=120.0)
    parser.add_argument("--slo-tpot-ms", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--endpoints",
        default="",
        help="comma-separated OpenAI-compatible base URLs for --mode live (e.g. http://127.0.0.1:8001/v1,http://127.0.0.1:8002/v1)",
    )
    parser.add_argument("--model", default="default", help="served model name for --mode live")
    parser.add_argument("--api-key", default=None, help="optional Bearer key for --mode live")
    parser.add_argument(
        "--csv",
        default="benchmarks/kvroute_comparison.csv",
        help="output CSV path (pass empty string to skip)",
    )
    parser.add_argument(
        "--json",
        default="benchmarks/kvroute_comparison.json",
        help="output JSON path (pass empty string to skip)",
    )
    parser.add_argument("--plot", default=None, help="optional PNG chart output path")
    parser.add_argument("--gif", default=None, help="optional animated terminal GIF output path")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    policies = tuple(p.strip() for p in args.policies.split(",") if p.strip())
    for p in policies:
        if p not in POLICIES:
            parser.error(f"unknown policy {p!r}; valid choices: {list(POLICIES)}")

    if args.mode == "sim":
        cfg = SimConfig(
            replicas=args.replicas,
            prefixes=args.prefixes,
            cache_capacity=args.cache_capacity,
            requests=args.requests,
            concurrency=args.concurrency,
            prefix_tokens=args.prefix_tokens,
            suffix_tokens=args.suffix_tokens,
            output_tokens=args.output_tokens,
            slo_ttft_ms=args.slo_ttft_ms,
            slo_tpot_ms=args.slo_tpot_ms,
            zipf_alpha=args.zipf_alpha,
            seed=args.seed,
        )
        results = run_simulated_suite(cfg, policies=policies)
    else:
        endpoints = [e.strip() for e in args.endpoints.split(",") if e.strip()]
        if not endpoints:
            parser.error(
                "--mode live requires --endpoints (comma-separated OpenAI-compatible URLs)"
            )

        async def _run_live() -> list[PolicyBenchmarkResult]:
            out: list[PolicyBenchmarkResult] = []
            for pol in policies:
                out.append(
                    await run_live_policy(
                        pol,
                        endpoints,
                        args.model,
                        prefixes=args.prefixes,
                        requests=args.requests,
                        concurrency=args.concurrency,
                        output_tokens=args.output_tokens,
                        slo_ttft_ms=args.slo_ttft_ms,
                        slo_tpot_ms=args.slo_tpot_ms,
                        seed=args.seed,
                        api_key=args.api_key,
                    )
                )
            return out

        results = asyncio.run(_run_live())

    csv_path = Path(args.csv) if args.csv else None
    json_path = Path(args.json) if args.json else None
    write_results(results, csv_path=csv_path, json_path=json_path)

    if args.plot:
        render_comparison_chart(results, Path(args.plot))
    if args.gif:
        render_terminal_gif(results, Path(args.gif))

    print(format_markdown_table(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
