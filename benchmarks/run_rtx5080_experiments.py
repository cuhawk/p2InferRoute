import csv
import json
import os
import subprocess
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

OUT_DIR = Path(r"c:\Users\soura\Documents\Jobs\ai_lab\local_experiments\results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

LLAMA_BENCH = r"C:\Users\soura\Documents\QWEN\llama-cpp\llama-bench.exe"
LLAMA_SERVER = r"C:\Users\soura\Documents\QWEN\llama-cpp\llama-server.exe"
MODEL_TURBO = (
    r"C:\Users\soura\Documents\QWEN\models\orcarouter_Qwen3.8-27B-Uncensored-IQ4_XS-16GB-Turbo.gguf"
)
MODEL_STD = r"C:\Users\soura\Documents\QWEN\models\orcarouter_Qwen3.8-27B-Uncensored-IQ4_XS.gguf"


def nvidia_smi_snapshot():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "gpu_name": parts[0],
            "driver": parts[1],
            "vram_total_mib": float(parts[2]),
            "vram_used_mib": float(parts[3]),
            "vram_free_mib": float(parts[4]),
            "temp_c": float(parts[5]),
            "power_w": parts[6],
        }
    except Exception as e:
        return {"error": str(e)}


def run_llama_bench_point(model_path: str, label: str, ngl: int, fa: int = 1, reps: int = 3):
    cmd = [
        LLAMA_BENCH,
        "-m",
        model_path,
        "-ngl",
        str(ngl),
        "-fa",
        str(fa),
        "-p",
        "512,2048",
        "-n",
        "128",
        "-r",
        str(reps),
        "-o",
        "json",
    ]
    print(f"[E4] Running llama-bench: {label} ngl={ngl} fa={fa} reps={reps} ...", flush=True)
    t0 = time.time()
    p = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=360
    )
    elapsed = round(time.time() - t0, 2)
    if p.returncode != 0:
        print(f"  WARN rc={p.returncode}: {p.stderr[-300:]}", flush=True)
        return []
    # Extract JSON array from stdout
    txt = p.stdout.strip()
    start = txt.find("[")
    if start < 0:
        print(f"  WARN no JSON array in stdout: {txt[:200]}", flush=True)
        return []
    rows = json.loads(txt[start:])
    out_rows = []
    for r in rows:
        out_rows.append(
            {
                "model_label": label,
                "model_size_gb": round(os.path.getsize(model_path) / 1e9, 3),
                "ngl": ngl,
                "flash_attn": fa,
                "build_commit": r.get("build_commit", ""),
                "build_number": r.get("build_number", ""),
                "n_prompt": r.get("n_prompt", 0),
                "n_gen": r.get("n_gen", 0),
                "avg_ts": round(float(r.get("avg_ts", 0.0)), 2),
                "stddev_ts": round(float(r.get("stddev_ts", 0.0)), 2),
                "avg_ns": r.get("avg_ns", 0),
                "elapsed_sec": elapsed,
            }
        )
    print(
        f"  OK ({elapsed}s): "
        + ", ".join(
            f"p{x['n_prompt']}/n{x['n_gen']}={x['avg_ts']}±{x['stddev_ts']} t/s" for x in out_rows
        ),
        flush=True,
    )
    return out_rows


def wait_server(port: int, timeout: int = 90):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def post_chat(port: int, messages: list, max_tokens: int = 48):
    payload = {
        "model": "qwen3.8-27b",
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "cache_prompt": True,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    timings = data.get("timings", {})
    usage = data.get("usage", {})
    msg = data.get("choices", [{}])[0].get("message", {})
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    return {
        "wall_ms": wall_ms,
        "prompt_n": timings.get("prompt_n", usage.get("prompt_tokens", 0)),
        "cache_n": timings.get("cache_n", 0),
        "predicted_n": timings.get("predicted_n", usage.get("completion_tokens", 0)),
        "prompt_ms": round(float(timings.get("prompt_ms", 0.0)), 2),
        "predicted_ms": round(float(timings.get("predicted_ms", 0.0)), 2),
        "prompt_tps": round(float(timings.get("prompt_per_second", 0.0)), 2),
        "gen_tps": round(float(timings.get("predicted_per_second", 0.0)), 2),
        "content": content,
        "reasoning_len": len(reasoning),
    }


def run_kv_11970_audit():
    """
    Reproduce & measure multi-turn /v1/chat/completions KV-cache reuse vs full re-evaluation
    (ggml-org/llama.cpp#11970 + open-webui#23339 <think> reinjection impact) on real llama-server.
    """
    results = []
    port = 18089
    configs = [
        (
            "default_no_cache_reuse",
            ["--ctx-size", "8192", "-ngl", "99", "-fa", "on", "--parallel", "1"],
        ),
        (
            "cache_reuse_256",
            [
                "--ctx-size",
                "8192",
                "-ngl",
                "99",
                "-fa",
                "on",
                "--parallel",
                "1",
                "--cache-reuse",
                "256",
            ],
        ),
    ]

    sys_prompt = (
        "You are a concise Python systems engineer. Answer each question in 2 short sentences.\n\n"
        + "Reference context block:\n"
        + "\n".join(
            f"- Subsystem module_{i:02d}: handles deterministic checkpointing, LRU page eviction, and batch alignment."
            for i in range(45)
        )
    )

    user_turns = [
        "Summarize module_01 and module_02 in two sentences.",
        "Now compare module_05 with module_10 briefly.",
        "Explain how module_15 interacts with module_20.\n\nInclude two bullet points.",
        "List three failure modes for module_25.",
        "Summarize all four previous answers in one short paragraph.",
    ]

    for cfg_name, extra_args in configs:
        cmd = [
            LLAMA_SERVER,
            "-m",
            MODEL_TURBO,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            *extra_args,
        ]
        print(f"[KV-11970] Starting llama-server ({cfg_name})...", flush=True)
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        try:
            if not wait_server(port, timeout=90):
                print(f"  ERROR: llama-server failed to start for {cfg_name}", flush=True)
                continue
            vram_loaded = nvidia_smi_snapshot()
            print(f"  Server ready. VRAM used: {vram_loaded.get('vram_used_mib')} MiB", flush=True)

            # Scenario A: Clean multi-turn replay (exact assistant content kept, no reasoning reinjected)
            for scenario in [
                "clean_assistant_replay",
                "strip_vs_keep_newline_mismatch",
                "reinjected_think_tag_bloat",
            ]:
                msgs = [{"role": "system", "content": sys_prompt}]
                for t_idx, utext in enumerate(user_turns, 1):
                    msgs.append({"role": "user", "content": utext})
                    r = post_chat(port, msgs, max_tokens=48)
                    total_in = r["cache_n"] + r["prompt_n"]
                    hit_pct = round(100.0 * r["cache_n"] / max(1, total_in), 2)
                    row = {
                        "server_config": cfg_name,
                        "scenario": scenario,
                        "turn": t_idx,
                        "cache_n": r["cache_n"],
                        "prompt_n_reeval": r["prompt_n"],
                        "total_prompt_tokens": total_in,
                        "kv_hit_pct": hit_pct,
                        "prompt_ms": r["prompt_ms"],
                        "gen_tps": r["gen_tps"],
                        "vram_used_mib": vram_loaded.get("vram_used_mib", 0),
                    }
                    results.append(row)
                    print(
                        f"  [{cfg_name} | {scenario} | T{t_idx}] cache_n={r['cache_n']} reeval={r['prompt_n']} hit={hit_pct}% prompt_ms={r['prompt_ms']}ms gen={r['gen_tps']}t/s",
                        flush=True,
                    )

                    assistant_reply = r["content"].strip() or "Acknowledged."
                    if scenario == "strip_vs_keep_newline_mismatch":
                        # Common client bug triggering #11970: client normalizes/mutates trailing whitespace or injects extra \n\n in prior assistant turn
                        assistant_reply = assistant_reply + "\n\n"
                    elif scenario == "reinjected_think_tag_bloat":
                        # Common client bug (open-webui#23339): reinjecting verbose <think> block into conversation history
                        fake_think = (
                            "<think>\n"
                            + (
                                "Let me carefully re-verify every subsystem constraint and edge case. "
                                * 14
                            )
                            + "\n</think>\n"
                        )
                        assistant_reply = fake_think + assistant_reply
                    msgs.append({"role": "assistant", "content": assistant_reply})
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
            time.sleep(2)

    return results


def make_charts(offload_rows, kv_rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Chart 1: RTX 5080 16GB Offload Cliff (decode tok/s & prefill tok/s vs ngl)
    if offload_rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
        fig.patch.set_facecolor("#0f172a")
        for ax in (ax1, ax2):
            ax.set_facecolor("#1e293b")
            ax.tick_params(colors="#e2e8f0")
            ax.xaxis.label.set_color("#e2e8f0")
            ax.yaxis.label.set_color("#e2e8f0")
            ax.title.set_color("#f8fafc")
            for sp in ax.spines.values():
                sp.set_color("#475569")
            ax.grid(True, color="#334155", alpha=0.5, linestyle="--")

        colors = {"IQ4_XS-16GB-Turbo (14.71 GB)": "#38bdf8", "IQ4_XS-Std (15.57 GB)": "#f97316"}
        for lbl in sorted({r["model_label"] for r in offload_rows}):
            tg = sorted(
                [
                    r
                    for r in offload_rows
                    if r["model_label"] == lbl and r["n_gen"] == 128 and r["n_prompt"] == 0
                ],
                key=lambda x: x["ngl"],
            )
            pp = sorted(
                [
                    r
                    for r in offload_rows
                    if r["model_label"] == lbl and r["n_prompt"] == 2048 and r["n_gen"] == 0
                ],
                key=lambda x: x["ngl"],
            )
            c = colors.get(lbl, "#a78bfa")
            if tg:
                ax1.errorbar(
                    [x["ngl"] for x in tg],
                    [x["avg_ts"] for x in tg],
                    yerr=[x["stddev_ts"] for x in tg],
                    marker="o",
                    linewidth=2.2,
                    capsize=4,
                    label=lbl,
                    color=c,
                )
            if pp:
                ax2.errorbar(
                    [x["ngl"] for x in pp],
                    [x["avg_ts"] for x in pp],
                    yerr=[x["stddev_ts"] for x in pp],
                    marker="s",
                    linewidth=2.2,
                    capsize=4,
                    label=lbl,
                    color=c,
                )

        ax1.set_title(
            "Decode Speed (tg128) vs GPU Offload Layers (-ngl)\nRTX 5080 Laptop 16 GB · Qwen3.8-27B"
        )
        ax1.set_xlabel("GPU Layers Offloaded (-ngl; 99 = all layers)")
        ax1.set_ylabel("Decode Throughput (tok/s)")
        ax1.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5)

        ax2.set_title(
            "Prefill Speed (pp2048) vs GPU Offload Layers (-ngl)\nRTX 5080 Laptop 16 GB · Qwen3.8-27B"
        )
        ax2.set_xlabel("GPU Layers Offloaded (-ngl; 99 = all layers)")
        ax2.set_ylabel("Prefill Throughput (tok/s)")
        ax2.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5)

        plt.tight_layout()
        p1 = OUT_DIR / "rtx5080_27b_offload_cliff.png"
        plt.savefig(p1, facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"Saved chart: {p1}", flush=True)

    # Chart 2: Multi-turn KV-Cache Reuse Audit (llama.cpp#11970 + <think> reinjection)
    if kv_rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
        fig.patch.set_facecolor("#0f172a")
        for ax in (ax1, ax2):
            ax.set_facecolor("#1e293b")
            ax.tick_params(colors="#e2e8f0")
            ax.xaxis.label.set_color("#e2e8f0")
            ax.yaxis.label.set_color("#e2e8f0")
            ax.title.set_color("#f8fafc")
            for sp in ax.spines.values():
                sp.set_color("#475569")
            ax.grid(True, color="#334155", alpha=0.5, linestyle="--")

        palette = {
            ("default_no_cache_reuse", "clean_assistant_replay"): (
                "#38bdf8",
                "Default · Clean replay",
            ),
            ("default_no_cache_reuse", "strip_vs_keep_newline_mismatch"): (
                "#f97316",
                "Default · Mutated \\n\\n (#11970)",
            ),
            ("default_no_cache_reuse", "reinjected_think_tag_bloat"): (
                "#ef4444",
                "Default · Reinjected <think> (#23339)",
            ),
            ("cache_reuse_256", "clean_assistant_replay"): ("#22c55e", "--cache-reuse 256 · Clean"),
            ("cache_reuse_256", "strip_vs_keep_newline_mismatch"): (
                "#eab308",
                "--cache-reuse 256 · Mutated \\n\\n",
            ),
            ("cache_reuse_256", "reinjected_think_tag_bloat"): (
                "#a855f7",
                "--cache-reuse 256 · Reinjected <think>",
            ),
        }
        for (cfg, sc), (col, label) in palette.items():
            sub = sorted(
                [r for r in kv_rows if r["server_config"] == cfg and r["scenario"] == sc],
                key=lambda x: x["turn"],
            )
            if sub:
                ax1.plot(
                    [x["turn"] for x in sub],
                    [x["kv_hit_pct"] for x in sub],
                    marker="o",
                    linewidth=2,
                    color=col,
                    label=label,
                )
                ax2.plot(
                    [x["turn"] for x in sub],
                    [x["prompt_ms"] for x in sub],
                    marker="s",
                    linewidth=2,
                    color=col,
                    label=label,
                )

        ax1.set_title(
            "Multi-Turn KV Cache Hit Rate (%) by Turn\nllama.cpp b12167 · Qwen3.8-27B IQ4_XS-Turbo"
        )
        ax1.set_xlabel("Conversation Turn")
        ax1.set_ylabel("KV Cache Hit Rate (%)")
        ax1.set_ylim(-5, 105)
        ax1.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=7.5)

        ax2.set_title(
            "Prompt Re-Evaluation Latency (ms) by Turn\nImpact of Prefix Drift & <think> Reinjection"
        )
        ax2.set_xlabel("Conversation Turn")
        ax2.set_ylabel("Prompt Processing Latency (ms)")
        ax2.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=7.5)

        plt.tight_layout()
        p2 = OUT_DIR / "llama_cpp_11970_kv_audit.png"
        plt.savefig(p2, facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"Saved chart: {p2}", flush=True)


def main():
    meta = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "gpu": nvidia_smi_snapshot(),
        "llama_bench_path": LLAMA_BENCH,
    }
    print("=== GPU META ===", json.dumps(meta, indent=2), flush=True)

    # Experiment E4: Offload sweep on RTX 5080 16GB (Turbo 14.71GB vs Std 15.57GB)
    offload_rows = []
    for ngl in [99, 56, 48, 40, 32, 0]:
        offload_rows.extend(
            run_llama_bench_point(
                MODEL_TURBO, "IQ4_XS-16GB-Turbo (14.71 GB)", ngl=ngl, fa=1, reps=3
            )
        )
    for ngl in [99, 56, 48, 32]:
        offload_rows.extend(
            run_llama_bench_point(MODEL_STD, "IQ4_XS-Std (15.57 GB)", ngl=ngl, fa=1, reps=3)
        )

    csv1 = OUT_DIR / "rtx5080_27b_offload_sweep.csv"
    if offload_rows:
        with csv1.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(offload_rows[0].keys()))
            w.writeheader()
            w.writerows(offload_rows)
        print(f"Wrote {csv1} ({len(offload_rows)} rows)", flush=True)

    # Experiment E6A / #11970: Multi-turn KV-cache reuse audit on llama-server
    kv_rows = run_kv_11970_audit()
    csv2 = OUT_DIR / "llama_cpp_11970_kv_audit.csv"
    if kv_rows:
        with csv2.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(kv_rows[0].keys()))
            w.writeheader()
            w.writerows(kv_rows)
        print(f"Wrote {csv2} ({len(kv_rows)} rows)", flush=True)

    make_charts(offload_rows, kv_rows)

    summary_path = OUT_DIR / "rtx5080_experiments_summary.json"
    summary_path.write_text(
        json.dumps(
            {"meta": meta, "offload_sweep": offload_rows, "kv_11970_audit": kv_rows}, indent=2
        ),
        encoding="utf-8",
    )
    print(f"DONE! Wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
