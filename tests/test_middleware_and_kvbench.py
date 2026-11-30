"""Unit and integration tests for Core AI request middleware, kvroute-bench, and audit scripts."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from inferroute.kvroute_bench import (
    ExactLRUKVCache,
    SimConfig,
    format_markdown_table,
    run_simulated_suite,
    simulate_policy,
)
from inferroute.kvroute_bench import (
    main as kvbench_main,
)
from inferroute.middleware import (
    apply_request_middleware,
    normalize_oneof_schema,
    normalize_request_schemas,
    parse_toggle_header,
    strip_think_from_messages,
)
from inferroute.providers.base import ChatRequest, ChatResult
from tests.conftest import CHAT_URL, chat_body, make_config

# --------------------------------------------------------------------------- strip_think_history


def test_strip_think_removes_prior_assistant_blocks_and_preserves_user() -> None:
    messages = [
        {
            "role": "system",
            "content": "Always explain clearly. Never leak <think>internal</think>.",
        },
        {"role": "user", "content": "What is inside <think>this user quote</think>?"},
        {
            "role": "assistant",
            "content": "<think>\nStep 1: analyze\nStep 2: solve\n</think>\nThe answer is 42.",
        },
        {"role": "user", "content": "Explain why <think>matters</think> in follow-up."},
    ]
    original = json.dumps(messages)
    cleaned, stats = strip_think_from_messages(messages)

    assert json.dumps(messages) == original  # never mutates caller input
    assert stats.blocks_removed == 1
    assert stats.messages_modified == 1
    assert stats.chars_removed > 20
    # System and user turns must remain 100% untouched
    assert cleaned[0]["content"] == messages[0]["content"]
    assert cleaned[1]["content"] == messages[1]["content"]
    assert cleaned[3]["content"] == messages[3]["content"]
    # Prior assistant turn has <think>...</think> stripped cleanly
    assert cleaned[2]["content"] == "The answer is 42."


def test_strip_think_multiple_blocks_case_insensitive_and_multimodal_parts() -> None:
    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "content": "<THINK>draft A</THINK>Part 1 <think attr='1'>draft B</think> Part 2",
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "<think>multimodal scratchpad</think>Visible caption"},
                {"type": "image_url", "image_url": {"url": "https://example.invalid/a.png"}},
            ],
        },
        {"role": "user", "content": "Next turn"},
    ]
    cleaned, stats = strip_think_from_messages(messages)
    assert stats.blocks_removed == 3
    assert stats.messages_modified == 2
    assert cleaned[0]["content"] == "Part 1 Part 2"
    assert cleaned[1]["content"][0]["text"] == "Visible caption"
    assert cleaned[1]["content"][1]["type"] == "image_url"


def test_strip_think_leaves_unclosed_tag_and_tool_turns_intact() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "tool", "tool_call_id": "call_1", "content": "<think>tool output</think>"},
        {"role": "assistant", "content": "<think>unclosed assistant prefill"},
    ]
    cleaned, stats = strip_think_from_messages(messages)
    assert not stats.modified
    assert cleaned == messages


def test_parse_toggle_header_semantics() -> None:
    assert parse_toggle_header("1", False) is True
    assert parse_toggle_header("true", False) is True
    assert parse_toggle_header("0", True) is False
    assert parse_toggle_header("false", True) is False
    assert parse_toggle_header(None, True) is True
    assert parse_toggle_header("invalid", False) is False


async def test_api_strip_think_header_and_config_override(client_factory: Any) -> None:
    cfg = make_config()
    app, client = client_factory(cfg)

    seen_requests: list[ChatRequest] = []
    provider = app.state.ctx.providers["mock-a"]
    orig_chat = provider.chat

    async def spy_chat(req: ChatRequest) -> ChatResult:
        seen_requests.append(req)
        return await orig_chat(req)

    provider.chat = spy_chat

    messages = [
        {"role": "user", "content": "Hello <think>keep user</think>"},
        {
            "role": "assistant",
            "content": "<think>" + ("internal chain of thought " * 25) + "</think>Concise reply.",
        },
        {"role": "user", "content": "Continue please."},
    ]

    # Default off -> upstream sees full <think> block
    r_off = await client.post(CHAT_URL, json=chat_body(model="small", messages=messages))
    assert r_off.status_code == 200
    assert "x-inferroute-think-stripped" not in r_off.headers
    assert "<think>" in str(seen_requests[-1].messages[1].content)
    tokens_off = r_off.json()["inferroute"]["estimated_prompt_tokens"]

    # Header enabled -> upstream receives stripped assistant turn & prompt estimate drops
    r_on = await client.post(
        CHAT_URL,
        json=chat_body(model="small", messages=messages),
        headers={"X-InferRoute-Strip-Think": "1"},
    )
    assert r_on.status_code == 200
    assert int(r_on.headers["x-inferroute-think-stripped"]) > 500
    assert seen_requests[-1].messages[1].content == "Concise reply."
    assert seen_requests[-1].messages[0].content == "Hello <think>keep user</think>"
    assert seen_requests[-1].messages[2].content == "Continue please."
    info = r_on.json()["inferroute"]
    assert info["estimated_prompt_tokens"] < tokens_off
    assert info["middleware"]["strip_think_history"]["blocks_removed"] == 1


async def test_api_strip_think_config_default_and_stream_bypass(client_factory: Any) -> None:
    cfg = make_config()
    cfg.gateway.strip_think_history = True
    app, client = client_factory(cfg)

    seen_stream: list[ChatRequest] = []
    provider = app.state.ctx.providers["mock-a"]
    orig_stream = provider.stream

    def spy_stream(req: ChatRequest) -> Any:
        seen_stream.append(req)
        return orig_stream(req)

    provider.stream = spy_stream

    messages = [
        {"role": "user", "content": "Start"},
        {"role": "assistant", "content": "<think>hidden reasoning</think>Public answer"},
        {"role": "user", "content": "Follow up"},
    ]

    # Streaming inherits config default = True
    resp = await client.post(
        CHAT_URL, json=chat_body(model="small", messages=messages, stream=True, max_tokens=3)
    )
    assert resp.status_code == 200
    assert int(resp.headers["x-inferroute-think-stripped"]) > 0
    assert seen_stream[-1].messages[1].content == "Public answer"

    # Explicit header X-InferRoute-Strip-Think: 0 overrides config default
    resp_bypass = await client.post(
        CHAT_URL,
        json=chat_body(model="small", messages=messages, stream=True, max_tokens=3),
        headers={"X-InferRoute-Strip-Think": "0"},
    )
    assert resp_bypass.status_code == 200
    assert "x-inferroute-think-stripped" not in resp_bypass.headers
    assert "<think>hidden reasoning</think>" in str(seen_stream[-1].messages[1].content)


# --------------------------------------------------------------------------- normalize_oneof_schema


def test_normalize_oneof_flattens_top_level_object_variants() -> None:
    schema: dict[str, Any] = {
        "oneOf": [
            {
                "type": "object",
                "properties": {
                    "action": {"const": "search"},
                    "query": {"type": "string"},
                },
                "required": ["action", "query"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "action": {"const": "fetch"},
                    "url": {"type": "string"},
                },
                "required": ["action", "url"],
                "additionalProperties": False,
            },
        ]
    }
    res = normalize_oneof_schema(schema)
    assert res.changed
    assert "oneOf" in schema  # immutability check: caller dict untouched
    out = res.schema
    assert "oneOf" not in out
    assert out["type"] == "object"
    assert out["required"] == ["action"]
    assert out["additionalProperties"] is False
    assert out["properties"]["action"] == {"type": "string", "enum": ["search", "fetch"]}
    assert out["properties"]["query"] == {"type": "string"}
    assert out["properties"]["url"] == {"type": "string"}


def test_normalize_nullable_anyof_and_literal_enum_union() -> None:
    schema = {
        "type": "object",
        "properties": {
            "nickname": {"anyOf": [{"type": "string", "minLength": 1}, {"type": "null"}]},
            "status": {"oneOf": [{"const": "ok"}, {"const": "retry"}, {"enum": ["failed"]}]},
            "score": {"anyOf": [{"type": "integer"}, {"type": "number"}]},
        },
        "required": ["status"],
    }
    res = normalize_oneof_schema(schema)
    assert res.changed
    props = res.schema["properties"]
    assert props["nickname"] == {"type": ["string", "null"], "minLength": 1}
    assert props["status"] == {"type": "string", "enum": ["ok", "retry", "failed"]}
    assert props["score"] == {"type": ["integer", "number"]}


def test_normalize_resolves_local_defs_refs_inside_oneof() -> None:
    schema = {
        "$defs": {
            "Add": {
                "type": "object",
                "properties": {"op": {"const": "add"}, "x": {"type": "integer"}},
                "required": ["op", "x"],
                "additionalProperties": False,
            },
            "Neg": {
                "type": "object",
                "properties": {"op": {"const": "neg"}, "target": {"type": "string"}},
                "required": ["op", "target"],
                "additionalProperties": False,
            },
        },
        "oneOf": [{"$ref": "#/$defs/Add"}, {"$ref": "#/$defs/Neg"}],
    }
    res = normalize_oneof_schema(schema)
    assert res.changed
    assert res.schema["type"] == "object"
    assert res.schema["required"] == ["op"]
    assert res.schema["properties"]["op"]["enum"] == ["add", "neg"]
    assert "x" in res.schema["properties"]
    assert "target" in res.schema["properties"]


def test_normalize_request_schemas_covers_tools_and_response_format() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "dispatch_job",
                "parameters": {
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": {"mode": {"const": "fast"}, "limit": {"type": "integer"}},
                            "required": ["mode"],
                        },
                        {
                            "type": "object",
                            "properties": {"mode": {"const": "exact"}, "seed": {"type": "integer"}},
                            "required": ["mode"],
                        },
                    ]
                },
            },
        }
    ]
    new_fmt, new_tools, rewrites = normalize_request_schemas(None, tools)
    assert new_fmt is None
    assert new_tools is not None
    assert len(rewrites) == 1
    params = new_tools[0]["function"]["parameters"]
    assert params["type"] == "object"
    assert "anyOf" not in params
    assert params["properties"]["mode"]["enum"] == ["fast", "exact"]


async def test_api_normalize_oneof_sends_flattened_schema_upstream_and_keeps_strict_local_validation(
    client_factory: Any,
) -> None:
    cfg = make_config()
    cfg.gateway.normalize_oneof_schema = True
    for model in cfg.models.values():
        model.supports_structured_output = True
    # small returns an object that satisfies the flattened union (has both query & url),
    # which violates strict mutual-exclusion oneOf! big returns a valid exclusive variant.
    cfg.providers["mock-a"].options["structured_output_text"] = (
        '{"kind":"search","query":"kv","url":"https://invalid"}'
    )
    cfg.providers["mock-b"].options["structured_output_text"] = (
        '{"kind":"search","query":"kv cache"}'
    )
    app, client = client_factory(cfg)

    upstream_formats: list[dict[str, Any] | None] = []
    for pname in ("mock-a", "mock-b"):
        prov = app.state.ctx.providers[pname]
        orig = prov.chat

        async def spy(req: ChatRequest, _orig: Any = orig) -> ChatResult:
            upstream_formats.append(req.response_format)
            return await _orig(req)

        prov.chat = spy

    body = {
        "messages": [{"role": "user", "content": "Emit a search or fetch command."}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "action_union",
                "strict": True,
                "schema": {
                    "oneOf": [
                        {
                            "type": "object",
                            "properties": {
                                "kind": {"const": "search"},
                                "query": {"type": "string"},
                            },
                            "required": ["kind", "query"],
                            "additionalProperties": False,
                        },
                        {
                            "type": "object",
                            "properties": {
                                "kind": {"const": "fetch"},
                                "url": {"type": "string"},
                            },
                            "required": ["kind", "url"],
                            "additionalProperties": False,
                        },
                    ]
                },
            },
        },
    }
    resp = await client.post(CHAT_URL, json=body)
    assert resp.status_code == 200
    assert resp.headers["x-inferroute-schema-normalized"] == "1"
    # Both upstream backends received the flattened root object schema (no top-level oneOf!)
    assert len(upstream_formats) == 2
    for fmt in upstream_formats:
        assert fmt is not None
        sent_schema = fmt["json_schema"]["schema"]
        assert sent_schema["type"] == "object"
        assert "oneOf" not in sent_schema
    # Yet local strict Draft 2020-12 validator STILL rejected mock-a's extra field and escalated to big!
    info = resp.json()["inferroute"]
    assert info["gateway_model"] == "big"
    assert len(info["fallbacks"]) == 1
    assert "normalize_oneof_schema" in info["middleware"]


# --------------------------------------------------------------------------- kvroute-bench & audits


def test_exact_lru_kv_cache_eviction_order() -> None:
    cache = ExactLRUKVCache(capacity=2)
    assert cache.access("p1") is False
    assert cache.access("p2") is False
    assert cache.access("p1") is True  # p1 promoted to MRU; p2 is now LRU
    assert cache.access("p3") is False  # evicts p2
    assert cache.evictions == 1
    assert cache.access("p1") is True
    assert cache.access("p2") is False  # p2 was evicted -> evicts p3
    assert cache.evictions == 2


def test_kvroute_bench_sim_is_deterministic_and_prefix_affinity_wins_capacity_regime() -> None:
    cfg = SimConfig(
        replicas=2, prefixes=20, cache_capacity=12, requests=240, concurrency=4, seed=42
    )
    run1 = run_simulated_suite(cfg)
    run2 = run_simulated_suite(cfg)
    assert [r.to_dict() for r in run1] == [r.to_dict() for r in run2]

    by_pol = {r.policy: r for r in run1}
    assert all(r.mode == "simulated" for r in run1)
    assert by_pol["prefix_affinity"].kv_cache_hit_rate > by_pol["round_robin"].kv_cache_hit_rate
    assert by_pol["prefix_affinity"].kv_cache_hit_rate > by_pol["least_loaded"].kv_cache_hit_rate
    assert (by_pol["prefix_affinity"].evictions or 0) < (by_pol["round_robin"].evictions or 0)
    assert by_pol["prefix_affinity"].ttft_p99_ms < by_pol["round_robin"].ttft_p99_ms
    assert by_pol["prefix_affinity"].slo_goodput_rps > by_pol["round_robin"].slo_goodput_rps


def test_kvroute_bench_cli_writes_csv_and_json_with_simulated_warning(tmp_path: Path) -> None:
    csv_out = tmp_path / "out.csv"
    json_out = tmp_path / "out.json"
    rc = kvbench_main(
        [
            "--mode",
            "sim",
            "--replicas",
            "2",
            "--prefixes",
            "16",
            "--cache-capacity",
            "10",
            "--requests",
            "80",
            "--csv",
            str(csv_out),
            "--json",
            str(json_out),
        ]
    )
    assert rc == 0
    assert csv_out.exists()
    assert json_out.exists()
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["mode"] == "simulated"
    assert "SIMULATED" in payload["warning"]
    assert len(payload["results"]) == 3


def test_kvroute_bench_markdown_table_and_zipf_workload() -> None:
    cfg = SimConfig(
        replicas=2, prefixes=24, cache_capacity=12, requests=120, zipf_alpha=1.1, seed=7
    )
    res = [simulate_policy(p, cfg) for p in ("round_robin", "prefix_affinity")]
    md = format_markdown_table(res)
    assert "SIMULATED" in md
    assert "| round_robin |" in md
    assert "| prefix_affinity |" in md


def test_apply_request_middleware_noop_when_flags_disabled() -> None:
    from inferroute.api.schemas import ChatCompletionRequest

    req = ChatCompletionRequest.model_validate(
        {
            "messages": [
                {"role": "assistant", "content": "<think>a</think>b"},
                {"role": "user", "content": "hi"},
            ]
        }
    )
    outcome = apply_request_middleware(req, strip_think_history=False, normalize_oneof=False)
    assert outcome.body is req
    assert outcome.to_metadata() is None
    assert outcome.notes == []


def test_colab_bench_dry_run_and_batch_invariance_selftest(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    dry = subprocess.run(
        [
            sys.executable,
            str(repo_root / "benchmarks/colab_vllm_sglang_prefix_bench.py"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(dry.stdout)
    assert plan["dry_run"] is True
    assert len(plan["commands"]["vllm"]) == 2

    audit_json = tmp_path / "audit.json"
    audit_csv = tmp_path / "audit.csv"
    audit = subprocess.run(
        [
            sys.executable,
            str(repo_root / "benchmarks/batch_invariance_audit.py"),
            "--mode",
            "self-test",
            "--batch-sizes",
            "1,8,16,32",
            "--json",
            str(audit_json),
            "--csv",
            str(audit_csv),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "synthetic_fp32_demo" in audit.stdout
    data = json.loads(audit_json.read_text(encoding="utf-8"))
    assert [row["batch_size"] for row in data["results"]] == [1, 8, 16, 32]
    assert data["results"][0]["max_logit_or_logprob_delta"] == 0.0
    assert audit_csv.exists()


async def test_api_normalize_oneof_header_toggle_for_tools(client_factory: Any) -> None:
    cfg = make_config()
    app, client = client_factory(cfg)

    seen_tools: list[list[dict[str, Any]] | None] = []
    prov = app.state.ctx.providers["mock-b"]
    orig = prov.chat

    async def spy(req: ChatRequest) -> ChatResult:
        seen_tools.append(req.tools)
        return await orig(req)

    prov.chat = spy

    body = chat_body(
        model="big",
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "query_metric",
                    "parameters": {
                        "oneOf": [
                            {
                                "type": "object",
                                "properties": {
                                    "metric": {"const": "ttft"},
                                    "p": {"type": "integer"},
                                },
                                "required": ["metric"],
                            },
                            {
                                "type": "object",
                                "properties": {
                                    "metric": {"const": "tpot"},
                                    "window": {"type": "string"},
                                },
                                "required": ["metric"],
                            },
                        ]
                    },
                },
            }
        ],
    )
    resp = await client.post(
        CHAT_URL,
        json=body,
        headers={"X-InferRoute-Normalize-OneOf": "1"},
    )
    assert resp.status_code == 200
    assert resp.headers["x-inferroute-schema-normalized"] == "1"
    assert seen_tools and seen_tools[-1] is not None
    params = seen_tools[-1][0]["function"]["parameters"]
    assert params["type"] == "object"
    assert "oneOf" not in params
    assert params["properties"]["metric"]["enum"] == ["ttft", "tpot"]


def test_cli_serve_parser_accepts_middleware_flags() -> None:
    from inferroute.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["serve", "--strip-think-history", "--normalize-oneof-schema"])
    assert args.command == "serve"
    assert args.strip_think_history is True
    assert args.normalize_oneof_schema is True
