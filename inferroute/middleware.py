"""Core AI request-transformation middleware for OpenAI-compatible chat payloads.

Provides two opt-in, deterministic request normalizers addressing common
multi-turn reasoning and strict-backend schema incompatibilities:

1. ``strip_think_history`` (open-webui#23339): removes ``<think>...</think>``
   reasoning blocks from prior ``assistant`` turns before forwarding upstream,
   preventing ``<think>`` tag imitation and multi-turn KV/context bloat while
   leaving ``user``, ``system``, ``developer``, and ``tool`` turns untouched.
2. ``normalize_oneof_schema`` (cc-switch#7459): rewrites unsupported top-level
   and nested ``oneOf`` / ``anyOf`` constructs in ``response_format`` and
   ``tools[*].function.parameters`` into strict OpenAI-compatible schemas
   (root ``type: "object"``, nullable type lists, merged enums) while
   preserving validation semantics.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any

from inferroute.api.schemas import ChatCompletionRequest, MessageModel

_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think>[ \t]*\r?\n?", re.IGNORECASE | re.DOTALL)

_TRUE_HEADER_VALUES = {"1", "true", "yes", "on"}
_FALSE_HEADER_VALUES = {"0", "false", "no", "off"}


def parse_toggle_header(value: str | None, default: bool) -> bool:
    """Resolve an optional boolean HTTP header against a config default."""
    if value is None:
        return default
    norm = value.strip().lower()
    if norm in _TRUE_HEADER_VALUES:
        return True
    if norm in _FALSE_HEADER_VALUES:
        return False
    return default


@dataclass(slots=True)
class ThinkStripStats:
    """Summary of ``<think>...</think>`` removal across prior assistant turns."""

    blocks_removed: int = 0
    chars_removed: int = 0
    messages_modified: int = 0

    @property
    def modified(self) -> bool:
        return self.blocks_removed > 0

    def to_dict(self) -> dict[str, int]:
        return {
            "blocks_removed": self.blocks_removed,
            "chars_removed": self.chars_removed,
            "messages_modified": self.messages_modified,
        }


def _strip_think_text(text: str) -> tuple[str, int, int]:
    """Remove all closed ``<think>...</think>`` blocks from a single string."""
    blocks = 0
    chars = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal blocks, chars
        blocks += 1
        chars += len(match.group(0))
        return ""

    cleaned = _THINK_BLOCK_RE.sub(_replace, text)
    if blocks > 0:
        cleaned = cleaned.strip()
    return cleaned, blocks, chars


def strip_think_from_messages(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], ThinkStripStats]:
    """Strip ``<think>...</think>`` blocks from prior ``assistant`` turns.

    ``user``, ``system``, ``developer``, ``tool``, and ``function`` turns are
    never modified — even if a user message quotes ``<think>`` tags verbatim.
    Returns a fresh message list without mutating the caller's input.
    """
    stats = ThinkStripStats()
    out: list[dict[str, Any]] = []

    for msg in messages:
        if msg.get("role") != "assistant":
            out.append(copy.deepcopy(msg))
            continue

        new_msg = copy.deepcopy(msg)
        content = new_msg.get("content")
        msg_blocks = 0
        msg_chars = 0

        if isinstance(content, str):
            cleaned, blocks, chars = _strip_think_text(content)
            if blocks > 0:
                new_msg["content"] = cleaned
                msg_blocks += blocks
                msg_chars += chars
        elif isinstance(content, list):
            new_parts: list[Any] = []
            for part in content:
                if (
                    isinstance(part, dict)
                    and part.get("type") == "text"
                    and isinstance(part.get("text"), str)
                ):
                    cleaned, blocks, chars = _strip_think_text(part["text"])
                    if blocks > 0:
                        updated_part = dict(part)
                        updated_part["text"] = cleaned
                        new_parts.append(updated_part)
                        msg_blocks += blocks
                        msg_chars += chars
                        continue
                new_parts.append(part)
            if msg_blocks > 0:
                new_msg["content"] = new_parts

        if msg_blocks > 0:
            stats.blocks_removed += msg_blocks
            stats.chars_removed += msg_chars
            stats.messages_modified += 1
        out.append(new_msg)

    return out, stats


# --------------------------------------------------------------------------- schema normalization


@dataclass(slots=True)
class SchemaNormalizeResult:
    """Result of normalizing a JSON Schema for strict OpenAI-compatible backends."""

    schema: dict[str, Any]
    changed: bool = False
    rewrites: list[str] = field(default_factory=list)


def _resolve_local_ref(branch: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any]:
    """Resolve a simple local ``#/$defs/...`` or ``#/definitions/...`` reference."""
    ref = branch.get("$ref")
    if not isinstance(ref, str):
        return branch
    for prefix in ("#/$defs/", "#/definitions/"):
        if ref.startswith(prefix):
            target_name = ref[len(prefix) :]
            target = defs.get(target_name)
            if isinstance(target, dict):
                merged = copy.deepcopy(target)
                for k, v in branch.items():
                    if k != "$ref":
                        merged[k] = copy.deepcopy(v)
                return merged
    return branch


def _is_null_branch(branch: dict[str, Any]) -> bool:
    return branch.get("type") == "null" and set(branch.keys()) <= {"type", "title", "description"}


def _literal_values(branch: dict[str, Any]) -> tuple[bool, list[Any]]:
    if "const" in branch:
        return True, [branch["const"]]
    if isinstance(branch.get("enum"), list):
        return True, list(branch["enum"])
    return False, []


def _json_type_of(value: Any) -> str | None:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return None


def _unique_ordered(values: list[Any]) -> list[Any]:
    out: list[Any] = []
    for item in values:
        if not any(existing == item and type(existing) is type(item) for existing in out):
            out.append(item)
    return out


def _merge_types(t1: Any, t2: Any) -> Any:
    list1 = t1 if isinstance(t1, list) else ([t1] if isinstance(t1, str) else [])
    list2 = t2 if isinstance(t2, list) else ([t2] if isinstance(t2, str) else [])
    combined = _unique_ordered([*list1, *list2])
    if not combined:
        return None
    if len(combined) == 1:
        return combined[0]
    return combined


def _merge_property_schemas(existing: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    """Merge two property schemas across object union variants without dropping valid values."""
    if existing == incoming:
        return copy.deepcopy(existing)

    # Both define literals (e.g. discriminator field `kind: const "a"` vs `kind: const "b"`).
    ok1, vals1 = _literal_values(existing)
    ok2, vals2 = _literal_values(incoming)
    if ok1 and ok2:
        merged_vals = _unique_ordered([*vals1, *vals2])
        result: dict[str, Any] = {"enum": merged_vals}
        inferred = _unique_ordered(
            [t for t in (_json_type_of(v) for v in merged_vals) if t is not None]
        )
        if len(inferred) == 1:
            result["type"] = inferred[0]
        elif inferred:
            result["type"] = inferred
        if "description" in existing:
            result["description"] = existing["description"]
        elif "description" in incoming:
            result["description"] = incoming["description"]
        return result

    merged = copy.deepcopy(existing)
    # Remove single-branch const/enum if the other branch allows general values of that type.
    if ok1 != ok2:
        merged.pop("const", None)
        merged.pop("enum", None)

    merged_type = _merge_types(existing.get("type"), incoming.get("type"))
    if merged_type is not None:
        merged["type"] = merged_type

    if existing.get("type") == "object" and incoming.get("type") == "object":
        props: dict[str, Any] = copy.deepcopy(existing.get("properties") or {})
        for k, v in (incoming.get("properties") or {}).items():
            if k in props and isinstance(props[k], dict) and isinstance(v, dict):
                props[k] = _merge_property_schemas(props[k], v)
            else:
                props[k] = copy.deepcopy(v)
        if props:
            merged["properties"] = props
        req1 = set(existing.get("required") or [])
        req2 = set(incoming.get("required") or [])
        shared_req = sorted(req1 & req2)
        if shared_req:
            merged["required"] = shared_req
        else:
            merged.pop("required", None)

    if "description" not in merged and "description" in incoming:
        merged["description"] = incoming["description"]
    return merged


def _merge_object_branches(
    parent: dict[str, Any],
    branches: list[dict[str, Any]],
) -> dict[str, Any]:
    """Flatten multiple object-typed union branches into a single root object schema."""
    merged_props: dict[str, Any] = copy.deepcopy(parent.get("properties") or {})
    required_sets: list[set[str]] = []
    all_strict_additional = True
    descriptions: list[str] = []

    for branch in branches:
        b_props = branch.get("properties")
        if isinstance(b_props, dict):
            for prop_name, prop_schema in b_props.items():
                if (
                    prop_name in merged_props
                    and isinstance(merged_props[prop_name], dict)
                    and isinstance(prop_schema, dict)
                ):
                    merged_props[prop_name] = _merge_property_schemas(
                        merged_props[prop_name], prop_schema
                    )
                else:
                    merged_props[prop_name] = copy.deepcopy(prop_schema)

        b_req = branch.get("required")
        required_sets.append(set(b_req) if isinstance(b_req, list) else set())

        if branch.get("additionalProperties") is not False:
            all_strict_additional = False
        if isinstance(branch.get("description"), str) and branch["description"]:
            descriptions.append(branch["description"])

    out = {k: copy.deepcopy(v) for k, v in parent.items() if k not in {"oneOf", "anyOf"}}
    out["type"] = "object"
    out["properties"] = merged_props

    parent_req = set(parent.get("required") or [])
    branch_common_req = set.intersection(*required_sets) if required_sets else set()
    final_req = sorted(parent_req | branch_common_req)
    if final_req:
        out["required"] = final_req
    else:
        out.pop("required", None)

    if "additionalProperties" not in out and all_strict_additional:
        out["additionalProperties"] = False
    if "description" not in out and descriptions:
        out["description"] = " | ".join(_unique_ordered(descriptions))
    return out


def _normalize_node(
    node: Any,
    defs: dict[str, Any],
    path: str,
    rewrites: list[str],
) -> Any:
    if isinstance(node, list):
        return [
            _normalize_node(item, defs, f"{path}[{i}]", rewrites) for i, item in enumerate(node)
        ]
    if not isinstance(node, dict):
        return node

    working = {k: copy.deepcopy(v) for k, v in node.items()}

    # Recurse into nested schema containers first.
    if isinstance(working.get("properties"), dict):
        working["properties"] = {
            k: _normalize_node(v, defs, f"{path}.properties.{k}", rewrites)
            for k, v in working["properties"].items()
        }
    if "items" in working:
        working["items"] = _normalize_node(working["items"], defs, f"{path}.items", rewrites)
    if isinstance(working.get("additionalProperties"), dict):
        working["additionalProperties"] = _normalize_node(
            working["additionalProperties"], defs, f"{path}.additionalProperties", rewrites
        )
    for defs_key in ("$defs", "definitions"):
        if isinstance(working.get(defs_key), dict):
            working[defs_key] = {
                k: _normalize_node(v, defs, f"{path}.{defs_key}.{k}", rewrites)
                for k, v in working[defs_key].items()
            }

    for union_key in ("oneOf", "anyOf"):
        raw_branches = working.get(union_key)
        if not isinstance(raw_branches, list) or not raw_branches:
            continue

        branches: list[dict[str, Any]] = []
        for idx, raw_branch in enumerate(raw_branches):
            if not isinstance(raw_branch, dict):
                continue
            resolved = _resolve_local_ref(raw_branch, defs)
            norm_branch = _normalize_node(resolved, defs, f"{path}.{union_key}[{idx}]", rewrites)
            if isinstance(norm_branch, dict):
                branches.append(norm_branch)

        if not branches:
            continue

        # Case 1: Single-branch union -> unwrap.
        if len(branches) == 1:
            base = {k: v for k, v in working.items() if k != union_key}
            merged = copy.deepcopy(branches[0])
            for k, v in base.items():
                merged.setdefault(k, v)
            rewrites.append(f"{path}: unwrapped single-branch {union_key}")
            working = merged
            continue

        # Case 2: Nullable union (`[T, {type: "null"}]`).
        null_branches = [b for b in branches if _is_null_branch(b)]
        non_null = [b for b in branches if not _is_null_branch(b)]
        if len(null_branches) >= 1 and len(non_null) == 1 and "type" in non_null[0]:
            base = {k: v for k, v in working.items() if k != union_key}
            target = copy.deepcopy(non_null[0])
            target["type"] = _merge_types(target.get("type"), "null")
            for k, v in base.items():
                target.setdefault(k, v)
            rewrites.append(f"{path}: flattened nullable {union_key} into type union")
            working = target
            continue

        # Case 3: Pure literal (`const` / `enum`) union -> `enum`.
        literal_checks = [_literal_values(b) for b in branches]
        if all(ok for ok, _ in literal_checks):
            values = _unique_ordered([v for _, vals in literal_checks for v in vals])
            base = {k: v for k, v in working.items() if k != union_key}
            base["enum"] = values
            inferred = _unique_ordered(
                [t for t in (_json_type_of(v) for v in values) if t is not None]
            )
            if "type" not in base and inferred:
                base["type"] = inferred[0] if len(inferred) == 1 else inferred
            rewrites.append(
                f"{path}: collapsed literal {union_key} into enum ({len(values)} values)"
            )
            working = base
            continue

        # Case 4: Object-variant union (primary cc-switch#7459 failure mode).
        if all(b.get("type") == "object" or "properties" in b for b in branches):
            working = _merge_object_branches(working, branches)
            rewrites.append(
                f"{path}: flattened {len(branches)}-variant object {union_key} into root object schema"
            )
            continue

        # Case 5: Primitive-type union without conflicting complex subschemas.
        primitive_keys = {"type", "title", "description"}
        if all(
            isinstance(b.get("type"), str) and set(b.keys()) <= primitive_keys for b in branches
        ):
            base = {k: v for k, v in working.items() if k != union_key}
            base["type"] = _unique_ordered([b["type"] for b in branches])
            rewrites.append(f"{path}: collapsed primitive {union_key} into type list")
            working = base
            continue

    return working


def normalize_oneof_schema(schema: dict[str, Any]) -> SchemaNormalizeResult:
    """Normalize ``oneOf``/``anyOf`` schemas for strict OpenAI-compatible backends.

    Returns a new schema dict alongside a list of applied rewrite descriptions.
    Never mutates the input schema.
    """
    defs: dict[str, Any] = {}
    for key in ("$defs", "definitions"):
        raw = schema.get(key)
        if isinstance(raw, dict):
            defs.update(raw)

    rewrites: list[str] = []
    normalized = _normalize_node(schema, defs, "$", rewrites)
    assert isinstance(normalized, dict)
    return SchemaNormalizeResult(
        schema=normalized,
        changed=bool(rewrites),
        rewrites=rewrites,
    )


def normalize_request_schemas(
    response_format: dict[str, Any] | None,
    tools: list[dict[str, Any]] | None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]] | None, list[str]]:
    """Normalize ``response_format.json_schema.schema`` and ``tools[*].function.parameters``."""
    rewrites: list[str] = []
    new_fmt = copy.deepcopy(response_format) if response_format is not None else None
    new_tools = copy.deepcopy(tools) if tools is not None else None

    if (
        isinstance(new_fmt, dict)
        and new_fmt.get("type") == "json_schema"
        and isinstance(new_fmt.get("json_schema"), dict)
        and isinstance(new_fmt["json_schema"].get("schema"), dict)
    ):
        res = normalize_oneof_schema(new_fmt["json_schema"]["schema"])
        if res.changed:
            new_fmt["json_schema"]["schema"] = res.schema
            rewrites.extend(f"response_format:{r}" for r in res.rewrites)

    if isinstance(new_tools, list):
        for idx, tool in enumerate(new_tools):
            fn = tool.get("function") if isinstance(tool, dict) else None
            if isinstance(fn, dict) and isinstance(fn.get("parameters"), dict):
                res = normalize_oneof_schema(fn["parameters"])
                if res.changed:
                    fn["parameters"] = res.schema
                    name = fn.get("name", f"tool_{idx}")
                    rewrites.extend(f"tool[{name}]:{r}" for r in res.rewrites)

    return new_fmt, new_tools, rewrites


@dataclass(slots=True)
class MiddlewareTransformOutcome:
    """Result of applying opt-in request middleware to a chat completion request."""

    body: ChatCompletionRequest
    think_stats: ThinkStripStats = field(default_factory=ThinkStripStats)
    schema_rewrites: list[str] = field(default_factory=list)
    original_response_format: dict[str, Any] | None = None

    @property
    def notes(self) -> list[str]:
        out: list[str] = []
        if self.think_stats.modified:
            out.append(
                f"strip_think_history: removed {self.think_stats.blocks_removed} "
                f"<think> block(s) ({self.think_stats.chars_removed} chars) "
                f"from {self.think_stats.messages_modified} prior assistant turn(s)"
            )
        if self.schema_rewrites:
            out.append(
                f"normalize_oneof_schema: applied {len(self.schema_rewrites)} schema rewrite(s)"
            )
        return out

    def to_metadata(self) -> dict[str, Any] | None:
        if not self.think_stats.modified and not self.schema_rewrites:
            return None
        meta: dict[str, Any] = {}
        if self.think_stats.modified:
            meta["strip_think_history"] = self.think_stats.to_dict()
        if self.schema_rewrites:
            meta["normalize_oneof_schema"] = {
                "rewrites": list(self.schema_rewrites),
            }
        return meta


def apply_request_middleware(
    body: ChatCompletionRequest,
    *,
    strip_think_history: bool = False,
    normalize_oneof: bool = False,
) -> MiddlewareTransformOutcome:
    """Apply configured request middleware without mutating the incoming model."""
    original_fmt = copy.deepcopy(body.response_format) if body.response_format is not None else None
    updates: dict[str, Any] = {}
    think_stats = ThinkStripStats()
    schema_rewrites: list[str] = []

    if strip_think_history:
        raw_msgs = body.to_raw_messages()
        cleaned_msgs, think_stats = strip_think_from_messages(raw_msgs)
        if think_stats.modified:
            updates["messages"] = [MessageModel.model_validate(m) for m in cleaned_msgs]

    if normalize_oneof:
        new_fmt, new_tools, schema_rewrites = normalize_request_schemas(
            body.response_format, body.tools
        )
        if schema_rewrites:
            updates["response_format"] = new_fmt
            updates["tools"] = new_tools

    transformed = body.model_copy(update=updates) if updates else body
    return MiddlewareTransformOutcome(
        body=transformed,
        think_stats=think_stats,
        schema_rewrites=schema_rewrites,
        original_response_format=original_fmt,
    )


__all__ = [
    "MiddlewareTransformOutcome",
    "SchemaNormalizeResult",
    "ThinkStripStats",
    "apply_request_middleware",
    "normalize_oneof_schema",
    "normalize_request_schemas",
    "parse_toggle_header",
    "strip_think_from_messages",
]
