#!/usr/bin/env python3
"""Lab 05: Context Engineering & Agent Harness (Narrow Tool Interface + Mock MCP + Trace).

Zero external dependencies (Python 3.10+ stdlib only, runs on any CPU).
Maps to Chapters 41, 42, 43, and 45 of D2L Extended.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# 1. Strict JSON payload validator (rejects duplicate keys, bool-as-int, extras)
# ---------------------------------------------------------------------------
def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate key")
    return out


class MockMCPServer:
    def __init__(self) -> None:
        self.initialized = False
        self.handbook = {"B17": 317, "B18": 405}
        self.tools = [
            {
                "name": "lookup_edition",
                "description": "Look up cards per set for an edition code (e.g., B17).",
                "required": ["edition"],
            },
            {
                "name": "mul",
                "description": "Multiply two integers in [0, 999].",
                "required": ["a", "b"],
            },
        ]

    def handle_rpc(self, request: dict[str, object]) -> dict[str, object]:
        method = request.get("method")
        req_id = request.get("id")
        if method == "initialize":
            self.initialized = True
            return {"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2025-06-18"}}
        if not self.initialized:
            return {"jsonrpc": "2.0", "id": req_id, "error": "not_initialized"}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.tools}}
        if method == "tools/call":
            params = request.get("params")
            assert isinstance(params, dict)
            raw_payload = params.get("payload")
            return {"jsonrpc": "2.0", "id": req_id, "result": self._dispatch(raw_payload)}
        return {"jsonrpc": "2.0", "id": req_id, "error": "unknown_method"}

    def _dispatch(self, payload: object) -> dict[str, object]:
        if type(payload) is not str or len(payload) > 256:
            return {"ok": False, "error": "size"}
        try:
            call = json.loads(payload, object_pairs_hook=_reject_duplicate_keys)
        except (ValueError, RecursionError):
            return {"ok": False, "error": "syntax"}
        if type(call) is not dict or set(call) != {"name", "arguments"}:
            return {"ok": False, "error": "envelope"}
        name = call["name"]
        args = call["arguments"]
        if type(args) is not dict:
            return {"ok": False, "error": "fields"}
        if name == "lookup_edition":
            if set(args) != {"edition"} or type(args["edition"]) is not str:
                return {"ok": False, "error": "domain"}
            if args["edition"] not in self.handbook:
                return {"ok": False, "error": "not_found"}
            return {"ok": True, "value": self.handbook[args["edition"]]}
        if name == "mul":
            if set(args) != {"a", "b"}:
                return {"ok": False, "error": "fields"}
            for v in args.values():
                if type(v) is not int or not (0 <= v <= 999):
                    return {"ok": False, "error": "domain"}
            return {"ok": True, "value": args["a"] * args["b"]}
        return {"ok": False, "error": "unknown_tool"}


# ---------------------------------------------------------------------------
# 2. Layered Context Manager (immutable L1 prefix + Observation Masking)
# ---------------------------------------------------------------------------
@dataclass
class ContextManager:
    system_prefix: str
    tools_schema: list[dict[str, object]]
    keep_recent_turns: int = 2
    max_obs_chars: int = 40
    turns: list[dict[str, str]] = field(default_factory=list)

    def stable_prefix(self) -> str:
        return json.dumps(
            {"system": self.system_prefix, "tools": self.tools_schema},
            ensure_ascii=False,
            sort_keys=True,
        )

    def prefix_hash(self) -> str:
        return hashlib.sha256(self.stable_prefix().encode("utf-8")).hexdigest()[:12]

    def add_turn(self, role: str, content: str) -> None:
        self.turns.append({"role": role, "content": content})

    def render(self) -> list[dict[str, str]]:
        messages = [{"role": "system", "content": self.stable_prefix()}]
        cutoff = max(0, len(self.turns) - self.keep_recent_turns)
        for i, turn in enumerate(self.turns):
            if i < cutoff and turn["role"] == "tool" and len(turn["content"]) > self.max_obs_chars:
                masked = f"[MASKED_OBS len={len(turn['content'])} head={turn['content'][:16]}...]"
                messages.append({"role": "tool", "content": masked})
            else:
                messages.append(dict(turn))
        return messages


def self_test() -> None:
    server = MockMCPServer()
    # Must initialize before calling tools
    uninit = server.handle_rpc({"jsonrpc": "2.0", "id": 0, "method": "tools/list"})
    assert uninit.get("error") == "not_initialized"

    init_res = server.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_res["result"]["protocolVersion"] == "2025-06-18"
    tools = server.handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]

    # Security / narrow-interface checks
    bad_payloads = [
        ('{"name":"mul","arguments":{"a":3,"a":4,"b":5}}', "syntax"),      # duplicate key
        ('{"name":"mul","arguments":{"a":true,"b":5}}', "domain"),         # bool issubclass int
        ('{"name":"mul","arguments":{"a":1000,"b":2}}', "domain"),         # out of range
        ('{"name":"mul","arguments":{"a":3,"b":4,"c":1}}', "fields"),      # extra field
        ('{"name":"eval","arguments":{"expr":"1+1"}}', "unknown_tool"),    # unapproved tool
    ]
    for payload, exp_err in bad_payloads:
        res = server.handle_rpc({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"payload": payload}})
        assert res["result"]["ok"] is False and res["result"]["error"] == exp_err, (payload, res)

    # Context engineering loop with observation masking + immutable prefix check
    ctx = ContextManager(
        system_prefix="You are a careful assistant. Verify counts with tools.",
        tools_schema=tools,
        keep_recent_turns=2,
        max_obs_chars=40,
    )
    prefix_h0 = ctx.prefix_hash()
    trace: list[dict[str, object]] = []

    scripted_calls = [
        '{"name":"lookup_edition","arguments":{"edition":"B17"}}',
        '{"name":"mul","arguments":{"a":317,"b":28}}',
    ]
    # Add an old verbose tool output to trigger observation masking
    ctx.add_turn("tool", "OLD_VERBOSE_LOG_" + ("x" * 120))
    for step, payload in enumerate(scripted_calls, 1):
        res = server.handle_rpc({"jsonrpc": "2.0", "id": 100 + step, "method": "tools/call", "params": {"payload": payload}})
        assert res["result"]["ok"] is True, res
        obs = json.dumps(res["result"], ensure_ascii=False)
        ctx.add_turn("tool", obs)
        trace.append({"step": step, "payload": payload, "result": res["result"], "prefix_hash": ctx.prefix_hash()})

    rendered = ctx.render()
    assert trace[-1]["result"]["value"] == 8876
    assert ctx.prefix_hash() == prefix_h0
    assert rendered[0]["content"] == ctx.stable_prefix()
    assert rendered[1]["content"].startswith("[MASKED_OBS ")
    assert rendered[-1]["content"] == '{"ok": true, "value": 8876}'

    print("[Lab 05 OK] Context Engineering & Agent Harness (Mock MCP + Narrow Interface)")
    print(f"  Rejected malformed/unsafe tool calls: {len(bad_payloads)}/{len(bad_payloads)}")
    print(f"  Stable L1 prefix hash across turns: {prefix_h0} (unchanged)")
    print(f"  Observation masking applied to old log ({len(ctx.turns[0]['content'])} -> {len(rendered[1]['content'])} chars)")
    print(f"  Final multi-step tool result: 317 * 28 = {trace[-1]['result']['value']} (trace steps={len(trace)})")


if __name__ == "__main__":
    self_test()
