#!/usr/bin/env python3
"""Refuse a served checkpoint that has stopped emitting tool calls.

Samples `n` agentic chat completions against an OpenAI-compatible serving
endpoint and verifies the checkpoint still emits structured `bash` tool calls
rather than collapsing into prose.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a bash command",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The bash command to execute"}
            },
            "required": ["command"],
        },
    },
}

PROMPT = (
    "You are working in the repository at /testbed. The test "
    "tests/test_utils.py::test_parse fails. Run it and show me the failure."
)


def _request(url: str, body: dict[str, Any], api_key: str, timeout: float = 120.0) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers=headers,
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def probe(api_base: str, api_key: str, n: int = 10, model: str = "native") -> dict[str, Any]:
    """Sample `n` agentic replies and count how many invoke the bash tool."""
    url = f"{api_base.rstrip('/')}/chat/completions"
    samples = []
    for seed in range(n):
        body = {
            "model": model,
            "messages": [{"role": "user", "content": PROMPT}],
            "tools": [BASH_TOOL],
            "temperature": 0.7,
            "top_p": 0.8,
            "max_tokens": 300,
            "seed": seed,
        }
        try:
            payload = _request(url, body, api_key)
            message = (payload.get("choices") or [{}])[0].get("message") or {}
            calls = message.get("tool_calls") or []
            samples.append(
                {
                    "seed": seed,
                    "tool_calls": len(calls),
                    "names": [call.get("function", {}).get("name") for call in calls],
                    "content": (message.get("content") or "")[:200],
                }
            )
        except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError) as failure:
            samples.append({"seed": seed, "tool_calls": 0, "error": f"{type(failure).__name__}: {failure}"})
    return {
        "tool_calls": sum(1 for sample in samples if sample["tool_calls"]),
        "n": n,
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-base", default=os.environ.get("NATIVE_API_BASE", ""))
    parser.add_argument("--api-key", default=os.environ.get("NATIVE_API_KEY", ""))
    parser.add_argument("--model", default="native")
    parser.add_argument("-n", type=int, default=10)
    parser.add_argument("--threshold", type=int, default=9, help="smallest passing tool-call count")
    parser.add_argument("--out", type=Path, help="where to record the probe result")
    args = parser.parse_args()
    if not args.api_base:
        raise SystemExit("--api-base or NATIVE_API_BASE must name the served endpoint")

    result = probe(args.api_base, args.api_key, args.n, args.model) | {"threshold": args.threshold}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"probe: {result['tool_calls']}/{result['n']} replies called the bash tool")
    if result["tool_calls"] < args.threshold:
        for sample in result["samples"]:
            if not sample["tool_calls"]:
                print(f"probe: seed {sample['seed']} {sample.get('error') or sample['content']!r}")
        raise SystemExit(
            f"the served model called the bash tool in {result['tool_calls']} of {result['n']} "
            f"replies, under the threshold of {args.threshold}"
        )


if __name__ == "__main__":
    main()
