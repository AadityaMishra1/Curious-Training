#!/usr/bin/env python3
"""Compare Hugging Face and vLLM prompt-token log probabilities."""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import torch

from .meta import load_checkpoint
from .train import _tiny_model

PROMPTS = (
    "Name one invariant a regression test should protect.",
    "A training loss becomes NaN after one optimizer step. Give the first diagnostic.",
    "Explain why a held-out query must not affect a support adaptation update.",
)


def _hf_logprobs(model, input_ids: torch.Tensor) -> list[float]:
    device = next(model.parameters()).device
    with torch.no_grad():
        logits = model(input_ids=input_ids.to(device), use_cache=False).logits[:, :-1].float()
        values = logits.log_softmax(-1).gather(-1, input_ids[:, 1:].to(device).unsqueeze(-1))
    return values.squeeze(0).squeeze(-1).cpu().tolist()


def _post(endpoint: str, api_key: str, payload: dict) -> dict:
    base = endpoint.rstrip("/")
    url = base + "/completions" if base.endswith("/v1") else base + "/v1/completions"
    request = urllib.request.Request(
        url,
        json.dumps(payload).encode(),
        {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.load(response)


def _vllm_prompt_logprobs(response: dict, expected_ids: list[int]) -> list[float]:
    choice = response["choices"][0]
    server_ids = choice.get("prompt_token_ids")
    if server_ids != expected_ids:
        raise ValueError(f"tokenization differs: HF={expected_ids} vLLM={server_ids}")
    rows = choice["prompt_logprobs"]
    values: list[float] = []
    for position, token_id in enumerate(expected_ids[1:], start=1):
        row = rows[position]
        entry = row.get(str(token_id)) if isinstance(row, dict) else None
        if entry is None and isinstance(row, dict):
            entry = row.get(token_id)
        if entry is None:
            raise ValueError(f"vLLM omitted prompt token {token_id} at position {position}")
        values.append(float(entry["logprob"] if isinstance(entry, dict) else entry))
    return values


def _self_test() -> None:
    torch.manual_seed(0)
    model = _tiny_model().eval()
    sequences = ([1, 2, 3, 4], [4, 9, 16, 25, 36], [3, 1, 4, 1, 5, 9])
    maximum = 0.0
    for sequence in sequences:
        ids = torch.tensor([sequence], dtype=torch.long)
        left, right = _hf_logprobs(model, ids), _hf_logprobs(model, ids.clone())
        maximum = max(maximum, max(abs(a - b) for a, b in zip(left, right, strict=True)))
    print(f"self-test HF-vs-HF max_abs_diff={maximum:.3e}")
    assert maximum == 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--endpoint")
    parser.add_argument("--api-key")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        _self_test()
        return
    if not all((args.checkpoint, args.endpoint, args.api_key)):
        parser.error("--checkpoint, --endpoint, and --api-key are required without --self-test")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    model = load_checkpoint(args.checkpoint, torch.bfloat16, "cpu").eval()
    maximum = 0.0
    for prompt in PROMPTS:
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)["input_ids"]
        hf_values = _hf_logprobs(model, encoded)
        response = _post(
            args.endpoint,
            args.api_key,
            {
                "model": "native",
                "prompt": prompt,
                "max_tokens": 1,
                "temperature": 0,
                "prompt_logprobs": 1,
                "return_token_ids": True,
            },
        )
        vllm_values = _vllm_prompt_logprobs(response, encoded[0].tolist())
        difference = max(abs(a - b) for a, b in zip(hf_values, vllm_values, strict=True))
        maximum = max(maximum, difference)
        print(f"prompt={prompt!r} max_abs_diff={difference:.6g}")
    print(f"overall max_abs_diff={maximum:.6g}")


if __name__ == "__main__":
    main()
