#!/usr/bin/env python3
"""Carry final-MLP SGD adaptation forward and save a merged checkpoint."""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from .meta import fast_adapt, fast_block_params, load_checkpoint, save_checkpoint
from .train import _load_example, _read_manifest


def _parity_child(checkpoint: Path, payload_path: Path, dtype: str, device: str) -> None:
    payload = torch.load(payload_path, map_location="cpu", weights_only=True)
    model = load_checkpoint(checkpoint, getattr(torch, dtype), device).eval()
    input_ids = payload["input_ids"].to(device)
    with torch.no_grad():
        logits = model(input_ids=input_ids, use_cache=False).logits.cpu()
    if not torch.equal(logits, payload["logits"]):
        delta = (logits.float() - payload["logits"].float()).abs().max().item()
        raise SystemExit(f"fresh-process reload parity failed: max_abs_diff={delta}")
    print("fresh-process reload parity: exact")


def _probe_ids(tokenizer, device: torch.device) -> torch.Tensor:
    """Token ids for the reload-parity probe prompt."""
    if tokenizer is None:
        return torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device=device)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "State one invariant checked during adaptation."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if not isinstance(prompt, str):
        raise TypeError(
            f"apply_chat_template(tokenize=False) returned {type(prompt).__name__}, expected str"
        )
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
    return encoded.to(device=device, dtype=torch.long)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--examples", nargs="+", required=True)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--inner-steps", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    manifest = _read_manifest(args.manifest)
    example_ids = manifest["adapt_support"] if args.examples == ["adapt_support"] else args.examples
    unknown = [example_id for example_id in example_ids if example_id not in manifest["examples"]]
    if unknown:
        raise SystemExit(f"unknown adaptation examples: {unknown}")
    device = torch.device("cpu" if args.dry_run else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.float32 if args.dry_run else torch.bfloat16
    model = load_checkpoint(args.checkpoint, dtype, device).eval()
    model.config.use_cache = False
    examples = [
        _load_example(
            args.manifest,
            manifest,
            example_id,
            manifest["caps"]["support_tokens"],
            device,
        )
        for example_id in example_ids
    ]
    results = fast_adapt(model, examples, args.alpha, args.inner_steps)
    log = [
        {"example_id": example_id, **result}
        for example_id, result in zip(example_ids, results, strict=True)
    ]

    tokenizer = None
    if not args.dry_run:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    save_checkpoint(model, args.out, tokenizer)
    (args.out / "adapt_log.json").write_text(json.dumps(log, indent=2) + "\n")
    if dtype == torch.bfloat16:
        with torch.no_grad():
            for parameter in fast_block_params(model).values():
                parameter.copy_(parameter.bfloat16().float())

    input_ids = _probe_ids(tokenizer, device)
    with torch.no_grad():
        reference = model(input_ids=input_ids, use_cache=False).logits.cpu()

    parity_device = device.type
    dtype_name = str(next(model.parameters()).dtype).removeprefix("torch.")
    payload = {"input_ids": input_ids.cpu(), "logits": reference}
    del examples, input_ids, reference, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    with tempfile.TemporaryDirectory() as temporary:
        payload_path = Path(temporary) / "parity.pt"
        torch.save(payload, payload_path)
        command = [
            sys.executable,
            "-m",
            "native_meta.adapt",
            "--parity-child",
            str(args.out.resolve()),
            str(payload_path),
            dtype_name,
            parity_device,
        ]
        result = subprocess.run(command, text=True, capture_output=True)
        print(result.stdout, end="")
        if result.returncode:
            detail = result.stderr.strip() or f"parity subprocess exited {result.returncode}"
            raise SystemExit(f"{detail}\nadapted checkpoint kept at {args.out}")
    print(f"saved adapted checkpoint to {args.out}")


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "--parity-child":
        _parity_child(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5])
    else:
        main()
