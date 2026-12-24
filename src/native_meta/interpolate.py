#!/usr/bin/env python3
"""Scale a checkpoint's update: ``theta_base + S * (theta_ckpt - theta_base)``.

Computes linear parameter interpolation in float32 per tensor and writes back
in the checkpoint's dtype one shard at a time so host memory stays bounded.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

INDEX = "model.safetensors.index.json"


def _weight_map(directory: Path) -> dict[str, str]:
    index = directory / INDEX
    if index.exists():
        return json.loads(index.read_text())["weight_map"]
    if (directory / "model.safetensors").exists():
        with safe_open(str(directory / "model.safetensors"), framework="pt") as handle:
            return {name: "model.safetensors" for name in handle.keys()}
    raise SystemExit(f"{directory} holds no safetensors weights")


def interpolate(base: Path, ckpt: Path, scale: float, out: Path) -> None:
    base_map, ckpt_map = _weight_map(base), _weight_map(ckpt)
    out.mkdir(parents=True, exist_ok=True)
    handles: dict[str, object] = {}
    missing: list[str] = []
    for shard in sorted(set(ckpt_map.values())):
        tensors = {}
        with safe_open(str(ckpt / shard), framework="pt") as source:
            for name in source.keys():
                value = source.get_tensor(name)
                base_shard = base_map.get(name)
                if base_shard is None or not value.is_floating_point():
                    missing.append(name)
                    tensors[name] = value
                    continue
                if base_shard not in handles:
                    handles[base_shard] = safe_open(str(base / base_shard), framework="pt")
                anchor = handles[base_shard].get_tensor(name).float()
                tensors[name] = (anchor + scale * (value.float() - anchor)).to(value.dtype)
                del anchor
        save_file(tensors, str(out / shard), metadata={"format": "pt"})
        del tensors
    for path in sorted(ckpt.iterdir()):
        if path.is_file() and path.suffix != ".safetensors":
            shutil.copy2(path, out / path.name)
    print(
        json.dumps(
            {
                "out": str(out),
                "scale": scale,
                "shards": len(set(ckpt_map.values())),
                "copied_unchanged": len(missing),
            },
            sort_keys=True,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve() in (args.base.resolve(), args.ckpt.resolve()):
        raise SystemExit("--out must be a new directory")
    with torch.no_grad():
        interpolate(args.base, args.ckpt, args.scale, args.out)


if __name__ == "__main__":
    main()
