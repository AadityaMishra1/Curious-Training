#!/usr/bin/env python3
"""Measure how much of the native-meta gradient is the second-order term.

For each of the first N units of a training plan, differentiates the same
bilevel meta-objective from identical weights twice: once exactly
(``create_graph=True``, flowing through the inner step's gradient) and once
first-order (``create_graph=False``, treating the inner gradient as constant).

Usage:
  python3 -m native_meta.second_order_probe --checkpoint path/to/model \\
      --manifest path/to/manifest.json --units 8 --alpha 0.03 --lam 1.0

Precision note: the backbone is bf16 (relative quantization floor near 4e-3),
while the fast block is float32 (``prepare_fast_block``), keeping the fast-block
comparison clean.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from . import train
from .meta import _meta_objective_impl, fast_block_params, load_checkpoint, meta_objective

PLAN_SEED = 20260917
RETENTION_EXAMPLES = 1


def _fast_parameter_ids(model: torch.nn.Module) -> set[int]:
    return {id(parameter) for parameter in fast_block_params(model).values()}


def _capture(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }


class _Accumulator:
    """Streaming float64 norms, difference norm, and dot product."""

    def __init__(self) -> None:
        self.full = self.first_order = self.difference = self.dot = 0.0

    def add(self, full: torch.Tensor, first_order: torch.Tensor) -> None:
        a = full.float()
        b = first_order.float()
        self.full += float(torch.sum(a * a))
        self.first_order += float(torch.sum(b * b))
        self.dot += float(torch.sum(a * b))
        difference = a - b
        self.difference += float(torch.sum(difference * difference))

    def report(self, prefix: str) -> dict[str, float]:
        norm_full = self.full**0.5
        norm_first_order = self.first_order**0.5
        scale = norm_full * norm_first_order
        return {
            f"{prefix}_rel_diff": self.difference**0.5 / norm_first_order if norm_first_order else float("nan"),
            f"{prefix}_cosine": self.dot / scale if scale else float("nan"),
            f"{prefix}_norm_full": norm_full,
            f"{prefix}_norm_fo": norm_first_order,
        }


def _compare(
    model: torch.nn.Module, full: dict[str, torch.Tensor], fast_ids: set[int]
) -> dict[str, float]:
    backbone, fast = _Accumulator(), _Accumulator()
    for name, parameter in model.named_parameters():
        if parameter.grad is None or name not in full:
            continue
        (fast if id(parameter) in fast_ids else backbone).add(full[name], parameter.grad.detach())
    return {**backbone.report("psi"), **fast.report("fast")}


def _mean(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = [key for key, value in rows[0].items() if isinstance(value, float)]
    return {key: sum(row[key] for row in rows) / len(rows) for key in keys}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--units", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=0.03)
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--inner-steps", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.units < 1 or args.inner_steps < 1:
        raise SystemExit("--units and --inner-steps must be positive")
    torch.manual_seed(PLAN_SEED)
    manifest = train._read_manifest(args.manifest)
    plan = train._plan(
        manifest,
        1,
        RETENTION_EXAMPLES,
        PLAN_SEED,
        train._retention_pool(manifest, None),
    )[: args.units]
    if not plan:
        raise SystemExit("plan is empty")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_checkpoint(args.checkpoint, torch.bfloat16, device)
    model.train()
    model.config.use_cache = False
    if device.type == "cuda":
        train._configure_checkpointing(model)
    fast_ids = _fast_parameter_ids(model)

    rows: list[dict[str, float]] = []
    for item in plan:
        tensors, _ = train._unit_tensors(args.manifest, manifest, item, device)
        model.zero_grad(set_to_none=True)
        exact, diagnostics = meta_objective(model, tensors, args.alpha, args.lam, args.inner_steps)
        exact.backward()
        full = _capture(model)

        model.zero_grad(set_to_none=True)
        first_order, first_order_diagnostics = _meta_objective_impl(
            model,
            tensors,
            args.alpha,
            args.lam,
            args.inner_steps,
            create_graph=False,
            detach_support_features=False,
        )
        first_order.backward()
        row = {
            "unit": item["unit"]["id"],
            **_compare(model, full, fast_ids),
            "loss_S_before": diagnostics["loss_S_before"],
            "loss_S_after_inner": diagnostics["loss_S_after_inner"],
            "alpha_used_full": diagnostics["inner_alpha_used"],
            "alpha_used_fo": first_order_diagnostics["inner_alpha_used"],
        }
        row["alpha_mismatch"] = row["alpha_used_full"] != row["alpha_used_fo"]
        del full
        model.zero_grad(set_to_none=True)
        rows.append(row)
        print("SECOND_ORDER " + json.dumps(row, sort_keys=True), flush=True)

    print(
        "SECOND_ORDER_MEAN "
        + json.dumps(
            {
                "units": len(rows),
                "alpha_mismatches": sum(1 for row in rows if row["alpha_mismatch"]),
                **_mean(rows),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
