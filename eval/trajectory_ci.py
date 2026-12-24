#!/usr/bin/env python3
"""Trajectory-clustered bootstrap confidence interval for deep-position deltas.

Pooled micro-averages over assistant spans in ``[16000,inf)`` are not composed
of independent trials: spans cluster within trajectories, so naive token-level
intervals understate uncertainty. This script reads a per-trajectory evaluation
ledger (``PER_TRAJECTORY.jsonl``) and resamples whole trajectories.

Usage:
    python3 eval/trajectory_ci.py <results-dir>
    python3 eval/trajectory_ci.py --self-check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BUCKET = "[16000,inf)"
SIDE = "side_full_causal_absolute_rope"
BASE = "base_only"
RESAMPLES = 10_000
SEED = 0
LEDGER = "PER_TRAJECTORY.jsonl"


def load_ledger(path: Path) -> list[dict]:
    """Read the ledger, keeping the last record per trajectory index."""
    latest: dict[int, dict] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("kind") not in (
            "swe_factory_position_eval_per_trajectory",
            "position_eval_per_trajectory",
        ):
            raise ValueError(f"unexpected record kind in {path}")
        latest[record["trajectory_index"]] = record
    return [latest[index] for index in sorted(latest)]


def contributions(records: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-trajectory (first-token spans, side correct, base correct)."""
    spans, side, base = [], [], []
    for record in records:
        side_bucket = record["geometries"][SIDE][BUCKET]
        base_bucket = record["geometries"][BASE][BUCKET]
        if side_bucket["first_tokens"] != base_bucket["first_tokens"]:
            raise ValueError("side and base saw different span counts")
        if side_bucket["first_tokens"] == 0:
            continue
        spans.append(side_bucket["first_tokens"])
        side.append(side_bucket["correct_first_tokens"])
        base.append(base_bucket["correct_first_tokens"])
    return np.array(spans), np.array(side), np.array(base)


def summarize(
    spans: np.ndarray,
    side: np.ndarray,
    base: np.ndarray,
    *,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> dict:
    per_trajectory = (side - base) / spans
    generator = np.random.default_rng(seed)
    draws = generator.integers(0, len(spans), size=(resamples, len(spans)))
    pooled = (side[draws].sum(1) - base[draws].sum(1)) / spans[draws].sum(1)
    means = per_trajectory[draws].mean(1)
    return {
        "geometry": SIDE,
        "position_bucket": BUCKET,
        "metric": "assistant_span_first_token_accuracy_delta_side_minus_base",
        "contributing_trajectories": int(len(spans)),
        "contributing_spans": int(spans.sum()),
        "pooled_micro_average_delta": float(
            (side.sum() - base.sum()) / spans.sum()
        ),
        "per_trajectory_delta_mean": float(per_trajectory.mean()),
        "per_trajectory_delta_median": float(np.median(per_trajectory)),
        "bootstrap": {
            "resamples": resamples,
            "seed": seed,
            "cluster": "trajectory",
            "pooled_micro_average_ci95": [
                float(value) for value in np.percentile(pooled, [2.5, 97.5])
            ],
            "per_trajectory_mean_ci95": [
                float(value) for value in np.percentile(means, [2.5, 97.5])
            ],
        },
    }


def _self_check() -> None:
    """Two trajectories with exact hand-checkable counts."""
    spans = np.array([2, 2])
    side = np.array([2, 1])
    base = np.array([0, 1])
    result = summarize(spans, side, base)
    assert result["contributing_trajectories"] == 2
    assert result["pooled_micro_average_delta"] == 0.5
    assert result["per_trajectory_delta_mean"] == 0.5
    low, high = result["bootstrap"]["pooled_micro_average_ci95"]
    assert 0.0 <= low <= 0.5 <= high <= 1.0, result
    assert summarize(spans, side, base) == result, "bootstrap is not seeded"
    print("self-check ok")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", nargs="?", type=Path)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)
    if args.self_check:
        _self_check()
        return 0
    if args.results_dir is None:
        parser.error("provide results_dir or pass --self-check")
    ledger = args.results_dir / LEDGER
    if not ledger.is_file():
        raise SystemExit(
            f"{ledger} is missing: supply a results directory containing {LEDGER}."
        )
    print(json.dumps(summarize(*contributions(load_ledger(ledger))), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
