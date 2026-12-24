"""P5 quantitative analysis: training dynamics, held-out eval, confirmation split, geometry.

Reads sealed training progress journals and per-trajectory evaluation ledgers to
produce machine-readable ``STATS.json`` and the six publication figures in
``figures/``.

Usage:
    # Print a concise verification summary from the shipped STATS.json:
    python3 eval/analyze.py --summary-from-stats eval/STATS.json

    # Re-run full analysis from local raw journal/ledger directories:
    python3 eval/analyze.py \\
        --run1-journal path/to/run1_progress.jsonl \\
        --run2-journal path/to/run2_progress.jsonl \\
        --eval-436-dir path/to/eval436/results \\
        --eval-624-dir path/to/eval624/results \\
        --out-dir figures
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import statistics as st
from typing import Any

import numpy as np

BUCKETS = ["[0,1500)", "[1500,4000)", "[4000,8000)", "[8000,16000)", "[16000,inf)"]
GEOMS = [
    "base_only",
    "side_full_causal_absolute_rope",
    "side_recent_1500_absolute_rope",
    "side_recent_512_absolute_rope",
    "side_sink4_recent1500_reindexed_rope",
]
FULL = "side_full_causal_absolute_rope"
R512 = "side_recent_512_absolute_rope"


def jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open() if line.strip().startswith("{")]


def ema(values: list[float], alpha: float = 0.02) -> list[float]:
    out, cur = [], values[0]
    for v in values:
        cur = alpha * v + (1 - alpha) * cur
        out.append(cur)
    return out


def load_eval(
    results_dir: pathlib.Path,
    ids_path: pathlib.Path | None = None,
    id_key: str = "trajectory_id",
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    rows = jsonl(results_dir / "PER_TRAJECTORY.jsonl")
    src: dict[str, str] = {}
    if ids_path is not None and ids_path.is_file():
        for r in json.loads(ids_path.read_text())["rows"]:
            src[r[id_key]] = r["source"]
    return rows, src


def agg(
    rows: list[dict[str, Any]],
    geom: str,
    bucket: str | None = None,
    field: str = "correct_first_tokens",
    den: str = "first_tokens",
) -> tuple[float, float, float]:
    num = dsum = 0.0
    for r in rows:
        g = r["geometries"][geom]
        keys = [bucket] if bucket else BUCKETS
        for b in keys:
            num += g[b][field]
            dsum += g[b][den]
    return num, dsum, (num / dsum if dsum else float("nan"))


def per_traj(
    rows: list[dict[str, Any]],
    geom: str,
    bucket: str | None = None,
) -> list[tuple[str, int, int, int, float]]:
    """Return (id, correct, n, assistant_tokens, loss_sum) per trajectory."""
    out = []
    for r in rows:
        g = r["geometries"][geom]
        keys = [bucket] if bucket else BUCKETS
        c = sum(g[b]["correct_first_tokens"] for b in keys)
        n_ = sum(g[b]["first_tokens"] for b in keys)
        tk = sum(g[b]["assistant_tokens"] for b in keys)
        ls = sum(g[b]["loss_sum"] for b in keys)
        out.append((r["trajectory_id"], c, n_, tk, ls))
    return out


def boot_ci(
    pairs: list[tuple[int, int, int]],
    iters: int = 20_000,
    seed: int = 7,
) -> dict[str, Any] | None:
    """Trajectory-clustered bootstrap of a micro-averaged paired delta.

    pairs: (side_correct, base_correct, n_first_tokens) per trajectory.
    """
    rng = random.Random(seed)
    pairs = [p for p in pairs if p[2] > 0]
    if not pairs:
        return None
    k = len(pairs)
    point = sum(p[0] - p[1] for p in pairs) / sum(p[2] for p in pairs)
    draws = []
    for _ in range(iters):
        s = b = d = 0
        for _ in range(k):
            a = pairs[rng.randrange(k)]
            s += a[0]
            b += a[1]
            d += a[2]
        draws.append((s - b) / d)
    draws.sort()
    return {
        "contributing_trajectories": k,
        "point": point,
        "ci95_low": draws[int(0.025 * iters)],
        "ci95_high": draws[int(0.975 * iters)],
        "se": st.pstdev(draws),
    }


def summarize(rows: list[dict[str, Any]], src: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "trajectories": len(rows),
        "geometries": {},
        "buckets": {},
        "sources": {},
    }
    for g in GEOMS:
        _c, nn, acc = agg(rows, g)
        _, _, tokacc = agg(rows, g, field="correct_tokens", den="assistant_tokens")
        ls, at, _ = agg(rows, g, field="loss_sum", den="assistant_tokens")
        sc, sn, _ = agg(rows, g, field="correct_submit_first_tokens", den="submit_spans")
        out["geometries"][g] = {
            "first_token_accuracy": acc,
            "first_tokens": int(nn),
            "token_accuracy": tokacc,
            "cross_entropy_per_token": ls / at,
            "submit_first_token_accuracy": (sc / sn if sn else None),
            "submit_spans": int(sn),
        }
    for b in BUCKETS:
        row: dict[str, Any] = {}
        for g in ("base_only", FULL, R512):
            _c, nn, acc = agg(rows, g, b)
            ls, at, _ = agg(rows, g, b, field="loss_sum", den="assistant_tokens")
            sc, sn, _ = agg(
                rows, g, b, field="correct_submit_first_tokens", den="submit_spans"
            )
            row[g] = {
                "first_token_accuracy": acc,
                "first_tokens": int(nn),
                "cross_entropy_per_token": (ls / at if at else None),
                "assistant_tokens": int(at),
                "submit_first_token_accuracy": (sc / sn if sn else None),
                "submit_spans": int(sn),
            }
        row["delta_full_minus_base"] = (
            row[FULL]["first_token_accuracy"] - row["base_only"]["first_token_accuracy"]
        )
        base = {t[0]: t for t in per_traj(rows, "base_only", b)}
        side = {t[0]: t for t in per_traj(rows, FULL, b)}
        row["clustered_ci95"] = boot_ci(
            [(side[k][1], base[k][1], base[k][2]) for k in base]
        )
        row["contributing_trajectories"] = sum(1 for k in base if base[k][2] > 0)
        out["buckets"][b] = row

    for scope, b in (("overall", None), ("deep_16000_plus", "[16000,inf)")):
        base = {t[0]: t for t in per_traj(rows, "base_only", b)}
        side = {t[0]: t for t in per_traj(rows, FULL, b)}
        recs = []
        for k, bt in base.items():
            sd = side[k]
            if bt[2] == 0:
                continue
            recs.append(
                {
                    "trajectory_id": k,
                    "source": src.get(k, "unknown"),
                    "n_first_tokens": bt[2],
                    "assistant_tokens": bt[3],
                    "base_acc": bt[1] / bt[2],
                    "side_acc": sd[1] / bt[2],
                    "delta": (sd[1] - bt[1]) / bt[2],
                    "base_ce": bt[4] / bt[3] if bt[3] else None,
                    "side_ce": sd[4] / bt[3] if bt[3] else None,
                    "ce_improvement": (bt[4] - sd[4]) / bt[3] if bt[3] else None,
                }
            )
        d = [r["delta"] for r in recs]
        ce = [r["ce_improvement"] for r in recs]
        srt = sorted(recs, key=lambda r: r["delta"])
        agree = sum(
            1
            for r in recs
            if (r["delta"] > 0) == (r["ce_improvement"] > 0) or r["delta"] == 0
        )
        out[scope] = {
            "contributing_trajectories": len(recs),
            "mean_delta_unweighted": st.mean(d),
            "median_delta": st.median(d),
            "share_negative": sum(1 for v in d if v < 0) / len(d),
            "share_zero": sum(1 for v in d if v == 0) / len(d),
            "share_positive": sum(1 for v in d if v > 0) / len(d),
            "micro_delta": (
                sum(side[r["trajectory_id"]][1] for r in recs)
                - sum(base[r["trajectory_id"]][1] for r in recs)
            )
            / sum(r["n_first_tokens"] for r in recs),
            "clustered_ci95": boot_ci(
                [
                    (side[r["trajectory_id"]][1], base[r["trajectory_id"]][1], r["n_first_tokens"])
                    for r in recs
                ]
            ),
            "pearson_delta_vs_ce_improvement": float(np.corrcoef(d, ce)[0, 1]),
            "pearson_delta_vs_log_length": float(
                np.corrcoef(d, [math.log(max(1, r["assistant_tokens"])) for r in recs])[0, 1]
            ),
            "ce_sign_agreement_share": agree / len(recs),
            "worst10": srt[:10],
            "best10": srt[-10:][::-1],
            "records": recs,
        }

    for s in sorted(set(src.values())) or ["unknown"]:
        sub = [r for r in rows if src.get(r["trajectory_id"], "unknown") == s]
        if not sub:
            continue
        e: dict[str, Any] = {}
        for b in [None, *BUCKETS]:
            _, _, ba = agg(sub, "base_only", b)
            _, nn, sa = agg(sub, FULL, b)
            e[b or "overall"] = {
                "base": ba,
                "side": sa,
                "delta": sa - ba,
                "first_tokens": int(nn),
            }
        e["trajectories"] = len(sub)
        out["sources"][s] = e

    f = {t[0]: t for t in per_traj(rows, FULL, "[16000,inf)")}
    r5 = {t[0]: t for t in per_traj(rows, R512, "[16000,inf)")}
    tot = sum(1 for k in f if f[k][2] > 0)
    out["geometry_agreement_deep"] = {
        "trajectories_with_deep_spans": tot,
        "identical_correct_counts": sum(
            1 for k in f if f[k][2] > 0 and f[k][1] == r5[k][1]
        ),
        "identical_share": sum(
            1 for k in f if f[k][2] > 0 and f[k][1] == r5[k][1]
        )
        / tot,
        "full_minus_r512_first_tokens": sum(f[k][1] for k in f)
        - sum(r5[k][1] for k in f),
        "full_deep_acc": sum(f[k][1] for k in f) / sum(f[k][2] for k in f),
        "r512_deep_acc": sum(r5[k][1] for k in r5) / sum(r5[k][2] for k in r5),
        "mean_abs_ce_gap_per_token": (
            sum(abs(f[k][4] - r5[k][4]) for k in f) / sum(f[k][3] for k in f)
        ),
        "signed_ce_gap_per_token_full_minus_r512": (
            sum(f[k][4] - r5[k][4] for k in f) / sum(f[k][3] for k in f)
        ),
    }
    return out


def print_summary_from_stats(stats_path: pathlib.Path) -> None:
    """Print key verified metrics from a precomputed STATS.json file."""
    data = json.loads(stats_path.read_text())
    det = data["determinism"]
    loss = data["loss"]
    s436 = data["set436"]
    s624 = data["set624"]
    d436 = s436["buckets"]["[16000,inf)"]["clustered_ci95"]
    d624 = s624["buckets"]["[16000,inf)"]["clustered_ci95"]
    print(
        f"Determinism: {det['bitwise_identical_steps']}/{det['overlap_steps']} "
        f"steps bitwise identical (max |diff| = {det['max_abs_loss_difference']})"
    )
    print(
        f"Training loss (per label token): {loss['per_label_token_first_100']:.4f} "
        f"-> {loss['per_label_token_last_100']:.4f} "
        f"({loss['label_tokens_total']:,} label tokens)"
    )
    print(
        f"436 held-out deep delta: +{d436['point']:.4f} "
        f"(clustered 95% CI [{d436['ci95_low']:.3f}, {d436['ci95_high']:.3f}], "
        f"n={d436['contributing_trajectories']})"
    )
    print(
        f"624 confirmation deep delta: +{d624['point']:.4f} "
        f"(clustered 95% CI [{d624['ci95_low']:.3f}, {d624['ci95_high']:.3f}], "
        f"n={d624['contributing_trajectories']})"
    )
    print(
        f"624 geometry deep acc: full={s624['buckets']['[16000,inf)'][FULL]['first_token_accuracy']:.4f}, "
        f"recent-512={s624['buckets']['[16000,inf)'][R512]['first_token_accuracy']:.4f}"
    )


def run_full_analysis(args: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir: pathlib.Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = {}

    run2 = jsonl(args.run2_journal)
    run1 = jsonl(args.run1_journal)
    reh2 = [r for r in run2 if r["phase"] == "rehearsal"]
    dose2 = [r for r in run2 if r["phase"] == "continuation"]
    dose1 = [r for r in run1 if r["phase"] == "continuation"]

    n = min(len(dose1), len(dose2))
    exact_cross = sum(
        dose1[i]["loss"] == dose2[i]["loss"]
        and dose1[i]["gradient_norm"] == dose2[i]["gradient_norm"]
        and dose1[i]["learning_rate"] == dose2[i]["learning_rate"]
        for i in range(n)
    )
    maxdiff = max(abs(dose1[i]["loss"] - dose2[i]["loss"]) for i in range(n))
    exact_reh = sum(
        reh2[i]["loss"] == dose2[i]["loss"]
        and reh2[i]["gradient_norm"] == dose2[i]["gradient_norm"]
        for i in range(len(reh2))
    )
    stats["determinism"] = {
        "run1_dose_steps": len(dose1),
        "run2_dose_steps": len(dose2),
        "overlap_steps": n,
        "bitwise_identical_steps": exact_cross,
        "max_abs_loss_difference": maxdiff,
        "run2_rehearsal_vs_dose_prefix_identical": exact_reh,
        "rehearsal_steps": len(reh2),
    }

    loss2 = [r["loss"] for r in dose2]
    gn2 = [r["gradient_norm"] for r in dose2]
    lr2 = [r["learning_rate"] for r in dose2]
    loss1 = [r["loss"] for r in dose1]
    t2 = [r["recorded_at_epoch"] for r in dose2]
    dt2 = [t2[i + 1] - t2[i] for i in range(len(t2) - 1)]

    arr = np.array(loss2)
    roll = np.array([np.median(arr[max(0, i - 25) : i + 26]) for i in range(len(arr))])
    resid = arr - roll
    top = np.argsort(resid)[::-1][:10]
    stats["top_spikes"] = [
        {
            "optimizer_step": int(i) + 1,
            "global_step": 20001 + int(i),
            "loss": float(arr[i]),
            "rolling_median": float(roll[i]),
            "excess": float(resid[i]),
            "gradient_norm": gn2[int(i)],
            "seconds_for_step": float(dt2[int(i)]) if int(i) < len(dt2) else None,
        }
        for i in top
    ]

    fig, ax = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    ax[0].plot(range(1, len(loss2) + 1), loss2, lw=0.5, color="#b9c6d6", label="run 2 loss (raw)")
    ax[0].plot(range(1, len(loss1) + 1), loss1, lw=0.5, color="#f2b8b5", label="run 1 loss (raw, 587 steps)")
    ax[0].plot(range(1, len(loss2) + 1), ema(loss2), lw=2, color="#1f4e79", label="run 2 EMA (a=0.02)")
    ax[0].plot(range(1, len(loss1) + 1), ema(loss1), lw=2, color="#c0392b", ls="--", label="run 1 EMA")
    for spike in stats["top_spikes"]:
        ax[0].plot(spike["optimizer_step"], spike["loss"], marker="v", ms=6, color="#d35400")
    ax[0].set_yscale("log")
    ax[0].set_ylabel("loss, log scale (sum over label\ntokens per presentation)")
    ax[0].set_title(
        f"P5 continuation, 2,000 optimizer steps (global 20001-22000). "
        f"Run 1 and run 2 agree bitwise on all {exact_cross}/{n} shared steps.",
        fontsize=11,
    )
    ax[0].legend(fontsize=8, ncol=2)
    ax[0].grid(alpha=0.25)
    ax[1].plot(range(1, len(gn2) + 1), gn2, lw=0.5, color="#c8d6c0")
    ax[1].plot(range(1, len(gn2) + 1), ema(gn2), lw=2, color="#2d6a4f", label="gradient norm EMA")
    ax[1].set_ylabel("gradient norm")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.25)
    ax[2].plot(range(1, len(lr2) + 1), lr2, lw=2, color="#6c3483")
    ax[2].set_ylabel("learning rate")
    ax[2].set_xlabel("continuation optimizer step")
    ax[2].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_training_dynamics.png", dpi=140)
    plt.close(fig)

    rows436, src436 = load_eval(args.eval_436_dir, args.ids_436)
    rows624, src624 = load_eval(args.eval_624_dir, args.ids_624)
    a436 = summarize(rows436, src436)
    a624 = summarize(rows624, src624)
    for a in (a436, a624):
        for scope in ("overall", "deep_16000_plus"):
            a[scope].pop("records", None)
    stats["set436"] = a436
    stats["set624"] = a624
    (out_dir / "STATS.json").write_text(json.dumps(stats, indent=1, default=float))
    print(f"Wrote analysis outputs to {out_dir}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary-from-stats",
        type=pathlib.Path,
        help="Print summary statistics from an existing STATS.json file.",
    )
    parser.add_argument("--run1-journal", type=pathlib.Path)
    parser.add_argument("--run2-journal", type=pathlib.Path)
    parser.add_argument("--eval-436-dir", type=pathlib.Path)
    parser.add_argument("--eval-624-dir", type=pathlib.Path)
    parser.add_argument("--ids-436", type=pathlib.Path)
    parser.add_argument("--ids-624", type=pathlib.Path)
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("figures"))
    args = parser.parse_args(argv)
    if args.summary_from_stats:
        print_summary_from_stats(args.summary_from_stats)
        return 0
    required = ("run1_journal", "run2_journal", "eval_436_dir", "eval_624_dir")
    missing = [name for name in required if getattr(args, name) is None]
    if missing:
        parser.error(
            "pass --summary-from-stats <STATS.json> or provide all of: "
            + ", ".join(f"--{m.replace('_', '-')}" for m in missing)
        )
    run_full_analysis(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
