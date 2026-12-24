#!/usr/bin/env python3
"""In-process drift and exam-likelihood reads against the frozen base model.

Both reads execute at the persistent weights (no inner step), with the fast
block rounded to bfloat16 to match served inference:

* held-out drift: mean KL(p_ref || p_model) over all target tokens and over
  the first ``DECISION_TOKENS`` tokens of each assistant turn;
* exam likelihood: single-forward next-token logit margin on A/B exam prompts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from .meta import bf16_fast_block, kl_to_reference, window_example

DECISION_TOKENS = 8


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _example(record: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.tensor(record["input_ids"], dtype=torch.long, device=device),
        "loss_mask": torch.tensor(record["loss_mask"], dtype=torch.long, device=device),
    }


def _decision_mask(mask: torch.Tensor, first: int = DECISION_TOKENS) -> torch.Tensor:
    """True at the first ``first`` trained tokens of each assistant turn."""
    keep = torch.zeros_like(mask, dtype=torch.bool)
    run = 0
    for index, value in enumerate(mask.tolist()):
        run = run + 1 if value else 0
        if value and run <= first:
            keep[index] = True
    return keep


def heldout_drift(
    model: torch.nn.Module,
    reference: torch.nn.Module,
    records: list[dict[str, Any]],
    window: int | None,
    device: torch.device,
) -> dict[str, Any]:
    """Mean ``KL(p_ref || p_model)`` on held-out trajectories, up to two windows each."""
    totals = {"drift": [0.0, 0], "decision": [0.0, 0]}
    for record in records:
        example = _example(record, device)
        length = int(example["input_ids"].numel())
        starts = sorted({0, max(0, length - window)}) if window else [0]
        for start in starts:
            windowed = window_example(example, window, start)
            mask = windowed["loss_mask"].reshape(-1)[1:]
            kept = (mask == 1).nonzero(as_tuple=True)[0]
            if kept.numel() == 0:
                continue
            values = kl_to_reference(model, reference, windowed, per_position=True)
            decision = _decision_mask(mask)[kept]
            totals["drift"][0] += float(values.sum())
            totals["drift"][1] += int(values.numel())
            totals["decision"][0] += float(values[decision].sum())
            totals["decision"][1] += int(decision.sum())
    return {
        "drift_kl": totals["drift"][0] / totals["drift"][1] if totals["drift"][1] else None,
        "decision_kl": totals["decision"][0] / totals["decision"][1] if totals["decision"][1] else None,
        "drift_tokens": totals["drift"][1],
        "decision_tokens": totals["decision"][1],
    }


def answer_ids(tokenizer) -> tuple[dict[str, int], list[str]]:
    """Return single token ids for ' A' and ' B' (or their first token with notes)."""
    ids: dict[str, int] = {}
    notes: list[str] = []
    for letter in ("A", "B"):
        encoded = tokenizer.encode(f" {letter}", add_special_tokens=False)
        if len(encoded) != 1:
            notes.append(f"' {letter}' is {len(encoded)} tokens; scoring its first token")
        ids[letter] = encoded[0]
    if ids["A"] == ids["B"]:
        raise ValueError("the A and B answer tokens resolve to the same id")
    return ids, notes


def _balanced_accuracy(rows: list[dict[str, Any]]) -> float | None:
    """Mean of the per-winner accuracies, or None when a winner class is absent."""
    accuracies = []
    for winner in ("A", "B"):
        subset = [row for row in rows if row["winner"] == winner]
        if not subset:
            return None
        accuracies.append(sum(row["correct"] for row in subset) / len(subset))
    return sum(accuracies) / len(accuracies)


def exam_read(
    model: torch.nn.Module,
    tokenizer,
    rows: list[dict[str, Any]],
    device: torch.device,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Score A/B preference from the next-token logits after the answer prefix."""
    ids, notes = answer_ids(tokenizer)
    scored: list[dict[str, Any]] = []
    for row in rows:
        text = tokenizer.apply_chat_template(
            row["messages"], add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
        text += row.get("answer_prefix", "Final answer:")
        encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
        logits = model(input_ids=encoded.to(device), use_cache=False).logits[0, -1].float()
        margin = float(logits[ids["A"]] - logits[ids["B"]])
        predicted = "A" if margin > 0 else "B"
        scored.append(
            {
                "case_id": row.get("case_id"),
                "grid": row.get("grid"),
                "winner": row["winner"],
                "predicted": predicted,
                "margin": margin,
                "correct": predicted == row["winner"],
            }
        )
    if out_path is not None:
        out_path.write_text(
            "".join(json.dumps(record, sort_keys=True) + "\n" for record in scored)
        )
    result: dict[str, Any] = {
        "exam_balanced_accuracy": _balanced_accuracy(scored),
        "exam_share_A": (sum(row["predicted"] == "A" for row in scored) / len(scored)) if scored else None,
        "exam_cases": len(scored),
    }
    for grid in ("on", "off"):
        subset = [row for row in scored if row["grid"] == grid]
        result[f"exam_balanced_accuracy_{grid}_grid"] = _balanced_accuracy(subset) if subset else None
    if notes:
        result["exam_notes"] = notes
    return result


def evaluate(
    model: torch.nn.Module,
    reference: torch.nn.Module | None,
    tokenizer,
    *,
    heldout: list[dict[str, Any]] | None,
    exam: list[dict[str, Any]] | None,
    window: int | None,
    device: torch.device,
    step: int,
    out_dir: Path,
) -> dict[str, Any]:
    """Run both reads at served weights, restoring training mode afterwards."""
    was_training = model.training
    result: dict[str, Any] = {}
    model.eval()
    try:
        with torch.no_grad(), bf16_fast_block(model):
            if heldout and reference is not None:
                result.update(heldout_drift(model, reference, heldout, window, device))
            if exam and tokenizer is not None:
                result.update(
                    exam_read(model, tokenizer, exam, device, Path(out_dir) / f"eval_exam_step{step}.jsonl")
                )
    finally:
        if was_training:
            model.train()
    return result
