#!/usr/bin/env python3
"""Clipped score-function credit for an episode's acquisition choice.

Applied as a separate post-episode AdamW step (never summed into the bilevel
meta-objective) using a PPO-style pessimistic clipped surrogate over the
recorded acquisition-choice tokens.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
import torch.nn.functional as F


def _ids(value: str | Sequence[int] | torch.Tensor, tokenizer) -> torch.Tensor:
    if isinstance(value, str):
        if tokenizer is None:
            raise ValueError("text needs a tokenizer; pass token ids otherwise")
        value = tokenizer(value, return_tensors="pt", add_special_tokens=False)["input_ids"]
    ids = torch.as_tensor(value, dtype=torch.long).reshape(-1)
    if ids.numel() == 0:
        raise ValueError("choice credit needs a non-empty prompt and choice")
    return ids


def _choice_logprob(
    model: torch.nn.Module, prompt_ids: torch.Tensor, choice_ids: torch.Tensor
) -> torch.Tensor:
    device = next(model.parameters()).device
    prompt, choice = prompt_ids.to(device), choice_ids.to(device)
    ids = torch.cat([prompt, choice]).unsqueeze(0)
    logits = model(input_ids=ids, use_cache=False).logits[0]
    start = prompt.numel() - 1
    predicted = logits[start : start + choice.numel()].float()
    return F.log_softmax(predicted, dim=-1).gather(1, choice.unsqueeze(1)).sum()


def log_choice_probability(
    model: torch.nn.Module,
    tokenizer_or_ids,
    prompt_ids: str | Sequence[int] | torch.Tensor,
    choice_ids: str | Sequence[int] | torch.Tensor,
) -> float:
    """Log-probability of the choice tokens under ``model`` in eval mode."""
    prompt = _ids(prompt_ids, tokenizer_or_ids)
    choice = _ids(choice_ids, tokenizer_or_ids)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            return float(_choice_logprob(model, prompt, choice))
    finally:
        model.train(was_training)


def choice_update(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    prompt_ids: Sequence[int] | torch.Tensor,
    choice_ids: Sequence[int] | torch.Tensor,
    old_logprob: float,
    reward: float,
    baseline: float,
    clip: tuple[float, float] = (0.8, 1.2),
) -> dict[str, float | bool]:
    """One clipped score-function step on the choice tokens.

    Surrogate: ``-min(r * A, clip(r, low, high) * A)`` with ``A = reward - baseline``
    and ``r = exp(new_logprob - old_logprob)``. Never summed into the meta objective.
    """
    low, high = clip
    advantage = float(reward) - float(baseline)
    prompt, choice = _ids(prompt_ids, None), _ids(choice_ids, None)
    new_logprob = _choice_logprob(model, prompt, choice)
    ratio = torch.exp(new_logprob - float(old_logprob))
    loss = -torch.minimum(ratio * advantage, ratio.clamp(low, high) * advantage)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    measured = float(ratio.detach())
    return {
        "new_logprob": float(new_logprob.detach()),
        "ratio": measured,
        "clipped": not low <= measured <= high,
        "advantage": advantage,
        "loss": float(loss.detach()),
    }


@dataclass(frozen=True)
class ChoiceRecord:
    """One episode's acquisition choice and the reward its update earned."""

    prompt_ids: list[int]
    choice_ids: list[int]
    old_logprob: float
    sampling_checkpoint: str
    reward: float
    baseline: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, data: str | Mapping) -> ChoiceRecord:
        entry = json.loads(data) if isinstance(data, str) else dict(data)
        known = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in entry.items() if key in known})


def running_baseline(past_rewards: Sequence[float]) -> float:
    """Running mean of past episode rewards; zero before the first episode."""
    return sum(past_rewards) / len(past_rewards) if past_rewards else 0.0


def load_choice_records(path: str | Path) -> list[ChoiceRecord]:
    """Read choice records from a JSON list or a JSON-lines file."""
    text = Path(path).read_text().strip()
    entries = (
        json.loads(text)
        if text.startswith("[")
        else [json.loads(line) for line in text.splitlines() if line.strip()]
    )
    return [ChoiceRecord.from_json(entry) for entry in entries]
