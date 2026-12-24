"""RLOO policy-gradient and chunked distribution statistics for the ladder learner."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class RLOOBatch:
    """Validated rewards and task-grouped leave-one-out bookkeeping."""

    rewards: Tensor
    group_ids: Tensor
    advantages: Tensor
    degenerate_group_ids: tuple[int, ...]
    active_sequence_count: int


@dataclass(frozen=True)
class DistributionStats:
    """Completion-token distribution diagnostics and their token count."""

    forward_kl: Tensor
    reverse_kl: Tensor
    policy_entropy: Tensor
    base_entropy: Tensor
    token_count: int


@dataclass
class BetaController:
    """Adaptive forward-KL leash controller with deadband [kappa/2, 1.5*kappa]."""

    beta: float = 0.02
    kappa: float = 0.05
    check_every: int = 40

    def __post_init__(self) -> None:
        if not math.isfinite(self.beta) or self.beta <= 0:
            raise ValueError("beta must be finite and positive")
        if not math.isfinite(self.kappa) or self.kappa <= 0:
            raise ValueError("kappa must be finite and positive")
        if type(self.check_every) is not int or self.check_every <= 0:
            raise ValueError("check_every must be a positive integer")

    def observe(self, mean_kl: float | Tensor, *, completed_step: int) -> float:
        """Update beta at the pinned cadence and return its current value."""
        if type(completed_step) is not int or completed_step <= 0:
            raise ValueError("completed_step must be a positive integer")
        if isinstance(mean_kl, Tensor):
            if mean_kl.numel() != 1:
                raise ValueError("mean_kl tensor must be scalar")
            measured = float(mean_kl.detach().item())
        else:
            measured = float(mean_kl)
        if not math.isfinite(measured):
            raise ValueError("mean_kl must be finite")
        if completed_step % self.check_every:
            return self.beta
        if measured > 1.5 * self.kappa:
            self.beta *= 2.0
        elif measured < self.kappa / 2.0:
            self.beta /= 2.0
        return self.beta


def _validate_grouped_rewards(rewards: Tensor, group_ids: Tensor) -> None:
    if not isinstance(rewards, Tensor) or not isinstance(group_ids, Tensor):
        raise TypeError("rewards and group_ids must be tensors")
    if rewards.ndim != 1 or group_ids.ndim != 1:
        raise ValueError("rewards and group_ids must be rank-1 tensors")
    if rewards.shape != group_ids.shape:
        raise ValueError("rewards and group_ids must have the same shape")
    if rewards.numel() == 0:
        raise ValueError("an RLOO batch must not be empty")
    if not rewards.is_floating_point():
        raise TypeError("rewards must use a floating-point dtype")
    if group_ids.dtype == torch.bool or group_ids.is_floating_point():
        raise TypeError("group_ids must use an integer dtype")
    if rewards.device != group_ids.device:
        raise ValueError("rewards and group_ids must be on the same device")
    if not bool(torch.isfinite(rewards).all().item()):
        raise ValueError("rewards must all be finite")


def leave_one_out_advantages(rewards: Tensor, group_ids: Tensor) -> Tensor:
    """Return each reward minus the mean reward of its group peers."""
    _validate_grouped_rewards(rewards, group_ids)

    advantages = torch.empty_like(rewards)
    for group_id in torch.unique(group_ids, sorted=True):
        selected = group_ids == group_id
        group_rewards = rewards[selected]
        if group_rewards.numel() < 2:
            raise ValueError("every RLOO group must contain at least two rewards")
        advantages[selected] = (
            group_rewards
            - (group_rewards.sum() - group_rewards) / (group_rewards.numel() - 1)
        )
    return advantages


def prepare_rloo_batch(
    rewards: Tensor,
    group_ids: Tensor,
    *,
    expected_group_size: int | None = None,
) -> RLOOBatch:
    """Validate and freeze one grouped RLOO reward batch."""
    advantages = leave_one_out_advantages(rewards, group_ids).detach()
    if expected_group_size is not None:
        if type(expected_group_size) is not int or expected_group_size < 2:
            raise ValueError("expected_group_size must be an integer of at least two")
        counts = torch.unique(group_ids, return_counts=True)[1]
        if bool((counts != expected_group_size).any().item()):
            raise ValueError(
                "every RLOO group must contain exactly "
                f"{expected_group_size} rewards"
            )
    frozen_rewards = rewards.detach()
    degenerate: list[int] = []
    active_sequences = 0
    for group_id in torch.unique(group_ids, sorted=True):
        selected = group_ids == group_id
        group_rewards = frozen_rewards[selected]
        if bool(torch.all(group_rewards == group_rewards[0]).item()):
            degenerate.append(int(group_id.item()))
        else:
            active_sequences += int(selected.sum().item())
    return RLOOBatch(
        rewards=frozen_rewards,
        group_ids=group_ids.detach(),
        advantages=advantages,
        degenerate_group_ids=tuple(degenerate),
        active_sequence_count=active_sequences,
    )


def rloo_policy_loss(sequence_log_probs: Tensor, batch: RLOOBatch) -> Tensor:
    """Return the mean grouped RLOO policy-gradient objective."""
    if not isinstance(batch, RLOOBatch):
        raise TypeError("batch must be an RLOOBatch")
    if not isinstance(sequence_log_probs, Tensor) or sequence_log_probs.ndim != 1:
        raise ValueError("sequence_log_probs must be a rank-1 tensor")
    if sequence_log_probs.shape != batch.advantages.shape:
        raise ValueError("sequence_log_probs must match the RLOO batch shape")
    if sequence_log_probs.device != batch.advantages.device:
        raise ValueError("sequence_log_probs and advantages must share a device")
    return -(sequence_log_probs * batch.advantages).mean()


def masked_completion_log_probs(
    logits: Tensor,
    labels: Tensor,
    completion_mask: Tensor,
    *,
    chunk_size: int | None = None,
) -> Tensor:
    """Sum causal-token log probabilities over each completion mask."""
    if not all(
        isinstance(value, Tensor) for value in (logits, labels, completion_mask)
    ):
        raise TypeError("logits, labels, and completion_mask must be tensors")
    if logits.ndim != 3:
        raise ValueError("logits must be a rank-3 [batch, sequence, vocab] tensor")
    if labels.shape != logits.shape[:2] or completion_mask.shape != labels.shape:
        raise ValueError("labels and completion_mask must match the logit sequence")
    if not logits.is_floating_point():
        raise TypeError("logits must use a floating-point dtype")
    if labels.dtype == torch.bool or labels.is_floating_point():
        raise TypeError("labels must use an integer dtype")
    if completion_mask.dtype != torch.bool:
        raise TypeError("completion_mask must use the bool dtype")
    if len({logits.device, labels.device, completion_mask.device}) != 1:
        raise ValueError("logits, labels, and completion_mask must share a device")
    if bool(completion_mask[:, 0].any().item()):
        raise ValueError("the first token cannot be a predicted completion token")
    if chunk_size is not None and (
        type(chunk_size) is not int or chunk_size <= 0
    ):
        raise ValueError("chunk_size must be a positive integer or None")

    shifted_mask = completion_mask[:, 1:]
    shifted_labels = labels[:, 1:]
    selected_labels = shifted_labels[shifted_mask]
    if selected_labels.numel() and (
        int(selected_labels.min().item()) < 0
        or int(selected_labels.max().item()) >= logits.shape[-1]
    ):
        raise ValueError("masked completion labels must be valid vocabulary ids")

    work_logits = logits[:, :-1]
    if chunk_size is None:
        return _completion_log_prob_chunk(
            work_logits, shifted_labels, shifted_mask
        )

    result_dtype = (
        torch.float64 if work_logits.dtype == torch.float64 else torch.float32
    )
    sequence_sums = work_logits.new_zeros(
        (work_logits.shape[0],), dtype=result_dtype
    )
    for start in range(0, work_logits.shape[1], chunk_size):
        stop = min(start + chunk_size, work_logits.shape[1])
        chunk_mask = shifted_mask[:, start:stop]
        if not bool(chunk_mask.any().item()):
            continue
        sequence_sums = sequence_sums + checkpoint(
            _completion_log_prob_chunk,
            work_logits[:, start:stop],
            shifted_labels[:, start:stop],
            chunk_mask,
            use_reentrant=False,
        )
    return sequence_sums


def _completion_log_prob_chunk(
    logits: Tensor, labels: Tensor, mask: Tensor
) -> Tensor:
    """Return per-sequence selected log-prob sums for one bounded slice."""
    safe_labels = labels.masked_fill(~mask, 0)
    work_logits = (
        logits if logits.dtype in (torch.float32, torch.float64)
        else logits.float()
    )
    token_log_probs = torch.log_softmax(work_logits, dim=-1).gather(
        dim=-1, index=safe_labels.unsqueeze(-1)
    ).squeeze(-1)
    return (token_log_probs * mask.to(token_log_probs.dtype)).sum(dim=-1)


def _validate_distribution_inputs(
    policy_logits: Tensor,
    base_logits: Tensor,
    mask: Tensor,
    chunk_size: int,
) -> None:
    if not all(
        isinstance(value, Tensor) for value in (policy_logits, base_logits, mask)
    ):
        raise TypeError("policy_logits, base_logits, and mask must be tensors")
    if policy_logits.ndim != 3 or base_logits.shape != policy_logits.shape:
        raise ValueError("policy and base logits must share a rank-3 shape")
    if mask.shape != policy_logits.shape[:2]:
        raise ValueError("mask must match the logit batch and sequence shape")
    if not policy_logits.is_floating_point() or not base_logits.is_floating_point():
        raise TypeError("distribution logits must use floating-point dtypes")
    if mask.dtype != torch.bool:
        raise TypeError("distribution mask must use the bool dtype")
    if len({policy_logits.device, base_logits.device, mask.device}) != 1:
        raise ValueError("distribution logits and mask must share a device")
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if not bool(mask.any().item()):
        raise ValueError("distribution mask must select at least one token")


def chunked_distribution_stats(
    policy_logits: Tensor,
    base_logits: Tensor,
    mask: Tensor,
    *,
    chunk_size: int = 128,
) -> DistributionStats:
    """Compute masked forward/reverse KL and entropy in sequence chunks."""
    _validate_distribution_inputs(policy_logits, base_logits, mask, chunk_size)
    work_dtype = (
        torch.float64 if policy_logits.dtype == torch.float64 else torch.float32
    )
    forward_sum = policy_logits.new_zeros((), dtype=work_dtype)
    reverse_sum = policy_logits.new_zeros((), dtype=work_dtype)
    policy_entropy_sum = policy_logits.new_zeros((), dtype=work_dtype)
    base_entropy_sum = policy_logits.new_zeros((), dtype=work_dtype)
    token_count = 0

    for start in range(0, policy_logits.shape[1], chunk_size):
        stop = min(start + chunk_size, policy_logits.shape[1])
        chunk_mask = mask[:, start:stop]
        selected = int(chunk_mask.sum().item())
        if selected == 0:
            continue
        policy_chunk = policy_logits[:, start:stop]
        base_chunk = base_logits[:, start:stop].detach()
        forward_sum = forward_sum + checkpoint(
            _forward_kl_chunk_sum,
            policy_chunk,
            base_chunk,
            chunk_mask,
            use_reentrant=False,
        )
        weights = chunk_mask.to(dtype=work_dtype)
        with torch.no_grad():
            policy_work = (
                policy_chunk if work_dtype == torch.float64 else policy_chunk.float()
            )
            base_work = (
                base_chunk if work_dtype == torch.float64 else base_chunk.float()
            )
            policy_log_probs = torch.log_softmax(policy_work, dim=-1)
            base_log_probs = torch.log_softmax(base_work, dim=-1)
            policy_probs = policy_log_probs.exp()
            base_probs = base_log_probs.exp()
            reverse_sum = reverse_sum + (
                base_probs * (base_log_probs - policy_log_probs)
            ).sum(dim=-1).mul(weights).sum()
            policy_entropy_sum = policy_entropy_sum + (
                -(policy_probs * policy_log_probs).sum(dim=-1)
            ).mul(weights).sum()
            base_entropy_sum = base_entropy_sum + (
                -(base_probs * base_log_probs).sum(dim=-1)
            ).mul(weights).sum()
        token_count += selected

    denominator = float(token_count)
    return DistributionStats(
        forward_kl=forward_sum / denominator,
        reverse_kl=reverse_sum / denominator,
        policy_entropy=policy_entropy_sum / denominator,
        base_entropy=base_entropy_sum / denominator,
        token_count=token_count,
    )


def _forward_kl_chunk_sum(
    policy_logits: Tensor, base_logits: Tensor, mask: Tensor
) -> Tensor:
    """Return the selected forward-KL sum for one bounded sequence slice."""
    work_dtype = (
        torch.float64 if policy_logits.dtype == torch.float64 else torch.float32
    )
    policy_work = (
        policy_logits if work_dtype == torch.float64 else policy_logits.float()
    )
    base_work = (
        base_logits.detach()
        if work_dtype == torch.float64 else base_logits.detach().float()
    )
    policy_log_probs = torch.log_softmax(policy_work, dim=-1)
    base_log_probs = torch.log_softmax(base_work, dim=-1)
    policy_probs = policy_log_probs.exp()
    weights = mask.to(dtype=work_dtype)
    return (
        policy_probs * (policy_log_probs - base_log_probs)
    ).sum(dim=-1).mul(weights).sum()


def chunked_forward_kl(
    policy_logits: Tensor,
    base_logits: Tensor,
    mask: Tensor,
    *,
    chunk_size: int = 128,
) -> Tensor:
    """Return mean KL(policy || base) on the selected positions."""
    return chunked_distribution_stats(
        policy_logits, base_logits, mask, chunk_size=chunk_size
    ).forward_kl


def chunked_reverse_kl(
    policy_logits: Tensor,
    base_logits: Tensor,
    mask: Tensor,
    *,
    chunk_size: int = 128,
) -> Tensor:
    """Return mean KL(base || policy) on the selected positions."""
    return chunked_distribution_stats(
        policy_logits, base_logits, mask, chunk_size=chunk_size
    ).reverse_kl


def chunked_entropy(
    logits: Tensor,
    mask: Tensor,
    *,
    chunk_size: int = 128,
) -> Tensor:
    """Return mean policy entropy on the selected positions."""
    return chunked_distribution_stats(
        logits, logits.detach(), mask, chunk_size=chunk_size
    ).policy_entropy
