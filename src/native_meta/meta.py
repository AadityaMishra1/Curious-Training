#!/usr/bin/env python3
"""Native-block bilevel meta-learning primitives for Qwen3.5."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.func import functional_call

MODEL_REPO = "Qwen/Qwen3.5-4B"
MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
LOSS_CHUNK = 512
# Full-vocabulary KL materializes this many positions at a time: 256 rows of a
# 151k vocabulary in float32 is about 155 MB per buffer.
KL_CHUNK = 256
# A cropped retention window starts mid-trajectory, so its first tokens are
# predicted without the context they were written with. Score only targets at
# least this far into a cropped window.
RETENTION_WARMUP = 64
FAST_BLOCK_FILE = "fast_block_fp32.safetensors"
# The vision-language checkpoint also ships a visual tower and an MTP head. The
# text-only CausalLM layout never consumes them, so only these are ignorable.
ALLOWED_UNEXPECTED = re.compile(r"^(mtp\.|model\.visual\.)")


def _torch_dtype(dtype: torch.dtype | str) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    name = dtype.removeprefix("torch.")
    try:
        value = getattr(torch, name)
    except AttributeError as error:
        raise ValueError(f"unknown torch dtype: {dtype}") from error
    if not isinstance(value, torch.dtype):
        raise ValueError(f"not a torch dtype: {dtype}")
    return value


def load_language_model(
    repo: str | Path,
    revision: str | None,
    dtype: torch.dtype | str,
    device: torch.device | str,
):
    """Load the text-only Qwen3.5 CausalLM layout accepted by vLLM 0.29."""
    from transformers import AutoConfig, Qwen3_5ForCausalLM

    repo = str(repo)
    config = AutoConfig.from_pretrained(repo, revision=revision)
    if hasattr(config, "text_config"):
        config = config.text_config
    config.architectures = ["Qwen3_5ForCausalLM"]
    config.use_cache = False
    target = torch.device(device)
    kwargs: dict[str, Any] = {
        "config": config,
        "dtype": _torch_dtype(dtype),
        "low_cpu_mem_usage": True,
    }
    if revision is not None:
        kwargs["revision"] = revision
    if target.type == "cuda":
        kwargs["device_map"] = {"": target.index or 0}
    model, info = Qwen3_5ForCausalLM.from_pretrained(repo, output_loading_info=True, **kwargs)
    missing = list(info.get("missing_keys") or ())
    if missing:
        raise RuntimeError(
            f"{len(missing)} language weights were not found in {repo}; a randomly "
            f"initialized backbone would silently train. First missing: {missing[:5]}"
        )
    unexpected = list(info.get("unexpected_keys") or ())
    surprising = [name for name in unexpected if not ALLOWED_UNEXPECTED.match(name)]
    if surprising:
        raise RuntimeError(f"unexpected checkpoint keys outside mtp/visual: {surprising[:5]}")
    if unexpected:
        print(f"[meta] ignored {len(unexpected)} unused mtp/visual checkpoint keys")
    if target.type != "cuda":
        model.to(target)
    model.config.use_cache = False
    prepare_fast_block(model)
    return model


def _backbone(model: torch.nn.Module) -> tuple[torch.nn.Module, str]:
    language_model = getattr(model.model, "language_model", None)
    return (language_model, "model.language_model") if language_model is not None else (model.model, "model")


def fast_block_params(model: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
    """Return the three projections in the final language decoder MLP."""
    backbone, prefix = _backbone(model)
    block = backbone.layers[-1].mlp
    block_prefix = f"{prefix}.layers.{len(backbone.layers) - 1}.mlp."
    params = {
        f"{block_prefix}{name}": parameter
        for name, parameter in block.named_parameters()
    }
    if not params or not {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}.issubset(
        {name.removeprefix(block_prefix) for name in params}
    ):
        raise ValueError("final decoder MLP does not have the expected Qwen projections")
    return params


def prepare_fast_block(model: torch.nn.Module) -> None:
    """Keep the final MLP update in float32 while preserving residual dtype."""
    backbone, _ = _backbone(model)
    block = backbone.layers[-1].mlp
    block.float()
    if getattr(block, "_native_meta_float32", False):
        return

    def promote_fp32(_module, args):
        _module._native_meta_residual_dtype = args[0].dtype
        return (args[0].float(), *args[1:])

    def restore_dtype(module, _args, output):
        return output.to(module._native_meta_residual_dtype)

    block.register_forward_pre_hook(promote_fp32)
    block.register_forward_hook(restore_dtype)
    block._native_meta_float32 = True


def restrict_trainable(
    model: torch.nn.Module, start: int, end: int, *, keep_fast_block: bool
) -> tuple[int, int]:
    """Train only the decoder layers in ``[start, end)``; freeze the rest.

    Embeddings, the final norm, the output head, and every other decoder layer
    stop requiring gradients, so the optimizer built afterwards holds no state
    for them. ``keep_fast_block`` leaves the final MLP differentiable, which the
    meta condition's inner step needs even when the range excludes that layer.
    Returns the trainable and total parameter counts.
    """
    backbone, _ = _backbone(model)
    layers = backbone.layers
    if not 0 <= start < end <= len(layers):
        raise ValueError(
            f"train-layers {start}:{end} is outside this model's {len(layers)} decoder layers"
        )
    keep = {
        id(parameter)
        for index in range(start, end)
        for parameter in layers[index].parameters()
    }
    if keep_fast_block:
        keep |= {id(parameter) for parameter in fast_block_params(model).values()}
    trainable = total = 0
    for parameter in model.parameters():
        parameter.requires_grad_(id(parameter) in keep)
        total += parameter.numel()
        trainable += parameter.numel() if parameter.requires_grad else 0
    return trainable, total


def _example_tensors(example: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    input_ids = example["input_ids"]
    loss_mask = example["loss_mask"]
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    if loss_mask.ndim == 1:
        loss_mask = loss_mask.unsqueeze(0)
    if input_ids.shape != loss_mask.shape or input_ids.shape[0] != 1:
        raise ValueError("native meta-learning expects one equally shaped input_ids/loss_mask sequence")
    attention_mask = example.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    elif attention_mask.ndim == 1:
        attention_mask = attention_mask.unsqueeze(0)
    if attention_mask.shape != input_ids.shape:
        raise ValueError("attention_mask must match input_ids")
    return input_ids, loss_mask, attention_mask


def _selected_states(
    model: torch.nn.Module,
    example: Mapping[str, torch.Tensor],
    fast_params: Mapping[str, torch.Tensor] | None = None,
    *,
    detach_fast_input: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hidden states and next-token targets at the positions ``loss_mask`` selects."""
    input_ids, loss_mask, attention_mask = _example_tensors(example)
    backbone, prefix = _backbone(model)
    relative = {
        name.removeprefix(prefix + "."): value
        for name, value in (fast_params or {}).items()
    }
    fast_mlp = backbone.layers[-1].mlp
    hook = (
        fast_mlp.register_forward_pre_hook(lambda _module, args: (args[0].detach(),))
        if detach_fast_input
        else nullcontext()
    )
    with hook:
        if relative:
            outputs = functional_call(
                backbone,
                relative,
                (),
                {"input_ids": input_ids, "attention_mask": attention_mask, "use_cache": False},
                strict=False,
            )
        else:
            outputs = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)

    states = outputs.last_hidden_state[0, :-1]
    targets = input_ids[0, 1:]
    kept = (loss_mask[0, 1:] == 1).nonzero(as_tuple=True)[0]
    if kept.numel() == 0:
        raise ValueError("loss_mask selects no next-token targets")
    return states[kept], targets[kept]


def masked_token_loss(
    model: torch.nn.Module,
    example: Mapping[str, torch.Tensor],
    fast_params: Mapping[str, torch.Tensor] | None = None,
    *,
    checkpoint_logits: bool = False,
    detach_fast_input: bool = False,
) -> torch.Tensor:
    """Mean next-token cross-entropy at positions selected by ``loss_mask``."""
    from torch.utils.checkpoint import checkpoint

    states, targets = _selected_states(
        model, example, fast_params, detach_fast_input=detach_fast_input
    )

    def chunk_loss(chunk_states: torch.Tensor, chunk_targets: torch.Tensor) -> torch.Tensor:
        logits = model.lm_head(chunk_states)
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        return F.cross_entropy(logits, chunk_targets, reduction="sum")

    total = states.new_zeros((), dtype=torch.float64 if states.dtype == torch.float64 else torch.float32)
    for start in range(0, len(states), LOSS_CHUNK):
        args = (states[start : start + LOSS_CHUNK], targets[start : start + LOSS_CHUNK])
        total = total + (
            checkpoint(chunk_loss, *args, use_reentrant=False)
            if checkpoint_logits
            else chunk_loss(*args)
        )
    return total / len(states)


def kl_to_reference(
    model: torch.nn.Module,
    reference: torch.nn.Module,
    example: Mapping[str, torch.Tensor],
    fast_params: Mapping[str, torch.Tensor] | None = None,
    *,
    reference_example: Mapping[str, torch.Tensor] | None = None,
    checkpoint_logits: bool = False,
    detach_fast_input: bool = False,
    chunk: int = KL_CHUNK,
    per_position: bool = False,
) -> torch.Tensor:
    """Mean full-vocabulary ``KL(p_ref || p_model)`` over the selected targets.

    ``reference`` is the frozen base model. It reads ``reference_example`` when
    one is given, which is how a lesson distills from a prompt the trained model
    does not see; the target tokens must be identical on both sides.
    """
    from torch.utils.checkpoint import checkpoint

    if reference is None:
        raise ValueError("kl_to_reference needs a frozen reference model")
    states, targets = _selected_states(
        model, example, fast_params, detach_fast_input=detach_fast_input
    )
    with torch.no_grad():
        reference_states, reference_targets = _selected_states(
            reference, reference_example if reference_example is not None else example
        )
    if len(reference_states) != len(states) or not torch.equal(reference_targets, targets):
        raise ValueError(
            "the reference rendering does not select the same target tokens as the trained one"
        )

    def chunk_kl(model_states: torch.Tensor, ref_states: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            reference_logp = reference.lm_head(ref_states).float().log_softmax(-1)
        logp = model.lm_head(model_states).float().log_softmax(-1)
        return F.kl_div(logp, reference_logp, log_target=True, reduction="none").sum(-1)

    parts = []
    for start in range(0, len(states), chunk):
        args = (states[start : start + chunk], reference_states[start : start + chunk])
        parts.append(
            checkpoint(chunk_kl, *args, use_reentrant=False)
            if checkpoint_logits
            else chunk_kl(*args)
        )
    values = torch.cat(parts)
    return values if per_position else values.mean()


def target_loss(
    model: torch.nn.Module,
    example: Mapping[str, torch.Tensor],
    fast_params: Mapping[str, torch.Tensor] | None = None,
    *,
    checkpoint_logits: bool = False,
    detach_fast_input: bool = False,
    reference: torch.nn.Module | None = None,
    mode: str = "nll",
) -> torch.Tensor:
    """Lesson loss on the target tokens: next-token NLL, or distillation."""
    if mode == "distill" and reference is not None and example.get("reference") is not None:
        return kl_to_reference(
            model,
            reference,
            example,
            fast_params,
            reference_example=example["reference"],
            checkpoint_logits=checkpoint_logits,
            detach_fast_input=detach_fast_input,
        )
    return masked_token_loss(
        model,
        example,
        fast_params,
        checkpoint_logits=checkpoint_logits,
        detach_fast_input=detach_fast_input,
    )


def _retention_term(
    model: torch.nn.Module,
    retention: Sequence[Mapping[str, torch.Tensor]],
    fast_params: Mapping[str, torch.Tensor] | None,
    *,
    reference: torch.nn.Module | None,
    mode: str,
) -> torch.Tensor:
    """``L_R``: replay NLL, or KL to the frozen base on base trajectories."""
    losses = [
        masked_token_loss(model, example, fast_params, checkpoint_logits=True)
        if mode == "replay"
        else kl_to_reference(model, reference, example, fast_params, checkpoint_logits=True)
        for example in retention
    ]
    return _token_mean(losses, retention)


@contextmanager
def bf16_fast_block(model: torch.nn.Module):
    """Round the float32 fast block to bfloat16 in place, then restore it.

    The served checkpoint is bfloat16, so an in-process read must see the
    weights the server would load rather than the training copy's extra bits.
    """
    parameters = fast_block_params(model)
    stash = {name: parameter.detach().clone() for name, parameter in parameters.items()}
    try:
        with torch.no_grad():
            for name, parameter in parameters.items():
                parameter.copy_(parameter.to(torch.bfloat16).to(parameter.dtype))
        yield model
    finally:
        with torch.no_grad():
            for name, parameter in parameters.items():
                parameter.copy_(stash[name])


def window_example(
    example: Mapping[str, torch.Tensor], size: int | None, start: int
) -> Mapping[str, torch.Tensor]:
    """Crop to ``size`` tokens from ``start``, dropping the warm-up targets."""
    input_ids, loss_mask, _ = _example_tensors(example)
    length = input_ids.shape[1]
    if size is None or length <= size:
        return example
    start = max(0, min(int(start), length - size))
    mask = loss_mask[:, start : start + size].clone()
    mask[:, :RETENTION_WARMUP] = 0
    cropped = {
        key: value
        for key, value in example.items()
        if key not in ("input_ids", "loss_mask", "attention_mask")
    }
    cropped["input_ids"] = input_ids[:, start : start + size]
    cropped["loss_mask"] = mask
    return cropped


def seeded_window(
    example: Mapping[str, torch.Tensor], size: int | None, key: str
) -> Mapping[str, torch.Tensor]:
    """Return a deterministic window that retains at least one target."""
    input_ids, loss_mask, _ = _example_tensors(example)
    length = input_ids.shape[1]
    if size is None or length <= size:
        return example
    generator = random.Random(key)
    for _ in range(8):
        candidate = window_example(example, size, generator.randrange(length - size + 1))
        if int(candidate["loss_mask"][:, 1:].sum()) > 0:
            return candidate
    last = int((loss_mask[0] == 1).nonzero(as_tuple=True)[0][-1])
    return window_example(example, size, min(max(0, last - RETENTION_WARMUP - 1), length - size))


def _retention_examples(unit_tensors: Mapping[str, Any]) -> Sequence[Mapping[str, torch.Tensor]]:
    retention = unit_tensors.get("retention", ())
    if isinstance(retention, Mapping):
        return (retention,)
    return retention


def _kept_tokens(example: Mapping[str, torch.Tensor]) -> int:
    _, loss_mask, _ = _example_tensors(example)
    return int((loss_mask[:, 1:] == 1).sum().item())


def _token_mean(losses: Sequence[torch.Tensor], examples: Sequence[Mapping[str, torch.Tensor]]) -> torch.Tensor:
    counts = [_kept_tokens(example) for example in examples]
    return sum((loss * count for loss, count in zip(losses, counts, strict=True)), losses[0].new_zeros(())) / sum(counts)


def _accepted_alpha(
    model: torch.nn.Module,
    support: Mapping[str, torch.Tensor],
    params: Mapping[str, torch.Tensor],
    gradients: Sequence[torch.Tensor],
    alpha: float,
    baseline: float,
    *,
    detach_fast_input: bool = False,
    reference: torch.nn.Module | None = None,
    lesson_loss: str = "nll",
) -> tuple[float, bool]:
    """Pick the largest of ``alpha`` and three halvings that lowers ``loss_S``.

    Each trial step is detached and evaluated without a graph, so only the
    returned step size enters the differentiated update and the accepted step
    stays exact.
    """
    candidates = [alpha / 2**halvings for halvings in range(4)]
    for candidate in candidates:
        trial = {
            name: parameter.detach() - candidate * gradient.detach()
            for (name, parameter), gradient in zip(params.items(), gradients, strict=True)
        }
        with torch.no_grad():
            loss = target_loss(
                model,
                support,
                trial,
                checkpoint_logits=False,
                detach_fast_input=detach_fast_input,
                reference=reference,
                mode=lesson_loss,
            )
        if loss.item() < baseline:
            return candidate, True
    return candidates[-1], False


def _adapted_fast_params(
    model: torch.nn.Module,
    support: Mapping[str, torch.Tensor],
    alpha: float,
    inner_steps: int,
    *,
    create_graph: bool = True,
    detach_support_features: bool = False,
    reference: torch.nn.Module | None = None,
    lesson_loss: str = "nll",
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, float, bool]:
    if inner_steps < 1:
        raise ValueError("inner_steps must be at least 1")
    adapted: dict[str, torch.Tensor] = dict(fast_block_params(model))
    before: torch.Tensor | None = None
    alpha_used, accepted = alpha, True
    for _ in range(inner_steps):
        loss = target_loss(
            model,
            support,
            adapted,
            checkpoint_logits=False,
            detach_fast_input=detach_support_features,
            reference=reference,
            mode=lesson_loss,
        )
        if before is None:
            before = loss
        gradients = torch.autograd.grad(
            loss,
            tuple(adapted.values()),
            create_graph=create_graph,
        )
        alpha_used, step_accepted = _accepted_alpha(
            model,
            support,
            adapted,
            gradients,
            alpha,
            loss.detach().item(),
            detach_fast_input=detach_support_features,
            reference=reference,
            lesson_loss=lesson_loss,
        )
        accepted = accepted and step_accepted
        adapted = {
            name: parameter - alpha_used * gradient
            for (name, parameter), gradient in zip(adapted.items(), gradients, strict=True)
        }
    with torch.no_grad():
        after = target_loss(
            model,
            support,
            adapted,
            checkpoint_logits=False,
            detach_fast_input=detach_support_features,
            reference=reference,
            mode=lesson_loss,
        )
    assert before is not None
    return adapted, before, after, alpha_used, accepted


def _meta_objective_impl(
    model: torch.nn.Module,
    unit_tensors: Mapping[str, Any],
    alpha: float,
    lam: float,
    inner_steps: int,
    *,
    create_graph: bool,
    detach_support_features: bool,
    serialization_diagnostics: bool = False,
    reference: torch.nn.Module | None = None,
    retention_mode: str = "replay",
    lesson_loss: str = "nll",
) -> tuple[torch.Tensor, dict[str, float | bool]]:
    adapted, support_before, support_after, alpha_used, accepted = _adapted_fast_params(
        model,
        unit_tensors["support"],
        alpha,
        inner_steps,
        create_graph=create_graph,
        detach_support_features=detach_support_features,
        reference=reference,
        lesson_loss=lesson_loss,
    )
    query_loss = target_loss(
        model,
        unit_tensors["query"],
        adapted,
        checkpoint_logits=True,
        reference=reference,
        mode=lesson_loss,
    )
    retention = _retention_examples(unit_tensors)
    if retention:
        retention_loss = _retention_term(
            model, retention, adapted, reference=reference, mode=retention_mode
        )
        objective = query_loss + lam * retention_loss
    else:
        retention_loss = query_loss.new_zeros(())
        objective = query_loss
    diagnostics: dict[str, float | bool] = {
        "loss_S_before": support_before.detach().item(),
        "loss_S_after_inner": support_after.detach().item(),
        "loss_Q": query_loss.detach().item(),
        "loss_R": retention_loss.detach().item(),
        "inner_alpha_used": alpha_used,
        "inner_accepted": accepted,
    }
    if serialization_diagnostics:
        diagnostics.update(_serialization_diagnostics(model, unit_tensors["support"], adapted))
    return objective, diagnostics


def meta_objective(
    model: torch.nn.Module,
    unit_tensors: Mapping[str, Any],
    alpha: float,
    lam: float,
    inner_steps: int = 1,
    *,
    serialization_diagnostics: bool = False,
    reference: torch.nn.Module | None = None,
    retention_mode: str = "replay",
    lesson_loss: str = "nll",
) -> tuple[torch.Tensor, dict[str, float | bool]]:
    """Return the exact second-order native-block objective for one unit."""
    return _meta_objective_impl(
        model,
        unit_tensors,
        alpha,
        lam,
        inner_steps,
        create_graph=True,
        detach_support_features=False,
        serialization_diagnostics=serialization_diagnostics,
        reference=reference,
        retention_mode=retention_mode,
        lesson_loss=lesson_loss,
    )


def _serialization_diagnostics(
    model: torch.nn.Module,
    support: Mapping[str, torch.Tensor],
    adapted: Mapping[str, torch.Tensor],
    starting: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, float]:
    starting = starting or fast_block_params(model)
    changed = sum(
        (adapted[name].detach().bfloat16() != parameter.detach().bfloat16()).sum().item()
        for name, parameter in starting.items()
    )
    total = sum(parameter.numel() for parameter in starting.values())
    serialized = {
        name: parameter.detach().bfloat16().float()
        for name, parameter in adapted.items()
    }
    with torch.no_grad():
        loss = masked_token_loss(model, support, serialized, checkpoint_logits=False)
    return {
        "changed_fraction_bf16": changed / total,
        "loss_S_after_inner_bf16": loss.item(),
    }


def sft_objective(
    model: torch.nn.Module,
    unit_tensors: Mapping[str, Any],
    lam: float,
    *,
    reference: torch.nn.Module | None = None,
    retention_mode: str = "replay",
    lesson_loss: str = "nll",
    query_only: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return ``L_S + L_Q + lam * L_R`` (or ``L_Q + lam * L_R`` if ``query_only``)."""
    if query_only:
        with torch.no_grad():
            support = target_loss(
                model,
                unit_tensors["support"],
                checkpoint_logits=False,
                reference=reference,
                mode=lesson_loss,
            )
    else:
        support = target_loss(
            model,
            unit_tensors["support"],
            checkpoint_logits=True,
            reference=reference,
            mode=lesson_loss,
        )
    query = target_loss(
        model, unit_tensors["query"], checkpoint_logits=True, reference=reference, mode=lesson_loss
    )
    retention = _retention_examples(unit_tensors)
    retention_loss = (
        _retention_term(model, retention, None, reference=reference, mode=retention_mode)
        if retention
        else query.new_zeros(())
    )
    objective = query + lam * retention_loss if query_only else support + query + lam * retention_loss
    return objective, {
        "loss_S": support.detach().item(),
        "loss_Q": query.detach().item(),
        "loss_R": retention_loss.detach().item(),
    }


def fast_adapt(
    model: torch.nn.Module,
    support_examples: Iterable[Mapping[str, torch.Tensor]],
    alpha: float,
    inner_steps: int = 1,
) -> list[dict[str, float | bool]]:
    """Carry in-place SGD updates to the fast block across support examples."""
    if inner_steps < 1:
        raise ValueError("inner_steps must be at least 1")
    parameters = tuple(fast_block_params(model).values())
    fast_ids = {id(parameter) for parameter in parameters}
    frozen = [
        parameter
        for parameter in model.parameters()
        if id(parameter) not in fast_ids and parameter.requires_grad
    ]
    for parameter in frozen:
        parameter.requires_grad_(False)
    try:
        return _fast_adapt_steps(model, support_examples, alpha, inner_steps, parameters)
    finally:
        for parameter in frozen:
            parameter.requires_grad_(True)


def _fast_adapt_steps(
    model: torch.nn.Module,
    support_examples: Iterable[Mapping[str, torch.Tensor]],
    alpha: float,
    inner_steps: int,
    parameters: tuple[torch.nn.Parameter, ...],
) -> list[dict[str, float | bool]]:
    log: list[dict[str, float | bool]] = []
    for example in support_examples:
        starting = {
            name: parameter.detach().clone()
            for name, parameter in fast_block_params(model).items()
        }
        before = masked_token_loss(model, example, checkpoint_logits=False)
        loss = before
        alpha_used, accepted = alpha, True
        for step in range(inner_steps):
            if step:
                loss = masked_token_loss(model, example, checkpoint_logits=False)
            gradients = torch.autograd.grad(loss, parameters)
            alpha_used, step_accepted = _accepted_alpha(
                model,
                example,
                fast_block_params(model),
                gradients,
                alpha,
                loss.detach().item(),
            )
            accepted = accepted and step_accepted
            with torch.no_grad():
                for parameter, gradient in zip(parameters, gradients, strict=True):
                    parameter.add_(gradient, alpha=-alpha_used)
        with torch.no_grad():
            after = masked_token_loss(model, example, checkpoint_logits=False)
        log.append(
            {
                "loss_before": before.detach().item(),
                "loss_after": after.item(),
                "inner_alpha_used": alpha_used,
                "inner_accepted": accepted,
                **_serialization_diagnostics(model, example, fast_block_params(model), starting),
            }
        )
    return log


def _sidecar_path(path: Path) -> Path:
    """Place the float32 fast-block sidecar without confusing weight loaders."""
    root = path if (path / "model.safetensors.index.json").exists() else path / "fast_block_fp32"
    return root / FAST_BLOCK_FILE


def save_checkpoint(model: torch.nn.Module, path: str | Path, tokenizer=None) -> None:
    from safetensors.torch import save_file

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    backbone, _ = _backbone(model)
    serving_dtype = backbone.embed_tokens.weight.dtype
    state = {
        name: value.to(serving_dtype) if value.is_floating_point() else value
        for name, value in model.state_dict().items()
    }
    model.save_pretrained(path, state_dict=state, safe_serialization=True)
    if tokenizer is not None:
        tokenizer.save_pretrained(path)
    # Served weights stay bfloat16 for vLLM, and a small fast-block step can
    # disappear under bfloat16 rounding. Keep the float32 tensors beside them
    # so training resumes from exact values.
    sidecar = _sidecar_path(path)
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            name: parameter.detach().to("cpu", torch.float32).contiguous()
            for name, parameter in fast_block_params(model).items()
        },
        str(sidecar),
        metadata={"format": "pt"},
    )


def load_fast_block_fp32(model: torch.nn.Module, path: str | Path) -> bool:
    """Restore the float32 fast block a checkpoint carries, if present."""
    from safetensors.torch import load_file

    sidecar = _sidecar_path(Path(path))
    if not sidecar.exists():
        return False
    saved = load_file(str(sidecar))
    parameters = fast_block_params(model)
    if set(saved) != set(parameters):
        raise ValueError(f"{sidecar} does not hold this model's fast block")
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(saved[name].to(parameter.device, parameter.dtype))
    return True


def _saved_weight_map(path: Path) -> dict[str, str]:
    from safetensors import safe_open

    index = path / "model.safetensors.index.json"
    if index.exists():
        return dict(json.loads(index.read_text())["weight_map"])
    single = path / "model.safetensors"
    if not single.exists():
        return {}
    with safe_open(str(single), framework="pt") as handle:
        return {name: single.name for name in handle.keys()}


def _state_dict_aliases(model: torch.nn.Module) -> dict[str, str | None]:
    by_pointer: dict[int, str] = {}
    for key, value in model.state_dict().items():
        by_pointer.setdefault(value.data_ptr(), key)
    return {
        name: by_pointer.get(parameter.data_ptr())
        for name, parameter in fast_block_params(model).items()
    }


def _saved_name(name: str, alias: str | None, weight_map: Mapping[str, str]) -> str:
    for candidate in (name, alias):
        if candidate is not None and candidate in weight_map:
            return candidate
    suffix = name[name.index("layers.") :] if "layers." in name else name
    matches = sorted(key for key in weight_map if key.endswith(suffix))
    if len(matches) > 1:
        raise ValueError(f"the suffix {suffix} matches {len(matches)} saved tensors: {matches[:4]}")
    if not matches:
        raise ValueError("missing from the saved weights")
    return matches[0]


def _saved_tensor(path: Path, saved_name: str, weight_map: Mapping[str, str]) -> torch.Tensor:
    from safetensors import safe_open

    with safe_open(str(path / weight_map[saved_name]), framework="pt") as handle:
        return handle.get_tensor(saved_name)


def verify_reload(model: torch.nn.Module, path: str | Path) -> bool:
    """Verify saved bfloat16 weights and float32 sidecar match in-memory values."""
    from safetensors.torch import load_file

    path = Path(path)
    sidecar_file = _sidecar_path(path)
    sidecar = load_file(str(sidecar_file)) if sidecar_file.exists() else {}
    weight_map = _saved_weight_map(path)
    aliases = _state_dict_aliases(model)
    failures: list[str] = []
    for name, parameter in fast_block_params(model).items():
        held = parameter.detach().to("cpu")
        try:
            saved = _saved_tensor(path, _saved_name(name, aliases.get(name), weight_map), weight_map)
        except ValueError as failure:
            saved = None
            failures.append(f"{name}: {failure}")
        if saved is not None and not torch.equal(saved, held.to(saved.dtype)):
            failures.append(f"{name}: served weights differ from the in-memory {saved.dtype} rounding")
        if name not in sidecar:
            failures.append(f"{name}: missing from {sidecar_file.name}")
        elif not torch.equal(sidecar[name], held.float()):
            failures.append(f"{name}: the float32 sidecar differs from the in-memory value")
    if failures:
        print(f"verify-reload FAIL {path}: " + "; ".join(failures))
        return False
    print(f"verify-reload PASS {path}: the fast block reloads bit for bit")
    return True


def load_checkpoint(
    path: str | Path,
    dtype: torch.dtype | str = torch.float32,
    device: torch.device | str = "cpu",
):
    return load_language_model(path, None, dtype, device)
