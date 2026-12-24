#!/usr/bin/env python3
"""Sequential native-block meta-training and full-parameter SFT control."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import torch

from . import drift
from .choice_credit import ChoiceRecord, choice_update, load_choice_records
from .meta import (
    MODEL_REPO,
    MODEL_REVISION,
    fast_block_params,
    load_checkpoint,
    load_fast_block_fp32,
    load_language_model,
    masked_token_loss,
    meta_objective,
    prepare_fast_block,
    restrict_trainable,
    save_checkpoint,
    seeded_window,
    sft_objective,
    target_loss,
    verify_reload,
)

# A100 80 GB budget: bf16 weights 8.7 GB + gradients 8.7 GB + two bf16 AdamW
# moments 17.4 GB + bf16 Kahan buffers 8.7 GB = ~43.5 GB persistent. Keeping the
# final MLP's weights, gradients, and moments in float32 adds under 1 GB. Prefix
# checkpointing and 10k/10k/5k token caps leave ~35 GB for the adapted block's
# higher-order graph, activations, and allocator slack.


def _tiny_model():
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    config = Qwen3_5TextConfig(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        layer_types=["linear_attention", "linear_attention", "full_attention", "linear_attention"],
        tie_word_embeddings=True,
        use_cache=False,
    )
    model = Qwen3_5ForCausalLM(config)
    prepare_fast_block(model)
    return model


def _read_manifest(path: Path, windowed_pool: bool = False) -> dict[str, Any]:
    manifest = json.loads(path.read_text())
    model = manifest["model"]
    if model != {"repo": MODEL_REPO, "revision": MODEL_REVISION, "enable_thinking": False}:
        raise ValueError("manifest does not pin the required Qwen3.5-4B revision with thinking disabled")
    if manifest.get("caps") != {
        "support_tokens": 10_000,
        "query_tokens": 10_000,
        "retention_tokens": 5_000,
    }:
        raise ValueError("manifest token caps do not match the experiment contract")
    if not manifest.get("exclusions", {}).get("asserted"):
        raise ValueError("manifest does not assert held-out exclusions")
    train_cap = max(manifest["caps"]["support_tokens"], manifest["caps"]["query_tokens"])
    trained_ids = {unit[role] for unit in manifest["units"] for role in ("support", "query")}
    pool_only = set(manifest.get("retention_pool", [])) - trained_ids if windowed_pool else set()
    over_cap = sorted(
        (example_id, entry["tokens"])
        for example_id, entry in manifest["examples"].items()
        if entry["tokens"] > train_cap and example_id not in pool_only
    )
    if over_cap:
        raise ValueError(
            f"{len(over_cap)} manifest examples exceed the {train_cap}-token training cap "
            f"(for example {over_cap[0][0]} at {over_cap[0][1]} tokens); rebuild examples with "
            "whole-turn truncation"
        )
    units = {unit["id"]: unit for unit in manifest["units"]}
    for block in manifest["blocks"]:
        if not block["units"]:
            raise ValueError(f"block {block['name']} has no units")
        for unit_id in block["units"]:
            if unit_id not in units:
                raise ValueError(f"block references unknown unit {unit_id}")
    if not manifest["blocks"]:
        raise ValueError("manifest has no blocks with units")
    manifest["_units"] = units
    return manifest


def _retention_pool(
    manifest: dict[str, Any], path: Path | None, *, windowed: bool = False
) -> list[str]:
    """Replay ids usable as R for every unit, from a file or the manifest."""
    pool = json.loads(path.read_text()) if path is not None else manifest.get("retention_pool", [])
    if isinstance(pool, dict):
        pool = (
            pool["retention_pool"]
            if "retention_pool" in pool
            else [{"id": key, **value} for key, value in pool.items()]
        )
    ids: list[str] = []
    for item in pool:
        if isinstance(item, str):
            example_id = item
        else:
            entry = dict(item)
            example_id = entry.pop("id")
            manifest["examples"].setdefault(example_id, entry)
        if example_id not in manifest["examples"]:
            raise ValueError(
                f"retention pool id {example_id} has no manifest example; supply the "
                "entry with the pool or add it to the manifest"
            )
        if windowed or _retention_file(manifest["examples"][example_id]):
            ids.append(example_id)
    return ids


def _plan(
    manifest: dict[str, Any],
    passes: int,
    retention_n: int,
    seed: int,
    pool: list[str] | None = None,
    *,
    grow_pool: bool = True,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    retained: list[str] = list(pool or ())
    plan: list[dict[str, Any]] = []
    for block in manifest["blocks"]:
        for pass_index in range(1, passes + 1):
            unit_ids = list(block["units"])
            rng.shuffle(unit_ids)
            for index, unit_id in enumerate(unit_ids):
                unit = manifest["_units"][unit_id]
                replay = rng.sample(retained, min(retention_n, len(retained)))
                plan.append(
                    {
                        "block": block["name"],
                        "pass": pass_index,
                        "unit": unit,
                        "retention": replay,
                        "pass_end": index == len(unit_ids) - 1,
                        "block_end": pass_index == passes and index == len(unit_ids) - 1,
                    }
                )
                if not grow_pool:
                    continue
                for example_id in (unit["support"], unit["query"]):
                    if example_id not in retained and _retention_file(
                        manifest["examples"][example_id]
                    ):
                        retained.append(example_id)
    return plan


def _episode_boundary(plan: list[dict[str, Any]], index: int) -> bool:
    """True when the manifest marks episodes and this unit ends one."""
    episode = plan[index]["unit"].get("episode_id")
    if episode is None:
        return False
    return index + 1 == len(plan) or plan[index + 1]["unit"].get("episode_id") != episode


def _retention_file(entry: dict[str, Any]) -> str | None:
    return entry.get("retention_variant", entry["file"])


def _load_example(
    manifest_path: Path,
    manifest: dict[str, Any],
    example_id: str,
    cap: int,
    device: torch.device,
    *,
    retention: bool = False,
    window: int | None = None,
    window_key: str = "",
    with_reference: bool = False,
) -> dict[str, torch.Tensor]:
    entry = manifest["examples"][example_id]
    name = entry["file"] if (retention and window is not None) else (
        _retention_file(entry) if retention else entry["file"]
    )
    if name is None:
        raise ValueError(f"{example_id} has no rendering that fits the {cap}-token retention cap")
    example = _load_tokens(manifest_path, name, example_id, cap, windowed=window is not None, device=device)
    if window is not None:
        example = dict(seeded_window(example, window, window_key))
    if with_reference and entry.get("reference_file"):
        example["reference"] = _load_tokens(
            manifest_path, entry["reference_file"], f"{example_id}.reference", cap, device=device
        )
    return example


def _load_tokens(
    manifest_path: Path,
    name: str,
    example_id: str,
    cap: int,
    *,
    windowed: bool = False,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    path = (manifest_path.parent / name).resolve()
    if not path.is_relative_to(manifest_path.parent.resolve()):
        raise ValueError(f"example path escapes manifest directory: {name}")
    record = json.loads(path.read_text())
    ids, mask = record["input_ids"], record["loss_mask"]
    if len(ids) != len(mask) or not ids or any(value not in (0, 1) for value in mask):
        raise ValueError(f"invalid token arrays for {example_id}")
    if len(ids) > cap and not windowed:
        raise ValueError(
            f"{example_id} ({name}) has {len(ids)} tokens, over its {cap}-token cap; "
            "rebuild examples with whole-turn truncation"
        )
    if not any(mask[1:]):
        raise ValueError(f"{example_id} selects no next-token targets")
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long, device=device),
        "loss_mask": torch.tensor(mask, dtype=torch.long, device=device),
    }


def _unit_tensors(
    manifest_path: Path,
    manifest: dict[str, Any],
    item: dict[str, Any],
    device: torch.device,
    *,
    window: int | None = None,
    window_key: str = "",
    distill: bool = False,
) -> tuple[dict[str, Any], dict[str, int]]:
    caps = manifest["caps"]
    support = _load_example(
        manifest_path,
        manifest,
        item["unit"]["support"],
        caps["support_tokens"],
        device,
        with_reference=distill,
    )
    query = _load_example(
        manifest_path,
        manifest,
        item["unit"]["query"],
        caps["query_tokens"],
        device,
        with_reference=distill,
    )
    retention = [
        _load_example(
            manifest_path,
            manifest,
            example_id,
            caps["retention_tokens"],
            device,
            retention=True,
            window=window,
            window_key=f"{window_key}:{example_id}",
        )
        for example_id in item["retention"]
    ]
    tensors = {"support": support, "query": query, "retention": retention}
    return tensors, {
        "S": support["input_ids"].numel(),
        "Q": query["input_ids"].numel(),
        "R": sum(example["input_ids"].numel() for example in retention),
    }


def _fast_path_available() -> bool:
    from transformers.models.qwen3_5.modeling_qwen3_5 import is_fast_path_available

    return bool(is_fast_path_available)


def _configure_checkpointing(model: torch.nn.Module) -> None:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    backbone = getattr(model.model, "language_model", model.model)
    for layer in backbone.layers[:-1]:
        layer.gradient_checkpointing = True
    # Load-bearing: the fast block lives in the final layer. Checkpointing it
    # would recompute its forward using the original fast weights instead of
    # the adapted ones held in the graph, silently turning the meta-gradient
    # first-order.
    backbone.layers[-1].gradient_checkpointing = False


def _fast_block_stash(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().to("cpu", torch.float32).clone()
        for name, parameter in fast_block_params(model).items()
    }


def _restore_fast_block(model: torch.nn.Module, stash: dict[str, torch.Tensor] | None) -> bool:
    if not stash:
        return False
    parameters = fast_block_params(model)
    if set(stash) != set(parameters):
        raise SystemExit("resume fast-block stash does not match the loaded fast block")
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(stash[name].to(parameter.device, parameter.dtype))
    return True


def _save_training_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    path: Path,
    resume_path: Path | None,
    state: dict[str, Any],
    tokenizer,
    *,
    verify: bool = False,
) -> None:
    save_checkpoint(model, path, tokenizer)
    if verify:
        verify_reload(model, path)
    (path / "training_state.pt").unlink(missing_ok=True)
    if resume_path is None:
        return
    save_checkpoint(model, resume_path, tokenizer)
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "state": state,
            "fast_block_fp32": _fast_block_stash(model),
        },
        resume_path / "training_state.pt",
    )


def _layer_range(value: str) -> tuple[int, int]:
    try:
        start, end = (int(part) for part in value.split(":"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be START:END, for example 24:36") from error
    if start < 0 or end <= start:
        raise argparse.ArgumentTypeError("must satisfy 0 <= START < END")
    return start, end


def _checkpoint_limit(value: str) -> int | None:
    if value == "all":
        return None
    try:
        limit = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be 'all' or a positive integer") from error
    if limit < 1:
        raise argparse.ArgumentTypeError("must be 'all' or a positive integer")
    return limit


def _prune_checkpoints(out: Path, current: Path, keep: int | None) -> None:
    if keep is None:
        return
    checkpoints = [
        path
        for path in out.iterdir()
        if path.is_dir()
        and path != current
        and (path.name.startswith("after_block_") or path.name.startswith("final"))
    ]
    checkpoints.sort(key=lambda path: path.stat().st_mtime_ns, reverse=True)
    for path in checkpoints[keep - 1 :]:
        shutil.rmtree(path)


def _optimizer(
    model: torch.nn.Module, lr: float, *, dry_run: bool, eps: float = 1e-8
) -> torch.optim.Optimizer:
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if dry_run:
        return torch.optim.AdamW(
            parameters,
            lr=lr,
            betas=(0.9, 0.95),
            eps=eps,
            weight_decay=0.0,
            foreach=False,
        )
    from optimi import AdamW

    return AdamW(
        parameters,
        lr=lr,
        betas=(0.9, 0.95),
        eps=eps,
        weight_decay=0.0,
        kahan_sum=True,
    )


def _write_eval_row(
    telemetry,
    model: torch.nn.Module,
    reference: torch.nn.Module | None,
    tokenizer,
    *,
    heldout: list[dict[str, Any]] | None,
    exam: list[dict[str, Any]] | None,
    window: int | None,
    device: torch.device,
    step: int,
    out: Path,
    cumulative_gpu_seconds: float,
) -> None:
    if heldout is None and exam is None:
        return
    row = drift.evaluate(
        model,
        reference,
        tokenizer,
        heldout=heldout,
        exam=exam,
        window=window,
        device=device,
        step=step,
        out_dir=out,
    )
    entry = {"kind": "eval", "step": step, "cumulative_gpu_seconds": cumulative_gpu_seconds, **row}
    telemetry.write(json.dumps(entry, sort_keys=True) + "\n")
    telemetry.flush()
    print(json.dumps(entry, sort_keys=True))


def _clip_and_step(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer
) -> tuple[float, bool]:
    total_norm = torch.nn.utils.clip_grad_norm_(
        [parameter for parameter in model.parameters() if parameter.grad is not None],
        max_norm=1.0,
    )
    if not torch.isfinite(total_norm):
        optimizer.zero_grad(set_to_none=True)
        return float(total_norm), True
    optimizer.step()
    return float(total_norm), False


def _aggregate(values: list[Any]) -> Any:
    if all(isinstance(value, bool) for value in values):
        return all(values)
    return sum(values) / len(values)


def _matched_gpu_seconds(path: Path) -> float:
    values = [
        json.loads(line)["cumulative_gpu_seconds"]
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    if not values:
        raise ValueError(f"no telemetry records in {path}")
    return max(values)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--condition", choices=("meta", "control"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--alpha",
        type=float,
        help="inner-step size; required for a real meta run, choose with --calibrate-alpha",
    )
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument(
        "--per-pass-clip",
        action="store_true",
        help="with --beta > 0: clip the meta pass and the direct pass to unit norm separately, then sum",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.0,
        help="meta only: weight on the direct term L_S + L_Q at the unadapted weights",
    )
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--inner-steps", type=int, default=1)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--retention-examples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260917)
    parser.add_argument("--max-units", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--no-resume-state",
        action="store_true",
        help="write only named weights-only checkpoints; skip optimizer resume state",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        help="start from this checkpoint directory's weights instead of the pinned repo",
    )
    parser.add_argument(
        "--retention-pool",
        type=Path,
        help="JSON file of replay example ids or entries usable as R for every unit",
    )
    parser.add_argument(
        "--choice-records-only",
        action="store_true",
        help="apply --choice-records to --init-checkpoint and save without running any unit",
    )
    parser.add_argument("--allow-slow-path", action="store_true")
    parser.add_argument("--calibrate-alpha", action="store_true")
    parser.add_argument("--extra-gpu-seconds", type=float)
    parser.add_argument("--match-telemetry", type=Path)
    parser.add_argument(
        "--choice-records",
        type=Path,
        help="JSON list or JSON-lines file of acquisition-choice records",
    )
    parser.add_argument(
        "--keep-checkpoints",
        type=_checkpoint_limit,
        default=None,
        metavar="all|N",
        help="keep all named checkpoints (default) or only the newest N",
    )
    parser.add_argument(
        "--retention-mode",
        choices=("replay", "kl"),
        default="replay",
        help="replay: NLL on replayed examples; kl: KL to frozen base on base trajectories",
    )
    parser.add_argument("--kl-reference", type=Path)
    parser.add_argument("--retention-window", type=int)
    parser.add_argument("--lesson-loss", choices=("nll", "distill"), default="nll")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--warmup-frac", type=float)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--drift-heldout", type=Path)
    parser.add_argument("--exam-prompts", type=Path)
    parser.add_argument("--verify-reload", action="store_true")
    parser.add_argument("--adam-eps", type=float, default=1e-8)
    parser.add_argument("--train-layers", type=_layer_range, metavar="START:END")
    parser.add_argument("--control-query-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.passes < 1 or args.retention_examples < 0 or args.inner_steps < 1:
        raise SystemExit("passes/inner-steps must be positive and retention-examples nonnegative")
    if args.beta < 0:
        raise SystemExit("--beta must be nonnegative")
    if args.beta > 0 and args.condition == "control":
        raise SystemExit("--beta applies to the meta objective only; the control already trains on L_S + L_Q")
    if args.resume and args.init_checkpoint:
        raise SystemExit("--resume already carries its own weights; drop --init-checkpoint")
    if args.control_query_only and args.condition != "control":
        raise SystemExit(
            "--control-query-only applies to the control; the meta objective already trains "
            "each lesson directly once"
        )
    if args.grad_accum < 1:
        raise SystemExit("--grad-accum must be at least 1")
    if args.per_pass_clip and args.grad_accum > 1:
        raise SystemExit(
            "--per-pass-clip clips one unit's two passes separately; it does not compose "
            "with --grad-accum > 1"
        )
    if args.warmup_frac is not None and not 0 < args.warmup_frac <= 1:
        raise SystemExit("--warmup-frac must be in (0, 1]")
    if args.eval_only:
        if not (args.init_checkpoint or args.resume):
            raise SystemExit("--eval-only reads a trained checkpoint; pass --init-checkpoint")
        if not (args.drift_heldout or args.exam_prompts):
            raise SystemExit("--eval-only needs --drift-heldout or --exam-prompts to read")
    if args.choice_records_only:
        if not args.choice_records:
            raise SystemExit("--choice-records-only needs --choice-records")
        if not (args.init_checkpoint or args.resume):
            raise SystemExit("--choice-records-only needs --init-checkpoint to update")
    if args.alpha is None:
        if (
            args.condition == "meta"
            and not args.dry_run
            and not args.calibrate_alpha
            and not args.choice_records_only
            and not args.eval_only
        ):
            raise SystemExit("--alpha is required for a real meta run; run --calibrate-alpha first")
        args.alpha = 0.05
    if args.extra_gpu_seconds is None:
        args.extra_gpu_seconds = float("inf") if args.match_telemetry else 0.0
    torch.manual_seed(args.seed)
    manifest = _read_manifest(args.manifest, windowed_pool=args.retention_mode == "kl")
    device = torch.device("cpu" if args.dry_run else ("cuda" if torch.cuda.is_available() else "cpu"))
    fast_path = _fast_path_available()
    if device.type == "cuda" and not fast_path and not args.allow_slow_path:
        raise SystemExit(
            "Qwen3.5 CUDA fast path is unavailable; install flash-linear-attention and "
            "causal-conv1d or pass --allow-slow-path for an explicitly slow run"
        )
    print(
        f"device={device} is_fast_path_available={fast_path} adam_eps={args.adam_eps} "
        f"control_query_only={args.control_query_only}"
    )

    env_model = os.environ.get("NATIVE_META_MODEL", "")
    local_model = Path(env_model) if env_model else None
    base_source: str | Path = (
        local_model if (local_model is not None and (local_model / "config.json").exists()) else MODEL_REPO
    )
    base_revision = None if isinstance(base_source, Path) else MODEL_REVISION
    tokenizer = None
    if args.resume or args.init_checkpoint:
        start = args.resume or args.init_checkpoint
        model = load_checkpoint(start, torch.float32 if args.dry_run else torch.bfloat16, device)
        print(f"init fast_block_fp32_sidecar={load_fast_block_fp32(model, start)}")
        if not args.dry_run:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(start)
    elif args.dry_run:
        model = _tiny_model().to(device)
    else:
        model = load_language_model(base_source, base_revision, torch.bfloat16, device)
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(base_source, revision=base_revision)
    model.train()
    model.config.use_cache = False
    if device.type == "cuda":
        _configure_checkpointing(model)

    reference = None
    if args.retention_mode == "kl" or args.drift_heldout or args.lesson_loss == "distill":
        if args.dry_run:
            import copy

            reference = copy.deepcopy(model)
        else:
            reference = load_language_model(
                args.kl_reference or base_source,
                None if args.kl_reference else base_revision,
                torch.bfloat16,
                device,
            )
        reference.eval()
        reference.config.use_cache = False
        for parameter in reference.parameters():
            parameter.requires_grad_(False)
        print(f"reference={args.kl_reference or base_source} retention_mode={args.retention_mode}")

    if args.train_layers:
        start, end = args.train_layers
        keep_fast_block = args.condition == "meta"
        try:
            trainable, total = restrict_trainable(
                model, start, end, keep_fast_block=keep_fast_block
            )
        except ValueError as failure:
            raise SystemExit(f"--train-layers {start}:{end}: {failure}") from failure
        print(
            f"train_layers={start}:{end} trainable_params={trainable} of {total} "
            f"fast_block_kept={keep_fast_block}"
        )

    windowed = args.retention_mode == "kl"
    window = (
        args.retention_window
        if args.retention_window is not None
        else manifest["caps"]["retention_tokens"]
    )
    train_window = window if windowed else None
    pool = _retention_pool(manifest, args.retention_pool, windowed=windowed)
    if windowed and args.retention_examples and not pool:
        raise SystemExit(
            "--retention-mode kl anchors on the base model's own trajectories; supply them "
            "with --retention-pool or the manifest's retention_pool key"
        )
    full_plan = _plan(
        manifest,
        args.passes,
        args.retention_examples,
        args.seed,
        pool,
        grow_pool=not windowed,
    )
    plan = full_plan[: args.max_units] if args.max_units is not None else full_plan
    if not plan:
        raise SystemExit("training plan is empty")

    if args.calibrate_alpha:
        tensors, _ = _unit_tensors(
            args.manifest,
            manifest,
            plan[0],
            device,
            window=train_window,
            window_key=f"{args.seed}:calibrate",
            distill=args.lesson_loss == "distill",
        )
        with torch.no_grad():
            loss_q_base = masked_token_loss(model, tensors["query"]).item()
        print(json.dumps({"loss_Q_base": loss_q_base}, sort_keys=True))
        qualifying = []
        for alpha in (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3):
            _, diagnostics = meta_objective(
                model,
                tensors,
                alpha,
                args.lam,
                args.inner_steps,
                serialization_diagnostics=True,
                reference=reference,
                retention_mode=args.retention_mode,
                lesson_loss=args.lesson_loss,
            )
            support_improved = diagnostics["loss_S_after_inner"] < diagnostics["loss_S_before"]
            query_ok = diagnostics["loss_Q"] <= 1.05 * loss_q_base
            if support_improved and query_ok:
                qualifying.append(alpha)
            print(
                json.dumps(
                    {
                        "alpha": alpha,
                        "loss_Q_base": loss_q_base,
                        "support_improved": support_improved,
                        "query_within_5pct": query_ok,
                        **diagnostics,
                    },
                    sort_keys=True,
                )
            )
        print(json.dumps({"selected_alpha": max(qualifying) if qualifying else "none"}, sort_keys=True))
        return

    if args.eval_only:
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "telemetry.jsonl").open("a") as telemetry:
            _write_eval_row(
                telemetry,
                model,
                reference,
                tokenizer,
                heldout=drift.load_jsonl(args.drift_heldout) if args.drift_heldout else None,
                exam=drift.load_jsonl(args.exam_prompts) if args.exam_prompts else None,
                window=window,
                device=device,
                step=0,
                out=args.out,
                cumulative_gpu_seconds=0.0,
            )
        return

    optimizer = _optimizer(model, args.lr, dry_run=args.dry_run, eps=args.adam_eps)
    start_index = 0
    cumulative_gpu_seconds = 0.0
    step = 0
    if args.resume:
        saved = torch.load(args.resume / "training_state.pt", map_location=device, weights_only=False)
        optimizer.load_state_dict(saved["optimizer"])
        restored = _restore_fast_block(model, saved.get("fast_block_fp32"))
        print(f"resume fast_block_fp32_restored={restored}")
        start_index = saved["state"]["plan_index"]
        cumulative_gpu_seconds = saved["state"]["cumulative_gpu_seconds"]
        step = saved["state"]["step"]
        if saved["state"]["condition"] != args.condition:
            raise SystemExit("resume checkpoint condition does not match --condition")

    pending_choices = load_choice_records(args.choice_records) if args.choice_records else []
    if pending_choices:
        consumed = sum(1 for index in range(start_index) if _episode_boundary(plan, index))
        pending_choices = pending_choices[consumed:]

    args.out.mkdir(parents=True, exist_ok=True)
    resume_path = None if args.no_resume_state else args.out / "resume"
    telemetry_path = args.out / "telemetry.jsonl"
    telemetry = telemetry_path.open("a")

    consecutive_nonfinite = 0
    total_steps = math.ceil(len(plan) / args.grad_accum)
    warmup_steps = max(1, round(args.warmup_frac * total_steps)) if args.warmup_frac else 10
    heldout = drift.load_jsonl(args.drift_heldout) if args.drift_heldout else None
    exam = drift.load_jsonl(args.exam_prompts) if args.exam_prompts else None

    def micro_step(item: dict[str, Any], scale: int) -> dict[str, Any]:
        tensors, token_counts = _unit_tensors(
            args.manifest,
            manifest,
            item,
            device,
            window=train_window,
            window_key=f"{args.seed}:{step}",
            distill=args.lesson_loss == "distill",
        )
        objective, losses = (
            meta_objective(
                model,
                tensors,
                args.alpha,
                args.lam,
                args.inner_steps,
                reference=reference,
                retention_mode=args.retention_mode,
                lesson_loss=args.lesson_loss,
            )
            if args.condition == "meta"
            else sft_objective(
                model,
                tensors,
                args.lam,
                reference=reference,
                retention_mode=args.retention_mode,
                lesson_loss=args.lesson_loss,
                query_only=args.control_query_only,
            )
        )
        (objective / scale).backward()
        objective_value = objective.detach().item()
        if args.condition == "meta" and args.beta > 0:
            stash = None
            if args.per_pass_clip:
                parameters = [q for q in model.parameters() if q.grad is not None]
                meta_norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
                losses["grad_norm_meta_pass"] = float(meta_norm)
                stash = [(q, q.grad.detach().clone()) for q in parameters]
                optimizer.zero_grad(set_to_none=True)
            direct_support = target_loss(
                model,
                tensors["support"],
                checkpoint_logits=True,
                reference=reference,
                mode=args.lesson_loss,
            )
            direct_query = target_loss(
                model,
                tensors["query"],
                checkpoint_logits=True,
                reference=reference,
                mode=args.lesson_loss,
            )
            direct = args.beta * (direct_support + direct_query)
            (direct / scale).backward()
            losses["loss_S_direct"] = direct_support.detach().item()
            losses["loss_Q_direct"] = direct_query.detach().item()
            objective_value += direct.detach().item()
            if stash is not None:
                direct_norm = torch.nn.utils.clip_grad_norm_(
                    [q for q in model.parameters() if q.grad is not None], max_norm=1.0
                )
                losses["grad_norm_direct_pass"] = float(direct_norm)
                for q, held in stash:
                    q.grad = held if q.grad is None else q.grad.add_(held)
                del stash
        return {
            "unit_id": item["unit"]["id"],
            "domain": item["unit"]["domain"],
            "tokens": token_counts,
            "retention_ids": list(item["retention"]),
            "losses": {"objective": objective_value, **losses},
        }

    def run_step(items: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal step, cumulative_gpu_seconds, consecutive_nonfinite
        optimizer.zero_grad(set_to_none=True)
        lr = args.lr * min((step + 1) / warmup_steps, 1.0)
        for group in optimizer.param_groups:
            group["lr"] = lr
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        micro = [micro_step(item, len(items)) for item in items]
        grad_norm, skipped = _clip_and_step(model, optimizer)
        if skipped:
            consecutive_nonfinite += 1
        else:
            consecutive_nonfinite = 0
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall = time.perf_counter() - started
        cumulative_gpu_seconds += wall if device.type == "cuda" else 0.0
        step += 1
        losses = {
            key: _aggregate([entry["losses"][key] for entry in micro if key in entry["losses"]])
            for key in sorted({key for entry in micro for key in entry["losses"]})
        }
        guard = {
            key: losses.pop(key)
            for key in ("inner_alpha_used", "inner_accepted")
            if key in losses
        }
        record = {
            "step": step,
            "unit_id": micro[0]["unit_id"],
            "units": [entry["unit_id"] for entry in micro],
            "domain": micro[0]["domain"],
            "losses": losses,
            "tokens": {
                key: sum(entry["tokens"][key] for entry in micro) for key in ("S", "Q", "R")
            },
            "retention_ids": [
                example_id for entry in micro for example_id in entry["retention_ids"]
            ],
            "grad_norm": grad_norm,
            "skipped_nonfinite": skipped,
            "step_wall_seconds": wall,
            "cumulative_gpu_seconds": cumulative_gpu_seconds,
            "peak_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
            "lr": lr,
            "is_fast_path_available": fast_path,
            **({"beta": args.beta} if args.beta > 0 else {}),
            **({"grad_accum": len(items)} if args.grad_accum > 1 else {}),
            **(
                {"micro_losses": [entry["losses"] for entry in micro]}
                if args.grad_accum > 1
                else {}
            ),
            **guard,
        }
        telemetry.write(json.dumps(record, sort_keys=True) + "\n")
        telemetry.flush()
        print(json.dumps(record, sort_keys=True))
        if consecutive_nonfinite >= 3:
            telemetry.close()
            raise SystemExit(
                f"three consecutive non-finite gradient steps ending at step {step}; aborting"
            )
        return record

    def apply_choice_updates(records: list[ChoiceRecord]) -> None:
        nonlocal cumulative_gpu_seconds
        if not records:
            return
        choice_optimizer = _optimizer(model, 1e-6, dry_run=args.dry_run, eps=args.adam_eps)
        for record in records:
            started = time.perf_counter()
            result = choice_update(
                model,
                choice_optimizer,
                record.prompt_ids,
                record.choice_ids,
                record.old_logprob,
                record.reward,
                record.baseline,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            wall = time.perf_counter() - started
            cumulative_gpu_seconds += wall if device.type == "cuda" else 0.0
            entry = {
                "kind": "choice_update",
                "step": step,
                "sampling_checkpoint": record.sampling_checkpoint,
                "reward": record.reward,
                "baseline": record.baseline,
                **result,
                "step_wall_seconds": wall,
                "cumulative_gpu_seconds": cumulative_gpu_seconds,
            }
            telemetry.write(json.dumps(entry, sort_keys=True) + "\n")
            telemetry.flush()
            print(json.dumps(entry, sort_keys=True))

    def record_eval() -> None:
        _write_eval_row(
            telemetry,
            model,
            reference,
            tokenizer,
            heldout=heldout,
            exam=exam,
            window=window,
            device=device,
            step=step,
            out=args.out,
            cumulative_gpu_seconds=cumulative_gpu_seconds,
        )

    index = start_index
    if not args.choice_records_only:
        record_eval()
    while index < len(plan) and not args.choice_records_only:
        group = plan[index : index + args.grad_accum]
        run_step(group)
        for offset in range(len(group)):
            if pending_choices and _episode_boundary(plan, index + offset):
                apply_choice_updates([pending_choices.pop(0)])
        index += len(group)
        state = {
            "condition": args.condition,
            "step": step,
            "plan_index": index,
            "cumulative_gpu_seconds": cumulative_gpu_seconds,
        }
        for item in group:
            if (
                item["pass_end"]
                and item["pass"] == 1
                and item["block"] == manifest["blocks"][0]["name"]
            ):
                checkpoint = args.out / f"after_block_{item['block']}_pass_1"
            elif item["block_end"]:
                checkpoint = args.out / f"after_block_{item['block']}"
            else:
                continue
            _save_training_checkpoint(
                model,
                optimizer,
                checkpoint,
                resume_path,
                state,
                tokenizer,
                verify=args.verify_reload,
            )
            _prune_checkpoints(args.out, checkpoint, args.keep_checkpoints)
        if args.eval_every and step % args.eval_every == 0:
            record_eval()

    apply_choice_updates(pending_choices)

    final_state = {
        "condition": args.condition,
        "step": step,
        "plan_index": len(plan),
        "cumulative_gpu_seconds": cumulative_gpu_seconds,
    }
    final_name = "final" if args.condition == "meta" else "final_equal_exposure"
    final_path = args.out / final_name
    record_eval()
    _save_training_checkpoint(
        model, optimizer, final_path, resume_path, final_state, tokenizer, verify=args.verify_reload
    )
    _prune_checkpoints(args.out, final_path, args.keep_checkpoints)

    if args.condition == "control" and args.match_telemetry:
        target = _matched_gpu_seconds(args.match_telemetry)
        extra_started = cumulative_gpu_seconds
        rng = random.Random(args.seed + 1_000_003)
        all_examples = sorted(
            {
                example_id
                for unit in manifest["units"]
                for example_id in (unit["support"], unit["query"])
            }
        )
        if windowed:
            all_examples = list(pool)
        while cumulative_gpu_seconds < target and cumulative_gpu_seconds - extra_started < args.extra_gpu_seconds:
            group = []
            for _ in range(args.grad_accum):
                unit = manifest["_units"][rng.choice(list(manifest["_units"]))]
                candidates = [
                    example_id
                    for example_id in all_examples
                    if example_id not in (unit["support"], unit["query"])
                ]
                replay = rng.sample(candidates, min(args.retention_examples, len(candidates)))
                group.append({"unit": unit, "retention": replay})
            run_step(group)
        if cumulative_gpu_seconds < target:
            raise SystemExit(
                f"cost matching stopped at {cumulative_gpu_seconds:.1f}s before target {target:.1f}s; "
                "increase --extra-gpu-seconds"
            )
        final_state.update(step=step, cumulative_gpu_seconds=cumulative_gpu_seconds)
        _save_training_checkpoint(
            model,
            optimizer,
            args.out / "final_cost_matched",
            resume_path,
            final_state,
            tokenizer,
            verify=args.verify_reload,
        )
        _prune_checkpoints(
            args.out, args.out / "final_cost_matched", args.keep_checkpoints
        )
    telemetry.close()
    print(f"saved {final_name} to {args.out / final_name}")


if __name__ == "__main__":
    main()
