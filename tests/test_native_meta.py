#!/usr/bin/env python3
"""Focused CPU checks for the native-block bilevel meta-learning rule."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
from transformers.utils import logging as transformers_logging

from native_meta import meta as meta_module
from native_meta.choice_credit import (
    ChoiceRecord,
    choice_update,
    log_choice_probability,
    running_baseline,
)
from native_meta.meta import (
    _adapted_fast_params,
    _meta_objective_impl,
    fast_adapt,
    fast_block_params,
    load_checkpoint,
    masked_token_loss,
    meta_objective,
    prepare_fast_block,
    save_checkpoint,
    sft_objective,
)
from native_meta.train import (
    _clip_and_step,
    _configure_checkpointing,
    _optimizer,
    _plan,
    _read_manifest,
    _restore_fast_block,
    _retention_pool,
    _save_training_checkpoint,
    _unit_tensors,
)

ROOT = Path(__file__).resolve().parents[1]
FINITE_ATOL = 3e-5
FINITE_RTOL = 3e-3
transformers_logging.disable_progress_bar()


def _cli_env() -> dict[str, str]:
    env = dict(os.environ)
    src = str(ROOT / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src}{os.pathsep}{existing}" if existing else src
    return env


def tiny_model(dtype: torch.dtype = torch.float32) -> Qwen3_5ForCausalLM:
    torch.manual_seed(7)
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
    return Qwen3_5ForCausalLM(config).to(dtype=dtype).eval()


def example(ids: list[int], mask: list[int] | None = None) -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "loss_mask": torch.tensor(mask or [0, 0, *([1] * (len(ids) - 2))], dtype=torch.long),
    }


def unit() -> dict:
    return {
        "support": example([1, 2, 3, 4, 5, 6]),
        "query": example([1, 8, 9, 10, 11, 12]),
        "retention": [example([1, 14, 15, 16, 17, 18])],
    }


def skeleton_manifest(examples: dict) -> dict:
    return {
        "model": {
            "repo": "Qwen/Qwen3.5-4B",
            "revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
            "enable_thinking": False,
        },
        "caps": {"support_tokens": 10000, "query_tokens": 10000, "retention_tokens": 5000},
        "examples": examples,
        "units": [
            {"id": "u1", "domain": "swe", "support": "s1", "query": "q1", "pairing_rationale": "same invariant"},
            {"id": "u2", "domain": "rnd", "support": "s2", "query": "q2", "pairing_rationale": "same method"},
        ],
        "blocks": [{"name": "swe", "units": ["u1"]}, {"name": "rnd", "units": ["u2"]}],
        "adapt_support": ["s1"],
        "exclusions": {"held_out_ids": [], "asserted": True},
    }


class TextChatTokenizer:
    def __init__(self) -> None:
        self.last_prompt = ""

    def apply_chat_template(self, conversation, *, tokenize=True, **kwargs) -> str:
        assert tokenize is False
        return " ".join(f"<{message['role']}> {message['content']}" for message in conversation)

    def __call__(self, text: str, *, return_tensors=None, add_special_tokens=True):
        assert isinstance(text, str) and return_tensors == "pt"
        self.last_prompt = text
        ids = [(len(word) % 500) + 1 for word in text.split()]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


def manual_loss(model, item: dict[str, torch.Tensor]) -> torch.Tensor:
    ids, mask = item["input_ids"].unsqueeze(0), item["loss_mask"][1:] == 1
    logits = model(input_ids=ids, use_cache=False).logits[0, :-1][mask]
    return F.cross_entropy(logits, ids[0, 1:][mask])


def write_cli_manifest(root: Path) -> Path:
    examples_dir = root / "examples"
    examples_dir.mkdir()
    records = {
        "s1": ([1, 2, 3, 4, 5], [0, 0, 1, 1, 1], "success"),
        "q1": ([1, 6, 7, 8, 9], [0, 0, 1, 1, 1], "failure_outcome"),
        "s2": ([1, 10, 11, 12, 13], [0, 0, 1, 1, 1], "rnd_improvement"),
        "q2": ([1, 14, 15, 16, 17], [0, 0, 1, 1, 1], "rnd_improvement"),
    }
    manifest_examples = {}
    for example_id, (ids, mask, kind) in records.items():
        record = {
            "input_ids": ids,
            "loss_mask": mask,
            "messages": [{"role": "user", "content": example_id}],
            "tokens": len(ids),
            "trained_tokens": sum(mask),
        }
        (examples_dir / f"{example_id}.json").write_text(json.dumps(record))
        manifest_examples[example_id] = {
            "file": f"examples/{example_id}.json",
            "domain": "swe" if example_id.endswith("1") else "rnd",
            "kind": kind,
            "source": {"record": example_id, "commit": "deadbeef"},
            "tokens": len(ids),
            "trained_tokens": sum(mask),
        }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(skeleton_manifest(manifest_examples)))
    return manifest_path


def train_argv(manifest_path: Path, out: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "native_meta.train",
        "--manifest",
        str(manifest_path),
        "--condition",
        "meta",
        "--out",
        str(out),
        "--passes",
        "1",
        "--max-units",
        "2",
        "--dry-run",
        "--keep-checkpoints",
        "1",
    ]


class MetaChecks(unittest.TestCase):
    def test_01_finite_difference(self) -> None:
        model = tiny_model(torch.float64)
        tensors = unit() | {"retention": []}
        objective, _ = meta_objective(model, tensors, alpha=0.08, lam=1.0, inner_steps=1)
        named = {
            "early_layer": model.model.layers[0].mlp.down_proj.weight,
            "embedding": model.model.embed_tokens.weight,
            "fast_block": model.model.layers[-1].mlp.down_proj.weight,
        }
        analytic = torch.autograd.grad(objective, tuple(named.values()))
        epsilon = 3e-4
        for (label, parameter), gradient in zip(named.items(), analytic, strict=True):
            flat_index = gradient.abs().argmax().item()
            index = tuple(torch.unravel_index(torch.tensor(flat_index), parameter.shape))
            expected = gradient[index].item()
            original = parameter[index].item()
            with torch.no_grad():
                parameter[index] = original + epsilon
            plus = meta_objective(model, tensors, 0.08, 1.0, 1)[0].item()
            with torch.no_grad():
                parameter[index] = original - epsilon
            minus = meta_objective(model, tensors, 0.08, 1.0, 1)[0].item()
            with torch.no_grad():
                parameter[index] = original
            measured = (plus - minus) / (2 * epsilon)
            error = abs(expected - measured)
            tolerance = FINITE_ATOL + FINITE_RTOL * abs(measured)
            self.assertLessEqual(error, tolerance, f"{label}: error={error} tol={tolerance}")

    def test_02_through_update_terms(self) -> None:
        source = tiny_model(torch.bfloat16)
        prepare_fast_block(source)
        state = source.state_dict()

        def gradient(*, create_graph: bool, detach: bool) -> torch.Tensor:
            model = tiny_model(torch.bfloat16)
            prepare_fast_block(model)
            model.load_state_dict(state)
            objective, _ = _meta_objective_impl(
                model,
                unit(),
                alpha=0.3,
                lam=1.0,
                inner_steps=1,
                create_graph=create_graph,
                detach_support_features=detach,
            )
            return torch.autograd.grad(objective, model.model.layers[0].mlp.down_proj.weight)[0]

        exact = gradient(create_graph=True, detach=False)
        detached = gradient(create_graph=True, detach=True)
        first_order = gradient(create_graph=False, detach=False)
        self.assertGreater((exact - detached).abs().max().item(), 1e-7)
        self.assertGreater((exact - first_order).abs().max().item(), 1e-7)

    def test_02a_bf16_backbone_preserves_fast_updates(self) -> None:
        alpha = 0.0001
        query = example([1, 443, 51, 223, 262, 153, 280, 454, 450, 207, 92, 301])
        model = tiny_model(torch.bfloat16)
        prepare_fast_block(model)
        start = {
            name: parameter.detach().clone()
            for name, parameter in fast_block_params(model).items()
        }
        self.assertTrue(all(parameter.dtype == torch.float32 for parameter in start.values()))
        self.assertEqual(model.model.layers[0].mlp.down_proj.weight.dtype, torch.bfloat16)
        query_before = masked_token_loss(model, query).detach()
        adapted, _, _, _, _ = _adapted_fast_params(model, unit()["support"], alpha, 1)
        changed_fraction = sum(
            (adapted[name].detach().bfloat16() != parameter.bfloat16()).sum().item()
            for name, parameter in start.items()
        ) / sum(parameter.numel() for parameter in start.values())
        query_after = masked_token_loss(model, query, adapted).detach()
        self.assertTrue(any(not torch.equal(start[name], adapted[name]) for name in start))
        self.assertLess(changed_fraction, 0.5)
        self.assertNotEqual(query_before.item(), query_after.item())

        persistent = tiny_model(torch.bfloat16)
        prepare_fast_block(persistent)
        persistent_start = {
            name: parameter.detach().clone()
            for name, parameter in fast_block_params(persistent).items()
        }
        persistent_before = masked_token_loss(persistent, query).detach()
        fast_adapt(persistent, [unit()["support"]], alpha=alpha)
        persistent_after = masked_token_loss(persistent, query).detach()
        self.assertTrue(
            any(
                not torch.equal(persistent_start[name], parameter)
                for name, parameter in fast_block_params(persistent).items()
            )
        )
        self.assertNotEqual(persistent_before.item(), persistent_after.item())

    def test_02b_prefix_checkpointing_preserves_exact_gradient(self) -> None:
        model = tiny_model().train()
        _configure_checkpointing(model)
        objective, _ = meta_objective(model, unit(), 0.05, 1.0, 1)
        objective.backward()
        flags = [layer.gradient_checkpointing for layer in model.model.layers]
        self.assertEqual(flags, [True, True, True, False])
        self.assertGreater(model.model.layers[0].mlp.down_proj.weight.grad.abs().max().item(), 0)
        self.assertGreater(model.model.layers[-1].mlp.down_proj.weight.grad.abs().max().item(), 0)

    def test_03_query_retention_do_not_leak_into_inner_update(self) -> None:
        model = tiny_model()
        original = unit()
        changed = copy.deepcopy(original)
        changed["query"]["input_ids"][2] = 111
        changed["retention"][0]["input_ids"][3] = 222
        left = _adapted_fast_params(model, original["support"], 0.05, 1)[0]
        right = _adapted_fast_params(model, changed["support"], 0.05, 1)[0]
        self.assertTrue(all(torch.equal(left[name], right[name]) for name in left))

    def test_04_failure_outcome_mask(self) -> None:
        model = tiny_model()
        left = example([1, 2, 3, 4, 5], [0, 0, 1, 1, 0])
        right = example([1, 2, 3, 4, 99], [0, 0, 1, 1, 0])
        self.assertTrue(torch.equal(masked_token_loss(model, left), masked_token_loss(model, right)))

    def test_05_save_reload_parity(self) -> None:
        fixed = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
        model = tiny_model()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with torch.no_grad():
                base_logits = model(input_ids=fixed, use_cache=False).logits
            save_checkpoint(model, root / "base")
            reloaded_base = load_checkpoint(root / "base")
            with torch.no_grad():
                self.assertTrue(
                    torch.equal(base_logits, reloaded_base(input_ids=fixed, use_cache=False).logits)
                )

            fast_adapt(model, [unit()["support"]], alpha=0.05, inner_steps=1)
            with torch.no_grad():
                adapted_logits = model(input_ids=fixed, use_cache=False).logits
            save_checkpoint(model, root / "adapted")
            reloaded_adapted = load_checkpoint(root / "adapted")
            with torch.no_grad():
                self.assertTrue(
                    torch.equal(adapted_logits, reloaded_adapted(input_ids=fixed, use_cache=False).logits)
                )

    def test_05b_bf16_checkpoint_reloads_float32_fast_block(self) -> None:
        from safetensors.torch import load_file

        model = tiny_model(torch.bfloat16)
        prepare_fast_block(model)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            save_checkpoint(model, path)
            state = load_file(path / "model.safetensors")
            self.assertTrue(
                all(value.dtype == torch.bfloat16 for value in state.values() if value.is_floating_point())
            )
            reloaded = load_checkpoint(path, torch.bfloat16)
            self.assertTrue(
                all(parameter.dtype == torch.float32 for parameter in fast_block_params(reloaded).values())
            )
            self.assertEqual(reloaded.model.layers[0].mlp.down_proj.weight.dtype, torch.bfloat16)

    def test_05c_parity_probe_tokenizes_rendered_text(self) -> None:
        from native_meta.adapt import _probe_ids

        tokenizer = TextChatTokenizer()
        ids = _probe_ids(tokenizer, torch.device("cpu"))
        self.assertEqual(ids.dtype, torch.long)
        self.assertEqual(ids.shape, (1, len(tokenizer.last_prompt.split())))
        self.assertIn("State one invariant", tokenizer.last_prompt)
        with torch.no_grad():
            tiny_model()(input_ids=ids, use_cache=False)
        fallback = _probe_ids(None, torch.device("cpu"))
        self.assertTrue(torch.equal(fallback, torch.tensor([[1, 2, 3, 4]], dtype=torch.long)))

    def test_06_control_is_plain_sft_and_updates_all_parameters(self) -> None:
        model = tiny_model()
        tensors = unit()
        tensors["retention"][0]["loss_mask"] = torch.tensor([0, 0, 1, 1, 0, 0])
        tensors["retention"].append(example([1, 20, 21, 22, 23, 24], [0, 0, 1, 1, 1, 1]))
        lam = 0.7
        objective, _ = sft_objective(model, tensors, lam)
        retention_counts = [int(item["loss_mask"][1:].sum()) for item in tensors["retention"]]
        retention_reference = sum(
            (
                manual_loss(model, item) * count
                for item, count in zip(tensors["retention"], retention_counts, strict=True)
            ),
            torch.zeros(()),
        ) / sum(retention_counts)
        reference = (
            manual_loss(model, tensors["support"])
            + manual_loss(model, tensors["query"])
            + lam * retention_reference
        )
        self.assertTrue(torch.allclose(objective, reference, atol=1e-6, rtol=1e-6))
        before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=1e-2, betas=(0.9, 0.95), weight_decay=0.0, foreach=False
        )
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
        unchanged = [name for name, parameter in model.named_parameters() if torch.equal(before[name], parameter)]
        self.assertEqual(unchanged, [])

    def test_06d_nonfinite_gradient_is_dropped(self) -> None:
        model = tiny_model()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, foreach=False)
        optimizer.zero_grad(set_to_none=True)
        masked_token_loss(model, unit()["support"]).backward()
        finite_norm, finite_skipped = _clip_and_step(model, optimizer)
        self.assertFalse(finite_skipped)
        self.assertTrue(torch.isfinite(torch.tensor(finite_norm)))

        before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        optimizer.zero_grad(set_to_none=True)
        (masked_token_loss(model, unit()["support"]) * float("nan")).backward()
        norm, skipped = _clip_and_step(model, optimizer)
        self.assertTrue(skipped)
        self.assertFalse(torch.isfinite(torch.tensor(norm)))
        self.assertTrue(
            all(
                torch.equal(before[name], parameter) and parameter.isfinite().all()
                for name, parameter in model.named_parameters()
            )
        )
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_06e_manifest_requires_populated_blocks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest.json"

            def read(mutate) -> None:
                manifest = skeleton_manifest({})
                mutate(manifest)
                path.write_text(json.dumps(manifest))
                _read_manifest(path)

            read(lambda manifest: None)
            with self.assertRaisesRegex(ValueError, "no units"):
                read(lambda manifest: manifest["blocks"][1].update(units=[]))
            read(lambda manifest: manifest["blocks"].pop(1))
            read(lambda manifest: manifest["blocks"].pop(0))
            with self.assertRaisesRegex(ValueError, "no blocks with units"):
                read(lambda manifest: manifest.update(blocks=[]))

    def test_06f_resume_restores_float32_fast_block(self) -> None:
        model = tiny_model(torch.bfloat16)
        prepare_fast_block(model)
        with torch.no_grad():
            for parameter in fast_block_params(model).values():
                parameter.add_(parameter.abs() * 1e-4)
        expected = {
            name: parameter.detach().clone()
            for name, parameter in fast_block_params(model).items()
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, foreach=False)
            _save_training_checkpoint(
                model, optimizer, root / "named", root / "resume", {"step": 0}, None
            )
            reloaded = load_checkpoint(root / "resume", torch.bfloat16)
            rounded = fast_block_params(reloaded)
            self.assertFalse(any(torch.equal(expected[name], rounded[name]) for name in expected))
            saved = torch.load(root / "resume/training_state.pt", weights_only=True)
            self.assertTrue(_restore_fast_block(reloaded, saved["fast_block_fp32"]))
            restored = fast_block_params(reloaded)
            self.assertTrue(all(torch.equal(expected[name], restored[name]) for name in expected))

    def test_06g_fast_adapt_freezes_non_fast_parameters(self) -> None:
        model = tiny_model()
        early = model.model.layers[0].mlp.down_proj.weight
        fast = model.model.layers[-1].mlp.down_proj.weight
        observed: list[tuple[bool, bool]] = []
        original = meta_module.masked_token_loss

        def spy(*args, **kwargs):
            observed.append((early.requires_grad, fast.requires_grad))
            return original(*args, **kwargs)

        with mock.patch.object(meta_module, "masked_token_loss", spy):
            fast_adapt(model, [unit()["support"]], alpha=0.05)
        self.assertTrue(observed)
        self.assertTrue(all(inside == (False, True) for inside in observed))
        self.assertTrue(early.requires_grad and fast.requires_grad)

    def test_06b_kahan_bf16_drift_matches_fp32(self) -> None:
        torch.manual_seed(23)
        base = torch.nn.Linear(8, 4, bias=False)
        with torch.no_grad():
            base.weight.uniform_(-0.035, 0.035)
        inputs = torch.randn(16, 8)
        targets = torch.randn(16, 4)

        def train_linear(dtype: torch.dtype, *, kahan: bool) -> torch.Tensor:
            model = copy.deepcopy(base).to(dtype)
            before = model.weight.detach().float().clone()
            optimizer = None if kahan else torch.optim.AdamW(
                model.parameters(),
                lr=1e-5,
                betas=(0.9, 0.95),
                eps=1e-8,
                weight_decay=0.0,
                foreach=False,
            )
            states = {
                parameter: [torch.zeros_like(parameter) for _ in range(3)]
                for parameter in model.parameters()
            }
            for step in range(1, 31):
                model.zero_grad(set_to_none=True)
                loss = F.mse_loss(model(inputs.to(dtype)).float(), targets)
                loss.backward()
                if optimizer is not None:
                    optimizer.step()
                    continue
                with torch.no_grad():
                    for parameter in model.parameters():
                        first, second, compensation = states[parameter]
                        first.mul_(0.9).add_(parameter.grad, alpha=0.1)
                        second.mul_(0.95).addcmul_(parameter.grad, parameter.grad, value=0.05)
                        update = (first / (1 - 0.9**step)) / (
                            (second / (1 - 0.95**step)).sqrt().add_(1e-8)
                        )
                        compensated = compensation - 1e-5 * update
                        previous = parameter.clone()
                        parameter.add_(compensated)
                        compensation.copy_(compensated + (previous - parameter))
            return (model.weight.detach().float() - before).flatten()

        reference = train_linear(torch.float32, kahan=False)
        plain = train_linear(torch.bfloat16, kahan=False)
        compensated = train_linear(torch.bfloat16, kahan=True)
        reference_norm = reference.norm().item()
        self.assertLess(abs(compensated.norm().item() / reference_norm - 1), 0.10)
        self.assertGreater(abs(plain.norm().item() / reference_norm - 1), 0.10)

    def test_06c_real_optimizer_enables_kahan(self) -> None:
        captured = {}

        class FakeAdamW:
            def __init__(self, parameters, **kwargs):
                captured.update(kwargs)
                captured["parameters"] = list(parameters)

        fake_optimi = types.SimpleNamespace(AdamW=FakeAdamW)
        model = torch.nn.Linear(2, 2)
        with mock.patch.dict(sys.modules, {"optimi": fake_optimi}):
            optimizer = _optimizer(model, 1e-5, dry_run=False)
        self.assertIsInstance(optimizer, FakeAdamW)
        self.assertIs(captured["kahan_sum"], True)
        self.assertEqual(captured["lr"], 1e-5)

    def test_07_cli_dry_runs(self) -> None:
        env = _cli_env()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = write_cli_manifest(root)
            train_out = root / "train"
            train_command = train_argv(manifest_path, train_out)
            trained = subprocess.run(
                train_command, cwd=ROOT, env=env, text=True, capture_output=True, timeout=120
            )
            self.assertEqual(trained.returncode, 0, trained.stdout + trained.stderr)
            calibrated = subprocess.run(
                train_command + ["--calibrate-alpha"],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
                timeout=120,
            )
            self.assertEqual(calibrated.returncode, 0, calibrated.stdout + calibrated.stderr)
            calibration = [
                json.loads(line)
                for line in calibrated.stdout.splitlines()
                if line.startswith("{")
            ]
            per_alpha = [record for record in calibration if "alpha" in record]
            self.assertEqual(
                [record["alpha"] for record in per_alpha],
                [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3],
            )
            selected = [record["selected_alpha"] for record in calibration if "selected_alpha" in record]
            self.assertEqual(len(selected), 1)
            qualifying = [
                record["alpha"]
                for record in per_alpha
                if record["loss_S_after_inner"] < record["loss_S_before"]
                and record["loss_Q"] <= 1.05 * record["loss_Q_base"]
            ]
            self.assertEqual(selected[0], max(qualifying) if qualifying else "none")

            resume_command = train_command.copy()
            resume_command[resume_command.index(str(train_out))] = str(root / "resumed")
            resume_command += ["--resume", str(train_out / "resume")]
            resumed = subprocess.run(
                resume_command, cwd=ROOT, env=env, text=True, capture_output=True, timeout=120
            )
            self.assertEqual(resumed.returncode, 0, resumed.stdout + resumed.stderr)
            self.assertTrue((root / "resumed/final/model.safetensors").exists())
            stashes = [
                torch.load(path / "resume/training_state.pt", weights_only=True)["fast_block_fp32"]
                for path in (train_out, root / "resumed")
            ]
            self.assertTrue(
                stashes[0]
                and all(torch.equal(stashes[0][name], stashes[1][name]) for name in stashes[0])
            )
            adapt_command = [
                sys.executable,
                "-m",
                "native_meta.adapt",
                "--checkpoint",
                str(train_out / "final"),
                "--manifest",
                str(manifest_path),
                "--examples",
                "adapt_support",
                "--out",
                str(root / "adapted"),
                "--dry-run",
            ]
            adapted = subprocess.run(
                adapt_command, cwd=ROOT, env=env, text=True, capture_output=True, timeout=120
            )
            self.assertEqual(adapted.returncode, 0, adapted.stdout + adapted.stderr)
            self.assertTrue((root / "adapted/adapt_log.json").exists())

    def test_08_no_resume_state_writes_only_named_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            out = root / "train"
            completed = subprocess.run(
                train_argv(write_cli_manifest(root), out) + ["--no-resume-state"],
                cwd=ROOT,
                env=_cli_env(),
                text=True,
                capture_output=True,
                timeout=120,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            self.assertTrue((out / "final/model.safetensors").exists())
            self.assertFalse((out / "resume").exists())
            self.assertEqual(sorted(out.rglob("training_state.pt")), [])

    def test_09_alpha_guard_halves_an_overshooting_inner_step(self) -> None:
        model = tiny_model(torch.float64)
        support = example([1, 7, 7, 7, 7, 7, 7, 7])
        params = dict(fast_block_params(model))
        loss = masked_token_loss(model, support, params)
        gradients = torch.autograd.grad(loss, tuple(params.values()))

        def loss_at(alpha: float) -> float:
            trial = {
                name: (parameter - alpha * gradient).detach()
                for (name, parameter), gradient in zip(params.items(), gradients, strict=True)
            }
            with torch.no_grad():
                return masked_token_loss(model, support, trial).item()

        self.assertGreater(loss_at(1.0), loss.item())
        self.assertLess(loss_at(0.5), loss.item())

        adapted, before, after, alpha_used, accepted = _adapted_fast_params(model, support, 1.0, 1)
        self.assertEqual((alpha_used, accepted), (0.5, True))
        self.assertLess(after.item(), before.item())
        _, before_big, after_big, alpha_big, accepted_big = _adapted_fast_params(
            tiny_model(torch.float64), support, 8.0, 1
        )
        self.assertEqual((alpha_big, accepted_big), (1.0, False))
        self.assertGreater(after_big.item(), before_big.item())

        log = fast_adapt(tiny_model(), [support], alpha=1.0)
        self.assertEqual((log[0]["inner_alpha_used"], log[0]["inner_accepted"]), (0.5, True))

    def test_09b_alpha_guard_is_a_noop_when_the_first_step_lowers_the_loss(self) -> None:
        model = tiny_model()
        _, before, after, alpha_used, accepted = _adapted_fast_params(
            model, unit()["support"], 0.05, 1
        )
        self.assertEqual((alpha_used, accepted), (0.05, True))
        self.assertLess(after.item(), before.item())
        _, diagnostics = meta_objective(model, unit(), 0.05, 1.0, 1)
        self.assertEqual(diagnostics["inner_alpha_used"], 0.05)
        self.assertIs(diagnostics["inner_accepted"], True)

    def test_09c_finite_difference_at_the_accepted_alpha(self) -> None:
        model = tiny_model(torch.float64)
        tensors = {
            "support": example([1, 7, 7, 7, 7, 7, 7, 7]),
            "query": example([1, 8, 9, 10, 11, 12]),
            "retention": [],
        }
        objective, diagnostics = meta_objective(model, tensors, alpha=1.0, lam=1.0, inner_steps=1)
        self.assertEqual(diagnostics["inner_alpha_used"], 0.5)
        named = {
            "early_layer": model.model.layers[0].mlp.down_proj.weight,
            "fast_block": model.model.layers[-1].mlp.down_proj.weight,
        }
        analytic = torch.autograd.grad(objective, tuple(named.values()))
        epsilon = 3e-4
        for (label, parameter), gradient in zip(named.items(), analytic, strict=True):
            flat_index = gradient.abs().argmax().item()
            index = tuple(torch.unravel_index(torch.tensor(flat_index), parameter.shape))
            expected = gradient[index].item()
            original = parameter[index].item()
            evaluated = []
            for offset in (epsilon, -epsilon):
                with torch.no_grad():
                    parameter[index] = original + offset
                value, perturbed = meta_objective(model, tensors, 1.0, 1.0, 1)
                self.assertEqual(perturbed["inner_alpha_used"], 0.5)
                evaluated.append(value.item())
            with torch.no_grad():
                parameter[index] = original
            measured = (evaluated[0] - evaluated[1]) / (2 * epsilon)
            error = abs(expected - measured)
            tolerance = FINITE_ATOL + FINITE_RTOL * abs(measured)
            self.assertLessEqual(error, tolerance, f"{label}: error={error} tol={tolerance}")

    def test_10_choice_update_follows_the_advantage(self) -> None:
        prompt, choice = [1, 2, 3, 4], [5, 6]
        for reward, rises in ((1.0, True), (-1.0, False)):
            model = tiny_model()
            old = log_choice_probability(model, None, prompt, choice)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=1e-2, weight_decay=0.0, foreach=False
            )
            result = choice_update(model, optimizer, prompt, choice, old, reward, 0.0)
            new = log_choice_probability(model, None, prompt, choice)
            self.assertAlmostEqual(result["ratio"], 1.0, places=5)
            self.assertAlmostEqual(result["new_logprob"], old, places=4)
            self.assertFalse(result["clipped"])
            if rises:
                self.assertGreater(new, old)
            else:
                self.assertLess(new, old)
            self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

        model = tiny_model()
        before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        old = log_choice_probability(model, None, prompt, choice)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0, foreach=False)
        zero = choice_update(model, optimizer, prompt, choice, old, 0.25, 0.25)
        self.assertEqual((zero["advantage"], zero["loss"]), (0.0, 0.0))
        self.assertTrue(
            all(torch.equal(before[name], parameter) for name, parameter in model.named_parameters())
        )

    def test_10b_ratio_is_clipped_when_the_model_changed(self) -> None:
        import math

        prompt, choice = [1, 2, 3, 4], [5, 6]
        model = tiny_model()
        old = log_choice_probability(model, None, prompt, choice)
        torch.manual_seed(11)
        with torch.no_grad():
            for parameter in fast_block_params(model).values():
                parameter.add_(torch.randn_like(parameter) * 1.5)
        ratio = math.exp(log_choice_probability(model, None, prompt, choice) - old)
        self.assertFalse(0.8 <= ratio <= 1.2)
        advantage = 1.0 if ratio > 1.2 else -1.0
        clipped_ratio = min(max(ratio, 0.8), 1.2)
        before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0, foreach=False)
        result = choice_update(model, optimizer, prompt, choice, old, advantage, 0.0)
        self.assertTrue(result["clipped"])
        self.assertAlmostEqual(
            result["loss"], -min(ratio * advantage, clipped_ratio * advantage), places=5
        )
        self.assertTrue(
            all(torch.equal(before[name], parameter) for name, parameter in model.named_parameters())
        )

    def test_10c_choice_record_round_trip(self) -> None:
        record = ChoiceRecord([1, 2], [3], -1.5, "out/final", 0.25, 0.1)
        self.assertEqual(ChoiceRecord.from_json(record.to_json()), record)
        extra = json.loads(record.to_json()) | {"episode_id": "rnd_reparam_01"}
        self.assertEqual(ChoiceRecord.from_json(extra), record)
        self.assertEqual(running_baseline([]), 0.0)
        self.assertEqual(running_baseline([1.0, 2.0]), 1.5)

    def test_10d_choice_records_do_not_change_the_unit_updates(self) -> None:
        env = _cli_env()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = write_cli_manifest(root)
            records_path = root / "choices.json"
            record = ChoiceRecord([1, 2, 3, 4], [5, 6], -1.0, "base", 1.0, 0.0)
            records_path.write_text(f"[{record.to_json()}]")
            outputs = {}
            for name, extra in (("plain", []), ("choice", ["--choice-records", str(records_path)])):
                out = root / name
                completed = subprocess.run(
                    train_argv(manifest_path, out) + extra,
                    cwd=ROOT,
                    env=env,
                    text=True,
                    capture_output=True,
                    timeout=180,
                )
                self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                outputs[name] = [
                    json.loads(line)
                    for line in (out / "telemetry.jsonl").read_text().splitlines()
                    if line.strip()
                ]
            plain = outputs["plain"]
            units = [entry for entry in outputs["choice"] if entry.get("kind") != "choice_update"]
            updates = [entry for entry in outputs["choice"] if entry.get("kind") == "choice_update"]
            self.assertEqual(len(updates), 1)
            self.assertEqual(len(units), len(plain))
            timing = ("step_wall_seconds", "cumulative_gpu_seconds")
            for left, right in zip(plain, units, strict=True):
                self.assertEqual(
                    {key: value for key, value in left.items() if key not in timing},
                    {key: value for key, value in right.items() if key not in timing},
                )
            self.assertNotEqual(
                (root / "plain/final/model.safetensors").read_bytes(),
                (root / "choice/final/model.safetensors").read_bytes(),
            )

    def test_11_init_checkpoint_starts_from_its_weights(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = write_cli_manifest(root)
            save_checkpoint(tiny_model(), root / "base")
            out = root / "train"
            completed = subprocess.run(
                train_argv(manifest_path, out) + ["--init-checkpoint", str(root / "base")],
                cwd=ROOT,
                env=_cli_env(),
                text=True,
                capture_output=True,
                timeout=180,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            first = json.loads((out / "telemetry.jsonl").read_text().splitlines()[0])
            manifest = _read_manifest(manifest_path)
            plan = _plan(manifest, 1, 1, 20260917)
            tensors, _ = _unit_tensors(manifest_path, manifest, plan[0], torch.device("cpu"))
            with torch.no_grad():
                expected = masked_token_loss(
                    load_checkpoint(root / "base"), tensors["support"]
                ).item()
            self.assertAlmostEqual(first["losses"]["loss_S_before"], expected, places=5)

    def test_12_retention_pool_supplies_replay_for_the_first_unit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = write_cli_manifest(root)
            manifest = _read_manifest(manifest_path)
            without = _plan(manifest, 1, 1, 20260917)
            self.assertEqual(without[0]["retention"], [])

            entry = dict(manifest["examples"]["q2"], id="pooled_q2")
            path = root / "pool.json"
            path.write_text(json.dumps({"retention_pool": ["q1", entry]}))
            pool = _retention_pool(manifest, path)
            self.assertEqual(pool, ["q1", "pooled_q2"])
            with_pool = _plan(manifest, 1, 1, 20260917, pool)
            self.assertTrue(all(item["retention"] for item in with_pool))
            _, counts = _unit_tensors(
                manifest_path, manifest, with_pool[0], torch.device("cpu")
            )
            self.assertGreater(counts["R"], 0)

    def test_13_choice_records_only_updates_without_a_unit_loop(self) -> None:
        env = _cli_env()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = write_cli_manifest(root)
            base = root / "base"
            save_checkpoint(tiny_model(), base)
            records_path = root / "choices.json"
            records_path.write_text(
                f"[{ChoiceRecord([1, 2, 3, 4], [5, 6], -1.0, 'base', 1.0, 0.0).to_json()}]"
            )
            out = root / "train"
            completed = subprocess.run(
                train_argv(manifest_path, out)
                + [
                    "--init-checkpoint",
                    str(base),
                    "--choice-records",
                    str(records_path),
                    "--choice-records-only",
                ],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
                timeout=180,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            records = [
                json.loads(line)
                for line in (out / "telemetry.jsonl").read_text().splitlines()
                if line.strip()
            ]
            self.assertEqual([entry["kind"] for entry in records], ["choice_update"])
            self.assertNotEqual(
                (base / "model.safetensors").read_bytes(),
                (out / "final/model.safetensors").read_bytes(),
            )


if __name__ == "__main__":
    unittest.main()
