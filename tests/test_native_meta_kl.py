#!/usr/bin/env python3
"""Focused CPU checks for the KL anchor, windows, accumulation, and reload."""

from __future__ import annotations

import argparse
import copy
import tempfile
import unittest
from pathlib import Path

import torch

from native_meta import drift
from native_meta.meta import (
    RETENTION_WARMUP,
    _backbone,
    bf16_fast_block,
    fast_block_params,
    kl_to_reference,
    load_fast_block_fp32,
    masked_token_loss,
    meta_objective,
    restrict_trainable,
    save_checkpoint,
    seeded_window,
    sft_objective,
    target_loss,
    verify_reload,
    window_example,
)
from native_meta.train import _aggregate, _clip_and_step, _layer_range, _tiny_model


def _example(length: int = 24, start: int = 8) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    mask = torch.zeros(length, dtype=torch.long)
    mask[start:] = 1
    return {"input_ids": torch.randint(0, 512, (length,)), "loss_mask": mask}


class KLAnchorTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = _tiny_model()
        self.reference = copy.deepcopy(self.model).eval()
        for parameter in self.reference.parameters():
            parameter.requires_grad_(False)
        self.example = _example()

    def test_zero_against_itself(self) -> None:
        value = kl_to_reference(self.model, self.reference, self.example)
        self.assertAlmostEqual(float(value), 0.0, places=6)

    def test_positive_after_a_perturbation_and_differentiable(self) -> None:
        with torch.no_grad():
            for parameter in fast_block_params(self.model).values():
                parameter.add_(0.05)
        value = kl_to_reference(self.model, self.reference, self.example)
        self.assertGreater(float(value), 0.0)
        value.backward()
        for name, parameter in fast_block_params(self.model).items():
            self.assertIsNotNone(parameter.grad, name)
            self.assertGreater(float(parameter.grad.abs().sum()), 0.0, name)
        backbone, _ = _backbone(self.model)
        first_layer = backbone.layers[0].mlp.down_proj.weight
        self.assertIsNotNone(first_layer.grad)
        self.assertGreater(float(first_layer.grad.abs().sum()), 0.0)

    def test_meta_condition_scores_the_anchor_at_the_adapted_block(self) -> None:
        unit = {
            "support": _example(),
            "query": _example(24, 10),
            "retention": [_example()],
        }
        objective, diagnostics = meta_objective(
            self.model, unit, 0.1, 1.0, 1, reference=self.reference, retention_mode="kl"
        )
        self.assertGreater(diagnostics["loss_R"], 0.0)
        objective.backward()
        for name, parameter in fast_block_params(self.model).items():
            self.assertGreater(float(parameter.grad.abs().sum()), 0.0, name)

    def test_distill_is_zero_when_the_prompts_agree(self) -> None:
        example = dict(_example())
        example["reference"] = _example()
        value = target_loss(self.model, example, reference=self.reference, mode="distill")
        self.assertAlmostEqual(float(value), 0.0, places=6)

    def test_nll_ignores_a_reference_rendering(self) -> None:
        example = dict(_example())
        example["reference"] = _example()
        self.assertAlmostEqual(
            float(target_loss(self.model, example, reference=self.reference, mode="nll")),
            float(masked_token_loss(self.model, example)),
            places=6,
        )


class WindowTest(unittest.TestCase):
    def setUp(self) -> None:
        self.example = {
            "input_ids": torch.arange(200),
            "loss_mask": torch.ones(200, dtype=torch.long),
        }

    def test_a_crop_drops_the_warm_up_targets(self) -> None:
        cropped = window_example(self.example, 100, 40)
        self.assertEqual(int(cropped["input_ids"][0, 0]), 40)
        self.assertEqual(int(cropped["loss_mask"][0, :RETENTION_WARMUP].sum()), 0)
        self.assertEqual(int(cropped["loss_mask"].sum()), 100 - RETENTION_WARMUP)

    def test_a_sequence_that_fits_is_untouched(self) -> None:
        self.assertIs(window_example(self.example, 200, 0), self.example)
        self.assertIs(seeded_window(self.example, None, "key"), self.example)

    def test_the_window_is_deterministic_and_moves_with_the_key(self) -> None:
        first = seeded_window(self.example, 100, "unit-7")
        self.assertTrue(torch.equal(first["input_ids"], seeded_window(self.example, 100, "unit-7")["input_ids"]))
        self.assertEqual(int(first["loss_mask"][0, :RETENTION_WARMUP].sum()), 0)
        starts = {int(seeded_window(self.example, 100, f"unit-{index}")["input_ids"][0, 0]) for index in range(5)}
        self.assertGreater(len(starts), 1)

    def test_a_window_keeps_at_least_one_target(self) -> None:
        mask = torch.zeros(200, dtype=torch.long)
        mask[-2:] = 1
        example = {"input_ids": torch.arange(200), "loss_mask": mask}
        window = seeded_window(example, 100, "late-targets")
        self.assertGreater(int(window["loss_mask"][:, 1:].sum()), 0)


class AccumulationTest(unittest.TestCase):
    def test_scaled_micro_steps_equal_the_group_mean(self) -> None:
        torch.manual_seed(0)
        layer = torch.nn.Linear(4, 2)
        batches = [torch.randn(3, 4) for _ in range(3)]
        for batch in batches:
            (layer(batch).pow(2).mean() / len(batches)).backward()
        accumulated = [parameter.grad.clone() for parameter in layer.parameters()]
        layer.zero_grad(set_to_none=True)
        (sum(layer(batch).pow(2).mean() for batch in batches) / len(batches)).backward()
        for micro, whole in zip(accumulated, layer.parameters(), strict=True):
            self.assertTrue(torch.allclose(micro, whole.grad, atol=1e-6))

    def test_telemetry_aggregates_means_and_flags(self) -> None:
        self.assertAlmostEqual(_aggregate([1.0, 2.0, 3.0]), 2.0)
        self.assertIs(_aggregate([True, True]), True)
        self.assertIs(_aggregate([True, False]), False)


class ReloadParityTest(unittest.TestCase):
    def test_saved_fast_block_matches_and_the_sidecar_restores_it(self) -> None:
        torch.manual_seed(0)
        model = _tiny_model()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint"
            save_checkpoint(model, path)
            self.assertTrue(verify_reload(model, path))
            held = {
                name: parameter.detach().clone()
                for name, parameter in fast_block_params(model).items()
            }
            with torch.no_grad():
                next(iter(fast_block_params(model).values())).add_(1.0)
            self.assertFalse(verify_reload(model, path))
            self.assertTrue(load_fast_block_fp32(model, path))
            for name, parameter in fast_block_params(model).items():
                self.assertTrue(torch.equal(parameter, held[name]), name)

    def test_saved_keys_may_carry_another_prefix(self) -> None:
        from safetensors.torch import load_file, save_file

        torch.manual_seed(0)
        model = _tiny_model()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint"
            save_checkpoint(model, path)
            weights = load_file(str(path / "model.safetensors"))
            save_file(
                {
                    f"model.language_model.{key.removeprefix('model.')}"
                    if key.startswith("model.")
                    else key: value
                    for key, value in weights.items()
                },
                str(path / "model.safetensors"),
                metadata={"format": "pt"},
            )
            self.assertTrue(verify_reload(model, path))

    def test_bf16_round_trip_restores_the_float32_values(self) -> None:
        torch.manual_seed(0)
        model = _tiny_model()
        before = {
            name: parameter.detach().clone()
            for name, parameter in fast_block_params(model).items()
        }
        with bf16_fast_block(model):
            inside = {
                name: parameter.detach().clone()
                for name, parameter in fast_block_params(model).items()
            }
        for name, parameter in fast_block_params(model).items():
            self.assertTrue(torch.equal(parameter, before[name]), name)
            self.assertTrue(torch.equal(inside[name], before[name].bfloat16().float()), name)


class ControlQueryOnlyTest(unittest.TestCase):
    def test_the_support_example_contributes_no_gradient(self) -> None:
        torch.manual_seed(0)
        model = _tiny_model()
        unit = {
            "support": _example(),
            "query": _example(24, 10),
            "retention": [_example(24, 12)],
        }

        def gradients(objective: torch.Tensor) -> list[torch.Tensor]:
            model.zero_grad(set_to_none=True)
            objective.backward()
            return [
                parameter.grad.detach().clone()
                for parameter in model.parameters()
                if parameter.grad is not None
            ]

        restricted, diagnostics = sft_objective(model, unit, 0.5, query_only=True)
        restricted_grads = gradients(restricted)
        expected = gradients(
            masked_token_loss(model, unit["query"])
            + 0.5 * masked_token_loss(model, unit["retention"][0])
        )
        whole = gradients(sft_objective(model, unit, 0.5)[0])
        for actual, wanted in zip(restricted_grads, expected, strict=True):
            self.assertTrue(torch.allclose(actual, wanted, atol=1e-6))
        self.assertFalse(
            all(
                torch.allclose(actual, other, atol=1e-6)
                for actual, other in zip(restricted_grads, whole, strict=True)
            )
        )
        self.assertGreater(diagnostics["loss_S"], 0.0)


class TrainLayersTest(unittest.TestCase):
    def test_only_the_named_layers_change_and_the_save_stays_complete(self) -> None:
        torch.manual_seed(0)
        model = _tiny_model()
        backbone, _ = _backbone(model)
        trainable, total = restrict_trainable(model, 1, 3, keep_fast_block=False)
        self.assertLess(trainable, total)
        self.assertEqual(
            trainable,
            sum(
                parameter.numel()
                for index in (1, 2)
                for parameter in backbone.layers[index].parameters()
            ),
        )
        before = [
            {name: parameter.detach().clone() for name, parameter in layer.named_parameters()}
            for layer in backbone.layers
        ]
        optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad], lr=0.1
        )
        masked_token_loss(model, _example()).backward()
        _, skipped = _clip_and_step(model, optimizer)
        self.assertFalse(skipped)
        for index, layer in enumerate(backbone.layers):
            changed = any(
                not torch.equal(parameter.detach(), before[index][name])
                for name, parameter in layer.named_parameters()
            )
            self.assertEqual(changed, index in (1, 2), f"layer {index}")
        with tempfile.TemporaryDirectory() as directory:
            from safetensors.torch import load_file

            save_checkpoint(model, Path(directory) / "restricted")
            save_checkpoint(_tiny_model(), Path(directory) / "whole")
            self.assertEqual(
                set(load_file(str(Path(directory) / "restricted" / "model.safetensors"))),
                set(load_file(str(Path(directory) / "whole" / "model.safetensors"))),
            )

    def test_the_range_flag_parses_and_rejects_nonsense(self) -> None:
        self.assertEqual(_layer_range("24:36"), (24, 36))
        for bad in ("36:24", "5", "a:b", "-1:3"):
            with self.assertRaises(argparse.ArgumentTypeError):
                _layer_range(bad)

    def test_the_meta_condition_keeps_the_fast_block(self) -> None:
        torch.manual_seed(0)
        model = _tiny_model()
        without, _ = restrict_trainable(model, 0, 1, keep_fast_block=False)
        self.assertFalse(any(p.requires_grad for p in fast_block_params(model).values()))
        with_fast, _ = restrict_trainable(model, 0, 1, keep_fast_block=True)
        self.assertGreater(with_fast, without)
        self.assertTrue(all(p.requires_grad for p in fast_block_params(model).values()))


class DriftReadTest(unittest.TestCase):
    def test_drift_is_zero_against_the_reference_and_positive_after_a_change(self) -> None:
        torch.manual_seed(0)
        model = _tiny_model()
        reference = copy.deepcopy(model).eval()
        record = {
            "input_ids": torch.randint(0, 512, (200,)).tolist(),
            "loss_mask": ([0] * 20 + [1] * 30) * 4,
        }
        device = torch.device("cpu")
        with torch.no_grad():
            same = drift.heldout_drift(model, reference, [record], 100, device)
            for parameter in fast_block_params(model).values():
                parameter.add_(0.05)
            moved = drift.heldout_drift(model, reference, [record], 100, device)
        self.assertAlmostEqual(same["drift_kl"], 0.0, places=6)
        self.assertGreater(moved["drift_kl"], 0.0)
        self.assertGreater(same["decision_tokens"], 0)
        self.assertLess(same["decision_tokens"], same["drift_tokens"])

    def test_balanced_accuracy_needs_both_winners(self) -> None:
        rows = [{"winner": "A", "correct": True}, {"winner": "B", "correct": False}]
        self.assertAlmostEqual(drift._balanced_accuracy(rows), 0.5)
        self.assertIsNone(drift._balanced_accuracy(rows[:1]))


if __name__ == "__main__":
    unittest.main()
