"""CPU tests for the ladder learner's RLOO and chunked distribution objectives."""

from __future__ import annotations

import math
import unittest

import torch

from ladder.rl import (
    BetaController,
    chunked_distribution_stats,
    chunked_entropy,
    chunked_forward_kl,
    chunked_reverse_kl,
    leave_one_out_advantages,
    masked_completion_log_probs,
    prepare_rloo_batch,
    rloo_policy_loss,
)


class LeaveOneOutAdvantagesTests(unittest.TestCase):
    def test_advantages_sum_to_zero_within_each_group(self):
        rewards = torch.tensor([0.0, 1.0, 2.0, 4.0, 4.0, 7.0])
        group_ids = torch.tensor([11, 11, 11, 23, 23, 23])

        advantages = leave_one_out_advantages(rewards, group_ids)

        self.assertTrue(torch.allclose(
            advantages,
            torch.tensor([-1.5, 0.0, 1.5, -1.5, -1.5, 3.0]),
        ))
        for group_id in (11, 23):
            self.assertAlmostEqual(
                advantages[group_ids == group_id].sum().item(), 0.0, places=6
            )

    def test_equal_reward_group_is_a_natural_zero_gradient_skip(self):
        policy_logits = torch.tensor(
            [0.3, -0.2, 0.7, 0.1], dtype=torch.float64, requires_grad=True
        )
        batch = prepare_rloo_batch(
            rewards=torch.full((4,), 1.25, dtype=torch.float64),
            group_ids=torch.zeros(4, dtype=torch.long),
        )

        loss = rloo_policy_loss(policy_logits, batch)
        loss.backward()

        self.assertEqual(batch.degenerate_group_ids, (0,))
        self.assertEqual(batch.active_sequence_count, 0)
        self.assertEqual(loss.item(), 0.0)
        self.assertTrue(torch.equal(policy_logits.grad, torch.zeros(4)))

    def test_rloo_step_ascends_the_rewarded_arm_in_a_deterministic_bandit(self):
        logits = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
        optimizer = torch.optim.SGD([logits], lr=0.2)
        actions = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        batch = prepare_rloo_batch(
            rewards=actions.eq(0).to(dtype=torch.float64),
            group_ids=torch.zeros(10, dtype=torch.long),
        )
        probability_before = torch.softmax(logits.detach(), dim=-1)[0].item()

        sequence_log_probs = torch.log_softmax(logits, dim=-1)[actions]
        loss = rloo_policy_loss(sequence_log_probs, batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        probability_after = torch.softmax(logits.detach(), dim=-1)[0].item()
        self.assertGreater(probability_after, probability_before)

    def test_expected_group_size_rejects_incomplete_rollout_groups(self):
        with self.assertRaisesRegex(ValueError, "exactly 10"):
            prepare_rloo_batch(
                rewards=torch.tensor([0.0, 1.0, 0.5]),
                group_ids=torch.tensor([7, 7, 7]),
                expected_group_size=10,
            )


class CompletionLogProbabilityTests(unittest.TestCase):
    def test_only_masked_completion_tokens_contribute_to_each_sequence(self):
        logits = torch.zeros((2, 4, 3), dtype=torch.float64)
        logits[0, 1] = torch.tensor(
            [0.0, math.log(2.0), 0.0], dtype=torch.float64
        )
        labels = torch.tensor([[0, 2, 1, -100], [2, 0, 1, 2]])
        completion_mask = torch.tensor([
            [False, False, True, False],
            [False, True, True, False],
        ])

        sequence_log_probs = masked_completion_log_probs(
            logits, labels, completion_mask
        )

        self.assertTrue(torch.allclose(
            sequence_log_probs,
            torch.tensor(
                [math.log(0.5), -2.0 * math.log(3.0)], dtype=torch.float64
            ),
            atol=1e-12,
            rtol=0.0,
        ))

    def test_checkpointed_chunks_match_full_g_and_f_objectives_and_gradients(self):
        generator = torch.Generator().manual_seed(17)
        original = torch.randn(
            (2, 7, 5), generator=generator, dtype=torch.float64
        )
        base = torch.randn((2, 7, 5), generator=generator, dtype=torch.float64)
        labels = torch.tensor([
            [0, 1, 2, 3, 4, 0, 1],
            [1, 2, 3, 4, 0, 1, 2],
        ])
        completion_mask = torch.tensor([
            [False, False, True, True, True, True, True],
            [False, True, True, True, False, True, True],
        ])
        shifted = completion_mask[:, 1:]

        reference_logits = original.clone().requires_grad_()
        reference_log_probs = torch.log_softmax(
            reference_logits[:, :-1], dim=-1
        )
        reference_sequence = reference_log_probs.gather(
            -1, labels[:, 1:].unsqueeze(-1)
        ).squeeze(-1).mul(shifted).sum(-1)
        policy_probs = reference_log_probs.exp()
        base_log_probs = torch.log_softmax(base[:, :-1], dim=-1)
        reference_kl = (
            policy_probs * (reference_log_probs - base_log_probs)
        ).sum(-1)[shifted].mean()
        advantages = torch.tensor([0.75, -0.25], dtype=torch.float64)
        reference_losses = {
            "G": -reference_sequence.mean() + 0.17 * reference_kl,
            "F": -(reference_sequence * advantages).mean() + 0.17 * reference_kl,
        }
        references = {}
        for name, loss in reference_losses.items():
            gradient = torch.autograd.grad(loss, reference_logits, retain_graph=True)[0]
            references[name] = (loss.detach(), gradient)

        for chunk_size in (1, 3, 6):
            for name in ("G", "F"):
                policy = original.clone().requires_grad_()
                sequence = masked_completion_log_probs(
                    policy, labels, completion_mask, chunk_size=chunk_size
                )
                stats = chunked_distribution_stats(
                    policy[:, :-1], base[:, :-1], shifted,
                    chunk_size=chunk_size,
                )
                objective = (
                    -sequence.mean() if name == "G"
                    else -(sequence * advantages).mean()
                ) + 0.17 * stats.forward_kl
                gradient = torch.autograd.grad(objective, policy)[0]

                self.assertTrue(torch.allclose(
                    objective, references[name][0], atol=1e-12, rtol=1e-12
                ))
                self.assertTrue(torch.allclose(
                    gradient, references[name][1], atol=1e-12, rtol=1e-12
                ))

    def test_checkpointing_never_saves_a_vocab_tensor_wider_than_chunk(self):
        policy = torch.randn((2, 9, 13), dtype=torch.float64, requires_grad=True)
        base = torch.randn_like(policy)
        labels = torch.arange(18).reshape(2, 9).remainder(13)
        completion_mask = torch.tensor([
            [False, False, True, True, True, True, True, True, True],
            [False, True, True, True, True, True, True, True, True],
        ])
        saved_sequence_extents = []

        def pack(tensor):
            if tensor.ndim == 3 and tensor.shape[-1] == policy.shape[-1]:
                saved_sequence_extents.append(tensor.shape[1])
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            sequence = masked_completion_log_probs(
                policy, labels, completion_mask, chunk_size=2
            )
            stats = chunked_distribution_stats(
                policy[:, :-1], base[:, :-1], completion_mask[:, 1:],
                chunk_size=2,
            )
            (-sequence.mean() + 0.1 * stats.forward_kl).backward()

        self.assertTrue(saved_sequence_extents)
        self.assertLessEqual(max(saved_sequence_extents), 2)


class ChunkedDistributionTests(unittest.TestCase):
    def test_chunked_kl_matches_unchunked_tiny_vocab(self):
        policy_logits = torch.tensor([[
            [0.0, 1.0, -1.0],
            [1.2, -0.2, 0.3],
            [-0.7, 0.1, 1.1],
            [0.4, 0.4, 0.4],
        ]], dtype=torch.float32)
        base_logits = torch.tensor([[
            [0.2, 0.7, -0.4],
            [0.8, 0.0, 0.5],
            [-0.3, 0.4, 0.8],
            [0.1, -0.1, 0.2],
        ]], dtype=torch.float32)
        mask = torch.tensor([[True, False, True, True]])

        policy_log_probs = torch.log_softmax(policy_logits, dim=-1)
        base_log_probs = torch.log_softmax(base_logits, dim=-1)
        policy_probs = policy_log_probs.exp()
        base_probs = base_log_probs.exp()
        expected_forward = (
            policy_probs * (policy_log_probs - base_log_probs)
        ).sum(-1)[mask].mean()
        expected_reverse = (
            base_probs * (base_log_probs - policy_log_probs)
        ).sum(-1)[mask].mean()
        expected_policy_entropy = (
            -(policy_probs * policy_log_probs).sum(-1)[mask].mean()
        )

        stats = chunked_distribution_stats(
            policy_logits, base_logits, mask, chunk_size=2
        )

        self.assertTrue(torch.allclose(
            stats.forward_kl, expected_forward, atol=1e-7
        ))
        self.assertTrue(torch.allclose(
            stats.reverse_kl, expected_reverse, atol=1e-7
        ))
        self.assertTrue(torch.allclose(
            stats.policy_entropy, expected_policy_entropy, atol=1e-7
        ))
        self.assertTrue(torch.allclose(
            chunked_forward_kl(policy_logits, base_logits, mask, chunk_size=1),
            expected_forward,
            atol=1e-7,
        ))
        self.assertTrue(torch.allclose(
            chunked_reverse_kl(policy_logits, base_logits, mask, chunk_size=3),
            expected_reverse,
            atol=1e-7,
        ))
        self.assertTrue(torch.allclose(
            chunked_entropy(policy_logits, mask, chunk_size=2),
            expected_policy_entropy,
            atol=1e-7,
        ))


class BetaControllerTests(unittest.TestCase):
    def test_updates_only_on_cadence_and_uses_strict_thresholds(self):
        controller = BetaController()

        self.assertEqual(controller.observe(1.0, completed_step=39), 0.02)
        self.assertEqual(
            controller.observe(1.5 * 0.05, completed_step=40), 0.02
        )
        self.assertEqual(controller.observe(0.08, completed_step=80), 0.04)
        self.assertEqual(
            controller.observe(0.5 * 0.05, completed_step=120), 0.04
        )
        self.assertEqual(controller.observe(0.024, completed_step=160), 0.02)


if __name__ == "__main__":
    unittest.main()
