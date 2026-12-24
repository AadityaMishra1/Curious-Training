"""End-to-end synthetic tests for position-resolved multi-geometry evaluation."""

from __future__ import annotations

import unittest

import torch

from eval.position_eval import (
    GEOMETRY_NAMES,
    PositionResolvedRuntime,
    TrajectoryMessage,
    build_metrics_report,
    render_position_curves_svg,
)
from ladder.model import LadderSideNet
from tests.test_ladder_model import TinyBaseLM


class PositionEvalTests(unittest.TestCase):
    def test_zero_init_side_matches_base_across_all_five_geometries(self) -> None:
        torch.manual_seed(7)
        base = TinyBaseLM(layers=3, width=12, vocab=31)
        side = LadderSideNet(
            base.config,
            taps=(1, 2, 3),
            side_width=8,
            num_heads=2,
            mlp_hidden=16,
            dtype=torch.float32,
        )
        runtime = PositionResolvedRuntime(base=base, side_net=side, logit_chunk_targets=4)
        im_end = 30
        input_ids = [1, 2, 3, 4, 5, im_end, 6, 7, 8, im_end]
        loss_mask = [False, False, False, True, True, True, False, True, True, True]
        messages = [
            TrajectoryMessage(role="assistant", content="<function=bash>ls</function>"),
            TrajectoryMessage(role="assistant", content="<function=submit></function>"),
        ]

        accumulators = runtime.evaluate_tokenized(
            input_ids=input_ids,
            loss_mask=loss_mask,
            assistant_messages=messages,
            im_end_token_id=im_end,
        )

        self.assertEqual(set(accumulators), set(GEOMETRY_NAMES))
        base_summary = accumulators["base_only"].as_dict()
        self.assertEqual(base_summary["denominators"]["assistant_tokens"], 6)
        self.assertEqual(base_summary["denominators"]["assistant_span_first_tokens"], 2)
        self.assertEqual(base_summary["denominators"]["structured_submit_spans"], 1)
        self.assertEqual(base_summary["denominators"]["assistant_terminate_tokens"], 2)

        for name in GEOMETRY_NAMES[1:]:
            summary = accumulators[name].as_dict()
            self.assertAlmostEqual(
                summary["cross_entropy"], base_summary["cross_entropy"], places=6
            )
            self.assertEqual(
                summary["first_token_accuracy"], base_summary["first_token_accuracy"]
            )

        report = build_metrics_report(
            accumulators,
            config_sha256="0" * 64,
            split_sha256="1" * 64,
            heldout_ids_sha256="2" * 64,
            completed_trajectories=1,
        )
        svg = render_position_curves_svg(report)
        self.assertIn("<svg", svg)
        self.assertIn("side_recent_512_absolute_rope", svg)


if __name__ == "__main__":
    unittest.main()
