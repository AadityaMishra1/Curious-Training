"""Tests for evaluation-only causal side-attention geometries."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch

from ladder.geometry import SideAttentionGeometry
from ladder.model import LadderSideNet

P5_GEOMETRY = SideAttentionGeometry(
    recent_keys=1500,
    sink_tokens=4,
    reindex_side_positions=True,
)


class SideGeometryTests(unittest.TestCase):
    def test_sinks_are_global_and_reindexed_keys_are_bounded(self) -> None:
        keys = P5_GEOMETRY.key_indices(5000, total_length=6000)

        self.assertEqual(keys[:4], (0, 1, 2, 3))
        self.assertEqual(keys[4], 3501)
        self.assertEqual(keys[-1], 5000)
        self.assertEqual(len(keys), 1504)
        self.assertEqual(
            tuple(P5_GEOMETRY.side_position(5000, key) for key in keys),
            tuple(range(1504)),
        )
        self.assertEqual(P5_GEOMETRY.query_side_position(5000), 1503)

    def test_optional_geometry_remains_evaluation_only(self) -> None:
        torch.manual_seed(8262026100)
        config = SimpleNamespace(
            hidden_size=8,
            num_hidden_layers=1,
            vocab_size=17,
            rope_theta=10_000.0,
            rms_norm_eps=1e-6,
        )
        side = LadderSideNet(
            config,
            taps=(1,),
            side_width=8,
            num_heads=2,
            mlp_hidden=16,
            dtype=torch.float32,
        )
        with torch.no_grad():
            side.output_projection.weight.fill_(0.1)
        taps = {1: torch.randn(1, 12, 8)}
        attention = torch.ones(1, 12, dtype=torch.long)
        positions = torch.arange(12).unsqueeze(0)

        with torch.no_grad():
            output = side(
                taps,
                attention_mask=attention,
                position_ids=positions,
                eval_geometry=P5_GEOMETRY,
            )[0]
        self.assertTrue(torch.isfinite(output).all())
        with self.assertRaisesRegex(ValueError, "evaluation-only"):
            side(
                taps,
                attention_mask=attention,
                position_ids=positions,
                eval_geometry=P5_GEOMETRY,
            )


if __name__ == "__main__":
    unittest.main()
