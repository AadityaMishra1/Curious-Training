"""Behavioral and parameter-scaling tests for the frozen-base ladder LM."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from ladder.geometry import SideAttentionGeometry
from ladder.model import (
    DimensionMismatch,
    LadderCausalLM,
    LadderSideNet,
    assert_base_dimensions,
)


class TinyDecoderLayer(nn.Module):
    """Token-local decoder layer exposing the Qwen residual-tap seam."""

    def __init__(self, width: int):
        super().__init__()
        self.proj = nn.Linear(width, width, bias=False)

    def forward(self, hidden_states, **kwargs):
        del kwargs
        return hidden_states + torch.tanh(self.proj(hidden_states))


class TinyInnerModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            TinyDecoderLayer(config.hidden_size)
            for _ in range(config.num_hidden_layers)
        )
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache=False,
        **kwargs,
    ):
        del attention_mask, position_ids, kwargs
        hidden = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden = layer(hidden)
        seen = (past_key_values or 0) + input_ids.shape[1]
        return SimpleNamespace(
            last_hidden_state=self.norm(hidden),
            past_key_values=seen if use_cache else None,
            hidden_states=None,
            attentions=None,
        )


class TinyBaseLM(nn.Module):
    """Small frozen-policy stand-in with Qwen's public module layout."""

    def __init__(
        self,
        *,
        layers: int = 3,
        width: int = 12,
        vocab: int = 31,
    ):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=width,
            num_hidden_layers=layers,
            vocab_size=vocab,
            rope_theta=10_000.0,
            rms_norm_eps=1e-6,
        )
        self.model = TinyInnerModel(self.config)
        self.lm_head = nn.Linear(width, vocab, bias=False)

    def forward(
        self,
        input_ids,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache=False,
        **kwargs,
    ):
        del kwargs
        output = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        return SimpleNamespace(
            logits=self.lm_head(output.last_hidden_state),
            past_key_values=output.past_key_values,
            hidden_states=None,
            attentions=None,
        )


def tiny_ladder(base, *, taps=None, dtype=torch.float32):
    taps = taps or tuple(range(1, base.config.num_hidden_layers + 1))
    side = LadderSideNet(
        base.config,
        taps=taps,
        side_width=8,
        num_heads=2,
        mlp_hidden=16,
        dtype=dtype,
    )
    return LadderCausalLM(base, side)


class TestRuntimeDimensionsAndScaling(unittest.TestCase):
    def test_checkpoint_dimensions_are_read_and_asserted_from_config(self):
        config = SimpleNamespace(
            hidden_size=2560,
            num_hidden_layers=36,
            vocab_size=151936,
            rope_theta=5_000_000.0,
            rms_norm_eps=1e-6,
        )

        got = assert_base_dimensions(
            config,
            {
                "hidden_size": 2560,
                "num_hidden_layers": 36,
                "vocab_size": 151936,
            },
        )

        self.assertEqual(
            got.as_dict(),
            {
                "hidden_size": 2560,
                "num_hidden_layers": 36,
                "vocab_size": 151936,
                "rope_theta": 5_000_000.0,
                "rms_norm_eps": 1e-6,
            },
        )
        with self.assertRaisesRegex(DimensionMismatch, "hidden_size"):
            assert_base_dimensions(config, {"hidden_size": 4096})

    def test_exact_83_4m_parameter_scaling_formula_on_meta_device(self):
        """Verify P_linear(768, 9) = 83,361,792 and P_total = 83,399,424."""
        config = SimpleNamespace(
            hidden_size=2560,
            num_hidden_layers=36,
            vocab_size=151936,
            rope_theta=5_000_000.0,
            rms_norm_eps=1e-6,
        )
        taps = (4, 8, 12, 16, 20, 24, 28, 32, 36)
        with torch.device("meta"):
            side = LadderSideNet(
                config,
                taps=taps,
                side_width=768,
                num_heads=12,
                mlp_hidden=2048,
                dtype=torch.bfloat16,
            )
        linear_params = sum(
            p.numel()
            for name, p in side.named_parameters()
            if "norm" not in name
        )
        norm_params = sum(
            p.numel()
            for name, p in side.named_parameters()
            if "norm" in name
        )
        total_params = sum(p.numel() for p in side.parameters())
        self.assertEqual(linear_params, 83_361_792)
        self.assertEqual(norm_params, 37_632)
        self.assertEqual(total_params, 83_399_424)


class TestLadderIdentity(unittest.TestCase):
    def test_long_inference_prefill_chunks_side_attention_queries(self):
        torch.manual_seed(13)
        side = LadderSideNet(
            TinyBaseLM().config,
            taps=(3,),
            side_width=64,
            num_heads=1,
            mlp_hidden=16,
        ).blocks[0].attention
        hidden = torch.randn(1, 300, 64, dtype=torch.bfloat16)
        mask = torch.ones(1, 300, dtype=torch.long)
        positions = torch.arange(300).unsqueeze(0)
        observed_query_lengths = []
        matmul = torch.matmul

        def observe(left, right):
            if left.ndim == 4:
                observed_query_lengths.append(left.shape[-2])
            return matmul(left, right)

        with mock.patch("ladder.model.torch.matmul", side_effect=observe):
            with torch.no_grad():
                side(
                    hidden,
                    attention_mask=mask,
                    position_ids=positions,
                    past_key_value=None,
                    use_cache=False,
                )

        self.assertTrue(observed_query_lengths)
        self.assertLessEqual(max(observed_query_lengths), 256)

    def test_bfloat16_side_keeps_rope_frequencies_and_long_positions_in_fp32(self):
        base = TinyBaseLM()
        base.config.rope_theta = 5_000_000.0
        side = LadderSideNet(
            base.config,
            taps=(1, 2, 3),
            side_width=64,
            num_heads=1,
            mlp_hidden=16,
            dtype=torch.bfloat16,
        )
        attention = side.blocks[0].attention

        self.assertEqual(attention.q_proj.weight.dtype, torch.bfloat16)
        self.assertEqual(attention.inv_freq.dtype, torch.float32)

        hidden = torch.arange(64, dtype=torch.bfloat16).view(1, 1, 1, 64) / 64
        position_ids = torch.tensor([[1535]])
        inverse = base.config.rope_theta ** (
            -torch.arange(0, 64, 2, dtype=torch.float32) / 64
        )
        angles = position_ids.float().unsqueeze(-1) * inverse.view(1, 1, -1)
        embedding = torch.cat((angles, angles), dim=-1).unsqueeze(1)
        first, second = hidden.chunk(2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
        expected = hidden * embedding.cos().to(hidden.dtype)
        expected = expected + rotated * embedding.sin().to(hidden.dtype)

        torch.testing.assert_close(
            attention._rope(hidden, position_ids), expected, rtol=0, atol=0
        )

    def test_zero_output_projection_preserves_eight_prompt_logits_exactly(self):
        torch.manual_seed(17)
        base = TinyBaseLM().to(torch.bfloat16)
        prompts = torch.randint(0, base.config.vocab_size, (8, 7))
        expected = base(prompts).logits

        output = tiny_ladder(base, dtype=torch.bfloat16)(prompts)

        torch.testing.assert_close(output.logits, expected, rtol=0, atol=0)
        torch.testing.assert_close(output.base_logits, expected, rtol=0, atol=0)
        self.assertIs(output[0], output.logits)
        self.assertIs(output["base_logits"], output.base_logits)
        self.assertFalse(any(parameter.requires_grad for parameter in base.parameters()))

    def test_cached_generation_skips_frozen_reference_logits_unless_requested(self):
        torch.manual_seed(19)
        base = TinyBaseLM()
        tokens = torch.randint(0, base.config.vocab_size, (2, 5))
        expected = base(tokens).logits
        model = tiny_ladder(base).eval()
        head_calls = 0

        def count_head_calls(_module, _inputs, _output):
            nonlocal head_calls
            head_calls += 1

        handle = base.lm_head.register_forward_hook(count_head_calls)
        try:
            policy_only = model(tokens, use_cache=True)
            self.assertEqual(head_calls, 1)
            self.assertIsNone(policy_only.base_logits)
            torch.testing.assert_close(policy_only.logits, expected, rtol=0, atol=0)

            with_reference = model(
                tokens,
                use_cache=True,
                return_base_logits=True,
            )
            self.assertEqual(head_calls, 3)
        finally:
            handle.remove()

        torch.testing.assert_close(with_reference.logits, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            with_reference.base_logits,
            expected,
            rtol=0,
            atol=0,
        )

    def test_interior_parameters_receive_gradient_after_the_output_gate_moves(self):
        torch.manual_seed(23)
        base = TinyBaseLM()
        model = tiny_ladder(base)
        optimizer = torch.optim.SGD(model.trainable_parameters(), lr=0.5)
        tokens = torch.randint(0, base.config.vocab_size, (3, 6))
        targets = torch.randint(0, base.config.vocab_size, (3, 6))

        first_loss = model(tokens, labels=targets).loss
        self.assertIsNotNone(first_loss)
        first_loss.backward()
        first_interior_grad = model.side_net.blocks[0].attention.q_proj.weight.grad
        self.assertTrue(
            first_interior_grad is None
            or torch.count_nonzero(first_interior_grad).item() == 0
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        second_loss = model(tokens, labels=targets).loss
        second_loss.backward()

        interior_grad = model.side_net.blocks[0].attention.q_proj.weight.grad
        self.assertIsNotNone(interior_grad)
        self.assertGreater(torch.count_nonzero(interior_grad).item(), 0)

    def test_side_kv_cache_matches_a_full_causal_forward(self):
        torch.manual_seed(31)
        base = TinyBaseLM()
        model = tiny_ladder(base).eval()
        with torch.no_grad():
            torch.nn.init.trunc_normal_(
                model.side_net.output_projection.weight,
                std=0.02,
                a=-0.04,
                b=0.04,
            )
        tokens = torch.randint(0, base.config.vocab_size, (2, 6))
        full_mask = torch.ones_like(tokens)

        with torch.no_grad():
            full = model(tokens, attention_mask=full_mask, use_cache=True)
            pieces = []
            cache = None
            for index in range(tokens.shape[1]):
                step = model(
                    tokens[:, index : index + 1],
                    attention_mask=full_mask[:, : index + 1],
                    past_key_values=cache,
                    use_cache=True,
                )
                pieces.append(step.logits)
                cache = step.past_key_values

        self.assertEqual(cache.seen_tokens, tokens.shape[1])
        torch.testing.assert_close(
            torch.cat(pieces, dim=1), full.logits, rtol=1e-5, atol=1e-6
        )

    def test_late_only_28_32_36_variant_constructs_and_preserves_identity(self):
        torch.manual_seed(41)
        base = TinyBaseLM(layers=36, width=8, vocab=19)
        tokens = torch.randint(0, base.config.vocab_size, (8, 4))
        expected = base(tokens).logits

        model = tiny_ladder(base, taps=(28, 32, 36))
        output = model(tokens)

        self.assertEqual(model.side_net.taps, (28, 32, 36))
        torch.testing.assert_close(output.logits, expected, rtol=0, atol=0)


class TestServedSideWindow(unittest.TestCase):
    """The served recent-key window must be an exact slice of absolute-RoPE attention."""

    window = 512
    length = 600

    def _model_and_tokens(self):
        torch.manual_seed(5122026)
        base = TinyBaseLM()
        model = tiny_ladder(base).eval()
        with torch.no_grad():
            torch.nn.init.trunc_normal_(
                model.side_net.output_projection.weight,
                std=0.02,
                a=-0.04,
                b=0.04,
            )
        tokens = torch.randint(0, base.config.vocab_size, (1, self.length))
        return model, tokens, torch.ones_like(tokens)

    def _pairwise_next_token_logits(self, model, tokens, mask):
        positions = torch.arange(tokens.shape[1]).unsqueeze(0)
        with torch.no_grad():
            _, taps = model._capture_base(
                {
                    "input_ids": tokens,
                    "attention_mask": mask,
                    "position_ids": positions,
                    "past_key_values": None,
                    "use_cache": False,
                }
            )
            correction, _, _ = model.side_net(
                taps,
                attention_mask=mask,
                position_ids=positions,
                use_cache=False,
                eval_geometry=SideAttentionGeometry(recent_keys=self.window),
            )
            final = taps[model.side_net.taps[-1]]
            kept = (final + correction.to(final.dtype))[:, -1:, :]
            return model._lm_head(model._final_norm(kept))[:, -1, :]

    def test_windowed_prefill_matches_pairwise_recent_key_geometry(self):
        model, tokens, mask = self._model_and_tokens()
        reference = self._pairwise_next_token_logits(model, tokens, mask)

        with torch.no_grad():
            served = model(
                tokens,
                attention_mask=mask,
                use_cache=True,
                logits_to_keep=1,
                side_window=self.window,
            )

        self.assertEqual(served.logits.shape, (1, 1, model.config.vocab_size))
        difference = (served.logits[:, -1, :] - reference).abs().max().item()
        self.assertEqual(difference, 0.0)
        self.assertTrue(torch.equal(served.logits[:, -1, :], reference))

    def test_windowed_decode_matches_pairwise_and_bounds_the_side_cache(self):
        model, tokens, mask = self._model_and_tokens()
        reference = self._pairwise_next_token_logits(model, tokens, mask)

        with torch.no_grad():
            prefill = model(
                tokens[:, :-1],
                attention_mask=mask[:, :-1],
                use_cache=True,
                logits_to_keep=1,
                side_window=self.window,
            )
            decoded = model(
                tokens[:, -1:],
                attention_mask=mask,
                past_key_values=prefill.past_key_values,
                use_cache=True,
                logits_to_keep=1,
                side_window=self.window,
            )

        for key, _ in prefill.past_key_values.side:
            self.assertEqual(key.shape[-2], self.window)
        self.assertEqual(decoded.past_key_values.seen_tokens, self.length)
        torch.testing.assert_close(
            decoded.logits[:, -1, :], reference, rtol=1e-5, atol=1e-6
        )

    def test_dose_zero_returns_base_logits_even_with_a_cached_side_buffer(self):
        torch.manual_seed(77)
        base = TinyBaseLM()
        model = tiny_ladder(base).eval()
        with torch.no_grad():
            torch.nn.init.trunc_normal_(
                model.side_net.output_projection.weight,
                std=0.02,
                a=-0.04,
                b=0.04,
            )
        tokens = torch.randint(0, base.config.vocab_size, (2, self.length))
        mask = torch.ones_like(tokens)

        with torch.no_grad():
            warm = model(
                tokens[:, :-1],
                attention_mask=mask[:, :-1],
                use_cache=True,
                logits_to_keep=1,
                side_window=self.window,
                dose=1.0,
            )
            served = model(
                tokens[:, -1:],
                attention_mask=mask,
                past_key_values=warm.past_key_values,
                use_cache=True,
                logits_to_keep=1,
                side_window=self.window,
                dose=0.0,
            )
            reference = base(tokens[:, -1:]).logits[:, -1, :]

        self.assertTrue(torch.equal(served.logits[:, -1, :], reference))

    def test_unwindowed_serving_still_keeps_the_full_side_cache(self):
        model, tokens, mask = self._model_and_tokens()

        with torch.no_grad():
            served = model(tokens, attention_mask=mask, use_cache=True)

        for key, _ in served.past_key_values.side:
            self.assertEqual(key.shape[-2], self.length)


if __name__ == "__main__":
    unittest.main()
