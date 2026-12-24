"""Frozen-base ladder side network and causal-LM adapter.

The side network reads detached residual-stream taps from a frozen decoder.
Its sole intervention is a correction immediately before the decoder's final
normalization.  The zero-initialized output projection therefore makes a new
ladder exactly the frozen policy while leaving a gradient path into the side
network.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

try:
    from transformers.utils import ModelOutput as _BaseModelOutput
except ImportError:  # pragma: no cover - lightweight fallback without transformers

    class _BaseModelOutput:
        """Minimal dict/tuple-compatible output container matching HF ModelOutput."""

        def _non_none_items(self) -> list[tuple[str, Any]]:
            return [
                (field_name, getattr(self, field_name))
                for field_name in self.__dataclass_fields__
                if getattr(self, field_name) is not None
            ]

        def __getitem__(self, key: int | str) -> Any:
            if isinstance(key, str):
                return getattr(self, key)
            return self.to_tuple()[key]

        def to_tuple(self) -> tuple[Any, ...]:
            return tuple(value for _, value in self._non_none_items())


from .geometry import SideAttentionGeometry


class DimensionMismatch(ValueError):
    """A checkpoint config does not satisfy its declared runtime contract."""


def _config_value(config: Any, name: str) -> Any:
    if isinstance(config, Mapping):
        if name in config:
            return config[name]
    elif hasattr(config, name):
        return getattr(config, name)
    raise DimensionMismatch(f"checkpoint config is missing {name}")


@dataclass(frozen=True)
class BaseDimensions:
    """Receipt-ready dimensions read from the checkpoint config."""

    hidden_size: int
    num_hidden_layers: int
    vocab_size: int
    rope_theta: float
    rms_norm_eps: float

    def as_dict(self) -> dict[str, int | float]:
        """Return JSON-compatible receipt fields."""
        return asdict(self)


def assert_base_dimensions(
    checkpoint_config: Any,
    expected: Mapping[str, int | float] | None = None,
) -> BaseDimensions:
    """Read, validate, and optionally match all base runtime dimensions.

    ``expected`` is supplied by the experiment config.  Model dimensions are
    never inferred from weights or duplicated in this module.
    """

    values: dict[str, int | float] = {}
    for name in ("hidden_size", "num_hidden_layers", "vocab_size"):
        value = _config_value(checkpoint_config, name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise DimensionMismatch(f"checkpoint {name} must be a positive integer")
        values[name] = value

    try:
        rope_theta = _config_value(checkpoint_config, "rope_theta")
    except DimensionMismatch:
        rope_parameters = _config_value(checkpoint_config, "rope_parameters")
        if not isinstance(rope_parameters, Mapping) or "rope_theta" not in rope_parameters:
            raise DimensionMismatch(
                "checkpoint config is missing rope_theta (including rope_parameters)"
            ) from None
        rope_theta = rope_parameters["rope_theta"]
    rms_norm_eps = _config_value(checkpoint_config, "rms_norm_eps")
    for name, value in (("rope_theta", rope_theta), ("rms_norm_eps", rms_norm_eps)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise DimensionMismatch(f"checkpoint {name} must be a positive number")
        values[name] = float(value)

    if expected is not None:
        unknown = set(expected) - set(values)
        if unknown:
            raise DimensionMismatch(
                f"expected dimensions contain unknown fields: {sorted(unknown)!r}"
            )
        for name, wanted in expected.items():
            if values[name] != wanted:
                raise DimensionMismatch(
                    f"checkpoint {name} mismatch: expected {wanted!r}, got {values[name]!r}"
                )

    return BaseDimensions(**values)  # type: ignore[arg-type]


@dataclass(frozen=True)
class LadderCache:
    """Combined frozen-base and side-network generation cache."""

    base: Any
    side: tuple[tuple[Tensor, Tensor] | None, ...]
    seen_tokens: int


@dataclass
class LadderCausalLMOutput(_BaseModelOutput):
    """HF-shaped causal-LM output with optional frozen-policy logits for KL."""

    loss: Tensor | None = None
    logits: Tensor | None = None
    base_logits: Tensor | None = None
    past_key_values: LadderCache | None = None
    hidden_states: tuple[Tensor, ...] | None = None
    attentions: tuple[Tensor, ...] | None = None


class _RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(width))
        self.eps = eps

    def forward(self, hidden: Tensor) -> Tensor:
        dtype = hidden.dtype
        normalized = hidden.float() * torch.rsqrt(
            hidden.float().pow(2).mean(dim=-1, keepdim=True) + self.eps
        )
        return (normalized * self.weight.float()).to(dtype)


# 64 Mi fp32 elements, so one inference score block stays around 256 MiB.
_SCORE_BLOCK_ELEMENTS = 1 << 26


def _rotate_half(hidden: Tensor) -> Tensor:
    first, second = hidden.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class _SideAttention(nn.Module):
    def __init__(self, width: int, heads: int, rope_theta: float) -> None:
        super().__init__()
        if width % heads:
            raise ValueError(f"side_width {width} must be divisible by num_heads {heads}")
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.rope_theta = float(rope_theta)
        if self.head_dim % 2:
            raise ValueError(f"side attention head_dim {self.head_dim} must be even")
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)
        inverse = self.rope_theta ** (
            -torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim
        )
        self.register_buffer("inv_freq", inverse, persistent=False)

    def _apply(self, fn: Any, recurse: bool = True) -> _SideAttention:
        """Move module state without reducing the RoPE frequency precision."""
        super()._apply(fn, recurse=recurse)
        # Parameters follow the requested side-network dtype, but the frozen
        # RoPE frequencies remain fp32.  Quantizing them to bf16 materially
        # changes long-context angles at the registered 5e6 theta.
        self.inv_freq = self.rope_theta ** (
            -torch.arange(
                0,
                self.head_dim,
                2,
                dtype=torch.float32,
                device=self.inv_freq.device,
            )
            / self.head_dim
        )
        return self

    def _rope(self, hidden: Tensor, position_ids: Tensor) -> Tensor:
        angles = position_ids.float().unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        embedding = torch.cat((angles, angles), dim=-1).unsqueeze(1)
        cos = embedding.cos().to(hidden.dtype)
        sin = embedding.sin().to(hidden.dtype)
        return hidden * cos + _rotate_half(hidden) * sin

    def _pairwise_rope_scores(
        self, query: Tensor, key: Tensor, relative_positions: Tensor
    ) -> Tensor:
        """Score query/key pairs using their side-only relative positions."""
        if relative_positions.ndim != 2:
            raise ValueError("pairwise relative positions must have shape (query, key)")
        angles = relative_positions.float().unsqueeze(-1) * self.inv_freq.view(
            1, 1, -1
        )
        cosine = angles.cos()
        sine = angles.sin()
        query_first, query_second = query.float().chunk(2, dim=-1)
        key_first, key_second = key.float().chunk(2, dim=-1)
        return (
            torch.einsum(
                "bhqf,bhkf,qkf->bhqk", query_first, key_first, cosine
            )
            + torch.einsum(
                "bhqf,bhkf,qkf->bhqk", query_second, key_second, cosine
            )
            + torch.einsum(
                "bhqf,bhkf,qkf->bhqk", query_first, key_second, sine
            )
            - torch.einsum(
                "bhqf,bhkf,qkf->bhqk", query_second, key_first, sine
            )
        )

    def _eval_pairwise(
        self,
        hidden: Tensor,
        *,
        attention_mask: Tensor | None,
        position_ids: Tensor,
        past_key_value: tuple[Tensor, Tensor] | None,
        use_cache: bool,
        geometry: SideAttentionGeometry,
    ) -> tuple[Tensor, None]:
        """Apply one bounded pairwise geometry during no-gradient evaluation."""
        if past_key_value is not None or use_cache:
            raise ValueError("pairwise side geometry requires a full no-cache prefill")
        batch, sequence_length, _ = hidden.shape
        if position_ids.ndim != 2 or position_ids.shape != (
            batch,
            sequence_length,
        ):
            raise ValueError("position_ids must cover the full pairwise prefill")
        if attention_mask is not None and attention_mask.shape != (
            batch,
            sequence_length,
        ):
            raise ValueError("attention_mask must cover the full pairwise prefill")

        def project(layer: nn.Linear) -> Tensor:
            value = layer(hidden)
            return value.view(
                batch, sequence_length, self.heads, self.head_dim
            ).transpose(1, 2)

        query = project(self.q_proj)
        key = project(self.k_proj)
        value = project(self.v_proj)
        attended_chunks = []
        for query_start in range(0, sequence_length, 128):
            query_stop = min(query_start + 128, sequence_length)
            query_indices = torch.arange(
                query_start, query_stop, device=hidden.device
            )
            segments = geometry.key_segments(
                query_start, query_stop, sequence_length
            )
            key_indices = torch.cat(
                [
                    torch.arange(start, stop, device=hidden.device)
                    for start, stop in segments
                ]
            )
            query_chunk = query[:, :, query_start:query_stop]
            key_chunk = key.index_select(-2, key_indices)
            if geometry.reindex_side_positions:
                recent_start = torch.clamp(
                    query_indices - geometry.recent_keys + 1,
                    min=geometry.sink_tokens,
                )
                query_side_positions = torch.where(
                    query_indices < geometry.sink_tokens,
                    query_indices,
                    geometry.sink_tokens + query_indices - recent_start,
                )
                key_grid = key_indices.view(1, -1).expand(
                    query_indices.numel(), -1
                )
                key_side_positions = torch.where(
                    key_grid < geometry.sink_tokens,
                    key_grid,
                    geometry.sink_tokens
                    + key_grid
                    - recent_start.view(-1, 1),
                )
                scores = self._pairwise_rope_scores(
                    query_chunk,
                    key_chunk,
                    query_side_positions.view(-1, 1) - key_side_positions,
                )
            else:
                scores = torch.matmul(
                    self._rope(
                        query_chunk, position_ids[:, query_start:query_stop]
                    ).float(),
                    self._rope(
                        key_chunk, position_ids.index_select(-1, key_indices)
                    )
                    .float()
                    .transpose(-1, -2),
                )
            scores = scores / math.sqrt(self.head_dim)
            recent_start = torch.clamp(
                query_indices - geometry.recent_keys + 1,
                min=geometry.sink_tokens,
            )
            key_grid = key_indices.view(1, -1)
            causal = key_grid <= query_indices.view(-1, 1)
            allowed = causal & (
                (key_grid < geometry.sink_tokens)
                | (key_grid >= recent_start.view(-1, 1))
            )
            allowed = allowed.view(1, 1, query_indices.numel(), -1)
            if attention_mask is not None:
                allowed = allowed & attention_mask.index_select(
                    -1, key_indices
                )[:, None, None, :].to(torch.bool)
            if not bool(allowed.any(dim=-1).all().item()):
                raise ValueError("pairwise side geometry leaves a query with no keys")
            scores = scores.masked_fill(
                ~allowed, torch.finfo(scores.dtype).min
            )
            probabilities = torch.softmax(scores, dim=-1).to(value.dtype)
            attended_chunks.append(
                torch.matmul(
                    probabilities, value.index_select(-2, key_indices)
                )
            )
        attended = torch.cat(attended_chunks, dim=-2)
        attended = attended.transpose(1, 2).contiguous().view(
            batch, sequence_length, self.width
        )
        return self.o_proj(attended), None

    def forward(
        self,
        hidden: Tensor,
        *,
        attention_mask: Tensor | None,
        position_ids: Tensor,
        past_key_value: tuple[Tensor, Tensor] | None,
        use_cache: bool,
        eval_geometry: SideAttentionGeometry | None = None,
        side_window: int | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        if eval_geometry is not None:
            if not isinstance(eval_geometry, SideAttentionGeometry):
                raise TypeError("eval_geometry must be a SideAttentionGeometry")
            return self._eval_pairwise(
                hidden,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                use_cache=use_cache,
                geometry=eval_geometry,
            )
        batch, query_length, _ = hidden.shape

        def project(layer: nn.Linear) -> Tensor:
            value = layer(hidden)
            return value.view(batch, query_length, self.heads, self.head_dim).transpose(1, 2)

        query = self._rope(project(self.q_proj), position_ids)
        key = self._rope(project(self.k_proj), position_ids)
        value = project(self.v_proj)
        past_length = 0
        if past_key_value is not None:
            past_key, past_value = past_key_value
            if past_key.shape[:2] != (batch, self.heads):
                raise ValueError("side KV cache batch/head shape does not match this forward")
            past_length = past_key.shape[-2]
            key = torch.cat((past_key, key), dim=-2)
            value = torch.cat((past_value, value), dim=-2)
        key_length = key.shape[-2]

        query_indices = torch.arange(query_length, device=hidden.device) + past_length
        key_indices = torch.arange(key_length, device=hidden.device)
        if attention_mask is not None:
            if attention_mask.ndim != 2 or attention_mask.shape[0] != batch:
                raise ValueError("attention_mask must have shape (batch, total_sequence)")
            # A windowed side cache holds only the trailing keys, so the mask
            # covers at least, not exactly, the surviving key span.
            if attention_mask.shape[1] < key_length or (
                side_window is None and attention_mask.shape[1] != key_length
            ):
                raise ValueError(
                    f"attention_mask length {attention_mask.shape[1]} does not match "
                    f"side KV length {key_length}"
                )
            attention_mask = attention_mask[:, attention_mask.shape[1] - key_length :]
        # Long SWE prompts make the explicit fp32 score matrix quadratic. Keep
        # the training path byte-for-byte equivalent, but bound inference
        # prefill memory by computing independent query rows in exact chunks.
        # The fp32 score block is (batch, heads, chunk, keys), so a fixed
        # chunk grows with batch and context. Cap its element count instead.
        # Query rows are independent, so any chunking is exact.
        query_chunk_size = (
            query_length
            if torch.is_grad_enabled()
            else max(
                1,
                min(
                    256,
                    _SCORE_BLOCK_ELEMENTS // max(batch * self.heads * key_length, 1),
                ),
            )
        )
        transposed_key = key.float().transpose(-1, -2)
        attended_chunks = []
        for start in range(0, query_length, query_chunk_size):
            stop = min(start + query_chunk_size, query_length)
            scores = torch.matmul(query[:, :, start:stop].float(), transposed_key)
            scores = scores / math.sqrt(self.head_dim)
            keys = key_indices.view(1, 1, 1, -1)
            queries = query_indices[start:stop].view(1, 1, -1, 1)
            allowed = keys <= queries
            if side_window is not None:
                allowed = allowed & (keys > queries - side_window)
            if attention_mask is not None:
                allowed = allowed & attention_mask[:, None, None, :].to(torch.bool)
            scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
            probabilities = torch.softmax(scores, dim=-1).to(value.dtype)
            attended_chunks.append(torch.matmul(probabilities, value))
        attended = torch.cat(attended_chunks, dim=-2)
        attended = attended.transpose(1, 2).contiguous().view(batch, query_length, self.width)
        new_cache = None
        if use_cache:
            # The window is a slice of the same absolute-RoPE function, so the
            # keys it can never reach again are dropped instead of cached.
            if side_window is not None and key_length > side_window:
                key = key[..., -side_window:, :]
                value = value[..., -side_window:, :]
            new_cache = (key, value)
        return self.o_proj(attended), new_cache


class _SwiGLU(nn.Module):
    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(width, hidden, bias=False)
        self.up_proj = nn.Linear(width, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, width, bias=False)

    def forward(self, value: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(value)) * self.up_proj(value))


class _SideBlock(nn.Module):
    def __init__(
        self,
        width: int,
        heads: int,
        mlp_hidden: int,
        rope_theta: float,
        rms_norm_eps: float,
    ) -> None:
        super().__init__()
        self.attn_norm = _RMSNorm(width, rms_norm_eps)
        self.attention = _SideAttention(width, heads, rope_theta)
        self.mlp_norm = _RMSNorm(width, rms_norm_eps)
        self.mlp = _SwiGLU(width, mlp_hidden)

    def forward(
        self,
        hidden: Tensor,
        *,
        attention_mask: Tensor | None,
        position_ids: Tensor,
        past_key_value: tuple[Tensor, Tensor] | None,
        use_cache: bool,
        eval_geometry: SideAttentionGeometry | None = None,
        side_window: int | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        attended, new_cache = self.attention(
            self.attn_norm(hidden),
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            use_cache=use_cache,
            eval_geometry=eval_geometry,
            side_window=side_window,
        )
        hidden = hidden + attended
        hidden = hidden + self.mlp(self.mlp_norm(hidden))
        return hidden, new_cache


class LadderSideNet(nn.Module):
    """Nine-depth side transformer that maps frozen residual taps to a correction."""

    def __init__(
        self,
        base_config: Any,
        *,
        taps: Sequence[int],
        side_width: int = 768,
        num_heads: int = 12,
        mlp_hidden: int = 2048,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.dimensions = assert_base_dimensions(base_config)
        if not taps:
            raise ValueError("taps must not be empty")
        normalized_taps = tuple(taps)
        if any(isinstance(tap, bool) or not isinstance(tap, int) for tap in normalized_taps):
            raise TypeError("taps must contain integers")
        if tuple(sorted(set(normalized_taps))) != normalized_taps:
            raise ValueError("taps must be unique and strictly increasing")
        if normalized_taps[0] < 1 or normalized_taps[-1] > self.dimensions.num_hidden_layers:
            raise ValueError(
                f"taps must lie in [1, {self.dimensions.num_hidden_layers}]"
            )
        if normalized_taps[-1] != self.dimensions.num_hidden_layers:
            raise ValueError("the final tap must be the base's final decoder layer")
        for name, value in (
            ("side_width", side_width),
            ("num_heads", num_heads),
            ("mlp_hidden", mlp_hidden),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        self.taps = normalized_taps
        self.side_width = side_width
        self.num_heads = num_heads
        self.mlp_hidden = mlp_hidden
        self.tap_norms = nn.ModuleList(
            _RMSNorm(self.dimensions.hidden_size, self.dimensions.rms_norm_eps)
            for _ in self.taps
        )
        self.down_projections = nn.ModuleList(
            nn.Linear(self.dimensions.hidden_size, side_width, bias=False)
            for _ in self.taps
        )
        self.blocks = nn.ModuleList(
            _SideBlock(
                side_width,
                num_heads,
                mlp_hidden,
                self.dimensions.rope_theta,
                self.dimensions.rms_norm_eps,
            )
            for _ in self.taps
        )
        self.output_norm = _RMSNorm(side_width, self.dimensions.rms_norm_eps)
        self.output_projection = nn.Linear(
            side_width, self.dimensions.hidden_size, bias=False
        )
        self._initialize_weights()
        self.to(dtype=dtype)

    @property
    def head_dim(self) -> int:
        return self.side_width // self.num_heads

    def _initialize_weights(self) -> None:
        for parameter in self.parameters():
            nn.init.trunc_normal_(
                parameter,
                mean=0.0,
                std=0.02,
                a=-0.04,
                b=0.04,
            )
        nn.init.zeros_(self.output_projection.weight)

    @staticmethod
    def _past_length(
        past_key_values: Sequence[tuple[Tensor, Tensor] | None] | None,
    ) -> int:
        if not past_key_values:
            return 0
        lengths = {
            cache[0].shape[-2]
            for cache in past_key_values
            if cache is not None
        }
        if not lengths:
            return 0
        if len(lengths) != 1:
            raise ValueError("side KV cache layers have inconsistent sequence lengths")
        return lengths.pop()

    def forward(
        self,
        tapped_hidden_states: Mapping[int, Tensor],
        *,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        past_key_values: Sequence[tuple[Tensor, Tensor] | None] | None = None,
        use_cache: bool = False,
        dose: float = 1.0,
        eval_geometry: SideAttentionGeometry | None = None,
        side_window: int | None = None,
    ) -> tuple[Tensor, tuple[tuple[Tensor, Tensor] | None, ...] | None, Tensor]:
        """Return ``(correction, cache, final_side_hidden)`` for one token span."""
        if eval_geometry is not None:
            if not isinstance(eval_geometry, SideAttentionGeometry):
                raise TypeError("eval_geometry must be a SideAttentionGeometry")
            if torch.is_grad_enabled():
                raise ValueError("eval_geometry is evaluation-only")
            if side_window is not None:
                raise ValueError("side_window and eval_geometry are alternatives")
        if side_window is not None and (
            isinstance(side_window, bool)
            or not isinstance(side_window, int)
            or side_window <= 0
        ):
            raise ValueError("side_window must be a positive integer or None")
        missing = [tap for tap in self.taps if tap not in tapped_hidden_states]
        if missing:
            raise ValueError(f"missing residual taps: {missing!r}")
        first = tapped_hidden_states[self.taps[0]]
        if first.ndim != 3 or first.shape[-1] != self.dimensions.hidden_size:
            raise ValueError("tap tensors must have shape (batch, sequence, base_hidden)")
        batch, query_length, _ = first.shape
        if past_key_values is None:
            layer_caches: tuple[tuple[Tensor, Tensor] | None, ...] = (None,) * len(
                self.taps
            )
        else:
            layer_caches = tuple(past_key_values)
            if len(layer_caches) != len(self.taps):
                raise ValueError(
                    f"side KV cache has {len(layer_caches)} layers; expected {len(self.taps)}"
                )
        past_length = self._past_length(layer_caches)
        if position_ids is None:
            position_ids = torch.arange(
                past_length,
                past_length + query_length,
                device=first.device,
            ).unsqueeze(0).expand(batch, -1)
        elif position_ids.ndim != 2 or position_ids.shape[-1] != query_length:
            raise ValueError("position_ids must have shape (batch or 1, query_sequence)")
        if position_ids.shape[0] == 1 and batch != 1:
            position_ids = position_ids.expand(batch, -1)
        if position_ids.shape[0] != batch:
            raise ValueError("position_ids batch does not match residual taps")

        side_dtype = self.output_projection.weight.dtype
        side = torch.zeros(
            batch,
            query_length,
            self.side_width,
            dtype=side_dtype,
            device=first.device,
        )
        new_caches: list[tuple[Tensor, Tensor] | None] = []
        for index, tap in enumerate(self.taps):
            residual = tapped_hidden_states[tap]
            if residual.shape != first.shape:
                raise ValueError("all residual taps must have the same shape")
            projected = self.down_projections[index](
                self.tap_norms[index](residual.detach().to(side_dtype))
            )
            side, new_cache = self.blocks[index](
                side + projected,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=layer_caches[index],
                use_cache=use_cache,
                eval_geometry=eval_geometry,
                side_window=side_window,
            )
            new_caches.append(new_cache)
        correction = self.output_projection(self.output_norm(side)) * float(dose)
        return correction, tuple(new_caches) if use_cache else None, side


class LadderCausalLM(nn.Module):
    """HF-shaped adapter that injects a side correction into a frozen Qwen base."""

    main_input_name = "input_ids"

    def __init__(self, base_model: nn.Module, side_net: LadderSideNet, *, dose: float = 1.0):
        super().__init__()
        self.base_model = base_model
        self.side_net = side_net
        self.dose = float(dose)
        self.config = base_model.config
        actual = assert_base_dimensions(self.config)
        if actual != side_net.dimensions:
            raise DimensionMismatch(
                f"side/base runtime dimensions disagree: {side_net.dimensions} != {actual}"
            )
        decoder, layers, final_norm, lm_head = self._resolve_base_parts(base_model)
        # These are aliases into base_model.  Bypass Module.__setattr__ so they
        # do not duplicate the frozen 4B parameters in this wrapper's state dict.
        object.__setattr__(self, "_decoder", decoder)
        object.__setattr__(self, "_layers", layers)
        object.__setattr__(self, "_final_norm", final_norm)
        object.__setattr__(self, "_lm_head", lm_head)
        for parameter in self.base_model.parameters():
            parameter.requires_grad_(False)
        self.base_model.eval()

    @staticmethod
    def _resolve_base_parts(base_model: nn.Module):
        inner = getattr(base_model, "model", None)
        layers = getattr(inner, "layers", None)
        final_norm = getattr(inner, "norm", None)
        lm_head = getattr(base_model, "lm_head", None)
        if layers is None or final_norm is None or lm_head is None:
            raise TypeError(
                "ladder base must expose Qwen seams model.layers, model.norm, and lm_head"
            )
        return inner, layers, final_norm, lm_head

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    def set_dose(self, dose: float) -> None:
        self.dose = float(dose)

    def trainable_parameters(self):
        return self.side_net.parameters()

    def _capture_base(self, base_kwargs: dict[str, Any]):
        captured: dict[int, Tensor] = {}
        handles = []
        for tap in self.side_net.taps:
            def save(_module, _inputs, output, *, tap=tap):
                value = output[0] if isinstance(output, tuple) else output
                captured[tap] = value.detach()

            handles.append(self._layers[tap - 1].register_forward_hook(save))
        try:
            # Enter below the causal-LM head.  This obtains the frozen final
            # hidden state and cache once; base and policy logits are then one
            # head application each instead of accidentally evaluating the
            # 151,936-way head three times.
            output = self._decoder(**base_kwargs)
        finally:
            for handle in handles:
                handle.remove()
        missing = set(self.side_net.taps) - set(captured)
        if missing:
            raise RuntimeError(f"base forward did not produce configured taps: {sorted(missing)!r}")
        return output, captured

    @staticmethod
    def _slice_logits(logits: Tensor, logits_to_keep: int | Tensor) -> Tensor:
        if isinstance(logits_to_keep, bool):
            raise TypeError("logits_to_keep must be an integer or tensor")
        if isinstance(logits_to_keep, int):
            if logits_to_keep < 0:
                raise ValueError("logits_to_keep must be nonnegative")
            return logits if logits_to_keep == 0 else logits[:, -logits_to_keep:, :]
        return logits[:, logits_to_keep, :]

    @staticmethod
    def _position_ids(
        input_ids: Tensor,
        attention_mask: Tensor | None,
        past_length: int,
        position_ids: Tensor | None,
    ) -> Tensor:
        query_length = input_ids.shape[1]
        if position_ids is not None:
            return position_ids[:, -query_length:]
        if attention_mask is not None:
            positions = attention_mask.long().cumsum(-1) - 1
            positions.masked_fill_(attention_mask == 0, 0)
            return positions[:, -query_length:]
        return torch.arange(
            past_length,
            past_length + query_length,
            device=input_ids.device,
        ).unsqueeze(0).expand(input_ids.shape[0], -1)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        past_key_values: LadderCache | None = None,
        use_cache: bool = False,
        return_base_logits: bool | None = None,
        labels: Tensor | None = None,
        logits_to_keep: int | Tensor = 0,
        output_hidden_states: bool = False,
        return_dict: bool = True,
        dose: float | None = None,
        side_window: int | None = None,
        **kwargs: Any,
    ) -> LadderCausalLMOutput | tuple[Any, ...]:
        """Run the Ladder policy with reference logits only when they are useful.

        Non-cached forwards keep frozen reference logits for KL training. Cached
        decode omits them unless ``return_base_logits=True`` is explicit.
        """
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, sequence)")
        if past_key_values is not None and not isinstance(past_key_values, LadderCache):
            raise TypeError("past_key_values must be a LadderCache returned by this model")
        if return_base_logits is None:
            return_base_logits = not use_cache
        elif not isinstance(return_base_logits, bool):
            raise TypeError("return_base_logits must be a bool or None")
        side_past = past_key_values.side if past_key_values is not None else None
        # A windowed side cache is shorter than the conversation, so the cache's
        # own token count, not its tensor length, is the position offset.
        past_length = past_key_values.seen_tokens if past_key_values is not None else 0
        position_ids = self._position_ids(
            input_ids, attention_mask, past_length, position_ids
        )
        base_kwargs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=(past_key_values.base if past_key_values is not None else None),
            use_cache=use_cache,
        )
        base_kwargs.update(kwargs)
        base_output, taps = self._capture_base(base_kwargs)
        correction, side_cache, side_hidden = self.side_net(
            taps,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=side_past,
            use_cache=use_cache,
            dose=self.dose if dose is None else dose,
            side_window=side_window,
        )
        final_residual = taps[self.side_net.taps[-1]]
        # Slice before the head, not after. The norm and the head are both
        # per-position, so this is the same arithmetic on the rows that survive
        # -- but projecting a 33k-token prompt into 151,936 columns first costs
        # 0.29 MiB per token and 26 TFLOP, all of it thrown away one line later.
        policy_logits = self._lm_head(
            self._final_norm(
                self._slice_logits(
                    final_residual + correction.to(final_residual.dtype),
                    logits_to_keep,
                )
            )
        )
        base_logits = None
        if return_base_logits:
            base_logits = self._lm_head(
                self._slice_logits(base_output.last_hidden_state, logits_to_keep)
            ).detach()

        loss = None
        if labels is not None:
            if logits_to_keep != 0:
                raise ValueError("labels require logits_to_keep=0")
            shifted_logits = policy_logits[:, :-1, :].contiguous().float()
            shifted_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shifted_logits.view(-1, shifted_logits.shape[-1]),
                shifted_labels.view(-1),
                ignore_index=-100,
            )
        cache = None
        if use_cache:
            if side_cache is None:
                raise RuntimeError("side network did not return a requested cache")
            cache = LadderCache(
                base=base_output.past_key_values,
                side=side_cache,
                seen_tokens=past_length + input_ids.shape[1],
            )
        output = LadderCausalLMOutput(
            loss=loss,
            logits=policy_logits,
            base_logits=base_logits,
            past_key_values=cache,
            hidden_states=(side_hidden,) if output_hidden_states else None,
            attentions=getattr(base_output, "attentions", None),
        )
        if return_dict:
            return output
        return output.to_tuple()
