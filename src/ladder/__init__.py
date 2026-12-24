"""Frozen-base ladder side-transformer modules.

Exports the 83.4M-parameter side-transformer architecture (`LadderSideNet`),
the HuggingFace-compatible residual-injection wrapper (`LadderCausalLM`),
evaluation-only causal attention geometries (`SideAttentionGeometry`),
RLOO + chunked forward/reverse KL utilities, and a safe `dbm`-backed
tokenization memoization helper.
"""

from .geometry import SideAttentionGeometry
from .model import (
    BaseDimensions,
    DimensionMismatch,
    LadderCache,
    LadderCausalLM,
    LadderCausalLMOutput,
    LadderSideNet,
    assert_base_dimensions,
)
from .rl import (
    BetaController,
    DistributionStats,
    RLOOBatch,
    chunked_distribution_stats,
    chunked_entropy,
    chunked_forward_kl,
    chunked_reverse_kl,
    leave_one_out_advantages,
    masked_completion_log_probs,
    prepare_rloo_batch,
    rloo_policy_loss,
)
from .window_cache import cache_key, cached_tokenize

__all__ = [
    "BaseDimensions",
    "BetaController",
    "DimensionMismatch",
    "DistributionStats",
    "LadderCache",
    "LadderCausalLM",
    "LadderCausalLMOutput",
    "LadderSideNet",
    "RLOOBatch",
    "SideAttentionGeometry",
    "assert_base_dimensions",
    "cache_key",
    "cached_tokenize",
    "chunked_distribution_stats",
    "chunked_entropy",
    "chunked_forward_kl",
    "chunked_reverse_kl",
    "leave_one_out_advantages",
    "masked_completion_log_probs",
    "prepare_rloo_batch",
    "rloo_policy_loss",
]
