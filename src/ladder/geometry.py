"""Evaluation-only causal key geometries for the ladder side network."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SideAttentionGeometry:
    """A causal recent-key window with optional persistent sink tokens."""

    recent_keys: int
    sink_tokens: int = 0
    reindex_side_positions: bool = False

    def __post_init__(self) -> None:
        if type(self.recent_keys) is not int or self.recent_keys <= 0:
            raise ValueError("recent_keys must be a positive integer")
        if type(self.sink_tokens) is not int or self.sink_tokens < 0:
            raise ValueError("sink_tokens must be a nonnegative integer")
        if type(self.reindex_side_positions) is not bool:
            raise TypeError("reindex_side_positions must be a boolean")
        if self.reindex_side_positions and self.sink_tokens == 0:
            raise ValueError("reindexed side positions require sink tokens")

    def _recent_start(self, query_index: int) -> int:
        return max(self.sink_tokens, query_index - self.recent_keys + 1)

    def key_indices(self, query_index: int, total_length: int) -> tuple[int, ...]:
        """Return chronological causal keys for one absolute query index."""
        if (
            type(query_index) is not int
            or type(total_length) is not int
            or not 0 <= query_index < total_length
        ):
            raise ValueError("query_index must lie inside total_length")
        sinks = range(min(self.sink_tokens, query_index + 1))
        recent = range(self._recent_start(query_index), query_index + 1)
        return tuple((*sinks, *recent))

    def query_side_position(self, query_index: int) -> int:
        """Return the query's RoPE position in this side-only geometry."""
        if type(query_index) is not int or query_index < 0:
            raise ValueError("query_index must be a nonnegative integer")
        if not self.reindex_side_positions or query_index < self.sink_tokens:
            return query_index
        return self.sink_tokens + query_index - self._recent_start(query_index)

    def side_position(self, query_index: int, key_index: int) -> int:
        """Return one allowed key's query-relative side-only RoPE position."""
        if type(key_index) is not int or key_index < 0:
            raise ValueError("key_index must be a nonnegative integer")
        if key_index > query_index:
            raise ValueError("side attention keys must be causal")
        if not self.reindex_side_positions or key_index < self.sink_tokens:
            return key_index
        recent_start = self._recent_start(query_index)
        if key_index < recent_start:
            raise ValueError("key_index is outside the recent-key window")
        return self.sink_tokens + key_index - recent_start

    def key_segments(
        self, query_start: int, query_stop: int, total_length: int
    ) -> tuple[tuple[int, int], ...]:
        """Return non-overlapping key slices covering a query chunk."""
        if not 0 <= query_start < query_stop <= total_length:
            raise ValueError("query chunk must lie inside total_length")
        segments: list[tuple[int, int]] = []
        sink_stop = min(self.sink_tokens, query_stop)
        if sink_stop:
            segments.append((0, sink_stop))
        recent_start = max(
            self.sink_tokens, query_start - self.recent_keys + 1
        )
        if recent_start < query_stop:
            segments.append((recent_start, query_stop))
        return tuple(segments)
