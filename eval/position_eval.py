"""Position-resolved multi-geometry teacher-forced evaluator.

Scores a frozen base decoder and four side-network attention geometries from a
single frozen-base forward pass per trajectory:

- ``base_only``
- ``side_full_causal_absolute_rope``
- ``side_recent_1500_absolute_rope``
- ``side_sink4_recent1500_reindexed_rope``
- ``side_recent_512_absolute_rope``

Metrics are accumulated by absolute target-position bucket
(``[0,1500)``, ``[1500,4000)``, ``[4000,8000)``, ``[8000,16000)``,
``[16000,inf)``) across assistant tokens, assistant-span opening tokens,
structured-submit spans, and assistant-terminate tokens.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
import json
import math
from typing import Any

from ladder.geometry import SideAttentionGeometry

POSITION_BUCKETS: tuple[str, ...] = (
    "[0,1500)",
    "[1500,4000)",
    "[4000,8000)",
    "[8000,16000)",
    "[16000,inf)",
)

GEOMETRY_NAMES: tuple[str, ...] = (
    "base_only",
    "side_full_causal_absolute_rope",
    "side_recent_1500_absolute_rope",
    "side_sink4_recent1500_reindexed_rope",
    "side_recent_512_absolute_rope",
)


class PositionEvalRefusal(RuntimeError):
    """A frozen evaluation identity or runtime invariant was violated."""


@dataclass(frozen=True)
class TrajectoryMessage:
    """One serialized conversation turn inside a trajectory."""

    role: str
    content: str
    tool_calls: tuple[str, ...] = ()


def position_bucket(position: int) -> str:
    """Return the absolute target-position bucket."""
    if type(position) is not int or position < 0:
        raise ValueError("target position must be a nonnegative integer")
    if position < 1500:
        return POSITION_BUCKETS[0]
    if position < 4000:
        return POSITION_BUCKETS[1]
    if position < 8000:
        return POSITION_BUCKETS[2]
    if position < 16000:
        return POSITION_BUCKETS[3]
    return POSITION_BUCKETS[4]


@dataclass(frozen=True)
class TargetLabel:
    """One token predicted at the preceding absolute trajectory position."""

    position: int
    token_id: int
    bucket: str
    action_start: bool
    submit_start: bool
    terminate: bool


@dataclass
class _MetricTotals:
    loss_sum: float = 0.0
    assistant_tokens: int = 0
    correct_tokens: int = 0
    first_tokens: int = 0
    correct_first_tokens: int = 0
    submit_spans: int = 0
    correct_submit_first_tokens: int = 0
    terminate_tokens: int = 0
    correct_terminate_tokens: int = 0

    def add(self, target: TargetLabel, loss: float, correct: bool) -> None:
        self.loss_sum += loss
        self.assistant_tokens += 1
        self.correct_tokens += int(correct)
        if target.action_start:
            self.first_tokens += 1
            self.correct_first_tokens += int(correct)
        if target.submit_start:
            self.submit_spans += 1
            self.correct_submit_first_tokens += int(correct)
        if target.terminate:
            self.terminate_tokens += 1
            self.correct_terminate_tokens += int(correct)

    def as_dict(self) -> dict[str, object]:
        def ratio(numerator: int, denominator: int) -> float | None:
            return numerator / denominator if denominator else None

        return {
            "denominators": {
                "assistant_tokens": self.assistant_tokens,
                "assistant_span_first_tokens": self.first_tokens,
                "structured_submit_spans": self.submit_spans,
                "assistant_terminate_tokens": self.terminate_tokens,
            },
            "cross_entropy": (
                self.loss_sum / self.assistant_tokens
                if self.assistant_tokens
                else None
            ),
            "token_accuracy": ratio(self.correct_tokens, self.assistant_tokens),
            "first_token_accuracy": ratio(
                self.correct_first_tokens, self.first_tokens
            ),
            "submit_first_token_accuracy": ratio(
                self.correct_submit_first_tokens, self.submit_spans
            ),
            "assistant_terminate_token_accuracy": ratio(
                self.correct_terminate_tokens, self.terminate_tokens
            ),
        }


class MetricAccumulator:
    """Accumulate exact token and assistant-span metrics by position bucket."""

    def __init__(self) -> None:
        self._overall = _MetricTotals()
        self._buckets = {bucket: _MetricTotals() for bucket in POSITION_BUCKETS}

    def add(
        self,
        targets: Sequence[TargetLabel],
        *,
        losses: Sequence[float],
        correct: Sequence[bool],
    ) -> None:
        if not (len(targets) == len(losses) == len(correct)):
            raise ValueError("targets, losses, and correctness must have equal length")
        for target, raw_loss, is_correct in zip(
            targets, losses, correct, strict=True
        ):
            if not isinstance(target, TargetLabel):
                raise TypeError("metrics require TargetLabel values")
            if (
                isinstance(raw_loss, bool)
                or not isinstance(raw_loss, (int, float))
                or not math.isfinite(float(raw_loss))
                or float(raw_loss) < 0
            ):
                raise ValueError("token cross entropy must be finite and nonnegative")
            if type(is_correct) is not bool:
                raise TypeError("token correctness values must be booleans")
            loss = float(raw_loss)
            self._overall.add(target, loss, is_correct)
            self._buckets[target.bucket].add(target, loss, is_correct)

    def as_dict(self) -> dict[str, object]:
        return {
            **self._overall.as_dict(),
            "position_buckets": {
                bucket: self._buckets[bucket].as_dict()
                for bucket in POSITION_BUCKETS
            },
        }

    def state_dict(self) -> dict[str, Any]:
        """Return exact additive totals for durable resume."""
        return {
            "overall": asdict(self._overall),
            "position_buckets": {
                bucket: asdict(self._buckets[bucket])
                for bucket in POSITION_BUCKETS
            },
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> MetricAccumulator:
        """Restore only a complete, nonnegative finite accumulator state."""
        if not isinstance(state, Mapping):
            raise ValueError("metric state must be a mapping")
        overall = state.get("overall")
        buckets = state.get("position_buckets")
        field_names = set(_MetricTotals.__dataclass_fields__)

        def restore(value: Any) -> _MetricTotals:
            if not isinstance(value, Mapping) or set(value) != field_names:
                raise ValueError("metric totals state differs")
            total = _MetricTotals(**value)
            if (
                not math.isfinite(total.loss_sum)
                or total.loss_sum < 0
                or any(
                    type(getattr(total, name)) is not int
                    or getattr(total, name) < 0
                    for name in field_names - {"loss_sum"}
                )
            ):
                raise ValueError("metric totals contain invalid values")
            return total

        if not isinstance(buckets, Mapping) or set(buckets) != set(POSITION_BUCKETS):
            raise ValueError("metric bucket state differs")
        result = cls()
        result._overall = restore(overall)
        result._buckets = {
            bucket: restore(buckets[bucket]) for bucket in POSITION_BUCKETS
        }
        return result


def _comparison(side: Mapping[str, Any], base: Mapping[str, Any]) -> dict[str, Any]:
    side_first = side.get("first_token_accuracy")
    base_first = base.get("first_token_accuracy")
    side_ce = side.get("cross_entropy")
    base_ce = base.get("cross_entropy")
    return {
        "accuracy_definition": "assistant_span_first_token_accuracy",
        "first_token_accuracy_delta_side_minus_base": (
            side_first - base_first
            if isinstance(side_first, (int, float))
            and isinstance(base_first, (int, float))
            else None
        ),
        "cross_entropy_improvement_base_minus_side": (
            base_ce - side_ce
            if isinstance(side_ce, (int, float))
            and isinstance(base_ce, (int, float))
            else None
        ),
    }


def build_metrics_report(
    accumulators: Mapping[str, MetricAccumulator],
    *,
    config_sha256: str,
    split_sha256: str,
    heldout_ids_sha256: str,
    completed_trajectories: int,
) -> dict[str, Any]:
    """Build the deterministic machine-readable result document."""
    if set(accumulators) - set(GEOMETRY_NAMES) or "base_only" not in accumulators:
        raise ValueError("metric accumulators contain unknown geometries or no base")
    if any(not isinstance(value, MetricAccumulator) for value in accumulators.values()):
        raise TypeError("metric report requires MetricAccumulator values")
    if type(completed_trajectories) is not int or completed_trajectories < 0:
        raise ValueError("completed_trajectories must be a nonnegative integer")
    for digest in (config_sha256, split_sha256, heldout_ids_sha256):
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ValueError("metric report digests must be full lowercase SHA-256")

    summaries = {
        name: accumulators[name].as_dict()
        for name in GEOMETRY_NAMES
        if name in accumulators
    }
    base = summaries["base_only"]
    for name, summary in summaries.items():
        if name == "base_only":
            continue
        summary["comparison_to_base"] = _comparison(summary, base)
        side_buckets = summary["position_buckets"]
        base_buckets = base["position_buckets"]
        for bucket in POSITION_BUCKETS:
            side_buckets[bucket]["comparison_to_base"] = _comparison(
                side_buckets[bucket], base_buckets[bucket]
            )
    return {
        "schema_version": 1,
        "kind": "position_resolved_teacher_forced_metrics",
        "config_sha256": config_sha256,
        "dataset": {
            "split_sha256": split_sha256,
            "heldout_ids_sha256": heldout_ids_sha256,
            "completed_trajectories": completed_trajectories,
        },
        "geometries": summaries,
    }


def post_p5_success(report: Mapping[str, Any], *, threshold: float = 0.1) -> dict[str, Any]:
    """Evaluate the deep-bucket first-token accuracy delta against the floor."""
    try:
        observed = report["geometries"]["side_full_causal_absolute_rope"][
            "position_buckets"
        ]["[16000,inf)"]["comparison_to_base"][
            "first_token_accuracy_delta_side_minus_base"
        ]
    except (KeyError, TypeError) as error:
        raise PositionEvalRefusal("post-P5 deep-bucket metric is missing") from error
    if type(observed) not in (int, float) or not math.isfinite(float(observed)):
        raise PositionEvalRefusal("post-P5 deep-bucket metric is not finite")
    return {
        "geometry": "side_full_causal_absolute_rope",
        "position_bucket": "[16000,inf)",
        "metric": "first_token_accuracy_delta_side_minus_base",
        "comparison": ">=",
        "threshold": float(threshold),
        "observed": float(observed),
        "success": float(observed) >= float(threshold),
    }


def canonical_json(value: Any) -> str:
    """Return stable UTF-8 JSON text for receipts and result hashing."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def preregistered_verdict(
    *,
    condition2_collapses: bool | None,
    conditions3_and4_retain_at_least_60: bool | None,
    all_side_conditions_decay: bool | None,
    windowed_delta_tends_to_zero: bool | None,
) -> str:
    """Evaluate preregistered qualitative geometry predicates."""
    values = (
        condition2_collapses,
        conditions3_and4_retain_at_least_60,
        all_side_conditions_decay,
        windowed_delta_tends_to_zero,
    )
    if any(value is not None and type(value) is not bool for value in values):
        raise TypeError("verdict predicates must be booleans or None")
    candidates = set()
    if condition2_collapses is True and conditions3_and4_retain_at_least_60 is True:
        candidates.add("A")
    if all_side_conditions_decay is True:
        candidates.add("B")
    if windowed_delta_tends_to_zero is True:
        candidates.add("C")
    return candidates.pop() if len(candidates) == 1 else "UNRESOLVED"


def render_position_curves_svg(report: Mapping[str, Any]) -> str:
    """Render deterministic first-token position curves without plot dependencies."""
    geometries = report.get("geometries")
    if not isinstance(geometries, Mapping):
        raise ValueError("metrics report has no geometries")
    colors = {
        "base_only": "#111827",
        "side_full_causal_absolute_rope": "#dc2626",
        "side_recent_1500_absolute_rope": "#2563eb",
        "side_sink4_recent1500_reindexed_rope": "#059669",
        "side_recent_512_absolute_rope": "#7c3aed",
    }
    left, top, width, height = 80, 40, 700, 360
    x_values = [left + index * width / (len(POSITION_BUCKETS) - 1) for index in range(5)]

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="520" viewBox="0 0 1100 520">',
        '<rect width="1100" height="520" fill="white"/>',
        '<text x="80" y="24" font-family="sans-serif" font-size="16">Assistant-span first-token accuracy by absolute target position</text>',
    ]
    for tick in range(6):
        value = tick / 5
        y = top + height * (1 - value)
        lines.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + width}" y2="{y:.1f}" stroke="#e5e7eb"/>'
        )
        lines.append(
            f'<text x="45" y="{y + 4:.1f}" font-family="sans-serif" font-size="11">{value:.1f}</text>'
        )
    for x, bucket in zip(x_values, POSITION_BUCKETS, strict=True):
        lines.append(
            f'<text x="{x:.1f}" y="425" text-anchor="middle" font-family="sans-serif" font-size="10">{bucket}</text>'
        )
    legend_y = 55
    for name in GEOMETRY_NAMES:
        summary = geometries.get(name)
        if not isinstance(summary, Mapping):
            continue
        bucket_values = summary.get("position_buckets")
        if not isinstance(bucket_values, Mapping):
            raise ValueError("geometry summary has no position buckets")
        points = []
        for x, bucket in zip(x_values, POSITION_BUCKETS, strict=True):
            value = bucket_values[bucket].get("first_token_accuracy")
            if isinstance(value, (int, float)):
                y = top + height * (1 - float(value))
                points.append((x, y))
        color = colors[name]
        if points:
            joined = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
            lines.append(
                f'<polyline points="{joined}" fill="none" stroke="{color}" stroke-width="2"/>'
            )
            lines.extend(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{color}"/>'
                for x, y in points
            )
        lines.append(
            f'<line x1="820" y1="{legend_y}" x2="845" y2="{legend_y}" stroke="{color}" stroke-width="2"/>'
        )
        lines.append(
            f'<text x="852" y="{legend_y + 4}" font-family="sans-serif" font-size="11">{name}</text>'
        )
        legend_y += 24
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def is_structured_submit(message: TrajectoryMessage) -> bool:
    """Return whether an assistant message carries a structured submit call."""
    if not isinstance(message, TrajectoryMessage) or message.role != "assistant":
        return False
    if "<function=submit>" in message.content:
        return True
    for raw_call in message.tool_calls:
        try:
            call = json.loads(raw_call)
        except (TypeError, json.JSONDecodeError):
            continue
        if (
            isinstance(call, dict)
            and isinstance(call.get("function"), dict)
            and call["function"].get("name") == "submit"
        ):
            return True
    return False


def build_target_plan(
    *,
    input_ids: Sequence[int],
    loss_mask: Sequence[bool],
    assistant_messages: Sequence[TrajectoryMessage],
    im_end_token_id: int,
) -> tuple[TargetLabel, ...]:
    """Bind every supervised token to action, submit, and terminal labels."""
    if (
        not input_ids
        or len(input_ids) != len(loss_mask)
        or any(type(token) is not int or token < 0 for token in input_ids)
        or any(type(selected) is not bool for selected in loss_mask)
    ):
        raise ValueError("input IDs and loss mask are malformed")
    if loss_mask[0]:
        raise ValueError("the first serialized token has no causal predictor")
    if type(im_end_token_id) is not int or im_end_token_id < 0:
        raise ValueError("im_end_token_id must be a nonnegative integer")
    messages = tuple(assistant_messages)
    if any(
        not isinstance(message, TrajectoryMessage)
        or message.role != "assistant"
        or not (message.content.strip() or message.tool_calls)
        for message in messages
    ):
        raise ValueError("assistant_messages must contain loss-bearing assistant spans")

    spans: list[tuple[int, int]] = []
    start: int | None = None
    for index, selected in enumerate((*loss_mask, False)):
        if selected and start is None:
            start = index
        elif not selected and start is not None:
            spans.append((start, index))
            start = None
    if len(spans) != len(messages):
        raise ValueError("serialized assistant spans differ from assistant messages")

    action_positions: dict[int, bool] = {}
    terminal_positions: set[int] = set()
    for message, (span_start, span_stop) in zip(messages, spans, strict=True):
        terminal = span_stop - 1
        if input_ids[terminal] != im_end_token_id:
            raise ValueError("assistant span does not terminate at <|im_end|>")
        action_positions[span_start] = is_structured_submit(message)
        terminal_positions.add(terminal)

    return tuple(
        TargetLabel(
            position=index,
            token_id=input_ids[index],
            bucket=position_bucket(index),
            action_start=index in action_positions,
            submit_start=action_positions.get(index, False),
            terminate=index in terminal_positions,
        )
        for index, selected in enumerate(loss_mask)
        if selected
    )


class PositionResolvedRuntime:
    """Evaluate all five geometries from one frozen-base pass per trajectory."""

    def __init__(self, *, base: Any, side_net: Any, logit_chunk_targets: int = 256) -> None:
        if type(logit_chunk_targets) is not int or logit_chunk_targets <= 0:
            raise ValueError("logit_chunk_targets must be a positive integer")
        decoder = getattr(base, "model", None)
        layers = getattr(decoder, "layers", None)
        final_norm = getattr(decoder, "norm", None)
        lm_head = getattr(base, "lm_head", None)
        taps = getattr(side_net, "taps", None)
        if (
            decoder is None
            or layers is None
            or final_norm is None
            or lm_head is None
            or not isinstance(taps, tuple)
            or not taps
        ):
            raise TypeError("runtime requires Qwen base seams and one configured side net")
        if taps[-1] > len(layers):
            raise ValueError("side taps exceed the frozen base decoder")
        self.base = base
        self.side_net = side_net
        self.decoder = decoder
        self.layers = layers
        self.final_norm = final_norm
        self.lm_head = lm_head
        self.taps = taps
        self.logit_chunk_targets = logit_chunk_targets
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.base.eval()
        self.side_net.eval()

    def _capture_base(
        self, input_ids: Any, attention_mask: Any, position_ids: Any
    ) -> tuple[Any, dict[int, Any]]:
        captured: dict[int, Any] = {}
        handles = []
        for tap in self.taps:
            def save(_module: Any, _inputs: Any, output: Any, *, tap: int = tap) -> None:
                value = output[0] if isinstance(output, tuple) else output
                captured[tap] = value.detach()

            handles.append(self.layers[tap - 1].register_forward_hook(save))
        try:
            output = self.decoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
            )
        finally:
            for handle in handles:
                handle.remove()
        missing = set(self.taps) - set(captured)
        if missing:
            raise PositionEvalRefusal(
                f"frozen base pass did not produce taps: {sorted(missing)!r}"
            )
        normalized = getattr(output, "last_hidden_state", None)
        if normalized is None:
            raise PositionEvalRefusal("frozen base pass produced no normalized output")
        return normalized.detach(), captured

    def _score_hidden(
        self,
        normalized_hidden: Any,
        targets: Sequence[TargetLabel],
        accumulator: MetricAccumulator,
    ) -> None:
        import torch
        import torch.nn.functional as F

        predictor_positions = torch.tensor(
            [target.position - 1 for target in targets],
            dtype=torch.long,
            device=normalized_hidden.device,
        )
        labels = torch.tensor(
            [target.token_id for target in targets],
            dtype=torch.long,
            device=normalized_hidden.device,
        )
        for start in range(0, len(targets), self.logit_chunk_targets):
            stop = min(start + self.logit_chunk_targets, len(targets))
            selected = normalized_hidden[0].index_select(
                0, predictor_positions[start:stop]
            )
            logits = self.lm_head(selected).float()
            token_losses = F.cross_entropy(
                logits, labels[start:stop], reduction="none"
            )
            if not bool(torch.isfinite(token_losses).all().item()):
                raise PositionEvalRefusal("teacher-forced cross entropy is non-finite")
            correct = logits.argmax(dim=-1) == labels[start:stop]
            accumulator.add(
                targets[start:stop],
                losses=tuple(float(value) for value in token_losses.tolist()),
                correct=tuple(bool(value) for value in correct.tolist()),
            )

    def evaluate_tokenized(
        self,
        *,
        input_ids: Sequence[int],
        loss_mask: Sequence[bool],
        assistant_messages: Sequence[TrajectoryMessage],
        im_end_token_id: int,
        accumulators: Mapping[str, MetricAccumulator] | None = None,
        heartbeat: Callable[[str], None] | None = None,
    ) -> dict[str, MetricAccumulator]:
        """Evaluate one full serialized trajectory and update all geometries."""
        import torch

        targets = build_target_plan(
            input_ids=input_ids,
            loss_mask=loss_mask,
            assistant_messages=assistant_messages,
            im_end_token_id=im_end_token_id,
        )
        if not targets:
            raise PositionEvalRefusal("serialized trajectory has no targets")
        if accumulators is None:
            metrics = {name: MetricAccumulator() for name in GEOMETRY_NAMES}
        else:
            if set(accumulators) != set(GEOMETRY_NAMES) or any(
                not isinstance(value, MetricAccumulator)
                for value in accumulators.values()
            ):
                raise ValueError("accumulators must cover the five frozen geometries")
            metrics = dict(accumulators)
        try:
            device = next(self.base.parameters()).device
        except StopIteration as error:
            raise PositionEvalRefusal("frozen base has no parameters") from error
        ids = torch.tensor([list(input_ids)], dtype=torch.long, device=device)
        attention = torch.ones_like(ids)
        positions = torch.arange(ids.shape[1], device=device).unsqueeze(0)
        side_geometries = {
            "side_full_causal_absolute_rope": None,
            "side_recent_1500_absolute_rope": SideAttentionGeometry(
                recent_keys=1500
            ),
            "side_sink4_recent1500_reindexed_rope": SideAttentionGeometry(
                recent_keys=1500,
                sink_tokens=4,
                reindex_side_positions=True,
            ),
            "side_recent_512_absolute_rope": SideAttentionGeometry(
                recent_keys=512
            ),
        }
        with torch.inference_mode():
            base_normalized, taps = self._capture_base(ids, attention, positions)
            self._score_hidden(base_normalized, targets, metrics["base_only"])
            if heartbeat is not None:
                heartbeat("base_only")
            final_residual = taps[self.taps[-1]]
            for name, geometry in side_geometries.items():
                side_kwargs: dict[str, Any] = {
                    "attention_mask": attention,
                    "position_ids": positions,
                    "use_cache": False,
                }
                if geometry is not None:
                    side_kwargs["eval_geometry"] = geometry
                correction, cache, _side_hidden = self.side_net(
                    taps, **side_kwargs
                )
                if cache is not None:
                    raise PositionEvalRefusal("eval-only side net returned a cache")
                normalized = self.final_norm(
                    final_residual + correction.to(final_residual.dtype)
                )
                self._score_hidden(normalized, targets, metrics[name])
                if heartbeat is not None:
                    heartbeat(name)
        return metrics
