"""Schemas for canonical-key convoy contributions, shard accumulators, and retractions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


FIXED_SCALE = 10**12
GRAD_DIM = 4


@dataclass(frozen=True)
class LegContribution:
    """Deterministic per-leg contribution keyed canonically for batch-invariant reduction."""

    canonical_key: tuple[str, int, str]
    corridor: str
    is_eligible: bool
    is_masked: bool
    quarantined: bool
    anchor_kpa: float
    shifted_resistance_kpa: float
    scaled_logit: float
    target_priority: float
    gradient: tuple[float, float, float, float]

    def to_dict(self) -> dict[str, Any]:
        """Compact JSON-safe payload for durable retraction snapshots."""
        return {
            "k": list(self.canonical_key),
            "c": self.corridor,
            "e": self.is_eligible,
            "m": self.is_masked,
            "q": self.quarantined,
            "a": self.anchor_kpa,
            "s": self.shifted_resistance_kpa,
            "l": self.scaled_logit,
            "p": self.target_priority,
            "g": list(self.gradient),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> LegContribution:
        key = payload["k"]
        grad = payload["g"]
        return cls(
            canonical_key=(str(key[0]), int(key[1]), str(key[2])),
            corridor=str(payload["c"]),
            is_eligible=bool(payload["e"]),
            is_masked=bool(payload["m"]),
            quarantined=bool(payload["q"]),
            anchor_kpa=float(payload["a"]),
            shifted_resistance_kpa=float(payload["s"]),
            scaled_logit=float(payload["l"]),
            target_priority=float(payload["p"]),
            gradient=(float(grad[0]), float(grad[1]), float(grad[2]), float(grad[3])),
        )


@dataclass(frozen=True)
class MergedConvoyStat:
    """Materialized batch-invariant statistics for a single polar corridor."""

    corridor: str
    active_count: int
    masked_count: int
    quarantined_count: int
    mean_resistance_kpa: float
    variance_kpa2: float
    mean_gradient: tuple[float, float, float, float]
    weighted_priority: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "corridor": self.corridor,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "quarantined_count": self.quarantined_count,
            "mean_resistance_kpa": round(self.mean_resistance_kpa, 12),
            "variance_kpa2": round(self.variance_kpa2, 12),
            "mean_gradient": [round(v, 12) for v in self.mean_gradient],
            "weighted_priority": round(self.weighted_priority, 12),
        }


@dataclass(frozen=True)
class CorridorAccumulator:
    """Exact scaled-integer and shifted-max exponential accumulator for one polar corridor."""

    corridor: str
    anchor_kpa: float
    active_count: int = 0
    masked_count: int = 0
    quarantined_count: int = 0
    scaled_sum_d: int = 0
    scaled_sum_d2: int = 0
    scaled_grad_sums: tuple[int, int, int, int] = (0, 0, 0, 0)
    max_scaled_logit: float = 0.0
    exp_denom: float = 0.0
    weighted_priority_num: float = 0.0
    scaled_priority_sum: int = 0

    def to_stat(self) -> MergedConvoyStat:
        if self.active_count <= 0:
            return MergedConvoyStat(
                self.corridor, 0, self.masked_count, self.quarantined_count,
                0.0, 0.0, (0.0, 0.0, 0.0, 0.0), 0.0,
            )
        mean_d = (self.scaled_sum_d / FIXED_SCALE) / self.active_count
        mean_d2 = (self.scaled_sum_d2 / FIXED_SCALE) / self.active_count
        var = max(0.0, mean_d2 - mean_d * mean_d)
        var = 0.0 if var <= 1e-12 else var
        mg = tuple((g / FIXED_SCALE) / self.active_count for g in self.scaled_grad_sums)
        # Exact scaled-integer priority mean: addition/subtraction are associative and
        # invertible, so retraction reproduces the full-batch recomputation bit-for-bit.
        wp = (self.scaled_priority_sum / FIXED_SCALE) / self.active_count
        return MergedConvoyStat(
            self.corridor, self.active_count, self.masked_count, self.quarantined_count,
            self.anchor_kpa + mean_d, var, (mg[0], mg[1], mg[2], mg[3]), wp,
        )

    def to_state_dict(self) -> dict[str, Any]:
        """Serialize the full exact accumulator (not just materialized floats) for WAL restore."""
        return {
            "anchor_kpa": repr(float(self.anchor_kpa)),
            "active_count": int(self.active_count),
            "masked_count": int(self.masked_count),
            "quarantined_count": int(self.quarantined_count),
            "scaled_sum_d": int(self.scaled_sum_d),
            "scaled_sum_d2": int(self.scaled_sum_d2),
            "scaled_grad_sums": [int(v) for v in self.scaled_grad_sums],
            "scaled_priority_sum": int(self.scaled_priority_sum),
            "max_scaled_logit": float(self.max_scaled_logit),
            "exp_denom": float(self.exp_denom),
            "weighted_priority_num": float(self.weighted_priority_num),
        }

    @classmethod
    def from_state_dict(cls, corridor: str, payload: dict[str, Any]) -> CorridorAccumulator:
        """Rebuild an exact corridor accumulator; unknown/legacy payloads degrade to empty."""
        if not isinstance(payload, dict) or "scaled_sum_d" not in payload:
            return cls(corridor=corridor)
        grads = tuple(int(v) for v in payload.get("scaled_grad_sums", (0, 0, 0, 0)))
        if len(grads) != GRAD_DIM:
            grads = (0,) * GRAD_DIM
        return cls(
            corridor=corridor,
            anchor_kpa=float(payload.get("anchor_kpa", 0.0)),
            active_count=int(payload.get("active_count", 0)),
            masked_count=int(payload.get("masked_count", 0)),
            quarantined_count=int(payload.get("quarantined_count", 0)),
            scaled_sum_d=int(payload.get("scaled_sum_d", 0)),
            scaled_sum_d2=int(payload.get("scaled_sum_d2", 0)),
            scaled_grad_sums=(grads[0], grads[1], grads[2], grads[3]),
            scaled_priority_sum=int(payload.get("scaled_priority_sum", 0)),
            max_scaled_logit=float(payload.get("max_scaled_logit", 0.0)),
            exp_denom=float(payload.get("exp_denom", 0.0)),
            weighted_priority_num=float(payload.get("weighted_priority_num", 0.0)),
        )


@dataclass(frozen=True)
class ShardAccumulator:
    """Bounded O(K) shard accumulator storing per-corridor exact reduction state."""

    epoch_id: str
    corridors: dict[str, CorridorAccumulator] = field(default_factory=dict)

    @property
    def total_active(self) -> int:
        return sum(c.active_count for c in self.corridors.values())

    @property
    def total_masked(self) -> int:
        return sum(c.masked_count for c in self.corridors.values())

    @property
    def total_quarantined(self) -> int:
        return sum(c.quarantined_count for c in self.corridors.values())

    @property
    def total_scaled_grad_sums(self) -> tuple[int, int, int, int]:
        sums = [sum(c.scaled_grad_sums[i] for c in self.corridors.values()) for i in range(GRAD_DIM)]
        return (sums[0], sums[1], sums[2], sums[3])

    def to_stats_dict(self) -> dict[str, dict[str, Any]]:
        return {cor: self.corridors[cor].to_stat().to_dict() for cor in sorted(self.corridors)}

    def to_state_dict(self) -> dict[str, dict[str, Any]]:
        """Exact per-corridor accumulator payload persisted in checkpoints for restore."""
        return {cor: self.corridors[cor].to_state_dict() for cor in sorted(self.corridors)}

    @classmethod
    def from_state_dict(cls, epoch_id: str, payload: dict[str, Any] | None) -> ShardAccumulator:
        """Rebuild an exact shard accumulator from a checkpoint payload (empty when absent)."""
        if not isinstance(payload, dict):
            return cls(epoch_id=epoch_id)
        corridors = {
            str(cor): CorridorAccumulator.from_state_dict(str(cor), state)
            for cor, state in payload.items()
            if isinstance(state, dict)
        }
        return cls(epoch_id=epoch_id, corridors=corridors)


@dataclass(frozen=True)
class RetractionDelta:
    """Audit summary of a late-shard retraction applied to a ShardAccumulator."""

    epoch_id: str
    retracted_active_count: int
    retracted_corridors: tuple[str, ...]
    retracted_grad_l2: float
