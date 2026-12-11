"""Top-level workflow orchestrating all polar convoy pairing and gradient accumulation modules."""

from __future__ import annotations

import threading
import time
from typing import Any, Sequence

from .cargo_weight_step import CargoWeightStepper, config_from_rule
from .convoy_rank_merge import ConvoyRankMerger, LegContribution, ShardAccumulator
from .floe_drift_arbiter import ArbiterConfig, FloeDriftArbiter
from .hull_escort_align import HullEscortAligner, HullNormConfig
from .packice_leg_intake import IntakeError, IntakePolicy, LegCandidate, LegIntakeFacade
from .polar_epoch_store import (
    DEFAULT_INITIAL_RULE,
    BatchRetractedError,
    PolarEpochRule,
    PolarEpochStore,
    RetractionUnavailableError,
)


class PolarConvoyWorkflow:
    """End-to-end stateful workflow propagating active epoch rules across downstream modules."""

    #: Default retraction window in seconds. A retraction is only accepted while the exact
    #: per-leg reversal snapshot is still retained; this keeps latency and memory bounded.
    DEFAULT_RETRACTION_WINDOW_S = 3600.0

    def __init__(
        self,
        db_path: str = ":memory:",
        initial_rule: PolarEpochRule = DEFAULT_INITIAL_RULE,
        max_retract_cache: int = 64,
        retraction_window_s: float = DEFAULT_RETRACTION_WINDOW_S,
    ) -> None:
        self._lock = threading.RLock()
        self._store = PolarEpochStore(db_path=db_path, initial_rule=initial_rule)
        self._intake = LegIntakeFacade()
        self._aligner = HullEscortAligner()
        self._arbiter = FloeDriftArbiter()
        self._merger = ConvoyRankMerger(self._arbiter)
        active_rule = self._store.get_active_epoch()
        self._stepper = CargoWeightStepper(config_from_rule(active_rule))
        self._accumulator = ShardAccumulator(epoch_id=active_rule.epoch_id)
        self._max_retract_cache = max(1, int(max_retract_cache))
        # Time window during which a retained reversal snapshot may be used for retraction.
        self._retraction_window_s = max(0.0, float(retraction_window_s))

        # Restore the effective version's accumulated corridor state and pending gradients so a
        # restart neither loses corridor totals nor double-counts already persisted batches.
        self._restore_from_checkpoint(active_rule.epoch_id)

    @property
    def store(self) -> PolarEpochStore:
        return self._store

    def close(self) -> None:
        with self._lock:
            self._store.close()

    def _restore_from_checkpoint(self, epoch_id: str) -> None:
        """Restore checkpointed weights, pending gradients, and exact corridor accumulators."""
        latest = self._store.get_latest_checkpoint(epoch_id)
        if latest is None:
            self._accumulator = ShardAccumulator(epoch_id=epoch_id)
            return
        self._stepper.switch_epoch(
            self._store.get_epoch(epoch_id),
            restored_weights=latest.weights,
            restored_step_count=latest.step_count,
        )
        self._stepper.restore_snapshot(latest.corridor_state.get("stepper"))
        self._accumulator = ShardAccumulator.from_state_dict(
            epoch_id, latest.corridor_state.get("corridors")
        )

    def _coerce_candidates(self, raw_legs: Sequence[LegCandidate | dict[str, Any]]) -> tuple[LegCandidate, ...]:
        if not raw_legs:
            return ()
        if isinstance(raw_legs[0], LegCandidate):
            return tuple(item for item in raw_legs if isinstance(item, LegCandidate))
        return self._intake.parse_candidates(raw_legs)  # type: ignore[arg-type]

    def _reject_retracted_resubmission(
        self, batch_key: str, candidates: Sequence[LegCandidate]
    ) -> None:
        """Reject replay of an explicitly retracted batch or of any leg it withdrew."""
        existing = self._store.get_convoy_commit(batch_key)
        if existing is not None and existing.retracted:
            raise BatchRetractedError(
                f"Batch '{batch_key}' was retracted and cannot be resubmitted"
            )
        for cand in candidates:
            withdrawn = self._store.find_retracted_leg(cand.voyage_id, cand.leg_seq, cand.vessel_id)
            if withdrawn is not None:
                origin_batch, reason = withdrawn
                raise BatchRetractedError(
                    f"Leg {cand.canonical_key} was withdrawn by retracted batch "
                    f"'{origin_batch}' ({reason}) and cannot be resubmitted"
                )

    def _cache_for_retraction(
        self, batch_key: str, epoch_id: str, contribs: tuple[LegContribution, ...], shard: ShardAccumulator
    ) -> None:
        """Persist an exact reversal snapshot, pruned to the configured time/memory budget.

        Only the last ``max_retract_cache`` batches retain a snapshot; when the budget is
        exceeded the oldest snapshot is dropped and its batch can no longer be retracted
        (``retraction_unavailable``) until recomputed. This is the explicit acceptance policy
        that trades a bounded number of extra per-leg records for a bounded retraction window.
        """
        snapshot = {
            "epoch_id": epoch_id,
            "inserted_ts": time.time(),
            "scaled_grads": list(shard.total_scaled_grad_sums),
            "active_count": shard.total_active,
            "corridors": sorted({item.corridor for item in contribs}),
            "contribs": [item.to_dict() for item in contribs],
        }
        self._store.save_retraction_snapshot(
            batch_key, epoch_id, snapshot, max_records=self._max_retract_cache
        )

    def _load_retraction_snapshot(
        self, batch_key: str
    ) -> tuple[str, tuple[LegContribution, ...], tuple[int, int, int, int], int] | None:
        """Return a usable snapshot, enforcing the time window; drop it if expired."""
        snapshot = self._store.get_retraction_snapshot(batch_key)
        if snapshot is None:
            return None
        age = time.time() - float(snapshot.get("inserted_ts", 0.0))
        if age > self._retraction_window_s:
            self._store.delete_retraction_snapshot(batch_key)
            return None
        contribs = tuple(LegContribution.from_dict(item) for item in snapshot.get("contribs", ()))
        grads_raw = snapshot.get("scaled_grads", (0, 0, 0, 0))
        grads = (int(grads_raw[0]), int(grads_raw[1]), int(grads_raw[2]), int(grads_raw[3]))
        return str(snapshot["epoch_id"]), contribs, grads, int(snapshot.get("active_count", 0))

    def _persist_checkpoint(self, epoch_id: str) -> dict[str, Any]:
        checkpoint = self._store.save_checkpoint(
            epoch_id=epoch_id, step_count=self._stepper.step_count,
            weights=self._stepper.weights, corridor_stats=self._accumulator.to_stats_dict(),
            corridor_state={
                "corridors": self._accumulator.to_state_dict(),
                "stepper": self._stepper.snapshot(),
            },
        )
        return checkpoint.to_dict()

    def submit_convoy_batch(
        self, batch_key: str, raw_legs: Sequence[LegCandidate | dict[str, Any]], flush: bool = True
    ) -> dict[str, Any]:
        """Execute intake -> align -> arbitrate -> merge -> weight step -> WAL checkpoint."""
        if not isinstance(batch_key, str) or not batch_key.strip():
            raise IntakeError("batch_key must be a non-empty string")
        candidates = self._coerce_candidates(raw_legs)

        with self._lock:
            self._reject_retracted_resubmission(batch_key, candidates)

            rule = self._store.get_active_epoch()
            if self._stepper.epoch_id != rule.epoch_id:
                self._stepper.switch_epoch(rule)
                self._accumulator = ShardAccumulator(epoch_id=rule.epoch_id)

            filtered = self._intake.filter_and_order(candidates, IntakePolicy(rule.epoch_id, rule.watermark_ts))
            alignment = self._aligner.align_batch(filtered, HullNormConfig(rule.epoch_id, rule.baseline_resistance_kpa))
            drift = self._arbiter.arbitrate_batch(filtered, ArbiterConfig(rule.epoch_id, rule.max_drift_kpa, rule.temperature))

            commit_rec, already_applied = self._store.record_convoy_commit(
                batch_key=batch_key, epoch_id=rule.epoch_id, active_digest=filtered.active_digest,
                active_count=filtered.summary.active_count, masked_count=filtered.summary.masked_count,
                quarantined_count=drift.quarantined_count, future_leaked_count=filtered.summary.future_leaked_count,
            )
            if already_applied:
                latest_ckpt = self._store.get_latest_checkpoint(rule.epoch_id)
                return {
                    "batch_key": batch_key, "epoch_id": rule.epoch_id, "idempotent_replay": True,
                    "commit": commit_rec.to_dict(), "stepper_state": self._stepper.state().to_dict(),
                    "corridor_stats": self._accumulator.to_stats_dict(),
                    "checkpoint": latest_ckpt.to_dict() if latest_ckpt else None,
                }

            contribs = self._merger.build_contributions(alignment, drift, self._stepper.weights, rule.baseline_resistance_kpa)
            shard = self._merger.reduce_contributions(rule.epoch_id, contribs)
            self._accumulator = self._merger.merge_shards((self._accumulator, shard), rule.epoch_id)
            self._stepper.accumulate_shard(shard)
            self._cache_for_retraction(batch_key, rule.epoch_id, contribs, shard)

            step_payload = self._stepper.flush_step().to_dict() if flush else None
            checkpoint = self._persist_checkpoint(rule.epoch_id)
            return {
                "batch_key": batch_key, "epoch_id": rule.epoch_id, "idempotent_replay": False,
                "active_digest": filtered.active_digest, "intake": filtered.summary.to_dict(),
                "drift": drift.to_dict(), "step": step_payload,
                "stepper_state": self._stepper.state().to_dict(),
                "corridor_stats": self._accumulator.to_stats_dict(), "checkpoint": checkpoint,
                "ranking": self._ranking_view(),
            }

    def _ranking_view(self) -> list[dict[str, Any]]:
        """Publish corridor priority ranking derived from the same exact accumulator state."""
        stats = self._accumulator.to_stats_dict()
        ordered = sorted(
            stats.values(),
            key=lambda item: (-item["weighted_priority"], item["corridor"]),
        )
        return [
            {"rank": idx + 1, "corridor": item["corridor"], "weighted_priority": item["weighted_priority"]}
            for idx, item in enumerate(ordered)
        ]

    def retract_batch(self, batch_key: str, reason: str = "late_shard_retraction") -> dict[str, Any]:
        """Idempotently retract a late convoy shard and restore exact corridor/priority state.

        The retraction is only accepted while the exact per-leg reversal snapshot is retained
        (bounded by ``max_retract_cache`` records and ``retraction_window_s``). Keeping the
        commit record and withdrawn-leg keys is cheap and lets later retransmission be rejected;
        retaining full per-leg snapshots is expensive, so an expired snapshot yields an explicit
        ``retraction_unavailable`` result instead of silently corrupting the accumulator.
        """
        with self._lock:
            commit_rec = self._store.get_convoy_commit(batch_key)
            if commit_rec is None:
                raise IntakeError(f"Cannot retract unknown batch_key: {batch_key}")
            if commit_rec.retracted:
                return {
                    "batch_key": batch_key, "already_retracted": True,
                    "retracted_active_count": 0, "commit": commit_rec.to_dict(),
                    "corridor_stats": self._accumulator.to_stats_dict(),
                    "ranking": self._ranking_view(),
                }

            loaded = self._load_retraction_snapshot(batch_key)
            if loaded is None:
                raise RetractionUnavailableError(batch_key)

            cached_epoch, contribs, scaled_grads, active_cnt = loaded
            withdrawn = [(item.canonical_key[0], item.canonical_key[1], item.canonical_key[2])
                         for item in contribs]
            commit_rec, _ = self._store.retract_convoy_commit(
                batch_key=batch_key, reason=reason, legs=withdrawn
            )
            self._store.delete_retraction_snapshot(batch_key)

            retracted_active = 0
            if cached_epoch == self._accumulator.epoch_id:
                self._accumulator, delta = self._merger.retract_contributions(self._accumulator, contribs)
                retracted_active = delta.retracted_active_count
                self._stepper.retract_scaled_grads(cached_epoch, active_cnt, scaled_grads)
                self._persist_checkpoint(cached_epoch)

            return {
                "batch_key": batch_key, "already_retracted": False,
                "retracted_active_count": retracted_active, "commit": commit_rec.to_dict(),
                "corridor_stats": self._accumulator.to_stats_dict(),
                "ranking": self._ranking_view(),
            }

    def publish_epoch(self, rule: PolarEpochRule, expected_version: int, activate: bool = True) -> dict[str, Any]:
        """Publish a new ice-class rule with optimistic lock and isolate pending accumulators."""
        with self._lock:
            created = self._store.publish_epoch(rule=rule, expected_version=expected_version, activate=activate)
            switch_summary = None
            if activate:
                switch_summary = self._stepper.switch_epoch(created)
                # A new version starts from an empty corridor accumulator for its own epoch.
                self._accumulator = ShardAccumulator(epoch_id=created.epoch_id)
            return {"epoch": created.to_dict(), "switch_summary": switch_summary.to_dict() if switch_summary else None}

    def rollback_epoch(self, target_epoch_id: str, reason: str = "api_rollback") -> dict[str, Any]:
        """Atomically roll back active epoch and restore that version's effective corridor totals."""
        with self._lock:
            rolled = self._store.rollback_to_epoch(target_epoch_id, reason=reason)
            target_ckpt = self._store.get_latest_checkpoint(rolled.epoch_id)
            switch_summary = self._stepper.switch_epoch(
                rolled,
                restored_weights=target_ckpt.weights if target_ckpt else None,
                restored_step_count=target_ckpt.step_count if target_ckpt else 0,
            )
            # Consume the target epoch's checkpointed pending gradients and corridor totals so the
            # rolled-back version resumes exactly where it left off rather than empty.
            if target_ckpt is not None:
                self._stepper.restore_snapshot(target_ckpt.corridor_state.get("stepper"))
                self._accumulator = ShardAccumulator.from_state_dict(
                    rolled.epoch_id, target_ckpt.corridor_state.get("corridors")
                )
            else:
                self._accumulator = ShardAccumulator(epoch_id=rolled.epoch_id)
            return {
                "active_epoch": rolled.to_dict(), "switch_summary": switch_summary.to_dict(),
                "restored_checkpoint": target_ckpt.to_dict() if target_ckpt else None,
                "stepper_state": self._stepper.state().to_dict(),
                "corridor_stats": self._accumulator.to_stats_dict(),
                "ranking": self._ranking_view(),
            }

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            active = self._store.get_active_epoch()
            latest = self._store.get_latest_checkpoint(active.epoch_id)
            return {
                "active_epoch": active.to_dict(), "stepper_state": self._stepper.state().to_dict(),
                "corridor_stats": self._accumulator.to_stats_dict(),
                "ranking": self._ranking_view(),
                "latest_checkpoint": latest.to_dict() if latest else None,
            }

    def get_audit(self, limit: int = 25) -> dict[str, Any]:
        with self._lock:
            snap = self._store.snapshot(commit_limit=limit)
            return {
                "active_epoch": snap.active_epoch.to_dict(),
                "epochs": [e.to_dict() for e in snap.epochs],
                "recent_commits": [c.to_dict() for c in snap.recent_commits],
                "retracted_count": snap.retracted_count,
                "latest_checkpoint": snap.latest_checkpoint.to_dict() if snap.latest_checkpoint else None,
            }

    def health(self) -> dict[str, Any]:
        with self._lock:
            active = self._store.get_active_epoch()
            latest = self._store.get_latest_checkpoint()
            return {
                "status": "ok", "service": "icebreak_pair_accum",
                "active_epoch": active.epoch_id, "active_version": active.version,
                "checkpoint_digest": latest.checkpoint_digest if latest else None,
            }
