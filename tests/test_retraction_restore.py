"""Regression tests for retraction correctness, restart restore, and resubmission rejection."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

from icebreak_pair_accum.convoy_order_bench import ConvoyOrderBench
from icebreak_pair_accum.polar_epoch_store import (
    DEFAULT_INITIAL_RULE,
    BatchRetractedError,
    PolarEpochRule,
    RetractionUnavailableError,
)
from icebreak_pair_accum.workflow import PolarConvoyWorkflow


class TestRetractionAndRestore(unittest.TestCase):
    def setUp(self) -> None:
        self.bench = ConvoyOrderBench()
        self.legs = self.bench.generate_synthetic_legs(24, seed=7, rule=DEFAULT_INITIAL_RULE)

    def _stats(self, workflow: PolarConvoyWorkflow) -> dict:
        state = workflow.get_state()
        return {
            "corridors": state["corridor_stats"],
            "ranking": state["ranking"],
            "steps": state["stepper_state"]["step_count"],
            "weights": state["stepper_state"]["weights"],
        }

    def test_retraction_priority_and_rank_match_full_recompute(self) -> None:
        workflow = PolarConvoyWorkflow(":memory:")
        reference = PolarConvoyWorkflow(":memory:")
        try:
            workflow.submit_convoy_batch("a", self.legs[:6])
            workflow.submit_convoy_batch("b", self.legs[6:12])
            workflow.submit_convoy_batch("c", self.legs[12:18])
            workflow.submit_convoy_batch("d", self.legs[18:])

            reference.submit_convoy_batch("a", self.legs[:6])
            reference.submit_convoy_batch("c", self.legs[12:18])
            reference.submit_convoy_batch("d", self.legs[18:])

            workflow.retract_batch("b")
            got, want = self._stats(workflow), self._stats(reference)
            self.assertEqual(got["ranking"], want["ranking"])
            for corridor, expected in want["corridors"].items():
                for key in ("active_count", "masked_count", "quarantined_count",
                            "mean_resistance_kpa", "variance_kpa2", "weighted_priority"):
                    self.assertEqual(got["corridors"][corridor][key], expected[key])
        finally:
            workflow.close()
            reference.close()

    def test_restart_restores_effective_corridor_totals(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = str(pathlib.Path(tmpdir) / "restart.db")
            workflow = PolarConvoyWorkflow(db)
            try:
                workflow.submit_convoy_batch("a", self.legs[:12])
                workflow.submit_convoy_batch("b", self.legs[12:])
                before = self._stats(workflow)
            finally:
                workflow.close()

            reopened = PolarConvoyWorkflow(db)
            try:
                after = self._stats(reopened)
            finally:
                reopened.close()

        self.assertEqual(after["corridors"], before["corridors"])
        self.assertEqual(after["ranking"], before["ranking"])
        self.assertEqual(after["steps"], before["steps"])
        self.assertEqual(after["weights"], before["weights"])

    def test_retraction_survives_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = str(pathlib.Path(tmpdir) / "retract.db")
            workflow = PolarConvoyWorkflow(db)
            try:
                workflow.submit_convoy_batch("a", self.legs[:12])
                workflow.submit_convoy_batch("b", self.legs[12:])
            finally:
                workflow.close()

            reopened = PolarConvoyWorkflow(db)
            try:
                reopened.retract_batch("b")
                stats = self._stats(reopened)
            finally:
                reopened.close()

            reference = PolarConvoyWorkflow(":memory:")
            try:
                reference.submit_convoy_batch("a", self.legs[:12])
                want = self._stats(reference)
            finally:
                reference.close()

        self.assertEqual(stats["ranking"], want["ranking"])
        self.assertEqual(stats["corridors"], want["corridors"])

    def test_rollback_restores_target_epoch_corridor_totals(self) -> None:
        workflow = PolarConvoyWorkflow(":memory:")
        try:
            workflow.submit_convoy_batch("v1", self.legs[:8])
            v1 = self._stats(workflow)

            v2 = PolarEpochRule(
                epoch_id="polar-ep-002", version=2,
                watermark_ts=DEFAULT_INITIAL_RULE.watermark_ts + 900,
                baseline_resistance_kpa=DEFAULT_INITIAL_RULE.baseline_resistance_kpa,
                max_drift_kpa=360.0, temperature=1.1, learning_rate=0.05,
                max_grad_norm=2.0, decay_rate=0.95,
                parent_epoch_id=DEFAULT_INITIAL_RULE.epoch_id,
            )
            workflow.publish_epoch(v2, expected_version=1, activate=True)
            self.assertEqual(workflow.get_state()["corridor_stats"], {})
            workflow.submit_convoy_batch("v2", self.legs[8:16])

            workflow.rollback_epoch(DEFAULT_INITIAL_RULE.epoch_id)
            restored = self._stats(workflow)
        finally:
            workflow.close()

        self.assertEqual(restored["corridors"], v1["corridors"])
        self.assertEqual(restored["ranking"], v1["ranking"])
        self.assertEqual(restored["steps"], v1["steps"])
        self.assertEqual(restored["weights"], v1["weights"])

    def test_resubmission_of_retracted_batch_or_leg_is_rejected(self) -> None:
        workflow = PolarConvoyWorkflow(":memory:")
        try:
            workflow.submit_convoy_batch("late", self.legs[12:])
            workflow.retract_batch("late")

            with self.assertRaises(BatchRetractedError):
                workflow.submit_convoy_batch("late", self.legs[12:])
            with self.assertRaises(BatchRetractedError):
                workflow.submit_convoy_batch("fresh", [self.legs[12]])
        finally:
            workflow.close()

    def test_retraction_requires_retained_snapshot_within_budget(self) -> None:
        workflow = PolarConvoyWorkflow(":memory:", max_retract_cache=2)
        try:
            workflow.submit_convoy_batch("a", self.legs[:4])
            workflow.submit_convoy_batch("b", self.legs[4:8])
            workflow.submit_convoy_batch("c", self.legs[8:12])
            with self.assertRaises(RetractionUnavailableError):
                workflow.retract_batch("a")
            self.assertFalse(workflow.retract_batch("c")["already_retracted"])
        finally:
            workflow.close()

    def test_retraction_window_expiry_reports_unavailable(self) -> None:
        workflow = PolarConvoyWorkflow(":memory:", retraction_window_s=0.0)
        try:
            workflow.submit_convoy_batch("x", self.legs[:4])
            with self.assertRaises(RetractionUnavailableError):
                workflow.retract_batch("x")
        finally:
            workflow.close()


if __name__ == "__main__":
    unittest.main()
