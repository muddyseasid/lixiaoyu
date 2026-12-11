"""Tests for material-change shadow trials, traceability, and evidence-based retention."""

from __future__ import annotations

import json
import random
import threading
import time
import tracemalloc
import unittest

from diecast_cavity_align.diecast_ckpt_db import (
    DiecastCheckpointStore,
    TrialDecision,
    TrialEvidenceRecord,
    TrialStateError,
    TrialStatus,
)
from diecast_cavity_align.engine import DiecastAlignmentEngine
from diecast_cavity_align.http_api import DiecastHttpRouter
from diecast_cavity_align.material_change_trial import (
    TrialAssessmentConfig,
    assess_trial_evidence,
)

_ZONES = (
    ("zone-fixed-gate", "gate_runner"),
    ("zone-fixed-rib", "fixed_half"),
    ("zone-moving-core", "moving_half"),
    ("zone-slide-boss", "slide_core"),
)


def make_shots(seed: int, batch_idx: int, count: int = 24, base_ts: int = 1_700_000_000_000) -> list[dict]:
    """Deterministic nominal shots centered on the v1 thermal targets."""
    rng = random.Random(seed * 7919 + batch_idx)
    readings = []
    ts0 = base_ts + batch_idx * 100_000
    for i in range(count):
        zone_id, role = _ZONES[i % len(_ZONES)]
        ts = ts0 + i * 400
        readings.append(
            {
                "shot_id": f"shot-{batch_idx:03d}-{i:04d}",
                "event_ts_ms": ts,
                "ingest_ts_ms": ts + rng.randint(5, 60),
                "shard_id": f"shard-{i % 3}",
                "zone_id": zone_id,
                "channel_id": f"tc-{(i % 2) + 1:02d}",
                "cavity_role": role,
                "flux_kw_m2": 185.0 + rng.uniform(-1.5, 1.5),
                "mold_temp_c": 235.0 + rng.uniform(-1.5, 1.5),
                "coolant_flow_lpm": 18.0 + rng.uniform(-1.0, 1.0),
            }
        )
    return readings


def open_strict_trial(engine: DiecastAlignmentEngine, change_id: str = "mc-1", trial_id: str = "tr-1") -> dict:
    return engine.open_material_change(
        change_id=change_id,
        ingot_batch="ALSI9CU3-LOT-8812",
        release_agent="RA-44",
        candidate_rule={
            "version": "v2-strict",
            "target_flux_kw_m2": 200.0,
            "target_temp_c": 242.0,
            "max_grad_norm": 1.5,
            "drift_sigma_limit": 3.5,
        },
        trial_config={"trial_id": trial_id, "min_evidence_batches": 2, "max_evidence_batches": 6},
    )


def open_equivalent_trial(engine: DiecastAlignmentEngine, change_id: str = "mc-eq", trial_id: str = "tr-eq") -> dict:
    return engine.open_material_change(
        change_id=change_id,
        ingot_batch="ALSI9CU3-LOT-8813",
        release_agent="RA-51",
        candidate_rule={
            "version": "v2-eq",
            "target_flux_kw_m2": 185.0,
            "target_temp_c": 235.0,
            "max_grad_norm": 1.2,
            "drift_sigma_limit": 3.5,
        },
        trial_config={"trial_id": trial_id, "min_evidence_batches": 2, "max_evidence_batches": 6},
    )


def submit(engine: DiecastAlignmentEngine, batch_key: str, seed: int, batch_idx: int, count: int = 24) -> dict:
    shots = make_shots(seed, batch_idx, count)
    return engine.process_shot_batch(batch_key, shots, watermark_ts_ms=max(s["event_ts_ms"] for s in shots))


class TestSamplingEntryTripleOutput(unittest.TestCase):
    """The shot sampling entry must report valve settings, cold-shut verdict, and traceability."""

    def setUp(self) -> None:
        self.engine = DiecastAlignmentEngine(":memory:")

    def tearDown(self) -> None:
        self.engine.close()

    def test_shots_response_contains_valve_settings_coldshut_and_traceability(self) -> None:
        self.engine.open_material_change("mc-open", "INGOT-01", "RA-44")
        out = submit(self.engine, "b-1", seed=11, batch_idx=0)

        valve = out["valve_settings"]
        self.assertEqual(valve["rule_version"], "v1")
        self.assertEqual(set(valve["zones"]), {z for z, _ in _ZONES})
        for zone_id, setting in valve["zones"].items():
            self.assertIn("setpoint_flow_lpm", setting)
            self.assertIn("previous_flow_lpm", setting)
            self.assertAlmostEqual(
                setting["previous_flow_lpm"] + setting["delta_flow_lpm"],
                setting["setpoint_flow_lpm"],
                places=9,
                msg=f"valve delta mismatch in {zone_id}",
            )

        conclusion = out["coldshut_conclusion"]
        self.assertEqual(conclusion["overall_action"], out["gate_report"]["overall_action"])
        self.assertIn(conclusion["conclusion"], {"nominal", "cooling_adjustment_watch", "coldshut_scrap_risk", "sensor_isolation"})
        self.assertEqual(conclusion["alert_zones"], out["gate_report"]["alert_zones"])

        trace = out["traceability_report"]
        self.assertEqual(trace["change_id"], "mc-open")
        self.assertEqual(trace["ingot_batch"], "INGOT-01")
        self.assertEqual(trace["release_agent"], "RA-44")
        self.assertEqual(trace["batches_under_change"], 1)
        self.assertEqual(trace["shots_under_change"], out["accepted_count"])
        self.assertEqual(trace["state_digest"], out["state_digest"])

    def test_traceability_reconciles_batches_per_change(self) -> None:
        self.engine.open_material_change("mc-a", "INGOT-A", "RA-1")
        submit(self.engine, "a-1", seed=1, batch_idx=0)
        submit(self.engine, "a-2", seed=2, batch_idx=1)
        self.engine.open_material_change("mc-b", "INGOT-B", "RA-2")
        out = submit(self.engine, "b-1", seed=3, batch_idx=2)

        view_a = self.engine.get_material_change_view("mc-a")
        self.assertEqual(view_a["change"]["status"], "closed")
        self.assertEqual(view_a["traceability_report"]["batches_under_change"], 2)
        trace_b = out["traceability_report"]
        self.assertEqual(trace_b["change_id"], "mc-b")
        self.assertEqual(trace_b["batches_under_change"], 1)
        self.assertEqual(len(trace_b["recent_commits"]), 1)
        self.assertEqual(trace_b["recent_commits"][0]["batch_key"], "b-1")

    def test_traceability_without_change_is_null_safe(self) -> None:
        out = submit(self.engine, "plain-1", seed=5, batch_idx=0)
        trace = out["traceability_report"]
        self.assertIsNone(trace["change_id"])
        self.assertEqual(trace["batches_under_change"], 0)
        self.assertTrue(trace["state_digest"])


class TestShadowTrialIsolation(unittest.TestCase):
    """Trial shadowing must not disturb production valves or cavity statistics."""

    def setUp(self) -> None:
        self.control = DiecastAlignmentEngine(":memory:")
        self.trial_eng = DiecastAlignmentEngine(":memory:")

    def tearDown(self) -> None:
        self.control.close()
        self.trial_eng.close()

    def test_trial_leaves_production_state_identical_to_control(self) -> None:
        open_strict_trial(self.trial_eng)
        for b in range(5):
            shots = make_shots(100 + b, b)
            watermark = max(s["event_ts_ms"] for s in shots)
            out_c = self.control.process_shot_batch(f"c-{b}", shots, watermark_ts_ms=watermark)
            out_t = self.trial_eng.process_shot_batch(f"t-{b}", shots, watermark_ts_ms=watermark)
            self.assertEqual(out_c["state_digest"], out_t["state_digest"])
            self.assertEqual(out_c["revision"], out_t["revision"])
            self.assertEqual(out_c["flow_state"]["zone_flows"], out_t["flow_state"]["zone_flows"])
            self.assertEqual(out_c["zone_summaries"], out_t["zone_summaries"])
            self.assertEqual(out_t["traceability_report"]["active_trial_id"], "tr-1")
        self.assertEqual(self.trial_eng.active_rule.version, "v1")

    def test_shadow_detects_coldshut_deviation_from_same_batch(self) -> None:
        open_strict_trial(self.trial_eng)
        out = submit(self.trial_eng, "t-0", seed=7, batch_idx=0)
        shadow = out["shadow_trial"]
        self.assertEqual(shadow["base_version"], "v1")
        self.assertEqual(shadow["candidate_version"], "v2-strict")
        obs = shadow["observation"]
        self.assertTrue(obs["deviation_detected"])
        self.assertTrue(obs["deviated_zones"])
        for zone_id in obs["deviated_zones"]:
            self.assertGreaterEqual(abs(obs["zone_prob_deltas"][zone_id]), 0.08)
        # Same accepted data fed both pipelines: shot counts must match the production batch
        self.assertEqual(sum(obs["zone_shot_counts"].values()), out["accepted_count"])
        # Candidate sees strictly higher cold-shut probability on the same data
        for verdict in obs["candidate_gate_report"]["verdicts"].values():
            base_v = out["gate_report"]["verdicts"][verdict["zone_id"]]
            self.assertGreaterEqual(verdict["coldshut_prob"], base_v["coldshut_prob"])

    def test_idempotent_replay_does_not_double_count_evidence(self) -> None:
        open_strict_trial(self.trial_eng)
        shots = make_shots(55, 0)
        watermark = max(s["event_ts_ms"] for s in shots)
        first = self.trial_eng.process_shot_batch("dup-0", shots, watermark_ts_ms=watermark)
        replay = self.trial_eng.process_shot_batch("dup-0", shots, watermark_ts_ms=watermark)
        self.assertFalse(first["idempotent_replay"])
        self.assertTrue(replay["idempotent_replay"])
        view = self.trial_eng.get_trial_view("tr-1")
        self.assertEqual(view["trial"]["batches_seen"], 1)
        self.assertEqual(view["assessment"]["batches_seen"], 1)


class TestEvidenceBasedRetention(unittest.TestCase):
    """The system sizes the retention window from evidence, not from a fixed constant."""

    @staticmethod
    def _ev(zone: str, batches: int, mean_delta: float, cand_alerts: int = 0, base_alerts: int = 0) -> TrialEvidenceRecord:
        return TrialEvidenceRecord(
            trial_id="tr-x", zone_id=zone, batches_seen=batches, shots_seen=batches * 10,
            sum_prob_delta=mean_delta * batches, sum_abs_prob_delta=abs(mean_delta) * batches,
            max_abs_prob_delta=abs(mean_delta), candidate_alerts=cand_alerts,
            base_alerts=base_alerts, last_watermark_ms=1000,
        )

    def test_conclusive_evidence_decides_at_minimum_retention(self) -> None:
        cfg = TrialAssessmentConfig(min_evidence_batches=3, max_evidence_batches=12, prob_delta_threshold=0.08)
        evidence = [self._ev(f"z{i}", 3, 0.30, cand_alerts=3) for i in range(4)]
        out = assess_trial_evidence(cfg, "tr-x", batches_seen=3, deviation_batches=3, evidence=evidence)
        self.assertEqual(out.decision, TrialDecision.ROLLBACK_READY)
        self.assertEqual(out.effective_retention_batches, 3)
        self.assertEqual(len(out.worse_zones), 4)

    def test_neutral_evidence_is_promote_ready_fast(self) -> None:
        cfg = TrialAssessmentConfig(min_evidence_batches=3, max_evidence_batches=12, prob_delta_threshold=0.08)
        evidence = [self._ev(f"z{i}", 3, 0.01) for i in range(4)]
        out = assess_trial_evidence(cfg, "tr-x", batches_seen=3, deviation_batches=0, evidence=evidence)
        self.assertEqual(out.decision, TrialDecision.PROMOTE_READY)
        self.assertEqual(out.effective_retention_batches, 3)

    def test_mixed_evidence_extends_retention_until_cap_then_conservative(self) -> None:
        cfg = TrialAssessmentConfig(min_evidence_batches=2, max_evidence_batches=5, prob_delta_threshold=0.08, consistency_ratio=0.75)
        evidence = [self._ev("z0", 4, 0.30, cand_alerts=4)] + [self._ev(f"z{i}", 4, 0.0) for i in range(1, 4)]
        out = assess_trial_evidence(cfg, "tr-x", batches_seen=4, deviation_batches=2, evidence=evidence)
        self.assertEqual(out.decision, TrialDecision.EXTEND)
        self.assertEqual(out.effective_retention_batches, 0)
        capped = assess_trial_evidence(cfg, "tr-x", batches_seen=5, deviation_batches=3, evidence=evidence)
        self.assertEqual(capped.decision, TrialDecision.ROLLBACK_READY)
        self.assertEqual(capped.effective_retention_batches, 5)

    def test_below_minimum_retention_always_extends(self) -> None:
        cfg = TrialAssessmentConfig(min_evidence_batches=3, max_evidence_batches=12)
        evidence = [self._ev("z0", 1, 0.50, cand_alerts=1)]
        out = assess_trial_evidence(cfg, "tr-x", batches_seen=1, deviation_batches=1, evidence=evidence)
        self.assertEqual(out.decision, TrialDecision.EXTEND)

    def test_strict_candidate_reaches_rollback_ready_via_engine(self) -> None:
        eng = DiecastAlignmentEngine(":memory:")
        try:
            open_strict_trial(eng)
            out = None
            for b in range(3):
                out = submit(eng, f"s-{b}", seed=b, batch_idx=b)
            assessment = out["shadow_trial"]["assessment"]
            self.assertEqual(assessment["decision"], "rollback_ready")
            self.assertGreaterEqual(assessment["deviation_batches"], 1)
            self.assertEqual(assessment["retention"]["effective_retention_batches"], assessment["batches_seen"])
        finally:
            eng.close()

    def test_equivalent_candidate_reaches_promote_ready_via_engine(self) -> None:
        eng = DiecastAlignmentEngine(":memory:")
        try:
            open_equivalent_trial(eng)
            out = None
            for b in range(3):
                out = submit(eng, f"e-{b}", seed=b, batch_idx=b)
            assessment = out["shadow_trial"]["assessment"]
            self.assertEqual(assessment["decision"], "promote_ready")
        finally:
            eng.close()


class TestCutoverAndRollbackReproducibility(unittest.TestCase):
    """Concurrent cutover/rollback must serialize deterministically and be reproducible."""

    def test_promote_adopts_shadow_state_atomically(self) -> None:
        eng = DiecastAlignmentEngine(":memory:")
        try:
            open_equivalent_trial(eng)
            out = None
            for b in range(3):
                out = submit(eng, f"p-{b}", seed=b, batch_idx=b)
            shadow_digest = out["shadow_trial"]["observation"]["candidate_state_digest"]
            shadow_valves = out["shadow_trial"]["observation"]["candidate_valve_settings"]
            promo = eng.promote_trial("tr-eq")
            self.assertEqual(promo["from_version"], "v1")
            self.assertEqual(promo["to_version"], "v2-eq")
            self.assertEqual(promo["adopted_state_digest"], shadow_digest)
            self.assertEqual(promo["current_state_digest"], shadow_digest)
            self.assertEqual(eng.active_rule.version, "v2-eq")
            for zone_id, setting in promo["valve_settings"]["zones"].items():
                self.assertAlmostEqual(setting["setpoint_flow_lpm"], shadow_valves[zone_id], places=9)
            # Production continues seamlessly on the adopted state
            follow = submit(eng, "p-follow", seed=99, batch_idx=9)
            self.assertEqual(follow["rule_version"], "v2-eq")
            self.assertNotIn("shadow_trial", follow)
        finally:
            eng.close()

    def test_rollback_after_promote_restores_pre_trial_production_digest(self) -> None:
        eng = DiecastAlignmentEngine(":memory:")
        try:
            open_equivalent_trial(eng)
            for b in range(3):
                submit(eng, f"r-{b}", seed=b, batch_idx=b)
            pre_promote_digest = eng.get_checkpoint_view()["state_digest"]
            eng.promote_trial("tr-eq")
            submit(eng, "r-post", seed=42, batch_idx=8)
            rb = eng.rollback_rule_version("v1", reason="trial rollback")
            self.assertEqual(rb["current_state_digest"], pre_promote_digest)
            self.assertEqual(eng.active_rule.version, "v1")
        finally:
            eng.close()

    def test_concurrent_promote_and_abort_exactly_one_wins(self) -> None:
        for _ in range(3):
            eng = DiecastAlignmentEngine(":memory:")
            try:
                open_equivalent_trial(eng)
                for b in range(2):
                    submit(eng, f"c-{b}", seed=b, batch_idx=b)
                barrier = threading.Barrier(2)
                outcomes: list[tuple[str, object]] = []
                lock = threading.Lock()

                def do_promote() -> None:
                    barrier.wait()
                    try:
                        res = eng.promote_trial("tr-eq")
                        with lock:
                            outcomes.append(("promote_ok", res))
                    except TrialStateError as exc:
                        with lock:
                            outcomes.append(("promote_conflict", str(exc)))

                def do_abort() -> None:
                    barrier.wait()
                    try:
                        res = eng.abort_trial("tr-eq", reason="racing abort")
                        with lock:
                            outcomes.append(("abort_ok", res))
                    except TrialStateError as exc:
                        with lock:
                            outcomes.append(("abort_conflict", str(exc)))

                threads = [threading.Thread(target=do_promote), threading.Thread(target=do_abort)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=10)

                kinds = sorted(k for k, _ in outcomes)
                self.assertEqual(len(outcomes), 2)
                if "promote_ok" in kinds:
                    self.assertIn("abort_conflict", kinds)
                    self.assertEqual(eng.active_rule.version, "v2-eq")
                    self.assertEqual(eng.get_trial_view("tr-eq")["trial"]["status"], "promoted")
                else:
                    self.assertIn("abort_ok", kinds)
                    self.assertIn("promote_conflict", kinds)
                    self.assertEqual(eng.active_rule.version, "v1")
                    self.assertEqual(eng.get_trial_view("tr-eq")["trial"]["status"], "aborted")
            finally:
                eng.close()

    def test_double_promote_rejected_and_trial_tables_consistent(self) -> None:
        eng = DiecastAlignmentEngine(":memory:")
        try:
            open_equivalent_trial(eng)
            submit(eng, "d-0", seed=1, batch_idx=0)
            eng.promote_trial("tr-eq")
            with self.assertRaises(TrialStateError):
                eng.promote_trial("tr-eq")
            with self.assertRaises(TrialStateError):
                eng.abort_trial("tr-eq", reason="too late")
        finally:
            eng.close()

    def test_full_scenario_replays_to_identical_digests(self) -> None:
        digests = []
        for _ in range(2):
            eng = DiecastAlignmentEngine(":memory:")
            try:
                open_strict_trial(eng)
                out = None
                for b in range(4):
                    out = submit(eng, f"f-{b}", seed=1000 + b, batch_idx=b)
                digests.append(
                    (
                        out["state_digest"],
                        out["shadow_trial"]["observation"]["candidate_state_digest"],
                        out["shadow_trial"]["assessment"]["decision"],
                    )
                )
            finally:
                eng.close()
        self.assertEqual(digests[0], digests[1])

    def test_shadow_state_survives_engine_restart(self) -> None:
        import pathlib
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(pathlib.Path(tmpdir) / "trial.sqlite3")
            eng_a = DiecastAlignmentEngine(db_file)
            open_strict_trial(eng_a)
            submit(eng_a, "rst-0", seed=1, batch_idx=0)
            submit(eng_a, "rst-1", seed=2, batch_idx=1)
            eng_a.close()

            eng_b = DiecastAlignmentEngine(db_file)
            try:
                out = submit(eng_b, "rst-2", seed=3, batch_idx=2)
                self.assertIn("shadow_trial", out)
                view = eng_b.get_trial_view("tr-1")
                self.assertEqual(view["trial"]["batches_seen"], 3)
                restarted_shadow_digest = out["shadow_trial"]["observation"]["candidate_state_digest"]
            finally:
                eng_b.close()

        # A single-process engine running the identical sequence must match exactly
        eng_c = DiecastAlignmentEngine(":memory:")
        try:
            open_strict_trial(eng_c)
            for b in range(3):
                out_c = submit(eng_c, f"rst-{b}", seed=b + 1, batch_idx=b)
            self.assertEqual(
                restarted_shadow_digest,
                out_c["shadow_trial"]["observation"]["candidate_state_digest"],
            )
        finally:
            eng_c.close()


class TestTrialPerformanceBounds(unittest.TestCase):
    """High-load latency must not grow and cavity memory must stay shift-invariant."""

    def test_batch_latency_does_not_grow_over_shifts(self) -> None:
        eng = DiecastAlignmentEngine(":memory:")
        try:
            open_strict_trial(eng)
            lat_first: list[float] = []
            lat_second: list[float] = []
            batches = 48
            for b in range(batches):
                shots = make_shots(300 + b, b, count=24)
                watermark = max(s["event_ts_ms"] for s in shots)
                t0 = time.perf_counter()
                eng.process_shot_batch(f"lat-{b}", shots, watermark_ts_ms=watermark)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                (lat_first if b < batches // 2 else lat_second).append(elapsed_ms)

            def p95(vals: list[float]) -> float:
                ordered = sorted(vals)
                return ordered[max(0, int(len(ordered) * 0.95) - 1)]

            # Second-half p95 must stay within a bounded envelope of the first half
            self.assertLessEqual(p95(lat_second), p95(lat_first) * 2.0 + 5.0)
        finally:
            eng.close()

    def test_cavity_memory_does_not_grow_with_shift_count(self) -> None:
        def run_batches(total: int) -> int:
            eng = DiecastAlignmentEngine(":memory:")
            try:
                open_strict_trial(eng)
                for b in range(total):
                    shots = make_shots(500 + b, b, count=24)
                    eng.process_shot_batch(
                        f"mem-{b}", shots, watermark_ts_ms=max(s["event_ts_ms"] for s in shots)
                    )
                return 0
            finally:
                eng.close()

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        try:
            run_batches(12)  # warm up interpreter-level caches
            tracemalloc.reset_peak()
            run_batches(24)
            _, peak_small = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            run_batches(48)
            _, peak_large = tracemalloc.get_traced_memory()
        finally:
            if not was_tracing:
                tracemalloc.stop()
        ratio = peak_large / max(peak_small, 1)
        self.assertLessEqual(ratio, 1.6, f"memory grew {ratio:.2f}x when shifts doubled")


class TestMaterialChangeHttpRoutes(unittest.TestCase):
    """HTTP contract for material changes, trials, cutover, and abort."""

    def setUp(self) -> None:
        self.engine = DiecastAlignmentEngine(":memory:")
        self.router = DiecastHttpRouter(self.engine)

    def tearDown(self) -> None:
        self.engine.close()

    def _open_change_payload(self) -> bytes:
        return json.dumps(
            {
                "change_id": "mc-http",
                "ingot_batch": "INGOT-HTTP-1",
                "release_agent": "RA-HTTP",
                "candidate_rule": {
                    "version": "v2-http",
                    "target_flux_kw_m2": 200.0,
                    "target_temp_c": 242.0,
                    "max_grad_norm": 1.5,
                    "drift_sigma_limit": 3.5,
                },
                "trial": {"trial_id": "tr-http", "min_evidence_batches": 2, "max_evidence_batches": 4},
            }
        ).encode("utf-8")

    def _shots_payload(self, batch_key: str, change_id: str | None = "mc-http") -> bytes:
        shots = make_shots(77, 0, count=8)
        body = {
            "batch_key": batch_key,
            "watermark_ts_ms": max(s["event_ts_ms"] for s in shots),
            "readings": shots,
        }
        if change_id is not None:
            body["material_change_id"] = change_id
        return json.dumps(body).encode("utf-8")

    def test_routes_catalog_lists_new_endpoints(self) -> None:
        status, routes = self.router.dispatch("GET", "/routes")
        self.assertEqual(status, 200)
        paths = {r["path"] for r in routes["routes"]}
        self.assertIn("/api/v1/diecast/material-changes", paths)
        self.assertIn("/api/v1/diecast/trials", paths)
        self.assertIn("/api/v1/diecast/trials/promote", paths)
        self.assertIn("/api/v1/diecast/trials/abort", paths)

    def test_full_trial_lifecycle_over_http(self) -> None:
        status, opened = self.router.dispatch("POST", "/api/v1/diecast/material-changes", self._open_change_payload())
        self.assertEqual(status, 200)
        self.assertEqual(opened["change"]["status"], "open")
        self.assertEqual(opened["candidate_rule"]["is_active"], False)
        self.assertEqual(opened["trial"]["status"], "shadowing")

        status, shot_out = self.router.dispatch("POST", "/api/v1/diecast/shots", self._shots_payload("http-b-0"))
        self.assertEqual(status, 200)
        self.assertIn("shadow_trial", shot_out)
        self.assertEqual(shot_out["traceability_report"]["change_id"], "mc-http")
        self.assertTrue(shot_out["shadow_trial"]["observation"]["deviation_detected"])

        status, change_view = self.router.dispatch("GET", "/api/v1/diecast/material-changes?change_id=mc-http")
        self.assertEqual(status, 200)
        self.assertEqual(change_view["traceability_report"]["batches_under_change"], 1)

        status, trial_view = self.router.dispatch("GET", "/api/v1/diecast/trials?trial_id=tr-http")
        self.assertEqual(status, 200)
        self.assertEqual(trial_view["trial"]["batches_seen"], 1)
        self.assertTrue(trial_view["evidence"])
        self.assertTrue(trial_view["is_live_shadow"])

        status, promo = self.router.dispatch(
            "POST", "/api/v1/diecast/trials/promote", json.dumps({"trial_id": "tr-http"}).encode("utf-8")
        )
        self.assertEqual(status, 200)
        self.assertEqual(promo["to_version"], "v2-http")
        self.assertEqual(promo["adopted_state_digest"], promo["current_state_digest"])

        status, health = self.router.dispatch("GET", "/healthz")
        self.assertEqual(health["active_rule_version"], "v2-http")

        status, conflict = self.router.dispatch(
            "POST", "/api/v1/diecast/trials/abort",
            json.dumps({"trial_id": "tr-http", "reason": "too late"}).encode("utf-8"),
        )
        self.assertEqual(status, 409)

    def test_abort_trial_keeps_production_untouched(self) -> None:
        self.router.dispatch("POST", "/api/v1/diecast/material-changes", self._open_change_payload())
        status, shot_out = self.router.dispatch("POST", "/api/v1/diecast/shots", self._shots_payload("http-ab-0"))
        digest_before = shot_out["state_digest"]
        status, aborted = self.router.dispatch(
            "POST", "/api/v1/diecast/trials/abort",
            json.dumps({"trial_id": "tr-http", "reason": "operator hold"}).encode("utf-8"),
        )
        self.assertEqual(status, 200)
        self.assertEqual(aborted["trial"]["status"], "aborted")
        self.assertEqual(aborted["active_rule_version"], "v1")
        self.assertEqual(aborted["state_digest"], digest_before)
        status, shot_out2 = self.router.dispatch("POST", "/api/v1/diecast/shots", self._shots_payload("http-ab-1"))
        self.assertNotIn("shadow_trial", shot_out2)

    def test_unknown_change_and_trial_return_404_and_bad_payload_400(self) -> None:
        status, _ = self.router.dispatch("GET", "/api/v1/diecast/material-changes?change_id=nope")
        self.assertEqual(status, 404)
        status, _ = self.router.dispatch("GET", "/api/v1/diecast/trials?trial_id=nope")
        self.assertEqual(status, 404)
        status, _ = self.router.dispatch(
            "POST", "/api/v1/diecast/material-changes", json.dumps({"change_id": "x"}).encode("utf-8")
        )
        self.assertEqual(status, 400)
        status, _ = self.router.dispatch(
            "POST", "/api/v1/diecast/trials/promote", json.dumps({}).encode("utf-8")
        )
        self.assertEqual(status, 400)
        status, _ = self.router.dispatch(
            "POST", "/api/v1/diecast/shots",
            json.dumps({"batch_key": "q", "material_change_id": "ghost", "readings": make_shots(1, 0, 2)}).encode("utf-8"),
        )
        self.assertEqual(status, 404)

    def test_second_trial_rejected_while_one_shadowing(self) -> None:
        self.router.dispatch("POST", "/api/v1/diecast/material-changes", self._open_change_payload())
        payload = json.dumps(
            {
                "change_id": "mc-http-2",
                "ingot_batch": "I-2",
                "release_agent": "RA-2",
                "candidate_rule": {
                    "version": "v2-other",
                    "target_flux_kw_m2": 190.0,
                    "target_temp_c": 238.0,
                    "max_grad_norm": 1.5,
                    "drift_sigma_limit": 3.5,
                },
                "trial": {"trial_id": "tr-http-2"},
            }
        ).encode("utf-8")
        status, err = self.router.dispatch("POST", "/api/v1/diecast/material-changes", payload)
        self.assertEqual(status, 409)
        self.assertIn("shadowing", err["error"])


class TestTrialStoreLevel(unittest.TestCase):
    """Store-level trial registration, evidence, and cutover invariants."""

    def setUp(self) -> None:
        self.store = DiecastCheckpointStore(":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def test_trial_requires_inactive_candidate_and_active_base(self) -> None:
        self.store.open_material_change("mc-s", "I-1", "RA-1")
        self.store.register_rule_version("v2", 190.0, 238.0, 1.4, 3.2, 6.0, False, "candidate")
        trial = self.store.register_trial("tr-s", "mc-s", "v1", "v2", 2, 6, 0.08, 0.5)
        self.assertEqual(trial.status, TrialStatus.SHADOWING)
        with self.assertRaises(TrialStateError):
            self.store.register_trial("tr-s2", "mc-s", "v1", "v2", 2, 6, 0.08, 0.5)

    def test_opening_new_change_closes_previous_open_one(self) -> None:
        self.store.open_material_change("mc-1", "I-1", "RA-1")
        self.store.open_material_change("mc-2", "I-2", "RA-2")
        self.assertEqual(self.store.get_material_change("mc-1").status.value, "closed")
        self.assertEqual(self.store.get_open_material_change().change_id, "mc-2")


if __name__ == "__main__":
    unittest.main()
