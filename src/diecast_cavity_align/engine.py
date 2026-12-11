"""End-to-end orchestration engine propagating active die rule versions across all modules."""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Iterable, Mapping

from diecast_cavity_align.cavity_flux_norm import CavityFluxNormalizer, FluxNormConfig
from diecast_cavity_align.cavity_replay_bench import CavityReplayBench
from diecast_cavity_align.coldshut_drift_gate import ColdShutDriftGate, DriftGateConfig
from diecast_cavity_align.coldshut_drift_gate.models import GateAction, GateDecisionReport
from diecast_cavity_align.cooling_grad_sched import (
    CoolingGradientScheduler,
    CoolingLoopRule,
    LoopGradientStep,
)
from diecast_cavity_align.die_zone_reducer import DieZoneReducer, QuantizedZoneAccumulator
from diecast_cavity_align.diecast_ckpt_db import (
    DieRuleRecord,
    DiecastCheckpointStore,
    MaterialChangeRecord,
    TrialDecision,
    TrialEvidenceWrite,
    TrialObservationWrite,
    TrialRunRecord,
    TrialStateError,
)
from diecast_cavity_align.material_change_trial import (
    ShadowTrialObservation,
    ShadowTrialPipeline,
    TrialAssessment,
    TrialAssessmentConfig,
    assess_trial_evidence,
    merge_evidence_rows,
)
from diecast_cavity_align.shot_cycle_loader import CavityReading, ShotCycleLoader, WatermarkWindow

_CONCLUSION_BY_ACTION = {
    GateAction.HOLD_INSPECT_COLDSHUT: "coldshut_scrap_risk",
    GateAction.ISOLATE_SENSOR_CHANNEL: "sensor_isolation",
    GateAction.ADJUST_COOLING: "cooling_adjustment_watch",
    GateAction.CONTINUE_CYCLE: "nominal",
}


class DiecastAlignmentEngine:
    """Thread-safe coordinator binding ingestion, normalization, reduction, control, gate, and SQLite."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._lock = threading.RLock()
        self._store = DiecastCheckpointStore(db_path=db_path)
        self._loader = ShotCycleLoader()
        self._bench = CavityReplayBench()
        self._rule: DieRuleRecord = self._store.get_active_rule()
        self._normalizer = self._build_normalizer(self._rule)
        self._reducer = DieZoneReducer(self._rule.version, self._rule.target_flux_kw_m2)
        self._scheduler = CoolingGradientScheduler(self._build_cooling_rule(self._rule))
        self._gate = self._build_gate(self._rule)
        self._last_watermark_ms = 0
        self._active_trial: tuple[TrialRunRecord, ShadowTrialPipeline] | None = None
        self._restore_from_latest_checkpoint()
        self._restore_active_trial()

    def close(self) -> None:
        with self._lock:
            self._store.close()

    @property
    def active_rule(self) -> DieRuleRecord:
        with self._lock:
            return self._rule

    @staticmethod
    def _build_normalizer(rule: DieRuleRecord) -> CavityFluxNormalizer:
        return CavityFluxNormalizer(FluxNormConfig(rule_version=rule.version, max_z_clip=rule.max_z_clip))

    @staticmethod
    def _build_cooling_rule(rule: DieRuleRecord) -> CoolingLoopRule:
        return CoolingLoopRule(
            rule_version=rule.version,
            target_flux_kw_m2=rule.target_flux_kw_m2,
            target_temp_c=rule.target_temp_c,
            max_grad_norm=rule.max_grad_norm,
        )

    @staticmethod
    def _build_gate(rule: DieRuleRecord) -> ColdShutDriftGate:
        return ColdShutDriftGate(
            DriftGateConfig(
                rule_version=rule.version,
                target_flux_kw_m2=rule.target_flux_kw_m2,
                target_temp_c=rule.target_temp_c,
                drift_sigma_limit=rule.drift_sigma_limit,
            )
        )

    def _sync_components_to_rule(self, rule: DieRuleRecord) -> None:
        self._rule = rule
        self._normalizer = self._build_normalizer(rule)
        self._reducer.reset_for_rule(rule.version, rule.target_flux_kw_m2)
        self._scheduler.switch_rule_version(self._build_cooling_rule(rule), restore_flows={}, restore_step=0)
        self._gate = self._build_gate(rule)

    def _restore_from_latest_checkpoint(self) -> None:
        ckpt = self._store.get_latest_checkpoint(self._rule.version)
        if ckpt is None:
            return
        self._last_watermark_ms = ckpt.watermark_ts_ms
        try:
            zone_payload = json.loads(ckpt.zone_summary_json)
            acc_map = {z: QuantizedZoneAccumulator.from_dict(raw) for z, raw in (zone_payload.get("accumulators") or {}).items()}
            if acc_map:
                self._reducer.restore_accumulators(self._rule.version, self._rule.target_flux_kw_m2, acc_map)
            flow_payload = json.loads(ckpt.flow_state_json)
            self._scheduler.switch_rule_version(
                self._build_cooling_rule(self._rule),
                restore_flows=flow_payload.get("zone_flows") or {},
                restore_step=int(flow_payload.get("global_step", 0)),
            )
        except (ValueError, KeyError, TypeError):
            return

    def _restore_active_trial(self) -> None:
        """Rebuild the shadow pipeline of a persisted shadowing trial after restart."""
        trial = self._store.get_active_trial()
        if trial is None:
            return
        if trial.base_version != self._rule.version:
            self._store.abort_trial(trial.trial_id, reason=f"Base rule changed to {self._rule.version}")
            return
        try:
            candidate = self._store.get_rule_version(trial.candidate_version)
        except KeyError:
            return
        pipeline = ShadowTrialPipeline(candidate)
        if trial.shadow_state_json:
            try:
                pipeline.restore_state(json.loads(trial.shadow_state_json))
            except (ValueError, KeyError, TypeError):
                pass
        self._active_trial = (trial, pipeline)

    def _drop_stale_trial_if_base_changed(self) -> None:
        """Abort the in-memory trial when the production base rule no longer matches."""
        if self._active_trial is None:
            return
        trial = self._active_trial[0]
        if trial.base_version != self._rule.version:
            self._store.abort_trial(trial.trial_id, reason=f"Base rule changed to {self._rule.version}")
            self._active_trial = None

    def register_and_activate_rule(
        self, version: str, target_flux_kw_m2: float, target_temp_c: float,
        max_grad_norm: float, drift_sigma_limit: float, max_z_clip: float = 6.0, note: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            rule = self._store.register_rule_version(
                version, target_flux_kw_m2, target_temp_c, max_grad_norm, drift_sigma_limit, max_z_clip, True, note
            )
            self._sync_components_to_rule(rule)
            self._drop_stale_trial_if_base_changed()
            return rule.to_dict()

    def open_material_change(
        self,
        change_id: str,
        ingot_batch: str,
        release_agent: str,
        note: str = "",
        candidate_rule: Mapping[str, Any] | None = None,
        trial_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Open a material change; optionally publish an inactive candidate rule and start a trial."""
        with self._lock:
            change_id = str(change_id).strip()
            if not change_id:
                raise ValueError("change_id must be non-empty")
            if trial_config is not None and candidate_rule is None:
                raise ValueError("trial_config requires a candidate_rule")
            if trial_config is not None and self._store.get_active_trial() is not None:
                raise TrialStateError("Another trial is already shadowing; abort or promote it first")
            rule_rec: DieRuleRecord | None = None
            if candidate_rule is not None:
                cand_version = str(candidate_rule["version"]).strip()
                if not cand_version:
                    raise ValueError("candidate_rule.version must be non-empty")
                try:
                    self._store.get_rule_version(cand_version)
                except KeyError:
                    pass
                else:
                    raise TrialStateError(f"Rule version {cand_version} already exists")
                rule_rec = self._store.register_rule_version(
                    cand_version,
                    float(candidate_rule["target_flux_kw_m2"]),
                    float(candidate_rule["target_temp_c"]),
                    float(candidate_rule["max_grad_norm"]),
                    float(candidate_rule["drift_sigma_limit"]),
                    float(candidate_rule.get("max_z_clip", 6.0)),
                    False,
                    str(candidate_rule.get("note", "")),
                )
            change = self._store.open_material_change(change_id, ingot_batch, release_agent, note)
            trial_rec: TrialRunRecord | None = None
            if trial_config is not None and rule_rec is not None:
                cfg = TrialAssessmentConfig.from_dict(dict(trial_config))
                trial_id = str(trial_config.get("trial_id") or f"trial-{change_id}")
                trial_rec = self._store.register_trial(
                    trial_id=trial_id,
                    change_id=change_id,
                    base_version=self._rule.version,
                    candidate_version=rule_rec.version,
                    min_evidence_batches=cfg.min_evidence_batches,
                    max_evidence_batches=cfg.max_evidence_batches,
                    prob_delta_threshold=cfg.prob_delta_threshold,
                    consistency_ratio=cfg.consistency_ratio,
                )
                self._active_trial = (trial_rec, ShadowTrialPipeline(rule_rec))
            return {
                "change": change.to_dict(),
                "candidate_rule": rule_rec.to_dict() if rule_rec else None,
                "trial": trial_rec.to_dict() if trial_rec else None,
            }

    def _resolve_change(self, material_change_id: str | None) -> MaterialChangeRecord | None:
        if material_change_id:
            return self._store.get_material_change(material_change_id)
        return self._store.get_open_material_change()

    def _assessment_config(self, trial: TrialRunRecord) -> TrialAssessmentConfig:
        return TrialAssessmentConfig(
            min_evidence_batches=trial.min_evidence_batches,
            max_evidence_batches=trial.max_evidence_batches,
            prob_delta_threshold=trial.prob_delta_threshold,
            consistency_ratio=trial.consistency_ratio,
        )

    def _run_shadow_observation(
        self, loaded: Any, gate_report: GateDecisionReport
    ) -> tuple[TrialRunRecord, ShadowTrialObservation, TrialAssessment, TrialObservationWrite]:
        """Evaluate the committed batch under the candidate rule and fold bounded evidence."""
        assert self._active_trial is not None
        trial = self._store.get_trial(self._active_trial[0].trial_id)
        pipeline = self._active_trial[1]
        observation = pipeline.evaluate_batch(
            loaded, gate_report, trial.prob_delta_threshold, trial_id=trial.trial_id
        )
        existing = {e.zone_id: e for e in self._store.get_trial_evidence(trial.trial_id)}
        merged = merge_evidence_rows(existing, observation, trial, loaded.watermark_ts_ms)
        assessment = assess_trial_evidence(
            self._assessment_config(trial),
            trial.trial_id,
            trial.batches_seen + 1,
            trial.deviation_batches + (1 if observation.deviation_detected else 0),
            merged.values(),
        )
        conclusive = assessment.decision in (TrialDecision.PROMOTE_READY, TrialDecision.ROLLBACK_READY)
        decided_at = int(time.time() * 1000) if conclusive else 0
        write = TrialObservationWrite(
            trial_id=trial.trial_id,
            deviation_detected=observation.deviation_detected,
            decision=assessment.decision,
            decision_reason=assessment.reason,
            decided_at_ms=decided_at,
            shadow_state_json=json.dumps(pipeline.state_payload(), sort_keys=True),
            evidence_rows=tuple(
                TrialEvidenceWrite(
                    zone_id=ev.zone_id,
                    batches_seen=ev.batches_seen,
                    shots_seen=ev.shots_seen,
                    sum_prob_delta=ev.sum_prob_delta,
                    sum_abs_prob_delta=ev.sum_abs_prob_delta,
                    max_abs_prob_delta=ev.max_abs_prob_delta,
                    candidate_alerts=ev.candidate_alerts,
                    base_alerts=ev.base_alerts,
                    last_watermark_ms=ev.last_watermark_ms,
                )
                for ev in merged.values()
            ),
        )
        self._active_trial = (trial, pipeline)
        return trial, observation, assessment, write

    def process_shot_batch(
        self,
        batch_key: str,
        readings: Iterable[CavityReading | Mapping[str, Any]],
        watermark_ts_ms: int | None = None,
        expected_revision: int | None = None,
        material_change_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            raw_list = list(readings)
            change = self._resolve_change(material_change_id)
            change_id = change.change_id if change else ""
            if watermark_ts_ms is None:
                ts_vals = [r.event_ts_ms if isinstance(r, CavityReading) else int(r["event_ts_ms"]) for r in raw_list]
                watermark_ts_ms = max(ts_vals) if ts_vals else max(self._last_watermark_ms, 1)

            window = WatermarkWindow(int(watermark_ts_ms), active_rule_version=self._rule.version)
            loaded = self._loader.load_batch(raw_list, window=window, batch_key=batch_key)
            latest_ckpt = self._store.get_latest_checkpoint(self._rule.version)
            exp_rev = (latest_ckpt.revision if latest_ckpt else 0) if expected_revision is None else int(expected_revision)

            prior = self._store.get_commit(batch_key)
            if prior is not None and prior.payload_digest == loaded.batch_digest:
                outcome = self._store.commit_shot_batch(
                    batch_key, self._rule.version, exp_rev, loaded.watermark_ts_ms,
                    loaded.effective_count, loaded.batch_digest, self._reducer.global_state_digest(), {}, {},
                    change_id=change_id,
                )
                summaries = self._reducer.summarize_all()
                report = self._gate.evaluate_zones(summaries)
                return self._build_batch_response(
                    batch_key=batch_key, outcome=outcome, loaded=loaded, clipped_z_count=0,
                    gate_report=report, grad_steps=None, change=change,
                    observation=None, assessment=None,
                )

            norm_result = self._normalizer.normalize_batch(loaded.accepted, masked_readings=loaded.masked_out)
            prior_acc, prior_sched = self._reducer.snapshot_accumulators(), self._scheduler.snapshot_state()
            trial_backup: tuple[TrialRunRecord, dict[str, Any]] | None = None
            if self._active_trial is not None:
                trial_backup = (self._active_trial[0], self._active_trial[1].state_payload())
            observation: ShadowTrialObservation | None = None
            assessment: TrialAssessment | None = None
            try:
                batch_red = DieZoneReducer(self._rule.version, self._rule.target_flux_kw_m2)
                batch_sum = batch_red.ingest_normalized_samples(norm_result.samples)
                summaries = self._reducer.ingest_normalized_samples(norm_result.samples)
                grad_steps = self._scheduler.step_once(batch_sum)
                gate_report = self._gate.evaluate_zones(summaries)
                state_digest = self._reducer.global_state_digest()
                persisted_zones = {
                    "summaries": {z: s.to_dict() for z, s in summaries.items()},
                    "accumulators": {z: acc.to_dict() for z, acc in self._reducer.snapshot_accumulators().items()},
                }
                flow_snapshot = self._scheduler.snapshot_state().to_dict()
                trial_update: TrialObservationWrite | None = None
                if self._active_trial is not None:
                    _, observation, assessment, trial_update = self._run_shadow_observation(loaded, gate_report)
                outcome = self._store.commit_shot_batch(
                    batch_key, self._rule.version, exp_rev, loaded.watermark_ts_ms, loaded.effective_count,
                    loaded.batch_digest, state_digest, persisted_zones, flow_snapshot,
                    change_id=change_id, trial_update=trial_update,
                )
                self._last_watermark_ms = max(self._last_watermark_ms, loaded.watermark_ts_ms)
            except Exception:
                self._reducer.restore_accumulators(self._rule.version, self._rule.target_flux_kw_m2, prior_acc)
                self._scheduler.switch_rule_version(
                    self._build_cooling_rule(self._rule), prior_sched.zone_flows, prior_sched.global_step
                )
                if trial_backup is not None and self._active_trial is not None:
                    self._active_trial[1].restore_state(trial_backup[1])
                raise

            return self._build_batch_response(
                batch_key=batch_key, outcome=outcome, loaded=loaded,
                clipped_z_count=norm_result.clipped_count, gate_report=gate_report,
                grad_steps=grad_steps, change=change, observation=observation, assessment=assessment,
            )

    def _build_batch_response(
        self,
        batch_key: str,
        outcome: Any,
        loaded: Any,
        clipped_z_count: int,
        gate_report: GateDecisionReport,
        grad_steps: Mapping[str, LoopGradientStep] | None,
        change: MaterialChangeRecord | None,
        observation: ShadowTrialObservation | None,
        assessment: TrialAssessment | None,
    ) -> dict[str, Any]:
        steps_dict = {z: st.to_dict() for z, st in (grad_steps or {}).items()}
        response: dict[str, Any] = {
            "batch_key": batch_key, "rule_version": self._rule.version, "idempotent_replay": outcome.idempotent_replay,
            "revision": outcome.revision, "watermark_ts_ms": loaded.watermark_ts_ms,
            "accepted_count": loaded.effective_count, "masked_out_count": len(loaded.masked_out),
            "future_fenced_count": len(loaded.future_fenced), "clipped_z_count": clipped_z_count,
            "state_digest": outcome.state_digest, "overall_action": gate_report.overall_action.value,
            "zone_summaries": {z: s.to_dict() for z, s in self._reducer.summarize_all().items()},
            "gradient_steps": steps_dict,
            "gate_report": gate_report.to_dict(), "flow_state": self._scheduler.snapshot_state().to_dict(),
            "valve_settings": self._build_valve_settings(grad_steps),
            "coldshut_conclusion": self._build_coldshut_conclusion(gate_report),
            "traceability_report": self._build_traceability_report(change, outcome.state_digest),
        }
        shadow_block = self._build_shadow_block(observation, assessment)
        if shadow_block is not None:
            response["shadow_trial"] = shadow_block
        return response

    def _build_valve_settings(self, grad_steps: Mapping[str, LoopGradientStep] | None) -> dict[str, Any]:
        snap = self._scheduler.snapshot_state()
        steps = grad_steps or {}
        zones: dict[str, Any] = {}
        for zone_id in sorted(set(snap.zone_flows) | set(steps)):
            setpoint = snap.zone_flows.get(zone_id, 0.0)
            step = steps.get(zone_id)
            delta = step.delta_flow_lpm if step else 0.0
            zones[zone_id] = {
                "setpoint_flow_lpm": setpoint,
                "previous_flow_lpm": setpoint - delta,
                "delta_flow_lpm": delta,
                "was_clipped": bool(step.was_clipped) if step else False,
            }
        return {"rule_version": snap.rule_version, "global_step": snap.global_step, "zones": zones}

    @staticmethod
    def _build_coldshut_conclusion(report: GateDecisionReport) -> dict[str, Any]:
        return {
            "conclusion": _CONCLUSION_BY_ACTION[report.overall_action],
            "overall_action": report.overall_action.value,
            "rule_version": report.rule_version,
            "alert_zones": list(report.alert_zones),
            "watch_zones": list(report.watch_zones),
            "isolated_zones": list(report.isolated_zones),
            "max_risk_prob": report.max_risk_prob,
            "weighted_mean_risk": report.weighted_mean_risk,
        }

    def _build_traceability_report(
        self, change: MaterialChangeRecord | None, state_digest: str
    ) -> dict[str, Any]:
        active_trial_id = self._active_trial[0].trial_id if self._active_trial else None
        if change is None:
            return {
                "change_id": None, "change_status": None, "ingot_batch": None, "release_agent": None,
                "batches_under_change": 0, "shots_under_change": 0,
                "first_watermark_ms": None, "last_watermark_ms": None,
                "recent_commits": [], "active_trial_id": active_trial_id,
                "state_digest": state_digest,
            }
        agg = self._store.summarize_change_commits(change.change_id)
        recent = self._store.list_commits_by_change(change.change_id, limit=8)
        return {
            "change_id": change.change_id, "change_status": change.status.value,
            "ingot_batch": change.ingot_batch, "release_agent": change.release_agent,
            "batches_under_change": agg["batches"], "shots_under_change": agg["shots"],
            "first_watermark_ms": agg["first_watermark_ms"] or None,
            "last_watermark_ms": agg["last_watermark_ms"] or None,
            "recent_commits": [
                {"batch_key": c.batch_key, "rule_version": c.rule_version,
                 "watermark_ts_ms": c.watermark_ts_ms, "shot_count": c.shot_count,
                 "state_digest": c.state_digest}
                for c in recent
            ],
            "active_trial_id": active_trial_id,
            "state_digest": state_digest,
        }

    def _build_shadow_block(
        self,
        observation: ShadowTrialObservation | None,
        assessment: TrialAssessment | None,
    ) -> dict[str, Any] | None:
        if self._active_trial is None:
            return None
        trial = self._store.get_trial(self._active_trial[0].trial_id)
        if assessment is None:
            evidence = self._store.get_trial_evidence(trial.trial_id)
            assessment = assess_trial_evidence(
                self._assessment_config(trial), trial.trial_id,
                trial.batches_seen, trial.deviation_batches, evidence,
            )
        return {
            "trial_id": trial.trial_id,
            "change_id": trial.change_id,
            "base_version": trial.base_version,
            "candidate_version": trial.candidate_version,
            "status": trial.status.value,
            "observation": observation.to_dict() if observation else None,
            "assessment": assessment.to_dict(),
        }

    def promote_trial(self, trial_id: str) -> dict[str, Any]:
        """Atomically cut production over to the candidate rule, adopting shadow state."""
        with self._lock:
            if self._active_trial is None or self._active_trial[0].trial_id != trial_id:
                stored = self._store.get_trial(trial_id)
                raise TrialStateError(
                    f"Trial {trial_id} is not the live shadow trial (status={stored.status.value})"
                )
            trial = self._store.get_trial(trial_id)
            pipeline = self._active_trial[1]
            candidate = self._store.get_rule_version(trial.candidate_version)
            zone_payload = pipeline.adopted_zone_payload()
            flow_payload = pipeline.adopted_flow_payload()
            shadow_digest = pipeline.shadow_digest()
            shadow_acc = pipeline.shadow_accumulators()
            shadow_flows, shadow_step = pipeline.shadow_flow_state()

            outcome = self._store.promote_trial(trial_id, zone_payload, flow_payload, shadow_digest)
            self._rule = self._store.get_active_rule()
            self._normalizer = self._build_normalizer(self._rule)
            self._gate = self._build_gate(self._rule)
            self._reducer.restore_accumulators(candidate.version, candidate.target_flux_kw_m2, shadow_acc)
            self._scheduler.switch_rule_version(
                self._build_cooling_rule(self._rule), restore_flows=shadow_flows, restore_step=shadow_step
            )
            self._active_trial = None
            return {
                "trial_id": outcome.trial_id,
                "from_version": outcome.from_version,
                "to_version": outcome.to_version,
                "adopted_revision": outcome.adopted_revision,
                "adopted_state_digest": outcome.adopted_state_digest,
                "current_state_digest": self._reducer.global_state_digest(),
                "valve_settings": self._build_valve_settings(None),
                "active_rule": self._rule.to_dict(),
            }

    def abort_trial(self, trial_id: str, reason: str = "") -> dict[str, Any]:
        """Abandon a shadowing trial without touching production valves or statistics."""
        with self._lock:
            rec = self._store.abort_trial(trial_id, reason=reason)
            if self._active_trial is not None and self._active_trial[0].trial_id == trial_id:
                self._active_trial = None
            return {
                "trial": rec.to_dict(),
                "active_rule_version": self._rule.version,
                "state_digest": self._reducer.global_state_digest(),
            }

    def rollback_rule_version(self, target_version: str, reason: str = "") -> dict[str, Any]:
        with self._lock:
            rb = self._store.rollback_to_version(target_version, reason=reason)
            rule = self._store.get_active_rule()
            self._sync_components_to_rule(rule)
            self._restore_from_latest_checkpoint()
            self._drop_stale_trial_if_base_changed()
            return {
                "from_version": rb.from_version, "to_version": rb.to_version,
                "restored_revision": rb.restored_revision, "invalidated_batches": rb.invalidated_batches,
                "restored_digest": rb.restored_digest, "active_rule": rule.to_dict(),
                "current_state_digest": self._reducer.global_state_digest(),
            }

    def get_checkpoint_view(self) -> dict[str, Any]:
        with self._lock:
            ckpt = self._store.get_latest_checkpoint(self._rule.version)
            summaries = self._reducer.summarize_all()
            return {
                "active_rule": self._rule.to_dict(), "revision": ckpt.revision if ckpt else 0,
                "watermark_ts_ms": ckpt.watermark_ts_ms if ckpt else self._last_watermark_ms,
                "state_digest": ckpt.state_digest if ckpt else self._reducer.global_state_digest(),
                "zone_summaries": {z: s.to_dict() for z, s in summaries.items()},
                "flow_state": self._scheduler.snapshot_state().to_dict(),
            }

    def get_material_change_view(self, change_id: str) -> dict[str, Any]:
        with self._lock:
            change = self._store.get_material_change(change_id)
            return {
                "change": change.to_dict(),
                "traceability_report": self._build_traceability_report(change, self._reducer.global_state_digest()),
                "trials": [t.to_dict() for t in self._store.list_trials(change_id=change_id)],
            }

    def list_material_changes_view(self, limit: int = 50) -> dict[str, Any]:
        with self._lock:
            open_change = self._store.get_open_material_change()
            return {
                "changes": [c.to_dict() for c in self._store.list_material_changes(limit=limit)],
                "open_change_id": open_change.change_id if open_change else None,
            }

    def get_trial_view(self, trial_id: str) -> dict[str, Any]:
        with self._lock:
            trial = self._store.get_trial(trial_id)
            evidence = self._store.get_trial_evidence(trial_id)
            assessment = assess_trial_evidence(
                self._assessment_config(trial), trial.trial_id,
                trial.batches_seen, trial.deviation_batches, evidence,
            )
            view: dict[str, Any] = {
                "trial": trial.to_dict(),
                "evidence": [e.to_dict() for e in evidence],
                "assessment": assessment.to_dict(),
                "is_live_shadow": bool(self._active_trial and self._active_trial[0].trial_id == trial_id),
            }
            if self._active_trial and self._active_trial[0].trial_id == trial_id:
                pipeline = self._active_trial[1]
                flows, step = pipeline.shadow_flow_state()
                view["shadow_state"] = {
                    "candidate_state_digest": pipeline.shadow_digest(),
                    "candidate_valve_settings": flows,
                    "global_step": step,
                }
            return view

    def list_trials_view(self, limit: int = 50) -> dict[str, Any]:
        with self._lock:
            return {
                "trials": [t.to_dict() for t in self._store.list_trials(limit=limit)],
                "active_trial_id": self._active_trial[0].trial_id if self._active_trial else None,
            }

    def get_audit_view(self, limit: int = 30) -> dict[str, Any]:
        with self._lock:
            events = self._store.list_audit_events(limit=limit)
            commits = self._store.list_commits()
            open_change = self._store.get_open_material_change()
            return {
                "active_rule_version": self._rule.version,
                "rule_versions": [r.to_dict() for r in self._store.list_rule_versions()],
                "commit_count": len(commits),
                "commits": [
                    {"batch_key": c.batch_key, "rule_version": c.rule_version, "watermark_ts_ms": c.watermark_ts_ms,
                     "shot_count": c.shot_count, "status": c.status.value, "state_digest": c.state_digest,
                     "change_id": c.change_id}
                    for c in commits[-limit:]
                ],
                "open_material_change": open_change.to_dict() if open_change else None,
                "active_trial": (
                    self._store.get_trial(self._active_trial[0].trial_id).to_dict()
                    if self._active_trial else None
                ),
                "audit_events": [
                    {"event_id": e.event_id, "event_type": e.event_type, "rule_version": e.rule_version,
                     "batch_key": e.batch_key, "detail": json.loads(e.detail_json), "created_at_ms": e.created_at_ms}
                    for e in events
                ],
            }

    def run_demo_scenario(self) -> dict[str, Any]:
        shots = self._bench.generate_synthetic_shots(
            num_shots=48, seed=9907, include_padding=True, include_future_shots=True, rule_version=self._rule.version
        )
        watermark = max(s.event_ts_ms for s in shots if not s.shot_id.startswith("future-"))
        batch_out = self.process_shot_batch("demo-hpdc-batch-001", shots, watermark_ts_ms=watermark)
        parity = self._bench.run_parity_audit(num_shots=48, seed=9907)
        return {
            "project": "diecast-cavity-align", "active_rule_version": self._rule.version,
            "watermark_ts_ms": batch_out["watermark_ts_ms"], "accepted_shots": batch_out["accepted_count"],
            "masked_out_shots": batch_out["masked_out_count"], "future_fenced_shots": batch_out["future_fenced_count"],
            "isolated_zones": batch_out["gate_report"]["isolated_zones"], "alert_zones": batch_out["gate_report"]["alert_zones"],
            "overall_action": batch_out["overall_action"], "checkpoint_revision": batch_out["revision"],
            "checkpoint_digest": batch_out["state_digest"], "parity_all_passed": parity.all_passed,
            "parity_max_delta": parity.max_overall_delta, "zone_count": len(batch_out["zone_summaries"]),
        }
