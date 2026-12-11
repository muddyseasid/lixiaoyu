"""Shadow trial pipeline and deterministic evidence-based retention assessment."""

from __future__ import annotations

from typing import Iterable, Mapping, Any

from diecast_cavity_align.cavity_flux_norm import CavityFluxNormalizer, FluxNormConfig
from diecast_cavity_align.coldshut_drift_gate import ColdShutDriftGate, DriftGateConfig
from diecast_cavity_align.coldshut_drift_gate.models import GateDecisionReport
from diecast_cavity_align.cooling_grad_sched import CoolingGradientScheduler, CoolingLoopRule
from diecast_cavity_align.die_zone_reducer import DieZoneReducer, QuantizedZoneAccumulator
from diecast_cavity_align.diecast_ckpt_db import (
    DieRuleRecord,
    TrialDecision,
    TrialEvidenceRecord,
    TrialRunRecord,
)
from diecast_cavity_align.shot_cycle_loader import LoadedShotBatch

from .models import (
    ShadowTrialObservation,
    TrialAssessment,
    TrialAssessmentConfig,
    ZoneEvidenceAssessment,
)


class ShadowTrialPipeline:
    """Read-only candidate-rule pipeline evaluating the same batches as production.

    The shadow keeps its own normalizer, reducer, scheduler, and gate so production
    valve settings and cavity statistics are never disturbed during the trial.
    Memory stays O(zone_count): only quantized accumulators and flow setpoints.
    """

    def __init__(self, candidate_rule: DieRuleRecord) -> None:
        self._rule = candidate_rule
        self._normalizer = CavityFluxNormalizer(
            FluxNormConfig(rule_version=candidate_rule.version, max_z_clip=candidate_rule.max_z_clip)
        )
        self._reducer = DieZoneReducer(candidate_rule.version, candidate_rule.target_flux_kw_m2)
        self._scheduler = CoolingGradientScheduler(
            CoolingLoopRule(
                rule_version=candidate_rule.version,
                target_flux_kw_m2=candidate_rule.target_flux_kw_m2,
                target_temp_c=candidate_rule.target_temp_c,
                max_grad_norm=candidate_rule.max_grad_norm,
            )
        )
        self._gate = ColdShutDriftGate(
            DriftGateConfig(
                rule_version=candidate_rule.version,
                target_flux_kw_m2=candidate_rule.target_flux_kw_m2,
                target_temp_c=candidate_rule.target_temp_c,
                drift_sigma_limit=candidate_rule.drift_sigma_limit,
            )
        )

    @property
    def candidate_version(self) -> str:
        return self._rule.version

    def evaluate_batch(
        self,
        loaded: LoadedShotBatch,
        base_report: GateDecisionReport,
        prob_delta_threshold: float,
        trial_id: str = "",
    ) -> ShadowTrialObservation:
        """Run the accepted/masked shots of one production batch through the candidate rule."""
        norm = self._normalizer.normalize_batch(loaded.accepted, masked_readings=loaded.masked_out)
        batch_red = DieZoneReducer(self._rule.version, self._rule.target_flux_kw_m2)
        batch_sum = batch_red.ingest_normalized_samples(norm.samples)
        summaries = self._reducer.ingest_normalized_samples(norm.samples)
        self._scheduler.step_once(batch_sum)
        shadow_report = self._gate.evaluate_zones(summaries)

        zone_prob_deltas: dict[str, float] = {}
        zone_shot_counts: dict[str, int] = {}
        deviated: list[str] = []
        candidate_alerts = set(shadow_report.alert_zones)
        base_alerts = set(base_report.alert_zones)
        for zone_id in sorted(set(shadow_report.verdicts) | set(base_report.verdicts)):
            cand_v = shadow_report.verdicts.get(zone_id)
            base_v = base_report.verdicts.get(zone_id)
            cand_count = cand_v.sample_count if cand_v else 0
            base_count = base_v.sample_count if base_v else 0
            if cand_count <= 0 and base_count <= 0:
                continue
            cand_prob = cand_v.coldshut_prob if cand_v else 0.0
            base_prob = base_v.coldshut_prob if base_v else 0.0
            delta = cand_prob - base_prob
            zone_prob_deltas[zone_id] = delta
            zone_shot_counts[zone_id] = base_count
            if (
                abs(delta) >= prob_delta_threshold
                or (zone_id in candidate_alerts) != (zone_id in base_alerts)
            ):
                deviated.append(zone_id)

        return ShadowTrialObservation(
            trial_id=trial_id,
            base_version=base_report.rule_version,
            candidate_version=self._rule.version,
            deviation_detected=bool(deviated),
            deviated_zones=tuple(deviated),
            zone_prob_deltas=zone_prob_deltas,
            zone_shot_counts=zone_shot_counts,
            base_alert_zones=tuple(sorted(base_alerts)),
            candidate_alert_zones=tuple(sorted(candidate_alerts)),
            base_action=base_report.overall_action.value,
            candidate_action=shadow_report.overall_action.value,
            candidate_valve_settings=self._scheduler.snapshot_state().zone_flows,
            candidate_state_digest=self._reducer.global_state_digest(),
            candidate_gate_report=shadow_report.to_dict(),
        )

    def state_payload(self) -> dict[str, Any]:
        """Serialize shadow accumulators and valve setpoints for crash-safe retention."""
        sched = self._scheduler.snapshot_state()
        return {
            "accumulators": {z: acc.to_dict() for z, acc in self._reducer.snapshot_accumulators().items()},
            "zone_flows": sched.zone_flows,
            "global_step": sched.global_step,
        }

    def restore_state(self, payload: Mapping[str, Any]) -> None:
        """Restore a previously persisted shadow state, making restarts reproducible."""
        acc_raw = payload.get("accumulators") or {}
        acc_map = {z: QuantizedZoneAccumulator.from_dict(raw) for z, raw in acc_raw.items()}
        if acc_map:
            self._reducer.restore_accumulators(self._rule.version, self._rule.target_flux_kw_m2, acc_map)
        self._scheduler.switch_rule_version(
            CoolingLoopRule(
                rule_version=self._rule.version,
                target_flux_kw_m2=self._rule.target_flux_kw_m2,
                target_temp_c=self._rule.target_temp_c,
                max_grad_norm=self._rule.max_grad_norm,
            ),
            restore_flows={str(z): float(v) for z, v in (payload.get("zone_flows") or {}).items()},
            restore_step=int(payload.get("global_step", 0)),
        )

    def adopted_zone_payload(self) -> dict[str, Any]:
        """Checkpoint payload used when the trial is promoted into production."""
        summaries = self._reducer.summarize_all()
        return {
            "summaries": {z: s.to_dict() for z, s in summaries.items()},
            "accumulators": {z: acc.to_dict() for z, acc in self._reducer.snapshot_accumulators().items()},
        }

    def adopted_flow_payload(self) -> dict[str, Any]:
        sched = self._scheduler.snapshot_state()
        return {"zone_flows": sched.zone_flows, "global_step": sched.global_step}

    def shadow_digest(self) -> str:
        return self._reducer.global_state_digest()

    def shadow_accumulators(self) -> dict[str, QuantizedZoneAccumulator]:
        return self._reducer.snapshot_accumulators()

    def shadow_flow_state(self) -> tuple[dict[str, float], int]:
        sched = self._scheduler.snapshot_state()
        return sched.zone_flows, sched.global_step


def _zone_verdict(mean_delta: float, candidate_alerts: int, base_alerts: int, threshold: float) -> str:
    if mean_delta > threshold or candidate_alerts > base_alerts:
        return "worse"
    if mean_delta < -threshold or base_alerts > candidate_alerts:
        return "better"
    return "neutral"


def assess_trial_evidence(
    config: TrialAssessmentConfig,
    trial_id: str,
    batches_seen: int,
    deviation_batches: int,
    evidence: Iterable[TrialEvidenceRecord],
) -> TrialAssessment:
    """Decide the retention scope purely from accumulated same-batch evidence.

    Strong conclusive evidence lets the trial decide at the minimum retention
    (fast material change); mixed evidence extends retention up to the maximum;
    once the maximum is reached the system falls back to the conservative
    rollback recommendation so ambiguous rules never ship defective parts.
    """
    zones: list[ZoneEvidenceAssessment] = []
    worse: list[str] = []
    better: list[str] = []
    neutral: list[str] = []
    for ev in sorted(evidence, key=lambda item: item.zone_id):
        denom = max(1, ev.batches_seen)
        mean_delta = ev.sum_prob_delta / denom
        verdict = _zone_verdict(mean_delta, ev.candidate_alerts, ev.base_alerts, config.prob_delta_threshold)
        zones.append(
            ZoneEvidenceAssessment(
                zone_id=ev.zone_id,
                batches_seen=ev.batches_seen,
                shots_seen=ev.shots_seen,
                mean_prob_delta=mean_delta,
                max_abs_prob_delta=ev.max_abs_prob_delta,
                candidate_alerts=ev.candidate_alerts,
                base_alerts=ev.base_alerts,
                verdict=verdict,
            )
        )
        (worse if verdict == "worse" else better if verdict == "better" else neutral).append(ev.zone_id)

    active = len(zones)
    min_b = max(1, config.min_evidence_batches)
    max_b = max(min_b, config.max_evidence_batches)
    decision = TrialDecision.EXTEND
    reason = "Evidence below minimum retention; keep shadowing"
    effective = 0

    if batches_seen >= min_b:
        if active > 0 and not worse:
            decision = TrialDecision.PROMOTE_READY
            reason = "Candidate rule is no worse than production in every active zone"
            effective = batches_seen
        elif active > 0 and (len(worse) / active) >= config.consistency_ratio:
            decision = TrialDecision.ROLLBACK_READY
            reason = f"Candidate degrades cold-shut risk in {len(worse)}/{active} zones"
            effective = batches_seen
        elif batches_seen >= max_b:
            decision = TrialDecision.ROLLBACK_READY
            reason = "Evidence still mixed at maximum retention; conservative rollback"
            effective = batches_seen
        else:
            decision = TrialDecision.EXTEND
            reason = f"Mixed evidence in {len(worse)} zone(s); extend retention window"
    if decision == TrialDecision.EXTEND and batches_seen >= max_b:
        decision = TrialDecision.ROLLBACK_READY
        reason = "Maximum retention reached without conclusive evidence; conservative rollback"
        effective = batches_seen

    if active == 0 and batches_seen >= min_b:
        decision = TrialDecision.EXTEND
        reason = "No active zone evidence yet; keep shadowing"
        effective = 0

    agreement = max(len(worse), len(better), len(neutral)) if active else 0
    strength = (agreement / active) if active else 0.0
    return TrialAssessment(
        trial_id=trial_id,
        decision=decision,
        batches_seen=batches_seen,
        deviation_batches=deviation_batches,
        zones=tuple(zones),
        worse_zones=tuple(sorted(worse)),
        better_zones=tuple(sorted(better)),
        neutral_zones=tuple(sorted(neutral)),
        evidence_strength=strength,
        reason=reason,
        min_evidence_batches=min_b,
        max_evidence_batches=max_b,
        effective_retention_batches=effective,
    )


def merge_evidence_rows(
    existing: Mapping[str, TrialEvidenceRecord],
    observation: ShadowTrialObservation,
    trial: TrialRunRecord,
    watermark_ts_ms: int,
) -> dict[str, TrialEvidenceRecord]:
    """Fold one shadow observation into bounded per-zone evidence aggregates."""
    candidate_alerts = set(observation.candidate_alert_zones)
    base_alerts = set(observation.base_alert_zones)
    merged: dict[str, TrialEvidenceRecord] = {}
    zones = sorted(set(observation.zone_prob_deltas) | set(existing))
    for zone_id in zones:
        prior = existing.get(zone_id)
        delta = observation.zone_prob_deltas.get(zone_id)
        shots = observation.zone_shot_counts.get(zone_id, 0)
        if prior is None:
            merged[zone_id] = TrialEvidenceRecord(
                trial_id=trial.trial_id,
                zone_id=zone_id,
                batches_seen=1 if delta is not None else 0,
                shots_seen=shots,
                sum_prob_delta=delta or 0.0,
                sum_abs_prob_delta=abs(delta) if delta is not None else 0.0,
                max_abs_prob_delta=abs(delta) if delta is not None else 0.0,
                candidate_alerts=1 if zone_id in candidate_alerts else 0,
                base_alerts=1 if zone_id in base_alerts else 0,
                last_watermark_ms=watermark_ts_ms,
            )
            continue
        merged[zone_id] = TrialEvidenceRecord(
            trial_id=trial.trial_id,
            zone_id=zone_id,
            batches_seen=prior.batches_seen + (1 if delta is not None else 0),
            shots_seen=prior.shots_seen + shots,
            sum_prob_delta=prior.sum_prob_delta + (delta or 0.0),
            sum_abs_prob_delta=prior.sum_abs_prob_delta + (abs(delta) if delta is not None else 0.0),
            max_abs_prob_delta=max(prior.max_abs_prob_delta, abs(delta) if delta is not None else 0.0),
            candidate_alerts=prior.candidate_alerts + (1 if zone_id in candidate_alerts else 0),
            base_alerts=prior.base_alerts + (1 if zone_id in base_alerts else 0),
            last_watermark_ms=max(prior.last_watermark_ms, watermark_ts_ms),
        )
    return merged
