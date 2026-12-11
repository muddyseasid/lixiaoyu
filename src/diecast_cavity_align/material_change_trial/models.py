"""Data contracts for material-change shadow trials and evidence-based retention."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from diecast_cavity_align.diecast_ckpt_db.models import TrialDecision


@dataclass(frozen=True)
class TrialAssessmentConfig:
    """Evidence thresholds letting the system size the trial retention window itself."""

    min_evidence_batches: int = 3
    max_evidence_batches: int = 12
    prob_delta_threshold: float = 0.08
    consistency_ratio: float = 0.5

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrialAssessmentConfig:
        return cls(
            min_evidence_batches=max(1, int(data.get("min_evidence_batches", 3))),
            max_evidence_batches=max(1, int(data.get("max_evidence_batches", 12))),
            prob_delta_threshold=float(data.get("prob_delta_threshold", 0.08)),
            consistency_ratio=float(data.get("consistency_ratio", 0.5)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_evidence_batches": self.min_evidence_batches,
            "max_evidence_batches": self.max_evidence_batches,
            "prob_delta_threshold": self.prob_delta_threshold,
            "consistency_ratio": self.consistency_ratio,
        }


@dataclass(frozen=True)
class ZoneEvidenceAssessment:
    """Per-zone verdict derived from bounded running evidence aggregates."""

    zone_id: str
    batches_seen: int
    shots_seen: int
    mean_prob_delta: float
    max_abs_prob_delta: float
    candidate_alerts: int
    base_alerts: int
    verdict: str  # "worse" | "better" | "neutral"

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "batches_seen": self.batches_seen,
            "shots_seen": self.shots_seen,
            "mean_prob_delta": self.mean_prob_delta,
            "max_abs_prob_delta": self.max_abs_prob_delta,
            "candidate_alerts": self.candidate_alerts,
            "base_alerts": self.base_alerts,
            "verdict": self.verdict,
        }


@dataclass(frozen=True)
class TrialAssessment:
    """System-decided retention scope: how much evidence the trial must keep before acting."""

    trial_id: str
    decision: TrialDecision
    batches_seen: int
    deviation_batches: int
    zones: tuple[ZoneEvidenceAssessment, ...]
    worse_zones: tuple[str, ...]
    better_zones: tuple[str, ...]
    neutral_zones: tuple[str, ...]
    evidence_strength: float
    reason: str
    min_evidence_batches: int
    max_evidence_batches: int
    effective_retention_batches: int  # 0 while the decision is still pending

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "decision": self.decision.value,
            "batches_seen": self.batches_seen,
            "deviation_batches": self.deviation_batches,
            "zones": [z.to_dict() for z in self.zones],
            "worse_zones": list(self.worse_zones),
            "better_zones": list(self.better_zones),
            "neutral_zones": list(self.neutral_zones),
            "evidence_strength": self.evidence_strength,
            "reason": self.reason,
            "retention": {
                "min_evidence_batches": self.min_evidence_batches,
                "max_evidence_batches": self.max_evidence_batches,
                "batches_seen": self.batches_seen,
                "effective_retention_batches": self.effective_retention_batches,
            },
        }


@dataclass(frozen=True)
class ShadowTrialObservation:
    """One same-batch parallel evaluation of the candidate rule against production."""

    trial_id: str
    base_version: str
    candidate_version: str
    deviation_detected: bool
    deviated_zones: tuple[str, ...]
    zone_prob_deltas: dict[str, float]
    zone_shot_counts: dict[str, int]
    base_alert_zones: tuple[str, ...]
    candidate_alert_zones: tuple[str, ...]
    base_action: str
    candidate_action: str
    candidate_valve_settings: dict[str, float]
    candidate_state_digest: str
    candidate_gate_report: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "base_version": self.base_version,
            "candidate_version": self.candidate_version,
            "deviation_detected": self.deviation_detected,
            "deviated_zones": list(self.deviated_zones),
            "zone_prob_deltas": dict(sorted(self.zone_prob_deltas.items())),
            "zone_shot_counts": dict(sorted(self.zone_shot_counts.items())),
            "base_alert_zones": list(self.base_alert_zones),
            "candidate_alert_zones": list(self.candidate_alert_zones),
            "base_action": self.base_action,
            "candidate_action": self.candidate_action,
            "candidate_valve_settings": dict(sorted(self.candidate_valve_settings.items())),
            "candidate_state_digest": self.candidate_state_digest,
            "candidate_gate_report": self.candidate_gate_report,
        }
