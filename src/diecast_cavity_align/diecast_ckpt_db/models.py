"""Data contracts and domain exceptions for die-casting checkpoint persistence."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class CommitStatus(str, Enum):
    """Lifecycle status for a persisted shot-batch commit."""

    COMMITTED = "committed"
    RETRACTED = "retracted"
    SUPERSEDED = "superseded"


class MaterialChangeStatus(str, Enum):
    """Lifecycle status for an aluminum ingot / release-agent material change."""

    OPEN = "open"
    CLOSED = "closed"


class TrialStatus(str, Enum):
    """Lifecycle status for a shadow trial of a candidate calibration rule."""

    SHADOWING = "shadowing"
    PROMOTED = "promoted"
    ABORTED = "aborted"


class TrialDecision(str, Enum):
    """Evidence-based retention decision produced by the trial assessor."""

    PENDING = "pending"
    EXTEND = "extend"
    PROMOTE_READY = "promote_ready"
    ROLLBACK_READY = "rollback_ready"


class OptimisticLockError(RuntimeError):
    """Raised when a concurrent checkpoint write references a stale revision."""


class IdempotencyConflictError(ValueError):
    """Raised when an existing batch_key is replayed with a mismatched digest."""


class RuleVersionNotFoundError(KeyError):
    """Raised when a requested die calibration rule version does not exist."""


class MaterialChangeNotFoundError(KeyError):
    """Raised when a requested material change event does not exist."""


class TrialNotFoundError(KeyError):
    """Raised when a requested shadow trial does not exist."""


class TrialStateError(RuntimeError):
    """Raised when a trial transition conflicts with its persisted lifecycle state."""


@dataclass(frozen=True)
class DieRuleRecord:
    """Versioned die thermal calibration rule propagated across pipeline modules."""

    version: str
    target_flux_kw_m2: float
    target_temp_c: float
    max_grad_norm: float
    drift_sigma_limit: float
    max_z_clip: float
    is_active: bool
    created_at_ms: int
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version, "target_flux_kw_m2": self.target_flux_kw_m2,
            "target_temp_c": self.target_temp_c, "max_grad_norm": self.max_grad_norm,
            "drift_sigma_limit": self.drift_sigma_limit, "max_z_clip": self.max_z_clip,
            "is_active": self.is_active, "created_at_ms": self.created_at_ms, "note": self.note,
        }


@dataclass(frozen=True)
class ShotCommitRecord:
    """Committed micro-batch or shard ledger record."""

    batch_key: str
    rule_version: str
    watermark_ts_ms: int
    shot_count: int
    status: CommitStatus
    state_digest: str
    payload_digest: str
    committed_at_ms: int
    change_id: str = ""


@dataclass(frozen=True)
class CavityCheckpointRecord:
    """Point-in-time checkpoint snapshot of cavity accumulators and cooling flows."""

    ckpt_id: int
    rule_version: str
    revision: int
    watermark_ts_ms: int
    zone_summary_json: str
    flow_state_json: str
    state_digest: str
    created_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "ckpt_id": self.ckpt_id, "rule_version": self.rule_version, "revision": self.revision,
            "watermark_ts_ms": self.watermark_ts_ms, "zone_summary_json": self.zone_summary_json,
            "flow_state_json": self.flow_state_json, "state_digest": self.state_digest,
            "created_at_ms": self.created_at_ms,
        }


@dataclass(frozen=True)
class CommitOutcome:
    """Result returned after committing or idempotently replaying a shot batch."""

    batch_key: str
    applied: bool
    idempotent_replay: bool
    revision: int
    rule_version: str
    state_digest: str


@dataclass(frozen=True)
class RollbackOutcome:
    """Result of rolling back active rule version and isolating stale state."""

    from_version: str
    to_version: str
    restored_revision: int
    invalidated_batches: int
    restored_digest: str
    restored_checkpoint: CavityCheckpointRecord | None


@dataclass(frozen=True)
class AuditEventRecord:
    """Structured audit log entry stored in SQLite for compliance and replay."""

    event_id: int
    event_type: str
    rule_version: str
    batch_key: str
    detail_json: str
    created_at_ms: int


@dataclass(frozen=True)
class MaterialChangeRecord:
    """An aluminum ingot batch / release-agent change event opened for reconciliation."""

    change_id: str
    ingot_batch: str
    release_agent: str
    status: MaterialChangeStatus
    opened_at_ms: int
    closed_at_ms: int
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "change_id": self.change_id, "ingot_batch": self.ingot_batch,
            "release_agent": self.release_agent, "status": self.status.value,
            "opened_at_ms": self.opened_at_ms, "closed_at_ms": self.closed_at_ms,
            "note": self.note,
        }


@dataclass(frozen=True)
class TrialRunRecord:
    """Persisted shadow-trial run binding a candidate rule to a material change."""

    trial_id: str
    change_id: str
    base_version: str
    candidate_version: str
    status: TrialStatus
    min_evidence_batches: int
    max_evidence_batches: int
    prob_delta_threshold: float
    consistency_ratio: float
    batches_seen: int
    deviation_batches: int
    decision: TrialDecision
    decision_reason: str
    opened_at_ms: int
    decided_at_ms: int
    shadow_state_json: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id, "change_id": self.change_id,
            "base_version": self.base_version, "candidate_version": self.candidate_version,
            "status": self.status.value,
            "min_evidence_batches": self.min_evidence_batches,
            "max_evidence_batches": self.max_evidence_batches,
            "prob_delta_threshold": self.prob_delta_threshold,
            "consistency_ratio": self.consistency_ratio,
            "batches_seen": self.batches_seen, "deviation_batches": self.deviation_batches,
            "decision": self.decision.value, "decision_reason": self.decision_reason,
            "opened_at_ms": self.opened_at_ms, "decided_at_ms": self.decided_at_ms,
        }


@dataclass(frozen=True)
class TrialEvidenceRecord:
    """Bounded per-zone running evidence aggregate retained for one shadow trial."""

    trial_id: str
    zone_id: str
    batches_seen: int
    shots_seen: int
    sum_prob_delta: float
    sum_abs_prob_delta: float
    max_abs_prob_delta: float
    candidate_alerts: int
    base_alerts: int
    last_watermark_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id, "zone_id": self.zone_id,
            "batches_seen": self.batches_seen, "shots_seen": self.shots_seen,
            "sum_prob_delta": self.sum_prob_delta,
            "sum_abs_prob_delta": self.sum_abs_prob_delta,
            "max_abs_prob_delta": self.max_abs_prob_delta,
            "candidate_alerts": self.candidate_alerts, "base_alerts": self.base_alerts,
            "last_watermark_ms": self.last_watermark_ms,
        }


@dataclass(frozen=True)
class TrialEvidenceWrite:
    """Absolute per-zone evidence aggregate written atomically with a shot commit."""

    zone_id: str
    batches_seen: int
    shots_seen: int
    sum_prob_delta: float
    sum_abs_prob_delta: float
    max_abs_prob_delta: float
    candidate_alerts: int
    base_alerts: int
    last_watermark_ms: int


@dataclass(frozen=True)
class TrialObservationWrite:
    """Trial-side effects persisted inside the same transaction as a shot commit."""

    trial_id: str
    deviation_detected: bool
    decision: TrialDecision
    decision_reason: str
    decided_at_ms: int
    shadow_state_json: str
    evidence_rows: tuple[TrialEvidenceWrite, ...]


@dataclass(frozen=True)
class TrialPromotionOutcome:
    """Result of an atomic trial cutover adopting the shadow state into production."""

    trial_id: str
    from_version: str
    to_version: str
    adopted_revision: int
    adopted_state_digest: str
