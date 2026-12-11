"""SQLite WAL store with optimistic locking, idempotent batch commits, and rollback."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from typing import Any, Iterator

from .models import (
    AuditEventRecord,
    CavityCheckpointRecord,
    CommitOutcome,
    CommitStatus,
    DieRuleRecord,
    IdempotencyConflictError,
    MaterialChangeNotFoundError,
    MaterialChangeRecord,
    MaterialChangeStatus,
    OptimisticLockError,
    RollbackOutcome,
    RuleVersionNotFoundError,
    ShotCommitRecord,
    TrialDecision,
    TrialEvidenceRecord,
    TrialNotFoundError,
    TrialObservationWrite,
    TrialPromotionOutcome,
    TrialRunRecord,
    TrialStateError,
    TrialStatus,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS die_rule_versions (
    version TEXT PRIMARY KEY, target_flux_kw_m2 REAL NOT NULL, target_temp_c REAL NOT NULL,
    max_grad_norm REAL NOT NULL, drift_sigma_limit REAL NOT NULL, max_z_clip REAL NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 0, created_at_ms INTEGER NOT NULL, note TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS shot_commits (
    batch_key TEXT PRIMARY KEY, rule_version TEXT NOT NULL, watermark_ts_ms INTEGER NOT NULL,
    shot_count INTEGER NOT NULL, status TEXT NOT NULL, state_digest TEXT NOT NULL,
    payload_digest TEXT NOT NULL, committed_at_ms INTEGER NOT NULL,
    change_id TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (rule_version) REFERENCES die_rule_versions(version)
);
CREATE TABLE IF NOT EXISTS cavity_checkpoints (
    ckpt_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_version TEXT NOT NULL, revision INTEGER NOT NULL,
    watermark_ts_ms INTEGER NOT NULL, zone_summary_json TEXT NOT NULL, flow_state_json TEXT NOT NULL,
    state_digest TEXT NOT NULL, created_at_ms INTEGER NOT NULL, is_superseded INTEGER NOT NULL DEFAULT 0,
    UNIQUE(rule_version, revision), FOREIGN KEY (rule_version) REFERENCES die_rule_versions(version)
);
CREATE TABLE IF NOT EXISTS audit_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL, rule_version TEXT NOT NULL,
    batch_key TEXT NOT NULL, detail_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS material_changes (
    change_id TEXT PRIMARY KEY, ingot_batch TEXT NOT NULL, release_agent TEXT NOT NULL,
    status TEXT NOT NULL, opened_at_ms INTEGER NOT NULL, closed_at_ms INTEGER NOT NULL DEFAULT 0,
    note TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS trial_runs (
    trial_id TEXT PRIMARY KEY, change_id TEXT NOT NULL, base_version TEXT NOT NULL,
    candidate_version TEXT NOT NULL, status TEXT NOT NULL,
    min_evidence_batches INTEGER NOT NULL, max_evidence_batches INTEGER NOT NULL,
    prob_delta_threshold REAL NOT NULL, consistency_ratio REAL NOT NULL,
    batches_seen INTEGER NOT NULL DEFAULT 0, deviation_batches INTEGER NOT NULL DEFAULT 0,
    decision TEXT NOT NULL DEFAULT 'pending', decision_reason TEXT NOT NULL DEFAULT '',
    opened_at_ms INTEGER NOT NULL, decided_at_ms INTEGER NOT NULL DEFAULT 0,
    shadow_state_json TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (change_id) REFERENCES material_changes(change_id),
    FOREIGN KEY (candidate_version) REFERENCES die_rule_versions(version)
);
CREATE TABLE IF NOT EXISTS trial_evidence (
    trial_id TEXT NOT NULL, zone_id TEXT NOT NULL,
    batches_seen INTEGER NOT NULL, shots_seen INTEGER NOT NULL,
    sum_prob_delta REAL NOT NULL, sum_abs_prob_delta REAL NOT NULL, max_abs_prob_delta REAL NOT NULL,
    candidate_alerts INTEGER NOT NULL, base_alerts INTEGER NOT NULL, last_watermark_ms INTEGER NOT NULL,
    PRIMARY KEY (trial_id, zone_id),
    FOREIGN KEY (trial_id) REFERENCES trial_runs(trial_id)
);
CREATE INDEX IF NOT EXISTS idx_commits_version ON shot_commits(rule_version, status);
CREATE INDEX IF NOT EXISTS idx_ckpts_version_rev ON cavity_checkpoints(rule_version, is_superseded, revision);
CREATE INDEX IF NOT EXISTS idx_commits_change ON shot_commits(change_id, committed_at_ms);
CREATE INDEX IF NOT EXISTS idx_trials_change ON trial_runs(change_id, status);
"""


def _now_ms() -> int:
    return int(time.time() * 1000)


class DiecastCheckpointStore:
    """Transactional SQLite WAL repository for die rule versions and cavity checkpoints."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.execute("PRAGMA busy_timeout = 5000;")
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")
        self._conn.executescript(SCHEMA_SQL)
        self._ensure_column("shot_commits", "change_id", "TEXT NOT NULL DEFAULT ''")
        cnt = self._conn.execute("SELECT COUNT(*) AS cnt FROM die_rule_versions").fetchone()
        if cnt and int(cnt["cnt"]) == 0:
            self.register_rule_version("v1", 185.0, 235.0, 1.5, 3.5, 6.0, True, "Initial HPDC rule")

    def _ensure_column(self, table: str, column: str, ddl: str) -> None:
        """Idempotently add a column for databases created before a schema extension."""
        cols = self._conn.execute(f"PRAGMA table_info({table})").fetchall()
        if all(str(row["name"]) != column for row in cols):
            self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Cursor]:
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE")
        try:
            yield cur
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
        finally:
            cur.close()

    def _log_audit(self, cur: sqlite3.Cursor, event_type: str, rule_version: str, batch_key: str, detail: dict[str, Any], ts: int) -> None:
        cur.execute(
            "INSERT INTO audit_events (event_type, rule_version, batch_key, detail_json, created_at_ms) VALUES (?, ?, ?, ?, ?)",
            (event_type, rule_version, batch_key, json.dumps(detail, sort_keys=True), ts),
        )

    def register_rule_version(
        self, version: str, target_flux_kw_m2: float, target_temp_c: float, max_grad_norm: float,
        drift_sigma_limit: float, max_z_clip: float = 6.0, activate: bool = True, note: str = "",
    ) -> DieRuleRecord:
        now = _now_ms()
        with self._write_tx() as cur:
            if activate:
                cur.execute("UPDATE die_rule_versions SET is_active = 0")
            cur.execute(
                "INSERT INTO die_rule_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (version, float(target_flux_kw_m2), float(target_temp_c), float(max_grad_norm),
                 float(drift_sigma_limit), float(max_z_clip), 1 if activate else 0, now, note),
            )
            self._log_audit(cur, "RULE_REGISTERED", version, "", {"activate": activate, "note": note}, now)
        return self.get_rule_version(version)

    def get_rule_version(self, version: str) -> DieRuleRecord:
        row = self._conn.execute("SELECT * FROM die_rule_versions WHERE version = ?", (version,)).fetchone()
        if row is None:
            raise RuleVersionNotFoundError(f"Unknown die rule version: {version}")
        return self._row_to_rule(row)

    def get_active_rule(self) -> DieRuleRecord:
        row = self._conn.execute("SELECT * FROM die_rule_versions WHERE is_active = 1 LIMIT 1").fetchone()
        if row is None:
            raise RuleVersionNotFoundError("No active die rule version found")
        return self._row_to_rule(row)

    def list_rule_versions(self) -> list[DieRuleRecord]:
        rows = self._conn.execute("SELECT * FROM die_rule_versions ORDER BY created_at_ms ASC, version ASC").fetchall()
        return [self._row_to_rule(r) for r in rows]

    def get_latest_checkpoint(self, rule_version: str | None = None) -> CavityCheckpointRecord | None:
        target_ver = rule_version or self.get_active_rule().version
        row = self._conn.execute(
            "SELECT * FROM cavity_checkpoints WHERE rule_version = ? AND is_superseded = 0 ORDER BY revision DESC LIMIT 1",
            (target_ver,),
        ).fetchone()
        return self._row_to_checkpoint(row) if row is not None else None

    def _insert_checkpoint(
        self, cur: sqlite3.Cursor, rule_version: str, revision: int, watermark_ts_ms: int,
        zone_summary: dict[str, Any], flow_state: dict[str, Any], state_digest: str, ts: int,
    ) -> None:
        cur.execute(
            "INSERT INTO cavity_checkpoints (rule_version, revision, watermark_ts_ms, zone_summary_json, flow_state_json, state_digest, created_at_ms, is_superseded) VALUES (?, ?, ?, ?, ?, ?, ?, 0)",
            (rule_version, revision, int(watermark_ts_ms), json.dumps(zone_summary, sort_keys=True),
             json.dumps(flow_state, sort_keys=True), state_digest, ts),
        )

    def _current_revision(self, cur: sqlite3.Cursor, rule_version: str) -> int:
        row = cur.execute(
            "SELECT COALESCE(MAX(revision), 0) AS max_rev FROM cavity_checkpoints WHERE rule_version = ? AND is_superseded = 0",
            (rule_version,),
        ).fetchone()
        return int(row["max_rev"]) if row else 0

    def commit_shot_batch(
        self, batch_key: str, rule_version: str, expected_revision: int, watermark_ts_ms: int,
        shot_count: int, payload_digest: str, state_digest: str,
        zone_summary: dict[str, Any], flow_state: dict[str, Any],
        change_id: str = "", trial_update: TrialObservationWrite | None = None,
    ) -> CommitOutcome:
        now = _now_ms()
        with self._write_tx() as cur:
            active_row = cur.execute("SELECT version FROM die_rule_versions WHERE is_active = 1 LIMIT 1").fetchone()
            if active_row is None or str(active_row["version"]) != rule_version:
                raise OptimisticLockError(f"Rule version mismatch: submitted={rule_version}")
            existing = cur.execute("SELECT * FROM shot_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            if existing is not None:
                if str(existing["payload_digest"]) == payload_digest and str(existing["rule_version"]) == rule_version:
                    return CommitOutcome(batch_key, False, True, self._current_revision(cur, rule_version) or expected_revision, rule_version, str(existing["state_digest"]))
                raise IdempotencyConflictError(f"Batch key '{batch_key}' already committed with different payload")
            current_rev = self._current_revision(cur, rule_version)
            if current_rev != expected_revision:
                raise OptimisticLockError(f"Stale revision for {rule_version}: expected={expected_revision}, actual={current_rev}")
            next_rev = current_rev + 1
            cur.execute(
                "INSERT INTO shot_commits (batch_key, rule_version, watermark_ts_ms, shot_count, status, state_digest, payload_digest, committed_at_ms, change_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (batch_key, rule_version, int(watermark_ts_ms), int(shot_count),
                 CommitStatus.COMMITTED.value, state_digest, payload_digest, now, change_id),
            )
            self._insert_checkpoint(cur, rule_version, next_rev, watermark_ts_ms, zone_summary, flow_state, state_digest, now)
            self._log_audit(cur, "BATCH_COMMITTED", rule_version, batch_key, {"revision": next_rev, "shot_count": shot_count, "change_id": change_id}, now)
            if trial_update is not None:
                self._apply_trial_observation(cur, trial_update, now)
            return CommitOutcome(batch_key, True, False, next_rev, rule_version, state_digest)

    def _apply_trial_observation(self, cur: sqlite3.Cursor, update: TrialObservationWrite, now: int) -> None:
        """Persist bounded shadow-trial evidence inside the enclosing commit transaction."""
        row = cur.execute("SELECT status FROM trial_runs WHERE trial_id = ?", (update.trial_id,)).fetchone()
        if row is None:
            raise TrialNotFoundError(f"Unknown trial for observation: {update.trial_id}")
        if str(row["status"]) != TrialStatus.SHADOWING.value:
            raise TrialStateError(f"Trial {update.trial_id} is not shadowing; cannot record observation")
        for ev in update.evidence_rows:
            cur.execute(
                "INSERT INTO trial_evidence (trial_id, zone_id, batches_seen, shots_seen, sum_prob_delta, sum_abs_prob_delta, max_abs_prob_delta, candidate_alerts, base_alerts, last_watermark_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(trial_id, zone_id) DO UPDATE SET "
                "batches_seen=excluded.batches_seen, shots_seen=excluded.shots_seen, "
                "sum_prob_delta=excluded.sum_prob_delta, sum_abs_prob_delta=excluded.sum_abs_prob_delta, "
                "max_abs_prob_delta=excluded.max_abs_prob_delta, candidate_alerts=excluded.candidate_alerts, "
                "base_alerts=excluded.base_alerts, last_watermark_ms=excluded.last_watermark_ms",
                (update.trial_id, ev.zone_id, ev.batches_seen, ev.shots_seen, ev.sum_prob_delta,
                 ev.sum_abs_prob_delta, ev.max_abs_prob_delta, ev.candidate_alerts, ev.base_alerts,
                 ev.last_watermark_ms),
            )
        cur.execute(
            "UPDATE trial_runs SET batches_seen = batches_seen + 1, deviation_batches = deviation_batches + ?, "
            "decision = ?, decision_reason = ?, decided_at_ms = MAX(decided_at_ms, ?), shadow_state_json = ? "
            "WHERE trial_id = ?",
            (1 if update.deviation_detected else 0, update.decision.value, update.decision_reason,
             int(update.decided_at_ms), update.shadow_state_json, update.trial_id),
        )
        self._log_audit(
            cur, "TRIAL_OBSERVED", update.trial_id, update.trial_id,
            {"deviation_detected": update.deviation_detected, "decision": update.decision.value}, now,
        )

    def retract_commit(
        self, batch_key: str, reason: str,
        updated_zone_summary: dict[str, Any], updated_flow_state: dict[str, Any], updated_digest: str,
    ) -> ShotCommitRecord:
        now = _now_ms()
        with self._write_tx() as cur:
            row = cur.execute("SELECT * FROM shot_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown batch_key for retraction: {batch_key}")
            rule_version = str(row["rule_version"])
            cur.execute("UPDATE shot_commits SET status = ?, state_digest = ? WHERE batch_key = ?", (CommitStatus.RETRACTED.value, updated_digest, batch_key))
            next_rev = self._current_revision(cur, rule_version) + 1
            self._insert_checkpoint(cur, rule_version, next_rev, int(row["watermark_ts_ms"]), updated_zone_summary, updated_flow_state, updated_digest, now)
            self._log_audit(cur, "BATCH_RETRACTED", rule_version, batch_key, {"reason": reason, "revision": next_rev}, now)
            return self._row_to_commit(cur.execute("SELECT * FROM shot_commits WHERE batch_key = ?", (batch_key,)).fetchone())

    def rollback_to_version(self, target_version: str, reason: str = "") -> RollbackOutcome:
        now = _now_ms()
        with self._write_tx() as cur:
            if cur.execute("SELECT version FROM die_rule_versions WHERE version = ?", (target_version,)).fetchone() is None:
                raise RuleVersionNotFoundError(f"Cannot rollback to unknown version: {target_version}")
            current = cur.execute("SELECT version FROM die_rule_versions WHERE is_active = 1 LIMIT 1").fetchone()
            from_version = str(current["version"]) if current else target_version
            invalidated = 0
            if from_version != target_version:
                res = cur.execute(
                    "UPDATE shot_commits SET status = ? WHERE rule_version = ? AND status = ?",
                    (CommitStatus.SUPERSEDED.value, from_version, CommitStatus.COMMITTED.value),
                )
                invalidated = int(res.rowcount)
                cur.execute("UPDATE cavity_checkpoints SET is_superseded = 1 WHERE rule_version = ?", (from_version,))
            cur.execute("UPDATE die_rule_versions SET is_active = 0")
            cur.execute("UPDATE die_rule_versions SET is_active = 1 WHERE version = ?", (target_version,))
            restored_row = cur.execute(
                "SELECT * FROM cavity_checkpoints WHERE rule_version = ? AND is_superseded = 0 ORDER BY revision DESC LIMIT 1",
                (target_version,),
            ).fetchone()
            restored_ckpt = self._row_to_checkpoint(restored_row) if restored_row else None
            self._log_audit(
                cur, "RULE_ROLLBACK", target_version, "",
                {"from_version": from_version, "to_version": target_version, "invalidated_batches": invalidated, "reason": reason},
                now,
            )
            return RollbackOutcome(
                from_version, target_version, restored_ckpt.revision if restored_ckpt else 0,
                invalidated, restored_ckpt.state_digest if restored_ckpt else "", restored_ckpt,
            )

    def open_material_change(
        self, change_id: str, ingot_batch: str, release_agent: str, note: str = ""
    ) -> MaterialChangeRecord:
        """Open a material change; any previously open change is closed in the same transaction."""
        now = _now_ms()
        with self._write_tx() as cur:
            prior = cur.execute(
                "SELECT change_id FROM material_changes WHERE status = ?", (MaterialChangeStatus.OPEN.value,)
            ).fetchall()
            for row in prior:
                cur.execute(
                    "UPDATE material_changes SET status = ?, closed_at_ms = ? WHERE change_id = ?",
                    (MaterialChangeStatus.CLOSED.value, now, str(row["change_id"])),
                )
                self._log_audit(cur, "MATERIAL_CHANGE_CLOSED", str(row["change_id"]), "", {"superseded_by": change_id}, now)
            cur.execute(
                "INSERT INTO material_changes (change_id, ingot_batch, release_agent, status, opened_at_ms, closed_at_ms, note) VALUES (?, ?, ?, ?, ?, 0, ?)",
                (change_id, ingot_batch, release_agent, MaterialChangeStatus.OPEN.value, now, note),
            )
            self._log_audit(
                cur, "MATERIAL_CHANGE_OPENED", change_id, "",
                {"ingot_batch": ingot_batch, "release_agent": release_agent, "note": note}, now,
            )
        return self.get_material_change(change_id)

    def get_material_change(self, change_id: str) -> MaterialChangeRecord:
        row = self._conn.execute("SELECT * FROM material_changes WHERE change_id = ?", (change_id,)).fetchone()
        if row is None:
            raise MaterialChangeNotFoundError(f"Unknown material change: {change_id}")
        return self._row_to_change(row)

    def get_open_material_change(self) -> MaterialChangeRecord | None:
        row = self._conn.execute(
            "SELECT * FROM material_changes WHERE status = ? ORDER BY opened_at_ms DESC LIMIT 1",
            (MaterialChangeStatus.OPEN.value,),
        ).fetchone()
        return self._row_to_change(row) if row is not None else None

    def list_material_changes(self, limit: int = 50) -> list[MaterialChangeRecord]:
        rows = self._conn.execute(
            "SELECT * FROM material_changes ORDER BY opened_at_ms DESC, change_id DESC LIMIT ?", (int(limit),)
        ).fetchall()
        return [self._row_to_change(r) for r in rows]

    def register_trial(
        self, trial_id: str, change_id: str, base_version: str, candidate_version: str,
        min_evidence_batches: int, max_evidence_batches: int,
        prob_delta_threshold: float, consistency_ratio: float,
    ) -> TrialRunRecord:
        """Register a shadow trial binding an inactive candidate rule to an open material change."""
        now = _now_ms()
        with self._write_tx() as cur:
            if cur.execute("SELECT change_id FROM material_changes WHERE change_id = ?", (change_id,)).fetchone() is None:
                raise MaterialChangeNotFoundError(f"Unknown material change: {change_id}")
            cand = cur.execute("SELECT is_active FROM die_rule_versions WHERE version = ?", (candidate_version,)).fetchone()
            if cand is None:
                raise RuleVersionNotFoundError(f"Unknown candidate rule version: {candidate_version}")
            if int(cand["is_active"]) != 0:
                raise TrialStateError(f"Candidate rule {candidate_version} must stay inactive during trial")
            active = cur.execute("SELECT version FROM die_rule_versions WHERE is_active = 1 LIMIT 1").fetchone()
            if active is None or str(active["version"]) != base_version:
                raise TrialStateError(f"Base version {base_version} is not the active production rule")
            live = cur.execute("SELECT trial_id FROM trial_runs WHERE status = ?", (TrialStatus.SHADOWING.value,)).fetchone()
            if live is not None:
                raise TrialStateError(f"Trial {live['trial_id']} already shadowing; abort or promote it first")
            cur.execute(
                "INSERT INTO trial_runs (trial_id, change_id, base_version, candidate_version, status, "
                "min_evidence_batches, max_evidence_batches, prob_delta_threshold, consistency_ratio, "
                "batches_seen, deviation_batches, decision, decision_reason, opened_at_ms, decided_at_ms, shadow_state_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?, '', ?, 0, '')",
                (trial_id, change_id, base_version, candidate_version, TrialStatus.SHADOWING.value,
                 int(min_evidence_batches), int(max_evidence_batches),
                 float(prob_delta_threshold), float(consistency_ratio),
                 TrialDecision.PENDING.value, now),
            )
            self._log_audit(
                cur, "TRIAL_REGISTERED", candidate_version, trial_id,
                {"change_id": change_id, "base_version": base_version,
                 "min_evidence_batches": int(min_evidence_batches),
                 "max_evidence_batches": int(max_evidence_batches)}, now,
            )
        return self.get_trial(trial_id)

    def get_trial(self, trial_id: str) -> TrialRunRecord:
        row = self._conn.execute("SELECT * FROM trial_runs WHERE trial_id = ?", (trial_id,)).fetchone()
        if row is None:
            raise TrialNotFoundError(f"Unknown trial: {trial_id}")
        return self._row_to_trial(row)

    def get_active_trial(self) -> TrialRunRecord | None:
        row = self._conn.execute(
            "SELECT * FROM trial_runs WHERE status = ? ORDER BY opened_at_ms DESC LIMIT 1",
            (TrialStatus.SHADOWING.value,),
        ).fetchone()
        return self._row_to_trial(row) if row is not None else None

    def list_trials(self, change_id: str | None = None, limit: int = 50) -> list[TrialRunRecord]:
        if change_id:
            rows = self._conn.execute(
                "SELECT * FROM trial_runs WHERE change_id = ? ORDER BY opened_at_ms DESC LIMIT ?", (change_id, int(limit))
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM trial_runs ORDER BY opened_at_ms DESC LIMIT ?", (int(limit),)).fetchall()
        return [self._row_to_trial(r) for r in rows]

    def get_trial_evidence(self, trial_id: str) -> list[TrialEvidenceRecord]:
        rows = self._conn.execute(
            "SELECT * FROM trial_evidence WHERE trial_id = ? ORDER BY zone_id ASC", (trial_id,)
        ).fetchall()
        return [self._row_to_evidence(r) for r in rows]

    def promote_trial(
        self, trial_id: str, zone_summary: dict[str, Any], flow_state: dict[str, Any], state_digest: str
    ) -> TrialPromotionOutcome:
        """Atomically cut over to the candidate rule, adopting the shadow state as revision 1."""
        now = _now_ms()
        with self._write_tx() as cur:
            row = cur.execute("SELECT * FROM trial_runs WHERE trial_id = ?", (trial_id,)).fetchone()
            if row is None:
                raise TrialNotFoundError(f"Unknown trial: {trial_id}")
            if str(row["status"]) != TrialStatus.SHADOWING.value:
                raise TrialStateError(f"Trial {trial_id} is {row['status']}; only shadowing trials can be promoted")
            candidate = str(row["candidate_version"])
            base = str(row["base_version"])
            active = cur.execute("SELECT version FROM die_rule_versions WHERE is_active = 1 LIMIT 1").fetchone()
            from_version = str(active["version"]) if active else base
            if from_version != base:
                raise TrialStateError(f"Active rule {from_version} no longer matches trial base {base}")
            cur.execute("UPDATE die_rule_versions SET is_active = 0")
            cur.execute("UPDATE die_rule_versions SET is_active = 1 WHERE version = ?", (candidate,))
            next_rev = self._current_revision(cur, candidate) + 1
            watermark = int(cur.execute(
                "SELECT COALESCE(MAX(watermark_ts_ms), 0) AS wm FROM shot_commits WHERE rule_version = ? AND status = ?",
                (base, CommitStatus.COMMITTED.value),
            ).fetchone()["wm"])
            self._insert_checkpoint(cur, candidate, next_rev, watermark, zone_summary, flow_state, state_digest, now)
            cur.execute(
                "UPDATE trial_runs SET status = ?, decided_at_ms = ? WHERE trial_id = ?",
                (TrialStatus.PROMOTED.value, now, trial_id),
            )
            self._log_audit(
                cur, "TRIAL_PROMOTED", candidate, trial_id,
                {"from_version": from_version, "to_version": candidate, "adopted_revision": next_rev,
                 "adopted_state_digest": state_digest}, now,
            )
            return TrialPromotionOutcome(trial_id, from_version, candidate, next_rev, state_digest)

    def abort_trial(self, trial_id: str, reason: str = "") -> TrialRunRecord:
        """Abandon a shadowing trial; the candidate rule stays inactive and production is untouched."""
        now = _now_ms()
        with self._write_tx() as cur:
            row = cur.execute("SELECT status, candidate_version FROM trial_runs WHERE trial_id = ?", (trial_id,)).fetchone()
            if row is None:
                raise TrialNotFoundError(f"Unknown trial: {trial_id}")
            if str(row["status"]) != TrialStatus.SHADOWING.value:
                raise TrialStateError(f"Trial {trial_id} is {row['status']}; only shadowing trials can be aborted")
            cur.execute(
                "UPDATE trial_runs SET status = ?, decided_at_ms = ? WHERE trial_id = ?",
                (TrialStatus.ABORTED.value, now, trial_id),
            )
            self._log_audit(cur, "TRIAL_ABORTED", str(row["candidate_version"]), trial_id, {"reason": reason}, now)
        return self.get_trial(trial_id)

    def get_commit(self, batch_key: str) -> ShotCommitRecord | None:
        """Single-row ledger lookup keeping the ingestion hot path O(1) in commit history."""
        row = self._conn.execute("SELECT * FROM shot_commits WHERE batch_key = ?", (batch_key,)).fetchone()
        return self._row_to_commit(row) if row is not None else None

    def list_commits_by_change(self, change_id: str, limit: int = 8) -> list[ShotCommitRecord]:
        rows = self._conn.execute(
            "SELECT * FROM shot_commits WHERE change_id = ? ORDER BY committed_at_ms DESC, batch_key DESC LIMIT ?",
            (change_id, int(limit)),
        ).fetchall()
        return [self._row_to_commit(r) for r in rows]

    def summarize_change_commits(self, change_id: str) -> dict[str, int]:
        """Aggregate reconciliation counters for a material change without loading rows."""
        row = self._conn.execute(
            "SELECT COUNT(*) AS batches, COALESCE(SUM(shot_count), 0) AS shots, "
            "COALESCE(MIN(watermark_ts_ms), 0) AS first_wm, COALESCE(MAX(watermark_ts_ms), 0) AS last_wm "
            "FROM shot_commits WHERE change_id = ? AND status = ?",
            (change_id, CommitStatus.COMMITTED.value),
        ).fetchone()
        return {
            "batches": int(row["batches"]), "shots": int(row["shots"]),
            "first_watermark_ms": int(row["first_wm"]), "last_watermark_ms": int(row["last_wm"]),
        }

    def list_audit_events(self, limit: int = 50) -> list[AuditEventRecord]:
        rows = self._conn.execute("SELECT * FROM audit_events ORDER BY event_id DESC LIMIT ?", (int(limit),)).fetchall()
        return [
            AuditEventRecord(int(r["event_id"]), str(r["event_type"]), str(r["rule_version"]),
                             str(r["batch_key"]), str(r["detail_json"]), int(r["created_at_ms"]))
            for r in rows
        ]

    def list_commits(self, rule_version: str | None = None) -> list[ShotCommitRecord]:
        if rule_version:
            rows = self._conn.execute("SELECT * FROM shot_commits WHERE rule_version = ? ORDER BY committed_at_ms ASC", (rule_version,)).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM shot_commits ORDER BY committed_at_ms ASC").fetchall()
        return [self._row_to_commit(r) for r in rows]

    @staticmethod
    def _row_to_rule(r: sqlite3.Row) -> DieRuleRecord:
        return DieRuleRecord(
            str(r["version"]), float(r["target_flux_kw_m2"]), float(r["target_temp_c"]),
            float(r["max_grad_norm"]), float(r["drift_sigma_limit"]), float(r["max_z_clip"]),
            bool(r["is_active"]), int(r["created_at_ms"]), str(r["note"]),
        )

    @staticmethod
    def _row_to_commit(r: sqlite3.Row) -> ShotCommitRecord:
        return ShotCommitRecord(
            str(r["batch_key"]), str(r["rule_version"]), int(r["watermark_ts_ms"]), int(r["shot_count"]),
            CommitStatus(str(r["status"])), str(r["state_digest"]), str(r["payload_digest"]), int(r["committed_at_ms"]),
            str(r["change_id"]) if "change_id" in r.keys() else "",
        )

    @staticmethod
    def _row_to_change(r: sqlite3.Row) -> MaterialChangeRecord:
        return MaterialChangeRecord(
            str(r["change_id"]), str(r["ingot_batch"]), str(r["release_agent"]),
            MaterialChangeStatus(str(r["status"])), int(r["opened_at_ms"]), int(r["closed_at_ms"]), str(r["note"]),
        )

    @staticmethod
    def _row_to_trial(r: sqlite3.Row) -> TrialRunRecord:
        return TrialRunRecord(
            str(r["trial_id"]), str(r["change_id"]), str(r["base_version"]), str(r["candidate_version"]),
            TrialStatus(str(r["status"])), int(r["min_evidence_batches"]), int(r["max_evidence_batches"]),
            float(r["prob_delta_threshold"]), float(r["consistency_ratio"]),
            int(r["batches_seen"]), int(r["deviation_batches"]),
            TrialDecision(str(r["decision"])), str(r["decision_reason"]),
            int(r["opened_at_ms"]), int(r["decided_at_ms"]), str(r["shadow_state_json"]),
        )

    @staticmethod
    def _row_to_evidence(r: sqlite3.Row) -> TrialEvidenceRecord:
        return TrialEvidenceRecord(
            str(r["trial_id"]), str(r["zone_id"]), int(r["batches_seen"]), int(r["shots_seen"]),
            float(r["sum_prob_delta"]), float(r["sum_abs_prob_delta"]), float(r["max_abs_prob_delta"]),
            int(r["candidate_alerts"]), int(r["base_alerts"]), int(r["last_watermark_ms"]),
        )

    @staticmethod
    def _row_to_checkpoint(r: sqlite3.Row) -> CavityCheckpointRecord:
        return CavityCheckpointRecord(
            int(r["ckpt_id"]), str(r["rule_version"]), int(r["revision"]), int(r["watermark_ts_ms"]),
            str(r["zone_summary_json"]), str(r["flow_state_json"]), str(r["state_digest"]), int(r["created_at_ms"]),
        )
