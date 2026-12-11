"""Command-line interface for die-casting cavity thermal alignment and verification."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Any, Sequence

from diecast_cavity_align.cavity_replay_bench import CavityReplayBench
from diecast_cavity_align.engine import DiecastAlignmentEngine
from diecast_cavity_align.http_api import create_http_server

_TRIAL_ZONES = (
    ("zone-fixed-gate", "gate_runner"),
    ("zone-fixed-rib", "fixed_half"),
    ("zone-moving-core", "moving_half"),
    ("zone-slide-boss", "slide_core"),
)


def _healthy_trial_shots(seed: int, batch_idx: int, count: int, base_ts: int) -> list[dict[str, Any]]:
    """Deterministic nominal shots centered on the v1 thermal targets."""
    rng = random.Random(seed * 7919 + batch_idx)
    readings: list[dict[str, Any]] = []
    ts0 = base_ts + batch_idx * 100_000
    for i in range(count):
        zone_id, role = _TRIAL_ZONES[i % len(_TRIAL_ZONES)]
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


def _run_strict_trial_once(batches: int, seed: int) -> dict[str, Any]:
    """Over-strict candidate rule: shadow must flag deviation while production stays put."""
    control = DiecastAlignmentEngine(":memory:")
    trial_eng = DiecastAlignmentEngine(":memory:")
    try:
        trial_eng.open_material_change(
            change_id="mc-strict",
            ingot_batch="ALSI9CU3-LOT-8812",
            release_agent="RA-44",
            candidate_rule={
                "version": "v2-strict",
                "target_flux_kw_m2": 200.0,
                "target_temp_c": 242.0,
                "max_grad_norm": 1.5,
                "drift_sigma_limit": 3.5,
            },
            trial_config={"trial_id": "tr-strict", "min_evidence_batches": 2, "max_evidence_batches": 6},
        )
        production_undisturbed = True
        deviation_batches = 0
        last: dict[str, Any] = {}
        for b in range(batches):
            shots = _healthy_trial_shots(seed, b, 24, 1_700_000_000_000)
            watermark = max(s["event_ts_ms"] for s in shots)
            out_control = control.process_shot_batch(f"ctrl-{b}", shots, watermark_ts_ms=watermark)
            out_trial = trial_eng.process_shot_batch(f"trial-{b}", shots, watermark_ts_ms=watermark)
            if (
                out_control["state_digest"] != out_trial["state_digest"]
                or out_control["flow_state"]["zone_flows"] != out_trial["flow_state"]["zone_flows"]
                or out_control["revision"] != out_trial["revision"]
            ):
                production_undisturbed = False
            observation = last_observation = out_trial["shadow_trial"]["observation"]
            deviation_batches += 1 if observation["deviation_detected"] else 0
            last = out_trial
        assessment = last["shadow_trial"]["assessment"]
        return {
            "production_undisturbed": production_undisturbed,
            "deviation_batches": deviation_batches,
            "decision": assessment["decision"],
            "batches_seen": assessment["batches_seen"],
            "final_state_digest": last["state_digest"],
            "shadow_digest": last_observation["candidate_state_digest"],
        }
    finally:
        control.close()
        trial_eng.close()


def _run_promote_rollback_once(batches: int, seed: int) -> dict[str, Any]:
    """Equivalent candidate rule: promote adopts shadow state; rollback restores v1 exactly."""
    eng = DiecastAlignmentEngine(":memory:")
    try:
        for b in range(2):
            shots = _healthy_trial_shots(seed, b, 24, 1_700_000_000_000)
            eng.process_shot_batch(f"pre-{b}", shots, watermark_ts_ms=max(s["event_ts_ms"] for s in shots))
        eng.open_material_change(
            change_id="mc-eq",
            ingot_batch="ALSI9CU3-LOT-8813",
            release_agent="RA-51",
            candidate_rule={
                "version": "v2-eq",
                "target_flux_kw_m2": 185.0,
                "target_temp_c": 235.0,
                "max_grad_norm": 1.2,
                "drift_sigma_limit": 3.5,
            },
            trial_config={"trial_id": "tr-eq", "min_evidence_batches": 2, "max_evidence_batches": 6},
        )
        out: dict[str, Any] = {}
        for b in range(2, 2 + batches):
            shots = _healthy_trial_shots(seed, b, 24, 1_700_000_000_000)
            out = eng.process_shot_batch(f"trial-{b}", shots, watermark_ts_ms=max(s["event_ts_ms"] for s in shots))
        assessment = out["shadow_trial"]["assessment"]
        shadow_digest = out["shadow_trial"]["observation"]["candidate_state_digest"]
        pre_promote_v1_digest = eng.get_checkpoint_view()["state_digest"]
        promo = eng.promote_trial("tr-eq")
        promote_digest_match = (
            promo["adopted_state_digest"] == shadow_digest
            and promo["current_state_digest"] == shadow_digest
            and eng.active_rule.version == "v2-eq"
        )
        shots = _healthy_trial_shots(seed, 999, 24, 1_700_000_000_000)
        eng.process_shot_batch("post-promote", shots, watermark_ts_ms=max(s["event_ts_ms"] for s in shots))
        rb = eng.rollback_rule_version("v1", reason="scenario reproducibility check")
        rollback_digest_match = rb["current_state_digest"] == pre_promote_v1_digest
        return {
            "decision": assessment["decision"],
            "promote_digest_match": promote_digest_match,
            "rollback_digest_match": rollback_digest_match,
            "restored_digest": rb["current_state_digest"],
        }
    finally:
        eng.close()


def run_trial_scenario(batches: int, seed: int) -> dict[str, Any]:
    """Execute the material-change shadow-trial verification scenario twice for reproducibility."""
    strict_first = _run_strict_trial_once(batches, seed)
    strict_second = _run_strict_trial_once(batches, seed)
    equivalent = _run_promote_rollback_once(batches, seed)
    reproducible = (
        strict_first["decision"] == strict_second["decision"]
        and strict_first["final_state_digest"] == strict_second["final_state_digest"]
        and strict_first["shadow_digest"] == strict_second["shadow_digest"]
        and strict_first["deviation_batches"] == strict_second["deviation_batches"]
    )
    checks = {
        "same_batch_deviation_detected": strict_first["deviation_batches"] == batches,
        "production_undisturbed_during_trial": strict_first["production_undisturbed"],
        "evidence_based_retention_decision": strict_first["decision"] == "rollback_ready",
        "cutover_rollback_reproducible": reproducible
        and equivalent["promote_digest_match"]
        and equivalent["rollback_digest_match"],
        "equivalent_candidate_promote_ready": equivalent["decision"] == "promote_ready",
    }
    return {
        "scenario": "material_change_trial",
        "batches": batches,
        "seed": seed,
        "strict_trial": strict_first,
        "equivalent_trial": equivalent,
        "checks": checks,
        "all_passed": all(checks.values()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="diecast-cavity-align",
        description="High-pressure die-casting aluminum mold cavity thermal alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run synthetic HPDC cavity alignment demo pipeline")
    p_demo.add_argument("--db", default=":memory:", help="SQLite path (default: :memory:)")

    p_bench = sub.add_parser("bench", help="Benchmark throughput, P95 latency, and O(N) memory")
    p_bench.add_argument("--items", type=int, default=600, help="Total streaming shots")
    p_bench.add_argument("--batches", type=int, default=20, help="Number of micro-batches")
    p_bench.add_argument(
        "--scaling-check",
        action="store_true",
        help="Also compare N vs 2N tracemalloc peak ratio",
    )

    p_fault = sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Verify single/micro/full/shuffled/sharded/masked parity, retraction, and rollback",
    )
    p_fault.add_argument("--shots", type=int, default=64, help="Synthetic shots per parity run")
    p_fault.add_argument("--seed", type=int, default=9907, help="Deterministic RNG seed")

    p_trial = sub.add_parser(
        "trial",
        help="Run material-change shadow trial scenario: deviation, retention, cutover, rollback",
    )
    p_trial.add_argument("--batches", type=int, default=6, help="Shadowed batches per trial run")
    p_trial.add_argument("--seed", type=int, default=9907, help="Deterministic RNG seed")

    p_serve = sub.add_parser("serve", help="Start HTTP diagnostic and alignment control server")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host address")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port")
    p_serve.add_argument(
        "--db",
        default=os.environ.get("DIECAST_DB_PATH", ":memory:"),
        help="SQLite WAL file path",
    )
    return parser


def run_cli(argv: Sequence[str] | None = None) -> tuple[int, dict[str, object]]:
    """Execute CLI command and return (exit_code, structured_payload)."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        engine = DiecastAlignmentEngine(db_path=args.db)
        try:
            payload = engine.run_demo_scenario()
            return (0 if payload["parity_all_passed"] else 1), payload
        finally:
            engine.close()

    if args.command == "bench":
        bench = CavityReplayBench()
        items = max(10, int(args.items))
        batches = max(1, int(args.batches))
        batch_size = max(1, items // batches)
        run = bench.benchmark_streaming(item_count=items, batch_size=batch_size)
        payload: dict[str, object] = {"benchmark": run.to_dict()}
        if args.scaling_check:
            scaling = bench.benchmark_memory_scaling(
                base_items=max(120, items // 2),
                batch_size=batch_size,
            )
            payload["memory_scaling"] = scaling.to_dict()
        return 0, payload

    if args.command in ("fault-replay", "fuzz"):
        bench = CavityReplayBench()
        report = bench.run_fault_replay(num_shots=int(args.shots), seed=int(args.seed))
        return (0 if report.all_passed else 1), report.to_dict()

    if args.command == "trial":
        payload = run_trial_scenario(batches=max(2, int(args.batches)), seed=int(args.seed))
        return (0 if payload["all_passed"] else 1), payload

    if args.command == "serve":
        engine = DiecastAlignmentEngine(db_path=args.db)
        server = create_http_server(engine, host=args.host, port=int(args.port))
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            engine.close()
        return 0, {"status": "stopped"}

    return 2, {"error": f"Unsupported command: {args.command}"}


def main(argv: Sequence[str] | None = None) -> int:
    code, payload = run_cli(argv)
    if payload:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
