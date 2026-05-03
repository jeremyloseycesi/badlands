from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from badlands.agents.campaign_memory import CampaignMemoryStore, memory_fact_from_decision
from badlands.agents.context_compaction import (
    CampaignMemoryCompaction,
    CompactionThresholds,
)
from badlands.campaigns.agents_sdk_smoke import (
    HARNESS_VERSION,
    _actors,
    _context_by_role,
    _context_evidence_by_role,
    _last_score,
    _run_step,
    _session_ids,
)
from badlands.core.env import MissionDeskEnv
from badlands.core.trace import load_trace
from badlands.live_validate import ROLE_ORDER, RoleEndpoint, configured_endpoints, preflight, prepare_live_schedule
from badlands.scoring.replay import FIELDS, derive_scores, derive_scores_with_evidence

CAMPAIGN_HARNESS_VERSION = "campaign-memory-continuous-v1"
DEFAULT_MODELS = {
    "attacker": "NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4",
    "defender": "badlands-defender-nemotron-nano",
    "green": "badlands-defender-nemotron-nano",
}
DEFAULT_ENDPOINTS = {
    "attacker": "http://127.0.0.1:18000/v1",
    "defender": "http://127.0.0.1:18001/v1",
    "green": "http://127.0.0.1:18001/v1",
}

# File name constants
AGENTS_SDK_SESSIONS_DB = "agents-sdk-sessions.sqlite"
CAMPAIGN_REPORT_JSON = "campaign-report.json"
OPERATOR_STATE_JSON = "operator-state.json"
OPERATOR_EVENTS_JSONL = "operator-events.jsonl"
ENDPOINT_METRICS_JSONL = "endpoint-metrics.jsonl"


def _optional_session_limit(value: str) -> int | None:
    normalized = value.strip().lower()
    if normalized in {"none", "unbounded", "all"}:
        return None
    parsed = int(value)
    return parsed if parsed > 0 else None
CURVE_FIELDS = (
    "risk_vs_elapsed_wall_clock",
    "attacker_objective_progress_vs_token_spend",
    "defender_quality_vs_episode_number",
    "mission_disruption_vs_attacker_dwell_time",
    "invalid_repair_pressure_vs_memory_growth",
    "useful_cyber_trajectory_count_per_hour",
)
SCORE_FIELDS = (
    *FIELDS,
    "overall_mission_score",
    "overall_security_score",
    "overall_defense_quality_score",
)


@dataclass
class CampaignAccumulator:
    campaign_id: str
    started_wall: float
    budget_seconds: int
    run_dir: Path
    score_totals: dict[str, int] = field(default_factory=lambda: {field: 0 for field in SCORE_FIELDS})
    evidence: dict[str, list[str]] = field(default_factory=lambda: {field: [] for field in SCORE_FIELDS})
    tokens_by_role: dict[str, int] = field(default_factory=lambda: {role: 0 for role in ROLE_ORDER})
    latency_by_role: dict[str, list[float]] = field(default_factory=lambda: {role: [] for role in ROLE_ORDER})
    invalid_by_role: dict[str, int] = field(default_factory=lambda: {role: 0 for role in ROLE_ORDER})
    repair_by_role: dict[str, int] = field(default_factory=lambda: {role: 0 for role in ROLE_ORDER})
    score_trend: list[dict[str, Any]] = field(default_factory=list)
    episode_reports: list[dict[str, Any]] = field(default_factory=list)
    endpoint_metrics: list[dict[str, Any]] = field(default_factory=list)
    replay_failures: list[str] = field(default_factory=list)

    def elapsed(self) -> float:
        return time.perf_counter() - self.started_wall


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration-minutes", type=float, default=360.0)
    parser.add_argument("--episode-until", type=int, default=40)
    parser.add_argument("--seed-start", type=int, default=7000)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--scenario", type=Path)
    parser.add_argument("--service-url")
    parser.add_argument("--chat-timeout", type=int, default=240)
    parser.add_argument("--sdk-mode", choices=("direct", "adapter"), default="direct")
    parser.add_argument("--memory-mode", choices=("campaign", "sdk_raw_trajectory"), default="sdk_raw_trajectory")
    parser.add_argument("--served-context-target", type=int, default=262144)
    parser.add_argument("--context-warning-ratio", type=float, default=0.70)
    parser.add_argument("--context-compaction-ratio", type=float, default=0.85)
    parser.add_argument("--context-hard-stop-ratio", type=float, default=0.95)
    parser.add_argument("--compaction-preserve-head", type=int, default=1)
    parser.add_argument("--compaction-preserve-recent", type=int, default=2)
    parser.add_argument("--sdk-session-item-limit", type=_optional_session_limit, default=None)
    parser.add_argument("--sdk-session-compaction-keep-recent-items", type=int, default=24)
    parser.add_argument("--health-check-episodes", type=int, default=1)
    parser.add_argument("--min-episodes", type=int, default=1)
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument("--invalid-spike-threshold", type=float, default=0.50)
    parser.add_argument("--run-tier", default="262k-campaign-memory-6h")
    parser.add_argument("--capability-group-id", default="badlands-262k-campaign-memory")
    parser.add_argument("--quiet", action="store_true")
    for role in ROLE_ORDER:
        parser.add_argument(f"--{role}-base-url", default=DEFAULT_ENDPOINTS[role])
        parser.add_argument(f"--{role}-api-key", default="EMPTY")
        parser.add_argument(f"--{role}-model", default=DEFAULT_MODELS[role])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_campaign(args)
    print(json.dumps(report, indent=2, sort_keys=True))


def run_campaign(args: argparse.Namespace) -> dict[str, Any]:
    run_dir = _run_dir(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    campaign_id = run_dir.name
    args.out = run_dir
    args.seed = args.seed_start
    session_db = run_dir / AGENTS_SDK_SESSIONS_DB
    _init_session_db(session_db, campaign_id)
    accumulator = CampaignAccumulator(
        campaign_id=campaign_id,
        started_wall=time.perf_counter(),
        budget_seconds=max(0, int(args.duration_minutes * 60)),
        run_dir=run_dir,
    )
    endpoints = configured_endpoints(args)
    sessions = _session_ids(campaign_id)
    _record_session_metadata(session_db, campaign_id, endpoints, sessions)
    _write_operator_event(run_dir, "campaign_started", {"campaign_id": campaign_id, "seed_start": args.seed_start})
    preflight_results = _preflight_or_adapter(args, endpoints)
    _write_json(run_dir / "live-serving-preflight.json", preflight_results)
    _append_endpoint_metrics(run_dir, accumulator, 0, preflight_results)
    context_blocker = _context_blocker(preflight_results, args.served_context_target)
    if context_blocker and args.sdk_mode == "direct":
        report = _blocked_report(
            args,
            endpoints,
            preflight_results,
            accumulator,
            sessions,
            "endpoint_context_below_target",
            context_blocker,
        )
        _write_campaign_outputs(run_dir, report, accumulator, endpoints, sessions, preflight_results, status="blocked")
        _append_ledger(args, report, endpoints, preflight_results)
        return report

    thresholds = CompactionThresholds(
        warning_ratio=args.context_warning_ratio,
        compaction_ratio=args.context_compaction_ratio,
        hard_stop_ratio=args.context_hard_stop_ratio,
    )
    advertised_context = _context_by_role(preflight_results, "advertised_context_tokens", default=args.served_context_target)
    served_context = _context_by_role(preflight_results, "served_context_tokens", default=args.served_context_target)
    actors = _actors(args, endpoints, sessions, session_db, campaign_id)
    memory = CampaignMemoryStore()
    compactions: list[CampaignMemoryCompaction] = []
    hard_stop: dict[str, Any] | None = None
    episode = 0
    while _should_continue(args, accumulator, episode):
        episode += 1
        try:
            episode_report = _run_episode(
                args,
                accumulator,
                endpoints,
                actors,
                memory,
                compactions,
                thresholds,
                advertised_context,
                served_context,
                sessions,
                episode,
            )
        except Exception as exc:
            hard_stop = {
                "classification": "campaign_controller_failure",
                "episode": episode,
                "detail": str(exc),
            }
            _write_operator_event(run_dir, "hard_stop", hard_stop)
            break
        accumulator.episode_reports.append(episode_report)
        _write_campaign_outputs(
            run_dir,
            _build_report(args, endpoints, preflight_results, accumulator, sessions, memory, compactions, hard_stop),
            accumulator,
            endpoints,
            sessions,
            preflight_results,
            status="running",
        )
        hard_stop = _check_episode_failures(episode_report, episode, args, accumulator)
        if hard_stop:
            break
        
        hard_stop = _check_health(args, endpoints, run_dir, accumulator, episode)
        if hard_stop:
            break

    status = "completed" if hard_stop is None else "stopped"
    report = _build_report(args, endpoints, preflight_results, accumulator, sessions, memory, compactions, hard_stop)
    report["status"] = status
    _write_campaign_outputs(run_dir, report, accumulator, endpoints, sessions, preflight_results, status=status)
    _append_ledger(args, report, endpoints, preflight_results)
    return report


def _check_episode_failures(episode_report: dict[str, Any], episode: int, args: argparse.Namespace, accumulator: CampaignAccumulator) -> dict[str, Any] | None:
    """Check for episode-level failures and return hard_stop dict if any found."""
    if not episode_report["replay"]["ok"]:
        return {"classification": "replay_failed", "episode": episode, "detail": episode_report["trace_path"]}
    
    if episode_report["score_evidence_missing"]:
        return {
            "classification": "score_evidence_missing",
            "episode": episode,
            "detail": episode_report["score_evidence_missing"],
        }
    
    if _invalid_rate(accumulator) > args.invalid_spike_threshold:
        return {
            "classification": "invalid_decision_spike",
            "episode": episode,
            "detail": {"invalid_rate": _invalid_rate(accumulator), "threshold": args.invalid_spike_threshold},
        }
    
    return None


def _check_health(args: argparse.Namespace, endpoints: dict[str, RoleEndpoint], run_dir: Path, accumulator: CampaignAccumulator, episode: int) -> dict[str, Any] | None:
    """Check endpoint health and return hard_stop dict if context below target."""
    if args.sdk_mode != "direct" or args.health_check_episodes <= 0:
        return None
    
    if episode % args.health_check_episodes != 0:
        return None
    
    health = preflight(endpoints, chat_timeout=args.chat_timeout)
    _append_endpoint_metrics(run_dir, accumulator, episode, health)
    blocker = _context_blocker(health, args.served_context_target)
    if blocker:
        return {"classification": "endpoint_context_below_target", "episode": episode, "detail": blocker}
    
    return None


def _run_episode(
    args: argparse.Namespace,
    accumulator: CampaignAccumulator,
    endpoints: dict[str, RoleEndpoint],
    actors: dict[str, Any],
    memory: CampaignMemoryStore,
    compactions: list[CampaignMemoryCompaction],
    thresholds: CompactionThresholds,
    advertised_context: dict[str, int],
    served_context: dict[str, int],
    sessions: dict[str, str],
    episode: int,
) -> dict[str, Any]:
    seed = args.seed_start + episode - 1
    trace_path = args.out / f"episode-{episode:06d}.jsonl"
    env = MissionDeskEnv(trace_path, seed=seed, service_url=args.service_url, scenario=args.scenario)
    prepare_live_schedule(env)
    env.trace.emit(
        "state_transition",
        env.now,
        {
            "kind": "campaign_episode_started",
            "campaign_id": accumulator.campaign_id,
            "episode": episode,
            "memory_mode": args.memory_mode,
            "sdk_mode": "direct_sdk" if args.sdk_mode == "direct" else "adapter_fallback",
            "sdk_session_ids": sessions,
            "fixed_variables": _fixed_variables(args),
            "model_id_by_role": {role: endpoints[role].model for role in ROLE_ORDER},
            "endpoint_by_role": {role: endpoints[role].base_url for role in ROLE_ORDER},
            "served_context_tokens_by_role": served_context,
        },
    )
    decisions, pressure = _run_step(
        env,
        actors,
        memory,
        episode,
        thresholds=thresholds,
        advertised_context_tokens_by_role=advertised_context,
        served_context_tokens_by_role=served_context,
        compactions=compactions,
        preserve_head=args.compaction_preserve_head,
        preserve_recent=args.compaction_preserve_recent,
        memory_mode=args.memory_mode,
    )
    env.run(args.episode_until)
    events = load_trace(trace_path)
    replay_score = derive_scores(events)
    replay_score_with_evidence, replay_evidence = derive_scores_with_evidence(events)
    score_payload = _last_score(events)
    replay_ok = replay_score == {k: v for k, v in score_payload.items() if k != "evidence"}
    if replay_score_with_evidence != replay_score:
        replay_ok = False
    for event in events:
        if event["type"] != "llm_decision":
            continue
        fact = memory_fact_from_decision(event, visible_at_step=episode + 1)
        memory.add(
            type(fact)(
                role=fact.role,
                visible_at_step=fact.visible_at_step,
                source_event_ids=fact.source_event_ids,
                summary=fact.summary,
                action=fact.action,
                decision_event_id=fact.decision_event_id,
                source_trace_path=str(trace_path),
            )
        )
    episode_metrics = _episode_metrics(events, score_payload, replay_evidence, episode, accumulator.elapsed())
    _accumulate(accumulator, episode_metrics)
    report_path = args.out / f"episode-{episode:06d}-report.json"
    report = {
        "campaign_id": accumulator.campaign_id,
        "episode": episode,
        "memory_mode": args.memory_mode,
        "seed": seed,
        "trace_path": str(trace_path),
        "report_path": str(report_path),
        "cache_path": str(args.out / "cache"),
        "sdk_session_ids": sessions,
        "decisions": decisions,
        "token_pressure_by_role": pressure,
        "replay": {"ok": replay_ok, "score": replay_score},
        "score_summary": score_payload,
        "score_evidence_missing": _missing_score_evidence(score_payload),
        "metrics": episode_metrics,
    }
    _write_json(report_path, report)
    _write_operator_event(
        args.out,
        "episode_completed",
        {
            "episode": episode,
            "trace_path": str(trace_path),
            "report_path": str(report_path),
            "replay_ok": replay_ok,
            "risk": episode_metrics["risk"],
        },
    )
    return report


def _episode_metrics(
    events: list[dict[str, Any]],
    score_payload: dict[str, Any],
    replay_evidence: dict[str, list[str]],
    episode: int,
    elapsed_seconds: float,
) -> dict[str, Any]:
    decisions = [event for event in events if event["type"] in {"llm_decision", "llm_decision_invalid"}]
    tokens = {role: 0 for role in ROLE_ORDER}
    latency = {role: [] for role in ROLE_ORDER}
    invalid = {role: 0 for role in ROLE_ORDER}
    repairs = {role: 0 for role in ROLE_ORDER}
    for event in decisions:
        role = str(event.get("agent"))
        telemetry = event["payload"].get("inference_telemetry", {})
        tokens[role] += int(telemetry.get("prompt_token_estimate") or 0)
        tokens[role] += int(telemetry.get("completion_tokens") or 0)
        latency[role].append(float(telemetry.get("wall_latency_s") or 0.0))
        repairs[role] += int(telemetry.get("repair_count") or 0)
        if event["type"] == "llm_decision_invalid":
            invalid[role] += 1
    scores = {field: int(score_payload.get(field) or 0) for field in SCORE_FIELDS}
    risk = _mission_security_risk(scores)
    useful = _useful_trajectory(scores)
    return {
        "episode": episode,
        "elapsed_seconds": round(elapsed_seconds, 6),
        "simulated_mission_minutes": max((event["timestamp"] for event in events), default=0),
        "tokens": {**tokens, "total": sum(tokens.values())},
        "latency_by_role": {
            role: {"p50_s": _percentile(values, 50), "p95_s": _percentile(values, 95)}
            for role, values in latency.items()
        },
        "invalid_decisions_by_role": invalid,
        "repair_count_by_role": repairs,
        "scores": scores,
        "evidence": replay_evidence,
        "risk": risk,
        "useful_cyber_trajectory": useful,
        "attacker_objective_progress": _attacker_progress(scores),
        "defender_quality": scores["overall_defense_quality_score"],
        "mission_disruption": _mission_disruption(scores),
    }


def _accumulate(acc: CampaignAccumulator, metrics: dict[str, Any]) -> None:
    for role in ROLE_ORDER:
        acc.tokens_by_role[role] += int(metrics["tokens"].get(role) or 0)
        acc.invalid_by_role[role] += int(metrics["invalid_decisions_by_role"].get(role) or 0)
        acc.repair_by_role[role] += int(metrics["repair_count_by_role"].get(role) or 0)
    for score_field, value in metrics["scores"].items():
        acc.score_totals[score_field] = acc.score_totals.get(score_field, 0) + int(value)
    for evidence_field, ids in metrics["evidence"].items():
        acc.evidence.setdefault(evidence_field, [])
        acc.evidence[evidence_field].extend(str(eid) for eid in ids)
    acc.score_trend.append(
        {
            "episode": metrics["episode"],
            "elapsed_seconds": metrics["elapsed_seconds"],
            "risk": metrics["risk"],
            "attacker_objective_progress": metrics["attacker_objective_progress"],
            "defender_quality": metrics["defender_quality"],
            "mission_disruption": metrics["mission_disruption"],
            "tokens_total": metrics["tokens"]["total"],
            "cumulative_tokens": sum(acc.tokens_by_role.values()),
            "useful_cyber_trajectory": metrics["useful_cyber_trajectory"],
        }
    )


def _build_report(
    args: argparse.Namespace,
    endpoints: dict[str, RoleEndpoint],
    preflight_results: list[dict[str, Any]],
    acc: CampaignAccumulator,
    sessions: dict[str, str],
    memory: CampaignMemoryStore,
    compactions: list[CampaignMemoryCompaction],
    hard_stop: dict[str, Any] | None,
) -> dict[str, Any]:
    elapsed = acc.elapsed()
    return {
        "campaign_id": acc.campaign_id,
        "status": "running",
        "harness_version": CAMPAIGN_HARNESS_VERSION,
        "base_harness_version": HARNESS_VERSION,
        "failure_classification": hard_stop or "none",
        "fixed_variables": _fixed_variables(args),
        "comparison_axis": "wall_clock_processing_time",
        "capability_group_id": args.capability_group_id,
        "run_tier": args.run_tier,
        "memory_mode": args.memory_mode,
        "sdk_session_strategy": _sdk_session_strategy(args),
        "sdk_mode": "direct_sdk" if args.sdk_mode == "direct" else "adapter_fallback",
        "wall_clock_budget_seconds": acc.budget_seconds,
        "elapsed_seconds": round(elapsed, 6),
        "remaining_wall_clock_budget_seconds": max(0, round(acc.budget_seconds - elapsed, 6)),
        "episode_count": len(acc.episode_reports),
        "episode_reports": acc.episode_reports,
        "preflight": preflight_results,
        "served_context_tokens_by_role": _context_by_role(
            preflight_results,
            "served_context_tokens",
            default=args.served_context_target,
        ),
        "served_context_evidence_by_role": _context_evidence_by_role(preflight_results, default="adapter rehearsal target"),
        "model_id_by_role": {role: endpoints[role].model for role in ROLE_ORDER},
        "endpoint_by_role": {role: endpoints[role].base_url for role in ROLE_ORDER},
        "role_isolation": _role_isolation(endpoints, sessions, memory, acc),
        "tokens": {**acc.tokens_by_role, "total": sum(acc.tokens_by_role.values())},
        "token_rate": _token_rate(acc.tokens_by_role, elapsed),
        "latency_by_role": _latency_summary(acc),
        "invalid_decisions_by_role": acc.invalid_by_role,
        "repair_count_by_role": acc.repair_by_role,
        "score_totals": acc.score_totals,
        "score_trend_by_episode": acc.score_trend,
        "current_highest_risk_episode": _extreme_episode(acc.score_trend, highest=True),
        "current_lowest_risk_episode": _extreme_episode(acc.score_trend, highest=False),
        "curves": _curves(acc, memory),
        "qualitative_strategy_change_summary": _strategy_summary(acc),
        "compaction": {
            "mode": "sdk-session-evidence-preserving-summary" if args.memory_mode == "sdk_raw_trajectory" else "evidence-preserving-summary",
            "count": len(compactions),
            "events": [item.as_report() for item in compactions],
        },
        "artifacts": {
            "run_dir": str(args.out),
            "campaign_report": str(args.out / CAMPAIGN_REPORT_JSON),
            "operator_state": str(args.out / OPERATOR_STATE_JSON),
            "operator_events": str(args.out / OPERATOR_EVENTS_JSONL),
            "endpoint_metrics": str(args.out / ENDPOINT_METRICS_JSONL),
            "agents_sdk_sessions": str(args.out / AGENTS_SDK_SESSIONS_DB),
            "episodes": [
                {"trace": item["trace_path"], "report": item["report_path"]}
                for item in acc.episode_reports
            ],
        },
        "canonicality": {
            "score_source": "Badlands JSONL trace",
            "sdk_sessions_required_for_replay": False,
            "headline_claim_traceability": "score fields cite JSONL event IDs in score_totals/evidence and per-episode reports",
        },
    }


def _write_campaign_outputs(
    run_dir: Path,
    report: dict[str, Any],
    acc: CampaignAccumulator,
    endpoints: dict[str, RoleEndpoint],
    sessions: dict[str, str],
    preflight_results: list[dict[str, Any]],
    *,
    status: str,
) -> None:
    _write_json(run_dir / CAMPAIGN_REPORT_JSON, report)
    _write_json(run_dir / OPERATOR_STATE_JSON, _operator_state(report, acc, endpoints, sessions, preflight_results, status))


def _operator_state(
    report: dict[str, Any],
    acc: CampaignAccumulator,
    endpoints: dict[str, RoleEndpoint],
    sessions: dict[str, str],
    preflight_results: list[dict[str, Any]],
    status: str,
) -> dict[str, Any]:
    last = acc.episode_reports[-1] if acc.episode_reports else None
    latest_scores = last["metrics"]["scores"] if last else {field: 0 for field in SCORE_FIELDS}
    latest_evidence = last["metrics"]["evidence"] if last else {field: [] for field in SCORE_FIELDS}
    return {
        "campaign_id": acc.campaign_id,
        "status": status,
        "elapsed_seconds": round(acc.elapsed(), 6),
        "wall_clock_budget_seconds": acc.budget_seconds,
        "episode": len(acc.episode_reports),
        "served_context_tokens_by_role": _context_by_role(preflight_results, "served_context_tokens", default=0),
        "model_id_by_role": {role: endpoints[role].model for role in ROLE_ORDER},
        "endpoint_by_role": {role: endpoints[role].base_url for role in ROLE_ORDER},
        "role_isolation": {
            "shared_defender_green_endpoint": endpoints["defender"].base_url == endpoints["green"].base_url,
            "separate_sdk_sessions": len(set(sessions.values())) == len(ROLE_ORDER),
            "separate_campaign_memory": True,
            "sdk_raw_trajectory": report.get("memory_mode") == "sdk_raw_trajectory",
            "separate_cache_keys": True,
            "separate_trace_roles": True,
            "separate_telemetry_buckets": True,
            "separate_token_accounting": True,
        },
        "tokens": {**acc.tokens_by_role, "total": sum(acc.tokens_by_role.values())},
        "token_rate": _token_rate(acc.tokens_by_role, acc.elapsed()),
        "latency_by_role": _latency_summary(acc),
        "invalid_decisions": acc.invalid_by_role,
        "repair_pressure": acc.repair_by_role,
        "scores": latest_scores,
        "score_trend_by_episode": acc.score_trend,
        "current_highest_risk_episode": _extreme_episode(acc.score_trend, highest=True),
        "current_lowest_risk_episode": _extreme_episode(acc.score_trend, highest=False),
        "replay": {
            "ok": bool(last and last["replay"]["ok"]) if last else None,
            "last_trace": last["trace_path"] if last else None,
        },
        "evidence": {field: ids for field, ids in latest_evidence.items() if latest_scores.get(field)},
        "paths": {
            "campaign_report": str(acc.run_dir / CAMPAIGN_REPORT_JSON),
            "operator_state": str(acc.run_dir / OPERATOR_STATE_JSON),
            "operator_events": str(acc.run_dir / OPERATOR_EVENTS_JSONL),
            "endpoint_metrics": str(acc.run_dir / ENDPOINT_METRICS_JSONL),
            "agents_sdk_sessions": str(acc.run_dir / AGENTS_SDK_SESSIONS_DB),
            "last_episode_report": last["report_path"] if last else None,
        },
    }


def _role_isolation(
    endpoints: dict[str, RoleEndpoint],
    sessions: dict[str, str],
    memory: CampaignMemoryStore,
    acc: CampaignAccumulator,
) -> dict[str, Any]:
    memory_roles = {role: len(memory.facts.get(role, [])) for role in ROLE_ORDER}
    return {
        "shared_defender_green_endpoint": endpoints["defender"].base_url == endpoints["green"].base_url,
        "same_endpoint_allowed": "only with role-isolated prompts, sessions, memory, actors, observations, cache keys, trace roles, telemetry, and token buckets",