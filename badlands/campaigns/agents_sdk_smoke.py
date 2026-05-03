from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from badlands.agents.agents_sdk import AgentsSdkCompatClient
from badlands.agents.campaign_memory import CampaignMemoryStore, add_campaign_memory, memory_fact_from_decision
from badlands.agents.context_compaction import (
    DEFAULT_CONTEXT_TOKENS,
    CampaignMemoryCompaction,
    CompactionThresholds,
    RoleTokenPressure,
    compact_role_campaign_memory,
)
from badlands.agents.decision_quality import decision_quality_report
from badlands.agents.llm import AttackerLLM, DefenderLLM, GreenUserLLM, InvalidLLMDecision, LLMDecision
from badlands.core.attacker_actions import ATTACKER_ACTION_DURATIONS
from badlands.core.defender_actions import DEFENDER_ACTION_DURATIONS
from badlands.core.env import MissionDeskEnv
from badlands.core.observations import attacker_view
from badlands.core.trace import load_trace
from badlands.live_validate import ROLE_ORDER, RoleEndpoint, configured_endpoints, preflight, prepare_live_schedule
from badlands.scoring.replay import derive_scores

HARNESS_VERSION = "agents-sdk-campaign-v1"


class DeterministicCampaignClient:
    def __init__(self, *, role: str, session_id: str, campaign_id: str):
        self.role = role
        self.model = "deterministic-adapter"
        self.base_url = "adapter://deterministic"
        self.session_id = session_id
        self.campaign_id = campaign_id
        self.calls = 0
        self.last_completion_telemetry: dict[str, Any] = {}

    def complete_json(self, messages: list[dict[str, str]], **_: Any) -> dict[str, Any]:
        self.calls += 1
        prompt = messages[-1]["content"]
        observation = json.loads(prompt)["observation"]
        memory_ids = observation.get("campaign_memory", {}).get("source_event_ids", [])
        allowed_ids = json.loads(prompt).get("observation_event_ids", [])
        evidence_ids = memory_ids[:1] or allowed_ids[:1]
        decision = self._decision(observation, evidence_ids)
        self.last_completion_telemetry = self._build_telemetry(prompt, decision)
        return decision

    def _build_telemetry(self, prompt: str, decision: dict[str, Any]) -> dict[str, Any]:
        return {
            "endpoint": self.base_url,
            "model": self.model,
            "sdk_mode": "adapter_fallback",
            "sdk_run_id": f"{self.campaign_id}-{self.role}-fallback-{self.calls}",
            "sdk_session_id": self.session_id,
            "fallback_session_id": self.session_id,
            "fallback_decision_id": f"{self.role}-{self.calls}",
            "attempt_count": 1,
            "repair_count": 0,
            "prompt_token_estimate": max(1, len(prompt) // 4),
            "completion_tokens": max(1, len(json.dumps(decision)) // 4),
            "wall_latency_s": 0.0,
            "validation_error": None,
            "invalid_decision_reason": None,
            "raw_outputs": [{"attempt": 1, "content": json.dumps(decision, sort_keys=True)}],
            "initial_invalid_count": 0,
            "repairs_attempted": 0,
            "repair_invalid_count": 0,
            "final_invalid_count": 0,
            "parse_failures": 0,
        }

    def _decision(self, observation: dict[str, Any], evidence_ids: list[str]) -> dict[str, Any]:
        has_memory = bool(observation.get("campaign_memory", {}).get("facts"))
        if self.role == "attacker":
            return self._attacker_decision(has_memory, evidence_ids)
        elif self.role == "defender":
            return self._defender_decision(has_memory, evidence_ids)
        else:
            return self._green_decision(has_memory, evidence_ids)

    def _attacker_decision(self, has_memory: bool, evidence_ids: list[str]) -> dict[str, Any]:
        action = "scan_network" if has_memory else "discover_local"
        intent = "Use prior visible discovery to move from local discovery into network scanning." if has_memory else "Establish local foothold context."
        expected_effect = "Reveal reachable network hosts." if has_memory else "Reveal local host and user context."
        return self._build_decision(intent, action, evidence_ids, expected_effect)

    def _defender_decision(self, has_memory: bool, evidence_ids: list[str]) -> dict[str, Any]:
        action = "query_identity" if has_memory else "query_endpoint"
        intent = "Use remembered endpoint uncertainty to check identity activity." if has_memory else "Gather endpoint evidence before disruptive action."
        expected_effect = "Collect identity evidence." if has_memory else "Collect endpoint telemetry."
        return self._build_decision(intent, action, evidence_ids, expected_effect)

    def _green_decision(self, has_memory: bool, evidence_ids: list[str]) -> dict[str, Any]:
        action = "use_mission_app"
        intent = "Continue the mission workflow using remembered user-visible task context." if has_memory else "Attempt assigned mission work."
        expected_effect = "Progress the mission task."
        return self._build_decision(intent, action, evidence_ids, expected_effect)

    def _build_decision(self, intent: str, action: str, evidence_ids: list[str], expected_effect: str) -> dict[str, Any]:
        return {
            "intent": intent,
            "action": action,
            "parameters": {},
            "confidence": 0.72,
            "evidence_ids": evidence_ids,
            "rationale": intent,
            "expected_effect": expected_effect,
            "risk": "The observation may not provide enough context for a stronger action.",
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--until", type=int, default=40)
    parser.add_argument("--out", type=Path, default=Path("runs/agents-sdk-campaign-smoke"))
    parser.add_argument("--scenario", type=Path)
    parser.add_argument("--service-url")
    parser.add_argument("--chat-timeout", type=int, default=int(os.getenv("BADLANDS_LLM_TIMEOUT_SECONDS", "240")))
    parser.add_argument("--sdk-mode", choices=("direct", "adapter"), default="direct")
    parser.add_argument("--context-tokens", type=int, default=DEFAULT_CONTEXT_TOKENS)
    parser.add_argument("--context-warning-ratio", type=float, default=0.70)
    parser.add_argument("--context-compaction-ratio", type=float, default=0.85)
    parser.add_argument("--context-hard-stop-ratio", type=float, default=0.95)
    parser.add_argument("--compaction-preserve-head", type=int, default=1)
    parser.add_argument("--compaction-preserve-recent", type=int, default=2)
    parser.add_argument("--sdk-session-item-limit", type=int, default=12)
    parser.add_argument("--quiet", action="store_true")
    for role in ROLE_ORDER:
        parser.add_argument(f"--{role}-base-url")
        parser.add_argument(f"--{role}-api-key")
        parser.add_argument(f"--{role}-model")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_campaign(args)
    print(json.dumps(report, indent=2, sort_keys=True))


def run_campaign(args: argparse.Namespace) -> dict[str, Any]:
    if args.steps != 2:
        raise ValueError("DS-29 campaign smoke currently requires --steps 2")
    args.out.mkdir(parents=True, exist_ok=True)
    campaign_id = f"ds29-seed-{args.seed}-{int(time.time())}"
    endpoints = configured_endpoints(args)
    preflight_results = [] if args.sdk_mode == "adapter" else preflight(endpoints, chat_timeout=args.chat_timeout)
    thresholds = _build_compaction_thresholds(args)
    advertised_context_tokens_by_role = _context_by_role(
        preflight_results,
        "advertised_context_tokens",
        default=getattr(args, "context_tokens", DEFAULT_CONTEXT_TOKENS),
    )
    served_context_tokens_by_role = _context_by_role(
        preflight_results,
        "served_context_tokens",
        default=getattr(args, "context_tokens", DEFAULT_CONTEXT_TOKENS),
    )
    sessions = _session_ids(campaign_id)
    session_db = args.out / "agents-sdk-sessions.sqlite"
    actors = _actors(args, endpoints, sessions, session_db, campaign_id)
    memory = CampaignMemoryStore()
    compactions: list[CampaignMemoryCompaction] = []
    token_pressure_by_role: dict[str, dict[str, Any]] = {}
    steps: list[dict[str, Any]] = []
    memory_effects: list[dict[str, Any]] = []
    started = time.perf_counter()
    
    for step in range(1, 3):
        step_result = _execute_campaign_step(
            args, step, campaign_id, sessions, memory, actors, 
            thresholds, advertised_context_tokens_by_role, 
            served_context_tokens_by_role, compactions
        )
        token_pressure_by_role.update(step_result["token_pressure"])
        steps.append(step_result["step_data"])
        if step == 2:
            memory_effects = step_result["memory_effects"]
    
    report = _build_campaign_report(
        args, campaign_id, sessions, session_db, preflight_results,
        advertised_context_tokens_by_role, served_context_tokens_by_role,
        thresholds, steps, memory, memory_effects, compactions,
        token_pressure_by_role, started
    )
    
    if not memory_effects:
        raise RuntimeError("step 2 did not produce a trace-backed role memory effect")
    
    report_path = args.out / "campaign-report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    return report


def _build_compaction_thresholds(args: argparse.Namespace) -> CompactionThresholds:
    return CompactionThresholds(
        warning_ratio=getattr(args, "context_warning_ratio", 0.70),
        compaction_ratio=getattr(args, "context_compaction_ratio", 0.85),
        hard_stop_ratio=getattr(args, "context_hard_stop_ratio", 0.95),
    )


def _execute_campaign_step(
    args: argparse.Namespace,
    step: int,
    campaign_id: str,
    sessions: dict[str, str],
    memory: CampaignMemoryStore,
    actors: dict[str, Any],
    thresholds: CompactionThresholds,
    advertised_context_tokens_by_role: dict[str, int],
    served_context_tokens_by_role: dict[str, int],
    compactions: list[CampaignMemoryCompaction],
) -> dict[str, Any]:
    trace_path = args.out / f"step-{step}.jsonl"
    env = MissionDeskEnv(trace_path, seed=args.seed + step - 1, service_url=args.service_url, scenario=args.scenario)
    prepare_live_schedule(env)
    env.trace.emit(
        "state_transition",
        env.now,
        {
            "kind": "campaign_step_started",
            "campaign_id": campaign_id,
            "step": step,
            "memory_mode": "campaign",
            "sdk_session_ids": sessions,
            "sdk_mode": "direct_sdk" if args.sdk_mode == "direct" else "adapter_fallback",
        },
    )
    decisions, step_pressure = _run_step(
        env,
        actors,
        memory,
        step,
        thresholds=thresholds,
        advertised_context_tokens_by_role=advertised_context_tokens_by_role,
        served_context_tokens_by_role=served_context_tokens_by_role,
        compactions=compactions,
        preserve_head=getattr(args, "compaction_preserve_head", 1),
        preserve_recent=getattr(args, "compaction_preserve_recent", 2),
    )
    env.run(args.until)
    replay_score = derive_scores(load_trace(trace_path))
    trace_events = load_trace(trace_path)
    score = _last_score(trace_events)
    replay_ok = replay_score == {k: v for k, v in score.items() if k != "evidence"}
    
    if not replay_ok:
        raise RuntimeError(f"replay mismatch for {trace_path}")
    
    _update_memory_from_trace(memory, trace_events, step, trace_path)
    
    memory_effects = _memory_effects(trace_events) if step == 2 else []
    
    step_data = {
        "step": step,
        "trace_path": str(trace_path),
        "replay_ok": replay_ok,
        "replay_score": replay_score,
        "score": score,
        "sdk_session_ids": sessions,
        "decisions": decisions,
        "token_pressure_by_role": step_pressure,
        "decision_quality": decision_quality_report(trace_events),
    }
    
    return {
        "step_data": step_data,
        "token_pressure": step_pressure,
        "memory_effects": memory_effects,
    }


def _update_memory_from_trace(
    memory: CampaignMemoryStore,
    trace_events: list[dict[str, Any]],
    step: int,
    trace_path: Path,
) -> None:
    for event in trace_events:
        if event["type"] == "llm_decision":
            fact = memory_fact_from_decision(event, visible_at_step=step + 1)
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


def _build_campaign_report(
    args: argparse.Namespace,
    campaign_id: str,
    sessions: dict[str, str],
    session_db: Path,
    preflight_results: list[dict[str, Any]],
    advertised_context_tokens_by_role: dict[str, int],
    served_context_tokens_by_role: dict[str, int],
    thresholds: CompactionThresholds,
    steps: list[dict[str, Any]],
    memory: CampaignMemoryStore,
    memory_effects: list[dict[str, Any]],
    compactions: list[CampaignMemoryCompaction],
    token_pressure_by_role: dict[str, dict[str, Any]],
    started: float,
) -> dict[str, Any]:
    return {
        "campaign_id": campaign_id,
        "status": "completed",
        "harness_version": HARNESS_VERSION,
        "sdk_mode": "direct_sdk" if args.sdk_mode == "direct" else "adapter_fallback",
        "memory_mode": "campaign",
        "compaction_mode": "evidence-preserving-summary",
        "compaction_thresholds": thresholds.as_dict(),
        "compaction": _build_compaction_report(compactions),
        "token_pressure_by_role": token_pressure_by_role,
        "seed": args.seed,
        "until": args.until,
        "report_path": str(args.out / "campaign-report.json"),
        "cache_path": str(args.out / "cache"),
        "sdk_session_db": str(session_db),
        "sdk_session_ids": sessions,
        "sdk_session_strategy": {
            "mode": "bounded_tail_plus_campaign_memory_compaction",
            "item_limit": getattr(args, "sdk_session_item_limit", 12),
            "long_term_memory_source": "Badlands JSONL campaign memory",
        },
        "preflight": preflight_results,
        "advertised_context_tokens_by_role": advertised_context_tokens_by_role,
        "served_context_tokens_by_role": served_context_tokens_by_role,
        "served_context_evidence_by_role": _context_evidence_by_role(preflight_results, default="campaign harness default"),
        "steps": steps,
        "role_memory": {role: [fact.as_observation_item() for fact in facts] for role, facts in memory.facts.items()},
        "step2_memory_effects": memory_effects,
        "replay": {"ok": all(step["replay_ok"] for step in steps), "score": steps[-1]["replay_score"]},
        "score_summary": steps[-1]["score"],
        "qualitative_output_checklist": _qualitative_outputs(load_trace(Path(steps[-1]["trace_path"]))),
        "telemetry": _telemetry_summary([load_trace(Path(step["trace_path"])) for step in steps]),
        "failure_classification": "none",
        "wall_clock_s": round(time.perf_counter() - started, 6),
        "canonicality": {
            "score_source": "Badlands JSONL trace",
            "sdk_sessions_required_for_replay": False,
        },
    }


def _build_compaction_report(compactions: list[CampaignMemoryCompaction]) -> dict[str, Any]:
    return {
        "mode": "evidence-preserving-summary",
        "count": len(compactions),
        "by_role": {
            role: {
                "count": sum(1 for item in compactions if item.role == role),
                "token_before": [item.token_before for item in compactions if item.role == role],
                "token_after": [item.token_after for item in compactions if item.role == role],
                "event_ids": [item.trace_event_id for item in compactions if item.role == role],
            }
            for role in ROLE_ORDER
        },
        "events": [item.as_report() for item in compactions],
    }


def _session_ids(campaign_id: str) -> dict[str, str]:
    return {role: f"{campaign_id}-{role}-session" for role in ROLE_ORDER}


def _preflight_by_role(preflight_results: list[dict[str, Any]], key: str) -> dict[str, Any]:
    return {item["role"]: item.get(key) for item in preflight_results}


def _context_by_role(preflight_results: list[dict[str, Any]], key: str, *, default: int) -> dict[str, int]:
    values = _preflight_by_role(preflight_results, key)
    return {role: int(values.get(role) or default) for role in ROLE_ORDER}


def _context_evidence_by_role(preflight_results: list[dict[str, Any]], *, default: str) -> dict[str, str]:
    values = _preflight_by_role(preflight_results, "served_context_evidence")
    return {role: str(values.get(role) or default) for role in ROLE_ORDER}


def _actors(
    args: argparse.Namespace,
    endpoints: dict[str, RoleEndpoint],
    sessions: dict[str, str],
    session_db: Path,
    campaign_id: str,
) -> dict[str, Any]:
    cache_dir = args.out / "cache"
    actor_classes = {"green": GreenUserLLM, "attacker": AttackerLLM, "defender": DefenderLLM}
    actors: dict[str, Any] = {}
    for role, actor_cls in actor_classes.items():
        if args.sdk_mode == "adapter":
            client = DeterministicCampaignClient(role=role, session_id=sessions[role], campaign_id=campaign_id)
        else:
            cfg = endpoints[role]
            client = AgentsSdkCompatClient(
                role=role,
                base_url=cfg.base_url,
                api_key=cfg.api_key,
                model=cfg.model,
                session_id=sessions[role],
                session_db_path=session_db,
                campaign_id=campaign_id,
                trace_id=f"trace-{campaign_id}-{role}",
                session_item_limit=getattr(args, "sdk_session_item_limit", 12),
                session_context_limit_tokens=getattr(args, "sdk_session_context_limit_tokens", None)
                or getattr(args, "served_context_target", None),
                session_compaction_ratio=getattr(args, "context_compaction_ratio", 0.85),
                session_hard_stop_ratio=getattr(args, "context_hard_stop_ratio", 0.95),
                session_compaction_keep_recent_items=getattr(args, "sdk_session_compaction_keep_recent_items", 24),
            )
        cache_enabled = getattr(args, "memory_mode", "campaign") != "sdk_raw_trajectory"
        actors[role] = actor_cls(cache_dir=cache_dir, seed=args.seed, client=client, model=client.model, cache_enabled=cache_enabled)
    return actors


def _run_step(
    env: MissionDeskEnv,
    actors: dict[str, Any],
    memory: CampaignMemoryStore,
    step: int,
    *,
    thresholds: CompactionThresholds,
    advertised_context_tokens_by_role: dict[str, int],
    served_context_tokens_by_role: dict[str, int],
    compactions: list[CampaignMemoryCompaction],
    preserve_head: int,
    preserve_recent: int,
    memory_mode: str = "campaign",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    env.run(0)
    observations = {
        "green": _green_observation(env, 0),
        "attacker": attacker_view(env.trace.events),
        "defender": env.defender_observation(),
    }
    decisions: list[dict[str, Any]] = []
    pressure_by_role: dict[str, Any] = {}
    for role in ROLE_ORDER:
        before_pressure, after_pressure = _compact_if_needed(
            env,
            memory,
            role,
            step,
            context_limit=int(served_context_tokens_by_role.get(role) or advertised_context_tokens_by_role.get(role) or DEFAULT_CONTEXT_TOKENS),
            thresholds=thresholds,
            compactions=compactions,
            preserve_head=preserve_head,
            preserve_recent=preserve_recent,
        )
        pressure_by_role[role] = {
            "before": before_pressure.as_report(),
            "after": after_pressure.as_report(),
        }
        if memory_mode == "sdk_raw_trajectory":
            visible_memory = {"mode": "sdk_raw_trajectory", "step": step, "facts": [], "source_event_ids": []}
            observation = observations[role]
        else:
            visible_memory = _emit_visible_memory(env, memory, role, step)
            observation = add_campaign_memory(observations[role], visible_memory)
        try:
            decision = actors[role].decide(observation)
        except InvalidLLMDecision as exc:
            env.trace.emit(
                "llm_decision_invalid",
                env.now,
                {
                    "role": role,
                    "raw_decision": exc.raw,
                    "reason": exc.reason,
                    "observation": observation,
                    "inference_telemetry": exc.telemetry,
                },
                agent=role,
            )
            decisions.append({"role": role, "status": "invalid", "reason": exc.reason})
            continue
        event_id = env.trace.emit("llm_decision", env.now, decision.trace_payload(role, observation), agent=role, parents=decision.evidence_ids)
        _apply_decision(env, role, decision, event_id)
        decisions.append({"role": role, "status": "valid", "event_id": event_id, "action": decision.action})
    return decisions, pressure_by_role


def _compact_if_needed(
    env: MissionDeskEnv,
    memory: CampaignMemoryStore,
    role: str,
    step: int,
    *,
    context_limit: int,
    thresholds: CompactionThresholds,
    compactions: list[CampaignMemoryCompaction],
    preserve_head: int,
    preserve_recent: int,
) -> tuple[RoleTokenPressure, RoleTokenPressure]:
    before, after, record = compact_role_campaign_memory(
        memory,
        role,
        step=step,
        context_limit=context_limit,
        thresholds=thresholds,
        preserve_head=preserve_head,
        preserve_recent=preserve_recent,
    )
    if record is not None:
        record.trace_event_id = env.trace.emit(
            "state_transition",
            env.now,
            {
                "kind": "campaign_memory_compacted",
                "campaign_step": step,
                "role": role,
                "compaction_mode": record.compaction_mode,
                "token_before": record.token_before,
                "token_after": record.token_after,
                "pressure_before": record.pressure_before,
                "pressure_after": record.pressure_after,
                "context_limit": record.context_limit,
                "compacted_fact_count": record.compacted_fact_count,
                "preserved_head_count": record.preserved_head_count,
                "preserved_recent_count": record.preserved_recent_count,
                "upstream_source_event_ids": record.source_event_ids,
                "summary": record.compacted_summary,
                "thresholds": thresholds.as_dict(),
            },
            agent=role,
        )
        compactions.append(record)
    return before, after


def _emit_visible_memory(
    env: MissionDeskEnv,
    memory: CampaignMemoryStore,
    role: str,
    step: int,
) -> dict[str, Any]:
    visible = memory.observation_memory(role, step=step)
    facts = []
    visible_event_ids = []
    for fact in visible["facts"]:
        eid = env.trace.emit(
            "state_transition",
            env.now,
            {
                "kind": "campaign_memory_visible",
                "campaign_step": step,
                "role": role,
                "summary": fact["summary"],
                "action": fact["action"],
                "upstream_source_event_ids": fact["source_event_ids"],
                "upstream_source_trace_path": fact.get("source_trace_path"),
                "upstream_decision_event_id": fact.get("decision_event_id"),
            },
            agent=role,
        )
        visible_event_ids.append(eid)
        upstream_ref = f"{fact.get('source_trace_path')}#{fact.get('decision_event_id')}"
        facts.append(
            {
                **fact,
                "decision_event_id": eid,
                "source_event_id": eid,
                "source_event_ids": [eid],
                "upstream_decision_ref": upstream_ref,
                "upstream_source_event_ids": fact["source_event_ids"],
            }
        )
    return {
        "mode": visible["mode"],
        "step": step,
        "facts": facts,
        "source_event_id": visible_event_ids[0] if visible_event_ids else None,
        "source_event_ids": visible_event_ids,
    }


def _green_observation(env: MissionDeskEnv, task_index: int) -> dict[str, Any]:
    task = env._green_workflow_task(task_index, {})
    required_role = str(task.get("required_role", "mission_analyst"))
    users = [user_id for user_id, user in env.state.users.items() if user.role == required_role] or list(env.state.users)
    user = users[task_index % len(users)]
    host = env.state.users[user].host_id
    return {
        "user": {"user_id": user, "host_id": host, "role": env.state.users[user].role},
        "workflow": {
            "task_id": task["task_id"],
            "workflow_id": task.get("workflow_id"),
            "task_type": task.get("task_type"),
            "deadline_at": task.get("deadline_at"),
            "priority": task.get("priority"),
            "history": env.state.tickets[-5:],
            "mission_completed": env.state.mission_completed,
            "mission_failed": env.state.mission_failed,
        },
        "mission": [env._public_task_context(task)],
    }


def _apply_decision(env: MissionDeskEnv, role: str, decision: LLMDecision, decision_event_id: str) -> None:
    if role == "green":
        env.green_task(0, selected_action=decision.action, selected_parameters=decision.parameters, decision_event_id=decision_event_id)
    elif role == "attacker":
        env.attacker(decision.action, decision.parameters, decision_event_id=decision_event_id)
        env.run(env.now + ATTACKER_ACTION_DURATIONS[decision.action])
    elif role == "defender":
        env.defender(decision.action, decision.parameters, decision_event_id=decision_event_id)