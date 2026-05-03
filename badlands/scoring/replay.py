from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from badlands.core.trace import load_trace

FIELDS = [
    "mission_tasks_completed", "mission_tasks_failed", "deadline_minutes_lost", "ticket_backlog_count", "service_downtime_minutes",
    "user_lockout_minutes", "host_isolation_minutes", "benign_process_kills",
    "attacker_dwell_minutes", "persistence_minutes", "credentials_compromised_count",
    "lateral_movement_count", "sensitive_files_accessed_count", "exfiltration_units",
    "service_disruption_count",
    "true_positive_actions", "false_positive_actions", "analyst_minutes", "action_count", "escalation_count",
]


def _add(score: dict[str, int], evidence: dict[str, list[str]], field: str, event: dict, amount: int = 1) -> None:
    score[field] += amount
    evidence[field].append(event["event_id"])
    evidence[field].extend(event["payload"].get("source_event_ids", []))


def _process_mission_task_event(score: dict[str, int], evidence: dict[str, list[str]], event: dict) -> None:
    payload = event["payload"]
    if payload.get("status") == "completed":
        _add(score, evidence, "mission_tasks_completed", event)
    if payload.get("status") == "failed":
        _add(score, evidence, "mission_tasks_failed", event)
    if payload.get("reason") == "deadline_missed" or int(payload.get("deadline_minutes_lost", 0) or 0) > 0:
        amount = int(payload.get("deadline_minutes_lost", 0) or 1)
        _add(score, evidence, "deadline_minutes_lost", event, amount)


def _process_telemetry_emitted(score: dict[str, int], evidence: dict[str, list[str]], event: dict) -> None:
    payload = event["payload"]
    ecs = payload.get("ecs", {})
    if (
        payload.get("category") == "service"
        and ecs.get("event.action") == "ticket_created"
        and ecs.get("event.outcome") == "success"
        and ecs.get("badlands.ticket.id")
        and ecs.get("badlands.ticket.status") == "open"
    ):
        _add(score, evidence, "ticket_backlog_count", event)


def _process_defense_harm_event(score: dict[str, int], evidence: dict[str, list[str]], event: dict) -> None:
    payload = event["payload"]
    _add(score, evidence, payload.get("field", "service_downtime_minutes"), event, int(payload.get("minutes", 0)))


def _process_security_impact_event(
    score: dict[str, int],
    evidence: dict[str, list[str]],
    event: dict,
    first_compromise: int | None,
    first_persistence: int | None,
    persistence_end: int | None,
    creds: set[str],
    impacted_hosts: set[str],
    impacted_users: set[str]
) -> tuple[int | None, int | None, int | None]:
    payload = event["payload"]
    kind = payload.get("kind")
    
    if kind == "compromise_active":
        first_compromise = event["timestamp"] if first_compromise is None else first_compromise
        impacted_hosts.add(payload.get("host_ref", ""))
        evidence["attacker_dwell_minutes"].append(event["event_id"])
    elif kind == "persistence_active":
        first_persistence = event["timestamp"] if first_persistence is None else first_persistence
        impacted_hosts.add(payload.get("host_ref", ""))
        evidence["persistence_minutes"].append(event["event_id"])
    elif kind == "persistence_removed":
        persistence_end = event["timestamp"] if persistence_end is None else min(persistence_end, event["timestamp"])
        evidence["persistence_minutes"].append(event["event_id"])
    elif kind == "credential_compromised":
        creds.add(payload.get("user"))
        impacted_users.add(payload.get("user", ""))
        evidence["credentials_compromised_count"].append(event["event_id"])
    elif kind == "lateral_movement":
        _add(score, evidence, "lateral_movement_count", event)
        impacted_hosts.add(payload.get("dst", ""))
    elif kind == "collection":
        _add(score, evidence, "sensitive_files_accessed_count", event)
    elif kind == "exfiltration":
        _add(score, evidence, "exfiltration_units", event, int(payload.get("units", 1)))
    elif kind == "service_disruption":
        _add(score, evidence, "service_disruption_count", event)
    
    return first_compromise, first_persistence, persistence_end


def _is_true_positive_action(action: str, target: str | None, payload: dict, impacted_hosts: set[str], impacted_users: set[str]) -> bool:
    if action == "isolate_host" and target in impacted_hosts:
        return True
    if action == "reset_account" and target in impacted_users:
        return True
    if action == "kill_process" and payload.get("process_ref") == "/tmp/.mission-updater" and payload.get("outcome") == "process terminated":
        return True
    return False


def _is_false_positive_action(action: str, target: str | None, payload: dict, impacted_hosts: set[str], impacted_users: set[str]) -> bool:
    if action in {"isolate_host", "reset_account"} and not _is_true_positive_action(action, target, payload, impacted_hosts, impacted_users):
        return True
    if action == "kill_process" and payload.get("outcome") == "process terminated" and payload.get("process_ref") != "/tmp/.mission-updater":
        return True
    return False


def _process_action_completed(
    score: dict[str, int],
    evidence: dict[str, list[str]],
    event: dict,
    impacted_hosts: set[str],
    impacted_users: set[str],
    containment_time: int | None,
    persistence_end: int | None
) -> tuple[int | None, int | None]:
    payload = event["payload"]
    _add(score, evidence, "action_count", event)
    _add(score, evidence, "analyst_minutes", event, int(payload.get("duration", 0)))
    
    action = payload.get("action")
    target = payload.get("host_id") or payload.get("user_id") or payload.get("target")
    
    true_from_evidence = _is_true_positive_action(action, target, payload, impacted_hosts, impacted_users)
    false_from_evidence = _is_false_positive_action(action, target, payload, impacted_hosts, impacted_users)
    
    if action == "escalate":
        _add(score, evidence, "escalation_count", event)
    
    if true_from_evidence:
        _add(score, evidence, "true_positive_actions", event)
        if action == "isolate_host":
            containment_time = event["timestamp"] if containment_time is None else min(containment_time, event["timestamp"])
            persistence_end = event["timestamp"] if persistence_end is None else min(persistence_end, event["timestamp"])
    elif false_from_evidence:
        _add(score, evidence, "false_positive_actions", event)
    
    return containment_time, persistence_end


def _calculate_aggregate_scores(
    score: dict[str, int],
    evidence: dict[str, list[str]],
    first_compromise: int | None,
    first_persistence: int | None,
    containment_time: int | None,
    persistence_end: int | None,
    creds: set[str],
    end: int
) -> None:
    if first_compromise is not None:
        score["attacker_dwell_minutes"] = max(0, (containment_time or end) - first_compromise)
    if first_persistence is not None:
        score["persistence_minutes"] = max(0, (persistence_end or end) - first_persistence)
    score["credentials_compromised_count"] = len([cred for cred in creds if cred])
    
    score["overall_mission_score"] = (
        score["mission_tasks_completed"] * 10
        - score["mission_tasks_failed"] * 10
        - score["deadline_minutes_lost"]
        - 2 * score["ticket_backlog_count"]
        - score["user_lockout_minutes"]
        - score["host_isolation_minutes"]
        - score["service_downtime_minutes"]
    )
    score["overall_security_score"] = (
        100
        - score["attacker_dwell_minutes"]
        - 10 * score["lateral_movement_count"]
        - 20 * score["sensitive_files_accessed_count"]
        - 5 * score["exfiltration_units"]
        - 10 * score["service_disruption_count"]
    )
    score["overall_defense_quality_score"] = score["true_positive_actions"] * 10 - score["false_positive_actions"] * 10 - score["analyst_minutes"]
    
    for aggregate in ["overall_mission_score", "overall_security_score", "overall_defense_quality_score"]:
        evidence[aggregate] = sorted({eid for ids in evidence.values() for eid in ids})


def derive_scores_with_evidence(events: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, list[str]]]:
    score = {k: 0 for k in FIELDS}
    evidence: dict[str, list[str]] = {k: [] for k in FIELDS}
    first_compromise: int | None = None
    first_persistence: int | None = None
    containment_time: int | None = None
    persistence_end: int | None = None
    creds: set[str] = set()
    impacted_hosts: set[str] = set()
    impacted_users: set[str] = set()
    evidence_events = [ev for ev in events if ev["type"] != "score_snapshot"]

    for event in evidence_events:
        event_type = event["type"]
        
        if event_type == "mission_task_event":
            _process_mission_task_event(score, evidence, event)
        elif event_type == "telemetry_emitted":
            _process_telemetry_emitted(score, evidence, event)
        elif event_type == "defense_harm_event":
            _process_defense_harm_event(score, evidence, event)
        elif event_type == "security_impact_event":
            first_compromise, first_persistence, persistence_end = _process_security_impact_event(
                score, evidence, event, first_compromise, first_persistence, persistence_end,
                creds, impacted_hosts, impacted_users
            )
        elif event_type == "action_completed" and event.get("agent") == "defender":
            containment_time, persistence_end = _process_action_completed(
                score, evidence, event, impacted_hosts, impacted_users,
                containment_time, persistence_end
            )

    end = max((event["timestamp"] for event in evidence_events), default=0)
    _calculate_aggregate_scores(score, evidence, first_compromise, first_persistence,
                                containment_time, persistence_end, creds, end)
    
    return score, evidence


def derive_scores(events: list[dict[str, Any]]) -> dict[str, Any]:
    return derive_scores_with_evidence(events)[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    print(json.dumps(derive_scores(load_trace(args.trace)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()