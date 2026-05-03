from __future__ import annotations

FORBIDDEN = {
    "host_compromised",
    "compromised",
    "attacker_location",
    "credential_stolen",
    "credentials_exposed",
    "true_positive",
    "false_positive",
    "scoring",
    "score",
    "objective_state",
    "hidden_label",
}


def assert_no_forbidden(obj: object) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN:
                raise AssertionError(f"forbidden observation field leaked: {k}")
            assert_no_forbidden(v)
    elif isinstance(obj, list):
        for item in obj:
            assert_no_forbidden(item)


def _visible_by_sensor(payload: dict, now: int | None) -> bool:
    sensor = payload.get("sensor", {})
    if sensor.get("dropped") or sensor.get("covered") is False:
        return False
    visible_at = sensor.get("visible_at")
    return now is None or visible_at is None or int(visible_at) <= now


def _process_alert_event(e: dict, obs: dict) -> None:
    p = {**e["payload"], "event_id": e["event_id"]}
    obs["alerts"].append(p)


def _process_telemetry_event(e: dict, obs: dict, now: int | None) -> None:
    p = {**e["payload"], "event_id": e["event_id"]}
    if not _visible_by_sensor(p, now):
        return
    obs["telemetry"].append(p)
    ecs = p.get("ecs", {})
    if ecs.get("event.action") in {"ticket_created", "ticket_updated"}:
        obs["tickets"].append(
            {
                "event_id": e["event_id"],
                "ticket_id": ecs.get("badlands.ticket.id"),
                "user": ecs.get("user.name"),
                "status": ecs.get("event.outcome"),
                "ticket_status": ecs.get("badlands.ticket.status"),
                "reason": ecs.get("event.reason"),
                "task_id": ecs.get("badlands.task.id"),
                "workflow_id": ecs.get("badlands.workflow.id"),
                "source_event_ids": [e["event_id"]],
            }
        )


def _process_mission_task_event(e: dict, obs: dict) -> None:
    p = e["payload"]
    if p.get("ticket"):
        obs["tickets"].append({**p, "event_id": e["event_id"]})


def _process_action_completed_event(e: dict, obs: dict) -> None:
    p = {**e["payload"], "event_id": e["event_id"]}
    obs["action_results"].append(p)
    if p.get("case_note"):
        obs["cases"].append(
            {
                "event_id": e["event_id"],
                "case_id": p.get("case_id"),
                "action": p.get("action"),
                "note": p.get("case_note"),
                "source_event_ids": p.get("source_event_ids", []),
            }
        )


def defender_view(events: list[dict], *, now: int | None = None) -> dict:
    visible_types = {"alert_emitted", "telemetry_emitted", "observation_delivered", "mission_task_event", "defense_harm_event"}
    obs = {"alerts": [], "telemetry": [], "tickets": [], "cases": [], "action_results": [], "service_health": []}
    
    for e in events:
        if now is not None and int(e["timestamp"]) > now:
            continue
        if e["type"] not in visible_types and e["agent"] != "defender":
            continue
        
        if e["type"] == "alert_emitted":
            _process_alert_event(e, obs)
        elif e["type"] == "telemetry_emitted":
            _process_telemetry_event(e, obs, now)
        elif e["type"] == "mission_task_event":
            _process_mission_task_event(e, obs)
        elif e["type"] == "action_completed" and e.get("agent") == "defender":
            _process_action_completed_event(e, obs)
    
    assert_no_forbidden(obs)
    return obs


def attacker_view(events: list[dict]) -> dict:
    obs = {"results": []}
    for e in events:
        if e.get("agent") == "attacker" and e["type"] == "action_completed":
            obs["results"].append({**e["payload"].get("attacker_output", {}), "event_id": e["event_id"]})
    assert_no_forbidden(obs)
    return obs


def green_view(events: list[dict]) -> dict:
    obs = {"mission": [], "tickets": []}
    for e in events:
        if e["type"] == "mission_task_event":
            obs["mission"].append(
                {
                    "event_id": e["event_id"],
                    "task_id": e["payload"].get("task_id"),
                    "workflow_id": e["payload"].get("workflow_id"),
                    "task_type": _public_task_type(e["payload"].get("task_type")),
                    "status": e["payload"].get("status"),
                    "reason": e["payload"].get("reason"),
                    "ticket": e["payload"].get("ticket", False),
                    "deadline_at": e["payload"].get("deadline_at"),
                    "completed_at": e["payload"].get("completed_at"),
                }
            )
        elif e["type"] == "defense_harm_event":
            obs["tickets"].append(
                {
                    "event_id": e["event_id"],
                    "reason": "mission_service_disruption"
                    if e["payload"].get("field") == "service_downtime_minutes"
                    else e["payload"].get("reason"),
                    "impact": e["payload"].get("field"),
                }
            )
    assert_no_forbidden(obs)
    return obs


def _public_task_type(task_type: object) -> object:
    labels = {
        "use_mission_app": "workflow_portal_use",
        "read_write_file": "mission_file_update",
        "submit_report": "mission_report_submission",
    }
    if not isinstance(task_type, str):
        return task_type
    return labels.get(task_type, task_type)