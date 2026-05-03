from __future__ import annotations

import heapq
import json
import random
import tempfile
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import badlands.network.mission_app as mission_app
from badlands.agents.llm import InvalidLLMDecision, LLMDecision
from badlands.core.attacker_actions import ATTACKER_ACTION_DURATIONS
from badlands.core.calibration import calibration_metadata
from badlands.core.defender_actions import DEFENDER_ACTION_DURATIONS
from badlands.core.dependencies import AVAILABLE, DEGRADED, UNAVAILABLE, DependencyGraph, build_dependency_graph, public_dependency_inventory
from badlands.core.observations import defender_view
from badlands.core.scenario import Scenario
from badlands.core.state import WorldState, initial_state
from badlands.core.trace import TraceWriter
from badlands.scoring.replay import derive_scores_with_evidence

# Constants for duplicated literals
ALERT_RULE = "badlands.alert.rule"
ALERT_SEVERITY = "badlands.alert.severity"
ALERT_CONFIDENCE = "badlands.alert.confidence"
SOURCE_HOST = "source.host"
HOST_NAME = "host.name"
DESTINATION_HOST = "destination.host"
IDP_LOGIN_PATH = "/idp/login"
EVENT_CATEGORY = "event.category"
EVENT_ACTION = "event.action"
EVENT_OUTCOME = "event.outcome"
EVENT_REASON = "event.reason"
USER_NAME = "user.name"
PROCESS_NAME = "process.name"
FILE_NAME = "file.name"
FILE_PATH = "file.path"
MISSION_UPDATER_PATH = "/tmp/.mission-updater"


@dataclass(order=True)
class Scheduled:
    at: int
    seq: int
    fn: Callable = field(compare=False)


@dataclass(frozen=True)
class SensorDecision:
    sensor_id: str
    covered: bool
    dropped: bool
    visibility_delay: int
    visible_at: int | None
    alert_delay: int


class MissionDeskEnv:
    def __init__(
        self,
        trace_path: Path,
        seed: int = 1,
        *,
        no_persistence: bool = False,
        no_green: bool = False,
        no_noise: bool = False,
        perfect_sensors: bool = False,
        magic_observations: bool = False,
        service_url: str | None = None,
        user_simulator: Any | None = None,
        scenario: Scenario | Path | str | None = None,
    ):
        self.rng = random.Random(seed)
        self.now = 0
        self.seq = 0
        self.queue: list[Scheduled] = []
        self.trace = TraceWriter(trace_path)
        self.state: WorldState = initial_state(seed, no_persistence=no_persistence, no_green=no_green, scenario=scenario)
        self.scenario = self.state.scenario
        if self.scenario is None:
            raise ValueError("MissionDeskEnv requires a loaded scenario")
        self.no_persistence = no_persistence
        self.no_green = no_green
        self.no_noise = no_noise
        self.perfect_sensors = perfect_sensors
        self.magic_observations = magic_observations
        self.run_id = f"run-{seed}-{trace_path.stem}"
        self.service_url = service_url.rstrip("/") if service_url else None
        self._local_service: ThreadingHTTPServer | None = None
        self._local_service_thread: threading.Thread | None = None
        self._local_service_root: tempfile.TemporaryDirectory[str] | None = None
        self.ingested_service_events: set[str] = set()
        self.idp_sessions: dict[str, str] = {}
        self.user_simulator = user_simulator
        self.dependency_graph: DependencyGraph = build_dependency_graph(self.scenario)
        self.dependency_states = self.dependency_graph.effective_states()
        self._ensure_identity_service()
        self.trace.emit(
            "state_transition",
            0,
            {"kind": "environment_started", "seed": seed, "scenario_id": self.scenario.scenario_id, "hosts": list(self.state.hosts)},
        )
        self._emit_dependency_snapshot("environment_started")
        for host_id in self.scenario.attacker.get("initial_compromised_hosts", []):
            self.trace.emit("security_impact_event", 0, {"kind": "compromise_active", "host_ref": host_id})
        if not no_green:
            for i, t in enumerate(self.scenario.green_task_schedule):
                self.schedule(t, lambda i=i: self.green_task(i))
        if not no_noise and not no_green:
            self._schedule_benign_noise()

    def _ensure_identity_service(self) -> None:
        if self.service_url is None:
            self._local_service_root = tempfile.TemporaryDirectory(prefix="badlands-idp-")
            mission_app.ROOT = Path(self._local_service_root.name)
            mission_app.LOG = mission_app.ROOT / "telemetry.jsonl"
            mission_app.FILES = mission_app.ROOT / "files"
            mission_app.TICKETS = mission_app.ROOT / "tickets.jsonl"
            mission_app.STATE = mission_app.ROOT / "state.json"
            mission_app.ROOT.mkdir(exist_ok=True)
            mission_app.FILES.mkdir(exist_ok=True)
            self._local_service = ThreadingHTTPServer(("127.0.0.1", 0), mission_app.Handler)
            self._local_service_thread = threading.Thread(
                target=self._local_service.serve_forever,
                daemon=True,
            )
            self._local_service_thread.start()
            self.service_url = f"http://127.0.0.1:{self._local_service.server_port}"
        self._service_post(
            "/admin/reset_state",
            {
                "users": sorted(self.scenario.user_ids),
                "user_roles": {user["user_id"]: user.get("role", "mission_analyst") for user in self.scenario.users},
                "files": self._scenario_files(),
                "workflow_tasks": self.scenario.workflow_tasks,
                "service_profiles": self.scenario.mission.get("service_profiles", {}),
                "service_states": self.dependency_graph.service_states(),
            },
            user="system",
        )
        self.ingest_service_logs()

    def _scenario_files(self) -> dict[str, str]:
        files: dict[str, str] = {}
        for host in self.scenario.hosts:
            files.update({str(name): str(content) for name, content in host.get("files", {}).items()})
        return files

    def _emit_dependency_snapshot(self, reason: str) -> None:
        for node_id, status in sorted(self.dependency_states.items()):
            node = self.dependency_graph.nodes[node_id]
            self.trace.emit(
                "dependency_state_changed",
                self.now,
                {
                    "node_id": node_id,
                    "kind": node.kind,
                    "ref": node.ref,
                    "previous_status": None,
                    "status": status,
                    "reason": reason,
                    "source_event_ids": [],
                },
            )

    def _set_dependency_state(
        self,
        node_id: str,
        status: str,
        reason: str,
        *,
        parent: str | None = None,
        agent: str | None = None,
    ) -> list[str]:
        previous = self.dependency_states
        self.dependency_graph.set_state(node_id, status)
        current = self.dependency_graph.effective_states()
        changed: list[str] = []
        parent_ids = [parent] if parent else []
        for changed_node_id in sorted(current):
            if previous.get(changed_node_id) == current[changed_node_id]:
                continue
            node = self.dependency_graph.nodes[changed_node_id]
            payload = {
                "node_id": changed_node_id,
                "kind": node.kind,
                "ref": node.ref,
                "previous_status": previous.get(changed_node_id, AVAILABLE),
                "status": current[changed_node_id],
                "reason": reason,
                "source_node_id": node_id,
                "source_event_ids": parent_ids,
            }
            eid = self.trace.emit("dependency_state_changed", self.now, payload, agent=agent, parents=parent_ids)
            changed.append(eid)
            if node.kind == "service":
                self._sync_service_state(node.ref, current[changed_node_id], reason, eid)
                if current[changed_node_id] in {DEGRADED, UNAVAILABLE}:
                    minutes = 5 if current[changed_node_id] == DEGRADED else 10
                    self.trace.emit(
                        "defense_harm_event",
                        self.now,
                        {
                            "field": "service_downtime_minutes",
                            "minutes": minutes,
                            "service": node.ref,
                            "reason": reason,
                            "dependency_status": current[changed_node_id],
                            "source_event_ids": [eid],
                        },
                        agent=agent,
                        parents=[eid],
                    )
                    if agent == "attacker":
                        self.trace.emit(
                            "security_impact_event",
                            self.now,
                            {
                                "kind": "service_disruption",
                                "service": node.ref,
                                "status": current[changed_node_id],
                                "reason": reason,
                                "source_event_ids": [eid],
                            },
                            agent=agent,
                            parents=[eid],
                        )
        self.dependency_states = current
        return changed

    def _sync_service_state(self, service: str, status: str, reason: str, source_event_id: str) -> None:
        self._service_post_json(
            "/admin/service_state",
            {"service": service, "status": status, "source": source_event_id, "host": "dependency-controller", "reason": reason},
            user="system",
        )
        self.ingest_service_logs()

    def _host_node(self, host_id: str) -> str:
        return f"host:{host_id}"

    def _service_node(self, service_id: str) -> str:
        return f"service:{service_id}"

    def schedule(self, delay: int, fn: Callable) -> None:
        self.seq += 1
        heapq.heappush(self.queue, Scheduled(self.now + delay, self.seq, fn))

    def run(self, until: int = 60) -> dict:
        while self.queue and self.queue[0].at <= until:
            item = heapq.heappop(self.queue)
            self.now = item.at
            item.fn()
        self.now = until
        score, evidence = derive_scores_with_evidence(self.trace.events)
        self.trace.emit("score_snapshot", self.now, {**score, "evidence": evidence})
        return score

    def telemetry(self, category: str, data: dict, *, parents: list[str] | None = None) -> str:
        sensor = self._sensor_decision(category)
        payload = {"category": category, "ecs": data, "sensor": self._sensor_payload(sensor)}
        eid = self.trace.emit("telemetry_emitted", self.now, payload, parents=parents)
        self.state.telemetry.append(payload)
        alert_rule = str(data.get(ALERT_RULE, category))
        if category in {"credential_access", "persistence", "lateral_movement"} or data.get(ALERT_RULE):
            if sensor.covered and not sensor.dropped:
                delay = sensor.visibility_delay + sensor.alert_delay
                self.schedule(delay, lambda eid=eid, rule=alert_rule, data=data: self.alert(rule, data, [eid]))
        return eid

    def alert(self, rule: str, data: dict, parents: list[str]) -> None:
        payload = {
            "rule_id": f"badlands.{rule}",
            "severity": data.get(ALERT_SEVERITY, "high"),
            "confidence": float(data.get(ALERT_CONFIDENCE, 0.72)),
            "source_event_ids": parents,
            "affected": {key: value for key, value in data.items() if not key.startswith("badlands.alert.")},
            "attck": ["TA0006" if rule == "credential_access" else "TA0003"],
        }
        self.state.alerts.append(payload)
        self.trace.emit("alert_emitted", self.now, payload, parents=parents)

    def defender_observation(self) -> dict[str, Any]:
        obs = defender_view(self.trace.events, now=self.now)
        obs["inventory"] = [
            {"host_id": h.host_id, "role": h.role, "owner": h.owner, "criticality": h.criticality, "isolated": h.isolated}
            for h in self.state.hosts.values()
        ]
        obs["service_inventory"] = public_dependency_inventory(self.dependency_graph)
        obs["sensor_status"] = self._public_sensor_status()
        return obs

    def _sensor_decision(self, category: str) -> SensorDecision:
        profile = self._sensor_profile(category)
        sensor_id = str(profile.get("sensor_id", f"badlands-{category}-sensor"))
        if self.perfect_sensors:
            return SensorDecision(sensor_id, True, False, 0, self.now, 0)
        coverage = float(profile.get("coverage", 1.0))
        drop_rate = float(profile.get("drop_rate", 0.0))
        delay = int(profile.get("delay", 0))
        alert_delay = int(profile.get("alert_delay", 2))
        covered = self.rng.random() <= coverage
        dropped = covered and self.rng.random() < drop_rate
        return SensorDecision(
            sensor_id=sensor_id,
            covered=covered,
            dropped=dropped,
            visibility_delay=delay,
            visible_at=self.now + delay if covered and not dropped else None,
            alert_delay=alert_delay,
        )

    def _sensor_payload(self, sensor: SensorDecision) -> dict[str, Any]:
        return {
            "sensor_id": sensor.sensor_id,
            "covered": sensor.covered,
            "dropped": sensor.dropped,
            "visibility_delay": sensor.visibility_delay,
            "visible_at": sensor.visible_at,
            "alert_delay": sensor.alert_delay,
            "mode": "perfect" if self.perfect_sensors else "scenario",
        }

    def _sensor_profile(self, category: str) -> dict[str, Any]:
        model = self.scenario.sensor_model or {}
        default = dict(model.get("default", {}))
        category_profile = dict(model.get("categories", {}).get(category, {}))
        return {**default, **category_profile}

    def _public_sensor_status(self) -> dict[str, Any]:
        model = self.scenario.sensor_model or {}
        categories = model.get("categories", {})
        return {
            "mode": "perfect" if self.perfect_sensors else "scenario",
            "categories": {
                name: {
                    "sensor_id": profile.get("sensor_id", f"badlands-{name}-sensor"),
                    "coverage": 1.0 if self.perfect_sensors else profile.get("coverage", model.get("default", {}).get("coverage", 1.0)),
                    "drop_rate": 0.0 if self.perfect_sensors else profile.get("drop_rate", model.get("default", {}).get("drop_rate", 0.0)),
                    "delay": 0 if self.perfect_sensors else profile.get("delay", model.get("default", {}).get("delay", 0)),
                }
                for name, profile in sorted(categories.items())
            },
        }

    def _visible_telemetry(self, *, host: str | None = None, category: str | None = None) -> list[dict[str, Any]]:
        visible: list[dict[str, Any]] = []
        for item in self.state.telemetry:
            sensor = item.get("sensor", {})
            if sensor.get("dropped") or sensor.get("covered") is False:
                continue
            if sensor.get("visible_at") is not None and int(sensor["visible_at"]) > self.now:
                continue
            if category is not None and item.get("category") != category:
                continue
            ecs = item.get("ecs", {})
            if host is not None and host not in {ecs.get(HOST_NAME), ecs.get(SOURCE_HOST), ecs.get(DESTINATION_HOST)}:
                continue
            visible.append(item)
        return visible

    def _schedule_benign_noise(self) -> None:
        for idx, item in enumerate(self.scenario.benign_noise.get("events", [])):
            delay = int(item.get("at", 0))
            self.schedule(delay, lambda idx=idx, item=item: self._emit_benign_noise(idx, item))

    def _emit_benign_noise(self, idx: int, item: dict[str, Any]) -> None:
        kind = str(item["kind"])
        user = str(item.get("user", "alice"))
        host = str(item.get("host", self.state.users.get(user, next(iter(self.state.users.values()))).host_id))
        noise_id = f"noise-{idx:03d}-{kind}"
        parent = self.trace.emit(
            "state_transition",
            self.now,
            {
                "kind": "benign_noise_scheduled",
                "noise_id": noise_id,
                "noise_kind": kind,
                "source": item.get("source", "scenario.benign_noise"),
            },
            agent="green",
        )
        
        if kind == "unusual_login":
            self._emit_unusual_login(user, host, parent)
        elif kind == "failed_auth_burst":
            self._emit_failed_auth_burst(user, host, item, parent)
        elif kind == "noisy_script":
            self._emit_noisy_script(user, host, item, parent)
        elif kind == "file_access_burst":
            self._emit_file_access_burst(user, host, item, parent)
        elif kind == "service_health_blip":
            self._emit_service_health_blip(item, idx, parent)
        elif kind == "ticket_spike":
            self._emit_ticket_spike(user, host, item, idx, parent)
        else:
            raise ValueError(f"unknown benign noise kind {kind}")

    def _emit_unusual_login(self, user: str, host: str, parent: str) -> None:
        login = self._idp_post(IDP_LOGIN_PATH, {"user": user, "host": host, "password": f"{user}-pw"}, user=user)
        self.telemetry(
            "auth_anomaly",
            {
                EVENT_CATEGORY: "authentication",
                EVENT_ACTION: "user_login",
                EVENT_OUTCOME: "success",
                EVENT_REASON: "unusual_source_host",
                USER_NAME: user,
                SOURCE_HOST: host,
                ALERT_RULE: "credential_access",
                ALERT_SEVERITY: "medium",
                ALERT_CONFIDENCE: 0.41,
            },
            parents=[parent, *login[2]],
        )

    def _emit_failed_auth_burst(self, user: str, host: str, item: dict[str, Any], parent: str) -> None:
        events: list[str] = []
        for _ in range(int(item.get("attempts", 2))):
            _, _, attempt_events = self._idp_post(IDP_LOGIN_PATH, {"user": user, "host": host, "password": "wrong-password"}, user=user)
            events.extend(attempt_events)
        self.telemetry(
            "credential_access",
            {
                EVENT_CATEGORY: "authentication",
                EVENT_ACTION: "user_login",
                EVENT_OUTCOME: "failure",
                EVENT_REASON: "bad_password_burst",
                USER_NAME: user,
                SOURCE_HOST: host,
                ALERT_SEVERITY: "medium",
                ALERT_CONFIDENCE: 0.46,
            },
            parents=[parent, *events],
        )

    def _emit_noisy_script(self, user: str, host: str, item: dict[str, Any], parent: str) -> None:
        process_name = str(item.get("process", "mission-cache-refresh"))
        if host in self.state.hosts and process_name not in self.state.hosts[host].processes:
            self.state.hosts[host].processes.append(process_name)
        self.telemetry(
            "persistence",
            {
                EVENT_CATEGORY: "process",
                EVENT_ACTION: "start",
                PROCESS_NAME: process_name,
                "process.command_line": str(item.get("command_line", "mission-cache-refresh --sync")),
                HOST_NAME: host,
                USER_NAME: user,
                ALERT_SEVERITY: "medium",
                ALERT_CONFIDENCE: 0.38,
            },
            parents=[parent],
        )

    def _emit_file_access_burst(self, user: str, host: str, item: dict[str, Any], parent: str) -> None:
        self.telemetry(
            "file",
            {
                EVENT_CATEGORY: "file",
                EVENT_ACTION: "read",
                FILE_NAME: str(item.get("file", self.scenario.attacker["collection_target"])),
                FILE_PATH: f"/share/{item.get('file', self.scenario.attacker['collection_target'])}",
                "event.count": int(item.get("count", 5)),
                HOST_NAME: host,
                USER_NAME: user,
                ALERT_RULE: "collection",
                ALERT_SEVERITY: "medium",
                ALERT_CONFIDENCE: 0.44,
            },
            parents=[parent],
        )

    def _emit_service_health_blip(self, item: dict[str, Any], idx: int, parent: str) -> None:
        service = str(item.get("service", self.scenario.mission_service_id))
        changed = self._set_dependency_state(
            self._service_node(service),
            DEGRADED,
            "benign_service_health_blip",
            parent=parent,
            agent="green",
        )
        self.telemetry(
            "service_health",
            {
                EVENT_CATEGORY: "service",
                EVENT_ACTION: "health_check",
                EVENT_OUTCOME: "failure",
                EVENT_REASON: "transient_degraded",
                "service.name": service,
                ALERT_RULE: "service_health",
                ALERT_SEVERITY: "low",
                ALERT_CONFIDENCE: 0.35,
            },
            parents=[parent, *changed],
        )
        self.schedule(int(item.get("duration", 2)), lambda service=service, parent=parent: self._set_dependency_state(self._service_node(service), AVAILABLE, "benign_service_health_recovered", parent=parent, agent="green"))

    def _emit_ticket_spike(self, user: str, host: str, item: dict[str, Any], idx: int, parent: str) -> None:
        events: list[str] = []
        for n in range(int(item.get("count", 2))):
            ticket = self._create_ticket(user=user, host=host, task_id=f"mission-support-{idx:03d}-{n}", reason=str(item.get("reason", "intermittent_latency")))
            events.extend(ticket["events"])
        self.telemetry(
            "service",
            {
                EVENT_CATEGORY: "service",
                EVENT_ACTION: "ticket_created",
                EVENT_OUTCOME: "success",
                EVENT_REASON: str(item.get("reason", "intermittent_latency")),
                USER_NAME: user,
                SOURCE_HOST: host,
                "destination.service": "ticket",
                ALERT_RULE: "ticket_spike",
                ALERT_SEVERITY: "low",
                ALERT_CONFIDENCE: 0.34,
            },
            parents=[parent, *events],
        )

    def request(
        self,
        agent: str,
        action: str,
        params: dict,
        duration: int,
        complete: Callable[[str], None],
        *,
        parents: list[str] | None = None,
    ) -> str:
        req = self.trace.emit("action_requested", self.now, {"action": action, "params": params}, agent=agent, parents=parents)
        start = self.trace.emit(
            "action_started",
            self.now,
            {
                "action": action,
                "duration": duration,
                "calibration": calibration_metadata(action, applied_duration=duration),
            },
            agent=agent,
            parents=[req],
        )
        self.schedule(duration, lambda: complete(start))
        return start

    def _emit_llm_decision(self, role: str, observation: dict[str, Any], decision: LLMDecision) -> str:
        return self.trace.emit(
            "llm_decision",
            self.now,
            decision.trace_payload(role, observation),
            agent=role,
            parents=decision.evidence_ids,
        )

    def _emit_invalid_llm(self, role: str, exc: InvalidLLMDecision, observation: dict[str, Any]) -> None:
        self.trace.emit(
            "llm_decision_invalid",
            self.now,
            {"role": role, "raw_decision": exc.raw, "reason": exc.reason, "observation": observation},
            agent=role,
        )

    def green_task(
        self,
        i: int,
        *,
        selected_action: str | None = None,
        selected_parameters: dict[str, Any] | None = None,
        decision_event_id: str | None = None,
    ) -> None:
        mission_service = self.scenario.mission_service_id
        mission_host = self.scenario.service_host(mission_service)
        task = self._green_workflow_task(i, selected_parameters or {})
        mission_file = self._task_file(task)
        required_role = str(task.get("required_role", "mission_analyst"))
        users = [user_id for user_id, user in self.state.users.items() if user.role == required_role] or list(self.state.users)
        weights = [self.state.auth_affinities[u].logons for u in users]
        user = self.rng.choices(users, weights=weights, k=1)[0]
        host = self.state.users[user].host_id
        decision_action = selected_action or str(task.get("requested_action", task.get("task_type", "use_mission_app")))
        action_parent: str | None = None
        
        if selected_action is not None:
            action_parent = self._start_green_action(
                selected_action,
                selected_parameters or {},
                decision_event_id=decision_event_id,
            )
        
        if selected_action is None and self.user_simulator is not None:
            decision_action = self._get_user_simulator_decision(i, user, host, task, action_parent, decision_action)
            if decision_action is None:
                return
        
        if decision_action == "create_ticket":
            self._fail_green_task(i, user, host, "green_created_ticket", [], task=task)
            self._complete_green_action(action_parent, decision_action, True, "ticket_created")
            return
        
        if self.state.hosts[host].isolated or self.state.hosts[mission_host].isolated:
            self._fail_green_task(i, user, host, "defensive_or_service_disruption", [], task=task)
            self._complete_green_action(action_parent, decision_action, False, "defensive_or_service_disruption")
            return
        
        login = self._idp_login(user, host)
        evidence = login["events"]
        if not login["ok"]:
            self._fail_green_task(i, user, host, login["reason"], evidence, task=task)
            self._complete_green_action(action_parent, decision_action, False, login["reason"])
            return
        
        session_id = login["session_id"]
        if mission_service in task.get("required_services", []):
            validate = self._idp_validate(user, host, session_id, mission_service)
            evidence.extend(validate["events"])
            if not validate["ok"]:
                self._fail_green_task(i, user, host, validate["reason"], evidence, task=task)
                self._complete_green_action(action_parent, decision_action, False, validate["reason"])
                return
        
        file_status = self._check_file_access(mission_file, task, decision_action, user, host, session_id, evidence)
        
        status, body, mission_events = self._mission_task(
            task=task,
            user=user,
            host=host,
            session_id=session_id,
        )
        evidence.extend(mission_events)
        
        if file_status >= 400 or status >= 400 or not body.get("ok"):
            self._fail_green_task(
                i,
                user,
                host,
                body.get("reason", "mission_app_auth_failed"),
                evidence,
                task=task,
                service_body=body,
                mission_recorded=True,
            )
            self._complete_green_action(action_parent, decision_action, False, body.get("reason", "mission_app_auth_failed"))
            return
        
        self._complete_green_task_success(task, user, body, evidence, action_parent, decision_action)

    def _get_user_simulator_decision(self, i: int, user: str, host: str, task: dict[str, Any], action_parent: str | None, decision_action: str) -> str | None:
        green_observation = {
            "user": {"user_id": user, "host_id": host, "role": self.state.users[user].role},
            "workflow": {
                "task_id": task["task_id"],