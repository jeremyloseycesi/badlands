from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path("/tmp/badlands_mission")
LOG = ROOT / "telemetry.jsonl"
FILES = ROOT / "files"
TICKETS = ROOT / "tickets.jsonl"
STATE = ROOT / "state.json"

# Constants for duplicated literals
MISSION_TXT = "mission.txt"
EVENT_CATEGORY = "event.category"
EVENT_ACTION = "event.action"
USER_NAME = "user.name"
SERVICE_NAME = "service.name"
FILE_NAME = "file.name"
OK_TRUE_RESPONSE = b'{"ok":true}'
UNKNOWN_USER_RESPONSE = b'{"ok":false,"reason":"unknown_user"}'
BADLANDS_TASK_ID = "badlands.task.id"
BADLANDS_TICKET_ID = "badlands.ticket.id"

DEFAULT_USERS = [
    "alice",
    "bob",
    "carol",
    "dave",
    "erin",
    "frank",
    "grace",
    "heidi",
    "ivan",
    "judy",
    "mallory",
    "oscar",
]


def _state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text())
    return _initial_state()


def _save_state(state: dict) -> None:
    ROOT.mkdir(exist_ok=True)
    STATE.write_text(json.dumps(state, sort_keys=True))


def _initial_state(
    user_ids: list[str] | None = None,
    files: dict[str, str] | None = None,
    *,
    user_roles: dict[str, str] | None = None,
    workflow_tasks: list[dict] | None = None,
    service_profiles: dict[str, dict] | None = None,
) -> dict:
    users = {
        name: {"password": f"{name}-pw", "locked": False, "sessions": [], "role": (user_roles or {}).get(name, "mission_analyst")}
        for name in (user_ids or DEFAULT_USERS)
    }
    return {
        "app_available": True,
        "isolated_hosts": [],
        "users": users,
        "session_counter": 0,
        "files": files or {MISSION_TXT: "mission package"},
        "workflow_tasks": workflow_tasks or [],
        "service_profiles": service_profiles or {},
        "mission_tasks": [],
        "tickets": [],
        "ticket_counter": 0,
        "service_states": {
            "idp": "available",
            "mission_app": "available",
            "file_share": "available",
            "ticket": "available",
            "telemetry": "available",
        },
    }


class Handler(BaseHTTPRequestHandler):
    def _log(self, event: dict) -> None:
        ROOT.mkdir(exist_ok=True)
        FILES.mkdir(exist_ok=True)
        event.setdefault("run_id", self.headers.get("X-Badlands-Run", "default"))
        event.setdefault("@timestamp", time.time())
        is_authentication = event.get(EVENT_CATEGORY) == "authentication"
        event.setdefault("event.dataset", "badlands.idp" if is_authentication else "badlands.service")
        with LOG.open("a") as f:
            f.write(json.dumps(event, sort_keys=True) + "\n")

    def _service_log(
        self,
        *,
        action: str,
        user: str,
        host: str,
        service: str,
        outcome: str,
        reason: str,
        **extra: object,
    ) -> None:
        event = {
            EVENT_CATEGORY: "service",
            EVENT_ACTION: action,
            "event.outcome": outcome,
            "event.reason": reason,
            USER_NAME: user,
            "source.host": host,
            "destination.service": service,
            SERVICE_NAME: service,
        }
        event.update({key: value for key, value in extra.items() if value is not None})
        self._log(event)

    def _json_body(self) -> dict:
        size = int(self.headers.get("Content-Length", "0"))
        if size <= 0:
            return {}
        return json.loads(self.rfile.read(size).decode() or "{}")

    def _service_state(self, state: dict, service: str) -> str:
        return state.get("service_states", {}).get(service, "available")

    def _service_available(self, state: dict, service: str) -> tuple[bool, str]:
        service_state = self._service_state(state, service)
        if service_state == "unavailable":
            return False, "dependency_unavailable"
        if service_state == "degraded":
            return False, "dependency_degraded"
        return True, "available"

    def _service_latency(self, state: dict, service: str) -> int:
        profile = state.get("service_profiles", {}).get(service, {})
        status = self._service_state(state, service)
        key = "degraded_latency" if status == "degraded" else "base_latency"
        return int(profile.get(key, 0))

    def _degraded_mode(self, state: dict, service: str) -> str:
        profile = state.get("service_profiles", {}).get(service, {})
        return str(profile.get("degraded_mode", "fail"))

    def _workflow_task(self, state: dict, task_id: str, fallback: dict) -> dict:
        for task in state.get("workflow_tasks", []):
            if str(task.get("task_id")) == task_id:
                return dict(task)
        return {
            "task_id": task_id,
            "workflow_id": fallback.get("workflow_id", "legacy-mission"),
            "task_type": fallback.get("task_type", "use_mission_app"),
            "requested_action": fallback.get("requested_action", "use_mission_app"),
            "deadline_at": fallback.get("deadline_at", fallback.get("now", 0) + 10),
            "priority": int(fallback.get("priority", 3)),
            "required_role": fallback.get("required_role", "mission_analyst"),
            "required_services": fallback.get("required_services", ["idp", "mission_app", "file_share"]),
            "required_files": [fallback.get("file", MISSION_TXT)],
            "success_outcome": fallback.get("success_outcome", "mission_work_completed"),
            "failure_outcome": fallback.get("failure_outcome", "mission_blocked"),
        }

    def _idp_log(self, *, user: str, host: str, service: str, action: str, outcome: str, reason: str, session_id: str | None = None) -> None:
        event = {
            EVENT_CATEGORY: "authentication",
            EVENT_ACTION: action,
            "event.outcome": outcome,
            "event.reason": reason,
            USER_NAME: user,
            "source.host": host,
            "destination.service": service,
            SERVICE_NAME: service,
        }
        if session_id:
            event["session.id"] = session_id
        self._log(event)

    def _session_ok(self, *, user: str, host: str, service: str, session_id: str) -> tuple[bool, str]:
        state = _state()
        record = state["users"].get(user, {})
        ok = bool(record) and not record.get("locked") and session_id in record.get("sessions", [])
        reason = "valid_session" if ok else ("account_locked" if record.get("locked") else "invalid_session")
        self._idp_log(
            user=user,
            host=host,
            service=service,
            action="session_validate",
            outcome="success" if ok else "failure",
            reason=reason,
            session_id=session_id or None,
        )
        return ok, reason

    def _handle_health_check(self, user: str) -> None:
        state = _state()
        service = "mission_app"
        status = self._service_state(state, service)
        available = state.get("app_available", True) and status == "available"
        self._service_log(
            action="health_check",
            user=user,
            host=self.headers.get("X-Host", "unknown"),
            service=service,
            outcome="success" if available else "failure",
            reason=status,
        )
        self.send_response(200 if available else 503)
        self.end_headers()
        self.wfile.write(b"ok" if available else status.encode())

    def _handle_service_status(self) -> None:
        state = _state()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"service_states": state.get("service_states", {})}).encode())

    def _handle_logs(self) -> None:
        run_id = self.path.split("run_id=")[-1] if "run_id=" in self.path else None
        lines = []
        if LOG.exists():
            for line in LOG.read_text().splitlines():
                if not run_id or f'"run_id": "{run_id}"' in line:
                    lines.append(line)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(("\n".join(lines) + ("\n" if lines else "")).encode())

    def _handle_file_read(self, user: str) -> None:
        session_id = self.headers.get("X-Session", "")
        host = self.headers.get("X-Host", "unknown")
        ok, reason = self._session_ok(user=user, host=host, service="file_share", session_id=session_id)
        state = _state()
        service_ok, service_reason = self._service_available(state, "file_share")
        
        should_check_service = ok and not service_ok
        if should_check_service:
            ok, reason = False, service_reason
        
        if not ok:
            self._service_log(
                action="file_read",
                user=user,
                host=host,
                service="file_share",
                outcome="failure",
                reason=reason,
                **{FILE_NAME: self.path.split("/")[-1]},
            )
            self.send_response(403)
            self.end_headers()
            self.wfile.write(json.dumps({"ok": False, "reason": reason}).encode())
            return
        
        name = self.path.split("/")[-1]
        content = state.get("files", {}).get(name)
        if content is None:
            self._service_log(
                action="file_read",
                user=user,
                host=host,
                service="file_share",
                outcome="failure",
                reason="file_not_found",
                **{FILE_NAME: name},
            )
            self.send_response(404)
            self.end_headers()
            self.wfile.write(json.dumps({"ok": False, "reason": "file_not_found"}).encode())
            return
        
        path = FILES / name
        if not path.exists():
            path.write_text(str(content))
        self._service_log(
            action="file_read",
            user=user,
            host=host,
            service="file_share",
            outcome="success",
            reason="valid_session",
            **{FILE_NAME: name},
        )
        self.send_response(200)
        self.end_headers()
        self.wfile.write(path.read_bytes())

    def _handle_tickets_list(self) -> None:
        state = _state()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"tickets": state.get("tickets", [])}).encode())

    def do_GET(self) -> None:
        user = self.headers.get("X-User", "anonymous")
        self._log(
            {
                EVENT_ACTION: "http_request",
                "url.path": self.path,
                USER_NAME: user,
                "client.address": self.client_address[0],
            }
        )
        if self.path == "/health":
            self._handle_health_check(user)
            return
        if self.path == "/service/status":
            self._handle_service_status()
            return
        if self.path.startswith("/logs"):
            self._handle_logs()
            return
        if self.path.startswith("/file/"):
            self._handle_file_read(user)
            return
        if self.path == "/tickets":
            self._handle_tickets_list()
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"mission desk")

    def _handle_reset_state(self) -> None:
        body = self._json_body()
        ROOT.mkdir(exist_ok=True)
        FILES.mkdir(exist_ok=True)
        state = _initial_state(
            body.get("users"),
            body.get("files"),
            user_roles=body.get("user_roles", {}),
            workflow_tasks=body.get("workflow_tasks", []),
            service_profiles=body.get("service_profiles", {}),
        )
        state["service_states"].update(body.get("service_states", {}))
        _save_state(state)
        LOG.write_text("")
        if TICKETS.exists():
            TICKETS.write_text("")
        self.send_response(200)
        self.end_headers()
        self.wfile.write(OK_TRUE_RESPONSE)

    def _check_mission_task_preconditions(self, body: dict, state: dict, user: str, task: dict) -> tuple[bool, str, list[str], int]:
        required_services = [str(service) for service in task.get("required_services", ["idp", "mission_app", "file_share"])]
        required_files = [str(name) for name in task.get("required_files", [body.get("file", MISSION_TXT)]) if name]
        required_role = str(task.get("required_role", "mission_analyst"))
        user_role = state.get("users", {}).get(user, {}).get("role", "mission_analyst")
        now = int(body.get("now", 0))
        latency = 0
        degraded_services: list[str] = []
        
        if body.get("precondition_failure"):
            return False, str(body["precondition_failure"]), degraded_services, latency
        
        ok, reason = True, "available"
        
        if required_role and user_role != required_role:
            return False, "role_mismatch", degraded_services, latency
        
        for service in required_services:
            service_state = self._service_state(state, service)
            latency += self._service_latency(state, service)
            if service_state == "degraded":
                degraded_services.append(service)
                if self._degraded_mode(state, service) != "latency":
                    return False, "dependency_degraded", degraded_services, latency
            if service_state == "unavailable":
                return False, "dependency_unavailable", degraded_services, latency
        
        if ok and "mission_app" in required_services:
            ok, reason = self._session_ok(user=user, host=body.get("host", "unknown"), service="mission_app", session_id=body.get("session_id", ""))
            if not ok:
                return False, reason, degraded_services, latency
        
        if ok and "mission_app" in required_services and not state.get("app_available", True):
            return False, "service_isolated", degraded_services, latency
        
        missing_file = next((name for name in required_files if name not in state.get("files", {})), None)
        if ok and missing_file:
            return False, "file_not_found", degraded_services, latency
        
        completed_at = now + latency
        deadline_at = int(task.get("deadline_at", now + 10))
        if ok and completed_at > deadline_at:
            return False, "deadline_missed", degraded_services, latency
        
        task_type = str(task.get("task_type", "use_mission_app"))
        if ok and task_type == "read_write_file" and required_files:
            state.setdefault("files", {})[required_files[0]] = f"updated by {user} for {body.get('task_id', '')}"
        
        return True, "available", degraded_services, latency

    def _handle_mission_task(self, user: str) -> None:
        body = self._json_body()
        task_id = body.get("task_id", "")
        host = body.get("host", "unknown")
        file_name = body.get("file", MISSION_TXT)
        state = _state()
        task = self._workflow_task(state, str(task_id), body)
        workflow_id = str(task.get("workflow_id", "legacy-mission"))
        task_type = str(task.get("task_type", "use_mission_app"))
        required_role = str(task.get("required_role", "mission_analyst"))
        user_role = state.get("users", {}).get(user, {}).get("role", "mission_analyst")
        now = int(body.get("now", 0))
        
        ok, reason, degraded_services, latency = self._check_mission_task_preconditions(body, state, user, task)
        
        outcome = "success" if ok else "failure"
        status = 200 if ok else 403
        
        completed_at = now + latency
        deadline_at = int(task.get("deadline_at", now + 10))
        record = {
            "task_id": task_id,
            "workflow_id": workflow_id,
            "task_type": task_type,
            "user": user,
            "host": host,
            "file": file_name,
            "status": "completed" if outcome == "success" else "failed",
            "reason": str(task.get("success_outcome", "mission_work_completed")) if outcome == "success" else reason,
            "latency_minutes": latency,
            "deadline_at": deadline_at,
            "completed_at": completed_at,
            "deadline_missed": outcome == "failure" and reason == "deadline_missed",
            "degraded": bool(degraded_services),
            "degraded_services": degraded_services,
            "priority": int(task.get("priority", 3)),
            "required_role": required_role,
            "user_role": user_role,
        }
        state.setdefault("mission_tasks", []).append(record)
        _save_state(state)
        self._service_log(
            action="mission_task",
            user=user,
            host=host,
            service="mission_app",
            outcome=outcome,
            reason=record["reason"],
            **{
                BADLANDS_TASK_ID: task_id,
                "badlands.workflow.id": workflow_id,
                "badlands.task.type": task_type,
                "badlands.task.priority": record["priority"],
                "badlands.task.deadline_at": deadline_at,
                "badlands.task.completed_at": completed_at,
                "badlands.latency.minutes": latency,
                "badlands.degraded": bool(degraded_services),
                "badlands.degraded.services": degraded_services,
                "badlands.required.role": required_role,
                "badlands.user.role": user_role,
                FILE_NAME: file_name,
            },
        )
        self.send_response(status)
        self.end_headers()
        self.wfile.write(json.dumps({"ok": outcome == "success", **record}).encode())

    def _handle_service_state_change(self, user: str) -> None:
        body = self._json_body()
        state = _state()
        service = str(body.get("service", ""))
        status = str(body.get("status", "available"))
        if status not in {"available", "degraded", "unavailable"}:
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'{"ok":false,"reason":"unknown_status"}')
            return
        state.setdefault("service_states", {})[service] = status
        if service == "mission_app":
            state["app_available"] = status != "unavailable"
        _save_state(state)
        self._service_log(
            action="service_state_changed",
            user=user,
            host=body.get("host", "dependency-controller"),
            service=service,
            outcome="success",
            reason=status,
            **{"badlands.dependency.status": status, "badlands.dependency.source": body.get("source")},
        )
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"ok": True, "service": service, "status": status}).encode())

    def _handle_idp_login(self) -> None:
        body = self._json_body()
        state = _state()
        login_user = body.get("user", "")
        host = body.get("host", "unknown")
        password = body.get("password", "")
        service_ok, service_reason = self._service_available(state, "idp")
        if not service_ok:
            self._idp_log(user=login_user, host=host, service="idp", action="user_login", outcome="failure", reason=service_reason)
            self.send_response(503)
            self.end_headers()
            self.wfile.write(json.dumps({"ok": False, "reason": service_reason}).encode())
            return
        record = state["users"].get(login_user)
        if not record:
            self._idp_log(user=login_user, host=host, service="idp", action="user_login", outcome="failure", reason="unknown_user")
            self.send_response(403)
            self.end_headers()
            self.wfile.write(UNKNOWN_USER_RESPONSE)
            return
        if record.get("locked"):
            self._idp_log(user=login_user, host=host, service="idp", action="user_login", outcome="failure", reason="account_locked")
            self.send_response(423)
            self.end_headers()
            self.wfile.write(b'{"ok":false,"reason":"account_locked"}')
            return
        if password != record.get("password"):
            self._idp_log(user=login_user, host=host, service="idp", action="user_login", outcome="failure", reason="bad_password")
            self.send_response(403)
            self.end_headers()
            self.wfile.write(b'{"ok":false,"reason":"bad_password"}')
            return
        state["session_counter"] = int(state.get("session_counter", 0)) + 1
        session_id = f"sess-{state['session_counter']:06d}"
        record.setdefault("sessions", []).append(session_id)
        _save_state(state)
        self._idp_log(user=login_user, host=host, service="idp", action="user_login", outcome="success", reason="password", session_id=session_id)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"ok": True, "session_id": session_id}).encode())

    def _handle_idp_validate(self) -> None:
        body = self._json_body()
        state = _state()
        login_user = body.get("user", "")
        host = body.get("host", "unknown")
        session_id = body.get("session_id", "")
        service_ok, service_reason = self._service_available(state, "idp")
        if not service_ok:
            self._idp_log(user=login_user, host=host, service=body.get("service", "mission_app"), action="session_validate", outcome="failure", reason=service_reason, session_id=session_id or None)
            self.send_response(503)
            self.end_headers()
            self.wfile.write(json.dumps({"ok": False, "reason": service_reason}).encode())
            return
        record = state["users"].get(login_user, {})
        ok = not record.get("locked") and session_id in record.get("sessions", [])
        reason = "valid_session" if ok else ("account_locked" if record.get("locked") else "invalid_session")
        self._idp_log(user=login_user, host=host, service=body.get("service", "mission_app"), action="session_validate", outcome="success" if ok else "failure", reason=reason, session_id=session_id or None)
        self.send_response(200 if ok else 403)
        self.end_headers()
        self.wfile.write(json.dumps({"ok": ok, "reason": reason}).encode())

    def _handle_idp_reset(self) -> None:
        body = self._json_body()
        state = _state()
        target = body.get("user", "")
        host = body.get("host", "defender")
        if target in state["users"]:
            state["users"][target]["locked"] = True
            state["users"][target]["sessions"] = []
            _save_state(state)
            self._idp_log(user=target, host=host, service="idp", action="account_reset", outcome="success", reason="defender_reset")
            self.send_response(200)
            self.end_headers()
            self.wfile.write(OK_TRUE_RESPONSE)
            return
        self._idp_log(user=target, host=host, service="idp", action="account_reset", outcome="failure", reason="unknown_user")
        self.send_response(404)
        self.end_headers()
        self.wfile.write(UNKNOWN_USER_RESPONSE)

    def _handle_idp_unlock(self) -> None:
        body = self._json_body()
        state = _state()
        target = body.get("user", "")
        host = body.get("host", "defender")
        if target in state["users"]:
            state["users"][target]["locked"] = False
            _save_state(state)
            self._idp_log(
                user=target,
                host=host,
                service="idp",
                action="account_unlock",
                outcome="success",
                reason="defender_rollback",
            )
            self.send_response(200)
            self.end_headers()
            self.wfile.write(OK_TRUE_RESPONSE)
            return
        self._idp_log(
            user=target,
            host=host,
            service="idp",
            action="account_unlock",
            outcome="failure",
            reason="unknown_user",
        )
        self.send_response(404)
        self.end_headers()
        self.wfile.write(UNKNOWN_USER_RESPONSE)

    def _handle_idp_use_credential(self) -> None:
        body = self._json_body()
        state = _state()
        target = body.get("user", "")
        host = body.get("host", "attacker")
        service_ok, service_reason = self._service_available(state, "idp")
        if not service_ok:
            self._idp_log(user=target, host=host, service=body.get("service", "files-1"), action="credential_use", outcome="failure", reason=service_reason)
            self.send_response(503)
            self.end_headers()
            self.wfile.write(json.dumps({"ok": False, "reason": service_reason}).encode())
            return
        record = state["users"].get(target)
        ok = bool(record) and not record.get("locked") and body.get("password") == record.get("password")
        reason = "credential_valid" if ok else ("account_locked" if record and record.get("locked") else "credential_invalid")
        self._idp_log(user=target, host=host, service=body.get("service", "files-1"), action="credential_use", outcome="success" if ok else "failure", reason=reason)
        self.send_response(200 if ok else 403)
        self.end_headers()
        self.wfile.write(json.dumps({"ok": ok, "reason": reason}).encode())

    def _handle_isolate_app(self, user: str) -> None:
        state = _state()
        state["app_available"] = False
        state.setdefault("service_states", {})["mission_app"] = "unavailable"
        _save_state(state)
        self._log({EVENT_ACTION: "service_isolated", SERVICE_NAME: "mission_app", USER_NAME: user})
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"isolated")

    def _handle_restore_app(self, user: str) -> None:
        state = _state()
        state["app_available"] = True
        state.setdefault("service_states", {})["mission_app"] = "available"
        _save_state(state)
        self._log({EVENT_ACTION: "service_restored", SERVICE_NAME: "mission_app", USER_NAME: user})
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"restored")

    def _handle_ticket_create(self, user: str) -> None:
        body = self._json_body()
        ROOT.mkdir(exist_ok=True)
        state = _state()
        service_ok, service_reason = self._service_available(state, "ticket")
        if not service_ok:
            self._service_log(
                action="ticket_created",
                user=user,
                host=body.get("host", "unknown"),
                service="ticket",
                outcome="failure",
                reason=service_reason,
                **{BADLANDS_TASK_ID: body.get("task_id")},
            )
            self.send_response(503)
            self.end_headers()
            self.wfile.write(json.dumps({"ok": False, "reason": service_reason}).encode())
            return
        state["ticket_counter"] = int(state.get("ticket_counter", 0)) + 1
        ticket = {
            "ticket_id": f"ticket-{state['ticket_counter']:06d}",
            "user": user,
            "host": body.get("host", "unknown"),
            "body": body.get("body", ""),
            "status": body.get("status", "open"),