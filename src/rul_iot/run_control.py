from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


RUNTIME_DIR_NAME = ".runtime"
DEMO_RUNS_DIR_NAME = "demo_runs"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_runtime_dir(project_root: Path) -> Path:
    runtime_dir = project_root / RUNTIME_DIR_NAME / DEMO_RUNS_DIR_NAME
    runtime_dir.mkdir(parents=True, exist_ok=True)
    return runtime_dir


def _normalize_path(control_file: str | Path) -> Path:
    return control_file if isinstance(control_file, Path) else Path(control_file)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    temp_path = path.with_suffix(f"{path.suffix}.tmp")
    temp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temp_path.replace(path)


def create_control_file(project_root: Path, command: str) -> Path:
    control_path = get_runtime_dir(project_root) / f"{uuid4().hex}.json"
    payload = {
        "run_id": None,
        "pid": None,
        "command": command,
        "state": "starting",
        "requested_action": "none",
        "updated_at": utc_now_iso(),
    }
    _atomic_write_json(control_path, payload)
    return control_path


def read_control_state(control_file: str | Path | None) -> dict[str, Any] | None:
    if control_file is None:
        return None

    path = _normalize_path(control_file)
    if not path.exists():
        return None

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(payload, dict):
        return None

    payload["control_file"] = str(path)
    return payload


def update_control_state(control_file: str | Path, **updates: Any) -> dict[str, Any]:
    path = _normalize_path(control_file)
    current = read_control_state(path) or {
        "run_id": None,
        "pid": None,
        "command": "",
        "state": "starting",
        "requested_action": "none",
        "updated_at": utc_now_iso(),
    }
    current.pop("control_file", None)
    current.update(updates)
    current["updated_at"] = utc_now_iso()
    _atomic_write_json(path, current)
    current["control_file"] = str(path)
    return current


def request_action(control_file: str | Path, action: str) -> dict[str, Any]:
    return update_control_state(control_file, requested_action=action)


def wait_for_run_id(
    control_file: str | Path,
    timeout_seconds: float = 3.0,
    poll_interval: float = 0.1,
) -> str | None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        state = read_control_state(control_file)
        if state is not None and state.get("run_id"):
            return str(state["run_id"])
        time.sleep(poll_interval)
    return None


def find_control_file_for_run(project_root: Path, run_id: str) -> Path | None:
    runtime_dir = get_runtime_dir(project_root)
    candidates = sorted(runtime_dir.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    for candidate in candidates:
        state = read_control_state(candidate)
        if state is not None and str(state.get("run_id")) == run_id:
            return candidate
    return None
