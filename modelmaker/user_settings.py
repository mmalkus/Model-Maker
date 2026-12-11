"""The Settings panel's file: this user's settings on this machine, kept in
~/.modelmaker/settings.json (or the file MODELMAKER_SETTINGS_FILE names)
so they hold across restarts and projects. One JSON object with a section
per part of the panel ("memory", "llm", ...).

Read from the file when needed, not held in memory: block worker processes
read it as well as the app. A missing, unreadable or half-written file
reads as empty, so everything falls back to its default. Secrets (API
keys) are never written here."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

SETTINGS_FILE_ENV = "MODELMAKER_SETTINGS_FILE"


def settings_path() -> Path:
    raw = os.environ.get(SETTINGS_FILE_ENV, "").strip()
    return Path(raw).expanduser() if raw else Path.home() / ".modelmaker" / "settings.json"


def read_all() -> dict[str, Any]:
    try:
        data = json.loads(settings_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def read_section(name: str) -> dict[str, Any]:
    section = read_all().get(name)
    return section if isinstance(section, dict) else {}


def write_section(name: str, values: dict[str, Any]) -> None:
    """Replaces one section, keeping the others. Written to a temporary file
    and moved into place, so a reader at the same moment sees the old file
    or the new, never half of one."""
    path = settings_path()
    data = read_all()
    data[name] = values
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def number(value: Any, low: float, high: float | None = None) -> float | None:
    """`value` when it's a number from `low` to `high`, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value < low or (high is not None and value > high):
        return None
    return float(value)


LLM_TIMEOUT_ENV = "MODELMAKER_LLM_TIMEOUT_SECONDS"


def llm_timeout_override() -> float | None:
    """The AI timeout the user chose, in seconds -- MODELMAKER_LLM_TIMEOUT_SECONDS,
    else Settings > AI timeout -- or None to use each provider's own."""
    raw = os.environ.get(LLM_TIMEOUT_ENV, "").strip()
    if raw:
        try:
            return float(raw)
        except ValueError:
            pass
    return number(read_section("llm").get("timeout_seconds"), 1)


def llm_timeout(default: float) -> float:
    """How long to wait for an AI response: the user's choice, else `default`."""
    found = llm_timeout_override()
    return default if found is None else found


# Said in the errors a timeout ends in.
LLM_TIMEOUT_HINT = "raise the AI timeout in Settings to wait longer"
