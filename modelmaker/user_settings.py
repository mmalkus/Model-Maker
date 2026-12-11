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
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable

SETTINGS_FILE_ENV = "MODELMAKER_SETTINGS_FILE"
# One writer at a time in this process: the API serves requests on a
# thread pool, and two sections saved at once must not lose either change.
_WRITE_LOCK = threading.RLock()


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
    of its own and moved into place, so a reader at the same moment sees
    the old file or the new, never half of one. Raises OSError when the file
    can't be written (a read-only home folder, say)."""
    path = settings_path()
    with _WRITE_LOCK:
        data = read_all()
        data[name] = values
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f"{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(json.dumps(data, indent=2))
            os.replace(tmp, path)
        except BaseException:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise


def update_section(name: str, change: Callable[[dict[str, Any]], dict[str, Any]]) -> dict[str, Any]:
    """Reads one section, has `change` make its new value and writes that,
    all under the write lock, so two updates at once can't lose either.
    Returns the new value; raises OSError as write_section does."""
    with _WRITE_LOCK:
        values = change(read_section(name))
        write_section(name, values)
        return values


def number(value: Any, low: float, high: float | None = None) -> float | None:
    """`value` when it's a number from `low` to `high`, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value < low or (high is not None and value > high):
        return None
    return float(value)


LLM_TIMEOUT_ENV = "MODELMAKER_LLM_TIMEOUT_SECONDS"
# The app's own AI timeout (LLMSettingsStore.from_file keeps it here), so it
# holds for this run even when the file couldn't be written. Unset: read
# the file (a process without the app's store, e.g. a script).
_UNSET: Any = object()
_llm_timeout_in_app: Any = _UNSET


def set_llm_timeout_in_app(seconds: float | None) -> None:
    global _llm_timeout_in_app
    _llm_timeout_in_app = seconds


def llm_timeout_override() -> float | None:
    """The AI timeout the user chose, in seconds -- MODELMAKER_LLM_TIMEOUT_SECONDS,
    else Settings > AI timeout -- or None to use each provider's own."""
    raw = os.environ.get(LLM_TIMEOUT_ENV, "").strip()
    if raw:
        try:
            return float(raw)
        except ValueError:
            pass
    if _llm_timeout_in_app is not _UNSET:
        return _llm_timeout_in_app
    return number(read_section("llm").get("timeout_seconds"), 1)


def llm_timeout(default: float) -> float:
    """How long to wait for an AI response: the user's choice, else `default`."""
    found = llm_timeout_override()
    return default if found is None else found


# Said in the errors a timeout ends in.
LLM_TIMEOUT_HINT = "raise the AI timeout in Settings to wait longer"
