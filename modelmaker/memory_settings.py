"""The Settings panel's Memory section (in user_settings' file): how much
memory one block's output may take (run_worker.collect_limit), how much
the result cache keeps in memory (cache.py) and how many spare worker
processes are kept started (worker_pool.py).

Read from the file each time it's needed, not held in memory: the limit is
worked out in the block worker processes as well as the app, and a worker
started before a change still sees it. MODELMAKER_COLLECT_LIMIT_MB,
MODELMAKER_CACHE_MEMORY_MB and MODELMAKER_WARM_WORKERS still override it."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

from .user_settings import number, read_section, settings_path, update_section, write_section

__all__ = ["MemorySettings", "load", "save", "settings_path", "update"]

# Defaults. A block's output may always take FREE_SHARE of the memory
# free when it starts, and up to TOTAL_SHARE of the machine's installed
# memory when the OS can make room by moving idle programs to swap -- but
# never more than the commit share (run_worker.COLLECT_COMMIT_SHARE) of
# what the OS can still hand out, swap included.
DEFAULT_FREE_SHARE = 0.4
DEFAULT_TOTAL_SHARE = 0.5
DEFAULT_CACHE_SHARE = 0.25
DEFAULT_WARM_WORKERS = 2


@dataclass
class MemorySettings:
    # Share (0-1) of the memory free when the block starts.
    free_share: float = DEFAULT_FREE_SHARE
    # Share (0-1) of the machine's installed memory; 0 = don't count it.
    total_share: float = DEFAULT_TOTAL_SHARE
    # A fixed limit in MB in place of the two shares; 0 = no limit at all,
    # None = use the shares.
    limit_mb: int | None = None
    # Share (0-1) of installed memory the app keeps finished blocks'
    # results in before moving the oldest to disk (cache.py); 0 = no limit.
    cache_share: float = 0.25
    # Spare worker processes kept started (worker_pool.py); None = the
    # default. Takes effect when Model-Maker next starts.
    warm_workers: int | None = None


def _share(value: object, default: float) -> float:
    found = number(value, 0, 1)
    return default if found is None else found


def load() -> MemorySettings:
    return _parse(read_section("memory"))


def _parse(raw: dict) -> MemorySettings:
    limit = number(raw.get("limit_mb"), 0)
    cache = number(raw.get("cache_share"), 0, 1)
    warm = number(raw.get("warm_workers"), 0, 16)
    return MemorySettings(
        free_share=_share(raw.get("free_share"), DEFAULT_FREE_SHARE),
        total_share=_share(raw.get("total_share"), DEFAULT_TOTAL_SHARE),
        limit_mb=None if limit is None else int(limit),
        cache_share=DEFAULT_CACHE_SHARE if cache is None else cache,
        warm_workers=None if warm is None else int(warm),
    )


def save(settings: MemorySettings) -> None:
    write_section("memory", asdict(settings))


def update(change: Callable[[MemorySettings], None]) -> MemorySettings:
    """Loads, has `change` edit and saves the settings in one step under
    the file's write lock, so two updates at once can't lose either."""

    def apply(raw: dict) -> dict:
        settings = _parse(raw)
        change(settings)
        return asdict(settings)

    return _parse(update_section("memory", apply))
