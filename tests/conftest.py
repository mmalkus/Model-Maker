from __future__ import annotations

import os
import sys
from pathlib import Path

# The git tests commit into throwaway repos; don't depend on the machine
# having a git identity configured (a fresh CI runner doesn't).
for _var, _value in {
    "GIT_AUTHOR_NAME": "Model-Maker Tests",
    "GIT_AUTHOR_EMAIL": "tests@example.invalid",
    "GIT_COMMITTER_NAME": "Model-Maker Tests",
    "GIT_COMMITTER_EMAIL": "tests@example.invalid",
}.items():
    os.environ.setdefault(_var, _value)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# A private block cache + recovery snapshot per test process, set before
# modelmaker.session reads it at import. The default (.modelmaker-cache in
# the cwd, i.e. the repo root) is shared by every pytest-xdist worker and by
# the TUI tests' API servers, and a stray recovery.json there makes the next
# server's startup stop on a "restore snapshot?" prompt.
import atexit  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402

_CACHE_DIR = tempfile.mkdtemp(prefix="modelmaker-test-cache-")
os.environ["MODELMAKER_CACHE_DIR"] = _CACHE_DIR
atexit.register(shutil.rmtree, _CACHE_DIR, ignore_errors=True)
# The Settings panel's file (memory_settings.py) -- never the user's own
# ~/.modelmaker/settings.json, whose memory limits would change results.
os.environ["MODELMAKER_SETTINGS_FILE"] = os.path.join(_CACHE_DIR, "settings.json")

# Pre-started block workers (see modelmaker/worker_pool.py) pay off when
# runs come one at a time; across pytest-xdist workers they mostly add
# memory -- a few hundred MB each, times every test process -- and compete
# for the CPU the parallel tests need. Off under xdist, unless set.
if os.environ.get("PYTEST_XDIST_WORKER"):
    os.environ.setdefault("MODELMAKER_WARM_WORKERS", "0")

import modelmaker  # noqa: E402,F401 -- loads every built-in block into BLOCK_REGISTRY

# MODELMAKER_TEST_EXECUTOR=remote: the whole suite with the default executor
# swapped for a RemoteExecutor over a local runner agent (see
# modelmaker/execution/agent.py), so every block run, streaming group,
# stochastic iteration and "Try it" goes through the runner protocol. Opt-in:
# the default run uses LocalExecutor, and the executor tests run against both.
if os.environ.get("MODELMAKER_TEST_EXECUTOR") == "remote":
    from modelmaker import runner as _runner  # noqa: E402
    from modelmaker.execution.remote import RemoteExecutor  # noqa: E402

    _runner.EXECUTOR = RemoteExecutor(local_context=True)
    atexit.register(_runner.EXECUTOR.close)

# The demo dataset isn't committed -- it's generated (fixed seed) by
# modelmaker/demo_data.py. The agent tests read it as a file through Read
# CSV, so write it to sample_data/ before collection, and rewrite it if the
# generator has changed since it was last written.
# The API's run endpoints answer "still running" after RUN_WAIT_SECONDS,
# which a cold block run can exceed on a loaded machine (parallel workers);
# the in-process API tests expect a run's result, so give it longer.
import modelmaker.api  # noqa: E402

modelmaker.api.RUN_WAIT_SECONDS = 120.0

from modelmaker import demo_data  # noqa: E402

_DEMO_CSV = Path(__file__).resolve().parents[1] / "sample_data" / demo_data.FILENAME
with tempfile.TemporaryDirectory() as _tmp:
    _fresh = demo_data.write_csv(Path(_tmp) / demo_data.FILENAME).read_bytes()
if not _DEMO_CSV.is_file() or _DEMO_CSV.read_bytes() != _fresh:
    # Write-then-rename: under pytest-xdist every worker runs this at once,
    # and a plain write would let one worker read another's half-written file.
    _DEMO_CSV.parent.mkdir(parents=True, exist_ok=True)
    _part = _DEMO_CSV.with_name(f"{_DEMO_CSV.name}.{os.getpid()}.part")
    _part.write_bytes(_fresh)
    try:
        os.replace(_part, _DEMO_CSV)
    except PermissionError:
        # Windows: another worker has the (identical) file open mid-replace.
        _part.unlink()


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def block_library_dir(tmp_path, monkeypatch):
    """Every test gets its own empty block library folder (see
    library_store.library_dir) instead of the user's ~/.modelmaker/blocks."""
    path = tmp_path / "block-library"
    monkeypatch.setenv("MODELMAKER_BLOCK_LIBRARY", str(path))
    return path


@pytest.fixture(autouse=True)
def no_block_code_in_this_process(monkeypatch):
    """The API process never executes library block code: only task
    processes do (see block_library.exec_block_source, which already refuses
    here). This also catches a call whose error some caller swallowed --
    any attempt in a test's own process fails that test."""
    from modelmaker import block_library

    attempts: list[str] = []
    real = block_library.exec_block_source

    def spy(source: str, filename: str, module_name: str):
        attempts.append(filename)
        return real(source, filename, module_name)

    monkeypatch.setattr(block_library, "exec_block_source", spy)
    yield attempts
    assert not attempts, f"block code was executed in the test (API) process: {attempts}"


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _private_settings_file(tmp_path_factory, monkeypatch):
    """A settings file per test: the app saves AI choices and memory limits
    there (user_settings.py), and one test's choices mustn't carry into the
    next."""
    from modelmaker import user_settings

    path = tmp_path_factory.mktemp("settings") / "settings.json"
    monkeypatch.setenv("MODELMAKER_SETTINGS_FILE", str(path))
    # The app's in-memory AI timeout too (set at import, by the default
    # workspace's store): each test reads its own file.
    monkeypatch.setattr(user_settings, "_llm_timeout_in_app", user_settings._UNSET)
