"""The Settings panel's saved choices (user_settings.py): AI choices kept
across restarts without API keys, the AI timeout, and the Memory
section's result cache and spare workers."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from modelmaker import memory_settings, user_settings
from modelmaker.llm.settings import LLMSettingsStore


def test_ai_choices_survive_a_restart_but_api_keys_do_not():
    store = LLMSettingsStore.from_file()
    store.update(
        "openai",
        True,
        {"openai": {"model": "gpt-x", "base_url": "http://local:1/v1", "api_key": "sk-secret"}},
        {"provider": "claude_cli", "model": "opus"},
        None,
        True,
        None,
    )
    text = user_settings.settings_path().read_text(encoding="utf-8")
    assert "sk-secret" not in text and "api_key" not in text
    again = LLMSettingsStore.from_file()  # the next start
    assert again.active_provider == "openai" and again.include_reference is True
    assert again.for_provider("openai") == {"model": "gpt-x", "base_url": "http://local:1/v1"}
    assert again.agent_plan == {"provider": "claude_cli", "model": "opus"}
    assert again.agent_small_context is True
    # A store made directly (tests, embedding) writes nothing.
    LLMSettingsStore().update("stub", None, None)
    assert LLMSettingsStore.from_file().active_provider == "openai"


def test_decision_hints_are_on_unless_switched_off_since_they_became_the_default():
    path = user_settings.settings_path()
    LLMSettingsStore.from_file().update("stub", None, None)
    saved = json.loads(path.read_text(encoding="utf-8"))
    # A file from when they were off by default says false without anyone choosing it.
    saved["llm"].pop("agent_hints")
    saved["llm"]["agent_decision_hints"] = False
    path.write_text(json.dumps(saved), encoding="utf-8")
    store = LLMSettingsStore.from_file()
    assert store.agent_decision_hints is True
    store.update(None, None, None, agent_decision_hints=False)
    assert LLMSettingsStore.from_file().agent_decision_hints is False


def test_providers_a_deployment_defines_are_not_saved_as_the_users():
    store = LLMSettingsStore.from_file()
    store.per_provider["corp"] = {"kind": "openai", "model": "m", "base_url": "http://corp"}
    store.update("stub", None, None)
    assert "corp" not in json.loads(user_settings.settings_path().read_text(encoding="utf-8"))["llm"]["per_provider"]


def test_ai_timeout_setting(monkeypatch):
    assert user_settings.llm_timeout(90) == 90
    store = LLMSettingsStore.from_file()
    store.update(None, None, None, timeout_seconds=1200)
    assert user_settings.llm_timeout(90) == 1200
    from modelmaker.llm.openai_provider import OpenAIProvider

    assert OpenAIProvider(model="m", api_key="sk-test").timeout_seconds == 1200
    monkeypatch.setenv(user_settings.LLM_TIMEOUT_ENV, "30")  # the environment wins
    assert user_settings.llm_timeout(90) == 30
    monkeypatch.delenv(user_settings.LLM_TIMEOUT_ENV)
    store.update(None, None, None, timeout_seconds=0)  # back to the provider's own
    assert user_settings.llm_timeout(90) == 90


def test_settings_endpoints_save_timeout_cache_and_workers(monkeypatch):
    from modelmaker import api as api_module, run_worker

    monkeypatch.delenv(user_settings.LLM_TIMEOUT_ENV, raising=False)
    monkeypatch.delenv("MODELMAKER_CACHE_MEMORY_MB", raising=False)
    monkeypatch.delenv("MODELMAKER_WARM_WORKERS", raising=False)
    monkeypatch.setattr(run_worker, "memory_bytes", lambda: (4 * 1024**3, 16 * 1024**3))
    client = TestClient(api_module.app)
    out = client.put("/api/llm/settings", json={"timeout_seconds": 600}).json()
    assert out["timeout_seconds"] == 600 and out["timeout_env"] is None
    out = client.get("/api/memory/settings").json()
    assert out["cache_pct"] == 25 and out["cache_bytes"] == 4 * 1024**3 and out["warm_workers"] == 2
    out = client.put("/api/memory/settings", json={"cache_pct": 10, "warm_workers": 0}).json()
    assert out["cache_pct"] == 10 and out["cache_bytes"] == int(1.6 * 1024**3)
    assert out["warm_workers"] == 0 and memory_settings.load().warm_workers == 0
    from modelmaker.worker_pool import pool_size_from_env

    assert pool_size_from_env() == 0
    assert client.put("/api/memory/settings", json={"warm_workers": 40}).status_code == 400


def test_the_result_cache_has_a_memory_limit_on_windows_too(monkeypatch):
    # os.sysconf has no SC_PHYS_PAGES on Windows, so the cache had no limit.
    from modelmaker import cache, run_worker

    monkeypatch.delenv(cache.MEMORY_ENV, raising=False)
    monkeypatch.setattr(run_worker, "memory_bytes", lambda: (None, 16 * 1024**3))
    assert cache.memory_budget_bytes() == 4 * 1024**3
    memory_settings.save(memory_settings.MemorySettings(cache_share=0))
    assert cache.memory_budget_bytes() is None
    monkeypatch.setenv(cache.MEMORY_ENV, "512")
    assert cache.memory_budget_bytes() == 512 * 1024**2


def _unwritable(monkeypatch, tmp_path):
    """A settings path that can't be created: its folder is a file."""
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setenv(user_settings.SETTINGS_FILE_ENV, str(blocker / "settings.json"))


def test_ai_settings_still_change_when_the_file_cant_be_written(monkeypatch, tmp_path, caplog):
    from modelmaker import api as api_module

    monkeypatch.delenv(user_settings.LLM_TIMEOUT_ENV, raising=False)
    store = LLMSettingsStore.from_file()
    _unwritable(monkeypatch, tmp_path)
    store.update("stub", None, None, timeout_seconds=700)  # no exception
    assert store.active_provider == "stub" and user_settings.llm_timeout(90) == 700
    assert "couldn't save the AI settings" in caplog.text
    monkeypatch.setattr(api_module, "_llm_settings", lambda: store)
    client = TestClient(api_module.app)
    assert client.put("/api/llm/settings", json={"timeout_seconds": 800}).status_code == 200
    # Memory settings live only in the file: an error that says so.
    resp = client.put("/api/memory/settings", json={"total_pct": 60})
    assert resp.status_code == 503 and "couldn't save the memory settings" in resp.json()["detail"]
    store.update(None, None, None, timeout_seconds=0)


def test_two_sections_saved_at_once_both_land():
    import threading

    errors: list[BaseException] = []

    def write(section: str) -> None:
        try:
            for i in range(40):
                user_settings.write_section(section, {"i": i})
        except BaseException as e:  # pragma: no cover - the failure being tested for
            errors.append(e)

    threads = [threading.Thread(target=write, args=(name,)) for name in ("a", "b", "c")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    data = user_settings.read_all()
    assert data["a"] == data["b"] == data["c"] == {"i": 39}
    assert not [p for p in user_settings.settings_path().parent.iterdir() if p.suffix == ".tmp"]


def test_a_smaller_cache_budget_frees_memory_at_once(tmp_path):
    import polars as pl

    from modelmaker.cache import CacheStore
    from modelmaker.packet import DataFramePacket

    store = CacheStore(cache_dir=tmp_path, memory_budget=None)
    for key in ("k1", "k2", "k3"):
        df = pl.DataFrame({"a": range(10_000)})
        store.set(key, {"out": DataFramePacket(data=df, schema_meta={})})
    assert len(store._mem) == 3
    store.set_memory_budget(1)
    assert list(store._mem) == ["k3"]  # the newest stays; the rest are on disk
    assert store.get("k1") is not None


def test_memory_updates_at_once_keep_every_change():
    import threading

    fields = ("free_share", "total_share", "cache_share")

    def bump(field: str) -> None:
        for i in range(1, 31):
            memory_settings.update(lambda s, f=field, v=i: setattr(s, f, v / 100))

    threads = [threading.Thread(target=bump, args=(f,)) for f in fields]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    loaded = memory_settings.load()
    assert (loaded.free_share, loaded.total_share, loaded.cache_share) == (0.3, 0.3, 0.3)


def test_a_test_starts_with_no_ai_timeout_from_an_earlier_one(monkeypatch):
    monkeypatch.delenv(user_settings.LLM_TIMEOUT_ENV, raising=False)
    assert user_settings.llm_timeout_override() is None
