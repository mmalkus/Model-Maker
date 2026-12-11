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
