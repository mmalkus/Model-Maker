from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# The per-provider fields saved to the settings file (never api_key).
_SAVED_PROVIDER_FIELDS = ("model", "base_url")


@dataclass
class LLMSettingsStore:
    """UI-editable LLM settings for the running server. The app's own store
    (from_file) also keeps them in the Settings file (user_settings.py), so
    the choices hold across restarts -- all but the API keys, which stay in
    memory only; a store made directly (tests, embedding) keeps nothing. Every
    field defaults to "unset" (None/empty): until the Settings panel changes
    something, each provider falls back to its own constructor defaults
    (env vars, then hardcoded constants), exactly as before this store
    existed. Setting a field here overrides that provider's default until
    changed again or the server restarts.

    This includes API keys (per_provider[name]["api_key"]): they live only
    in this process's memory, are never written to disk, and the API layer
    (see api.py's _effective_llm_settings) never echoes a raw key value back
    to the client -- only whether one is currently set and where it came
    from (an explicit override here vs. an environment variable)."""

    active_provider: str | None = None
    per_provider: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Global include-Polars-reference toggle (see DraftContext.include_reference),
    # applied across every provider's draft calls. None = each provider's own default.
    include_reference: bool | None = None
    # The AI builder's two LLMs (see /agent-builder-proposal.md §9.1), each
    # {"provider": ..., "model": ...} with either key optional -- unset
    # means the active provider and that provider's configured model.
    agent_plan: dict[str, Any] = field(default_factory=dict)
    agent_build: dict[str, Any] = field(default_factory=dict)
    # The AI builder's small-context mode (BuildOptions.small_context): a
    # fresh conversation per stage, for models with a small context window.
    agent_small_context: bool = False
    # The AI builder's decision hints (BuildOptions.decision_hints).
    agent_decision_hints: bool = True
    # How long to wait for an AI response, in seconds; None = each
    # provider's own (see user_settings.llm_timeout, which reads it).
    timeout_seconds: float | None = None
    # Whether changes are written to the Settings file.
    persist: bool = field(default=False, repr=False, compare=False)

    @classmethod
    def from_file(cls) -> "LLMSettingsStore":
        """The store the app uses: what the Settings file holds, saved back
        on every change."""
        from ..user_settings import number, read_section

        raw = read_section("llm")
        per_provider: dict[str, dict[str, Any]] = {}
        for name, values in (raw.get("per_provider") or {}).items():
            if isinstance(name, str) and isinstance(values, dict):
                kept = {k: v for k, v in values.items() if k in _SAVED_PROVIDER_FIELDS and isinstance(v, str) and v}
                if kept:
                    per_provider[name] = kept

        def choice(value: Any) -> dict[str, Any]:
            if not isinstance(value, dict):
                return {}
            return {k: v for k, v in value.items() if k in ("provider", "model") and isinstance(v, str) and v}

        active = raw.get("active_provider")
        reference = raw.get("include_reference")
        store = cls(
            active_provider=active if isinstance(active, str) and active else None,
            per_provider=per_provider,
            include_reference=reference if isinstance(reference, bool) else None,
            agent_plan=choice(raw.get("agent_plan")),
            agent_build=choice(raw.get("agent_build")),
            agent_small_context=raw.get("agent_small_context") is True,
            # Saved as "agent_hints": files from when hints were off by
            # default hold an "agent_decision_hints": false nobody chose.
            agent_decision_hints=raw.get("agent_hints") is not False,
            timeout_seconds=number(raw.get("timeout_seconds"), 1),
            persist=True,
        )
        from ..user_settings import set_llm_timeout_in_app

        set_llm_timeout_in_app(store.timeout_seconds)
        return store

    def save(self) -> None:
        """Writes the choices to the Settings file. One that can't be
        written (a read-only home folder, say) leaves them in effect for
        this run only, as before they were saved at all: logged, not
        raised, so changing a setting still works."""
        if not self.persist:
            return
        import logging

        from ..user_settings import write_section

        saved = {}
        for name, values in self.per_provider.items():
            kept = {k: v for k, v in values.items() if k in _SAVED_PROVIDER_FIELDS and isinstance(v, str) and v}
            # Providers a deployment defines ("kind") aren't the user's to keep.
            if kept and not values.get("kind"):
                saved[name] = kept
        try:
            write_section(
                "llm",
                {
                    "active_provider": self.active_provider,
                    "per_provider": saved,
                    "include_reference": self.include_reference,
                    "agent_plan": self.agent_plan,
                    "agent_build": self.agent_build,
                    "agent_small_context": self.agent_small_context,
                    "agent_hints": self.agent_decision_hints,
                    "timeout_seconds": self.timeout_seconds,
                },
            )
        except OSError as e:
            logging.getLogger(__name__).warning("couldn't save the AI settings to %s: %s", e.filename, e)

    def for_provider(self, name: str) -> dict[str, Any]:
        return self.per_provider.get(name, {})

    def update(
        self,
        active_provider: str | None,
        include_reference: bool | None,
        settings: dict[str, dict[str, Any]] | None,
        agent_plan: dict[str, Any] | None = None,
        agent_build: dict[str, Any] | None = None,
        agent_small_context: bool | None = None,
        agent_decision_hints: bool | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        """Applies the changes given (None = leave as is) and saves them.
        A timeout of 0 goes back to each provider's own."""
        self._apply(
            active_provider,
            include_reference,
            settings,
            agent_plan,
            agent_build,
            agent_small_context,
            agent_decision_hints,
        )
        if timeout_seconds is not None:
            self.timeout_seconds = timeout_seconds if timeout_seconds > 0 else None
            if self.persist:
                from ..user_settings import set_llm_timeout_in_app

                set_llm_timeout_in_app(self.timeout_seconds)
        self.save()

    def _apply(
        self,
        active_provider: str | None,
        include_reference: bool | None,
        settings: dict[str, dict[str, Any]] | None,
        agent_plan: dict[str, Any] | None,
        agent_build: dict[str, Any] | None,
        agent_small_context: bool | None,
        agent_decision_hints: bool | None,
    ) -> None:
        if agent_small_context is not None:
            self.agent_small_context = agent_small_context
        if agent_decision_hints is not None:
            self.agent_decision_hints = agent_decision_hints
        if active_provider is not None:
            self.active_provider = active_provider
        if include_reference is not None:
            self.include_reference = include_reference
        for slot, values in ((self.agent_plan, agent_plan), (self.agent_build, agent_build)):
            for key, value in (values or {}).items():
                if value in (None, ""):
                    slot.pop(key, None)
                else:
                    slot[key] = value
        for name, values in (settings or {}).items():
            slot = self.per_provider.setdefault(name, {})
            for key, value in values.items():
                # An explicit null clears a previously-set override (e.g. an
                # emptied text field, or "Remove key") so the provider falls
                # back to its own default (env var / hardcoded constant)
                # instead of being stuck with a stale value.
                if value is None:
                    slot.pop(key, None)
                else:
                    slot[key] = value
