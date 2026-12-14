from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import shutil
import sys
from time import monotonic
import types
from contextlib import contextmanager
from contextvars import ContextVar

from dataclasses import asdict
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Iterator, Literal

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import capabilities, features, gitops, library_store, memory_settings, preflight, project
from .agent.catalogue import TAGS as BLOCK_TAGS
from .user_settings import LLM_TIMEOUT_ENV
from .agent.build import BUILD_LOG_DIRNAME, AgentBuild, BuildOptions, LLMChoice, build_log_dir
from .agent.controller import BuildError
from .agent.loop import AGENT_CAPABLE_PROVIDERS, AgentLoop
from .agent.tools import tools_for_phase
from .blocks.base import BLOCK_REGISTRY
from .compiler import CompileError, compile_graph
from .forms import block_form
from .llm import ColumnInfo, DraftContext, LLM_PROVIDER_REGISTRY, LLMProvider
from .llm import claude_cli_provider as _claude_cli_provider
from .llm import copilot_provider as _copilot_provider
from .llm import gemini_provider as _gemini_provider
from .llm import lmstudio_provider as _lmstudio_provider
from .llm import openai_provider as _openai_provider
from .llm.redact import column_info_for_llm
from .packet import ColumnRole, DataFramePacket
from .runslot import RunBusy, RunFailed
from .session import ProjectSession, wire_is_valid
from .workspace import API_KEY_ENV_VARS as _API_KEY_ENV_VARS
from .workspace import Workspace

try:
    from .llm import anthropic_provider as _anthropic_provider
except ImportError:
    _anthropic_provider = None

# Load a local .env file (if present) into the process environment before
# anything reads provider API keys/config from os.environ -- lets
# ANTHROPIC_API_KEY etc. live in a gitignored .env instead of being
# exported by hand or typed into Settings every run. A missing .env is not
# an error; existing environment variables always take precedence.
from dotenv import load_dotenv  # noqa: E402

load_dotenv()

app = FastAPI(title="Model-Maker API")
# CORS and the optional auth token are registered at the end of this module,
# after every other middleware, so they wrap them (see _cors_kwargs).

# Where Save/Load default to when no project path is already known (see
# Toolbar.tsx) -- a subdirectory next to wherever the server runs. Not
# created at import time (nothing should touch the filesystem just from
# importing this module, e.g. under test) -- see project_default_dir below,
# which creates it on first request instead. The default workspace's; any
# other workspace brings its own (Workspace.projects_dir).
DEFAULT_PROJECTS_DIR = Path(os.environ.get("MODELMAKER_PROJECTS_DIR", "./projects")).expanduser().resolve()

# ---- workspaces ----------------------------------------------------------
#
# Everything per-user -- the open project, the run slot, the AI builder,
# the LLM settings and the env vars set from the UI -- lives in a
# Workspace (see workspace.py), and every route works on the workspace of
# its request: current_workspace(). The local app has exactly one, this
# default; an application embedding this API can host several in one
# process by installing a resolver (set_workspace_resolver) that picks the
# workspace from the request -- by a header, a path prefix, a session
# cookie: this module doesn't care how.

DEFAULT_WORKSPACE = Workspace("default", projects_dir=DEFAULT_PROJECTS_DIR)

WorkspaceResolver = Callable[[Request], Workspace]
_resolver: WorkspaceResolver | None = None

# The request being handled, set by _WorkspaceScope for each HTTP request:
# {"scope": its ASGI scope, "workspace": the resolved one, once asked}.
# Resolution is lazy -- only routes that touch per-user state pay for it,
# so /api/health and static files never call the resolver. A dict shared by
# reference, so resolving on a threadpool thread (sync routes run there,
# with a copy of this context) caches it for the rest of the request.
_REQUEST: ContextVar[dict[str, Any] | None] = ContextVar("modelmaker_request", default=None)


def set_workspace_resolver(resolver: WorkspaceResolver | None) -> None:
    """Install the function that picks each request's workspace -- the one
    hook an embedding application needs to host several users in one
    process. It's called at most once per request, the first time a route
    (or the AI-build canvas lock) needs the workspace, with the Starlette
    Request (headers, URL, cookies; the body isn't read, and path params
    aren't parsed yet), on whatever thread asked -- so it must be
    thread-safe. It returns a Workspace, or raises HTTPException (e.g. 401
    or 404) to refuse the request. None restores the default: every
    request gets DEFAULT_WORKSPACE.

    One request the resolver must route without the embedder's own
    credentials: the claude CLI agent's MCP bridge (/api/agent/mcp/...)
    calls back to the address the build was started from
    (Workspace.agent_callback_url) carrying only its X-Agent-Token header.
    A path-prefix scheme gets this for free; a header-based one can match
    that token against its workspaces' `agent.token`."""
    global _resolver
    _resolver = resolver


def current_workspace() -> Workspace:
    """The workspace the current request works on -- or, outside any
    request (a test calling a helper directly, a script), the one bound by
    workspace_context(), else DEFAULT_WORKSPACE.

    Background threads don't inherit this: a route that hands work to
    another thread (a run, an AI build) binds the workspace's objects
    first, so the thread never has to ask."""
    holder = _REQUEST.get()
    if holder is None:
        return DEFAULT_WORKSPACE
    ws = holder.get("workspace")
    if ws is None:
        resolver = _resolver
        ws = DEFAULT_WORKSPACE if resolver is None else resolver(Request(holder["scope"]))
        if not isinstance(ws, Workspace):
            raise TypeError(f"the workspace resolver returned {type(ws).__name__}, not a Workspace")
        holder["workspace"] = ws
    return ws


# The block library folder and git's environment follow the workspace too
# (Workspace.library_dir / git_env; None keeps the process-wide default).
library_store.set_library_dir_resolver(lambda: current_workspace().library_dir)
gitops.set_env_resolver(lambda: current_workspace().git_env)
# So does what its blocks may reach (filesystem, datasets, sources, exports):
# the palette, the AI catalogue and placement all ask capabilities.granted().
capabilities.set_resolver(lambda: current_workspace().capabilities)


def _confined(raw: str | os.PathLike[str] | None) -> Path | None:
    """`raw` as an absolute, resolved path -- refused with a 403 when the
    request's workspace has a `root` and the path (symlinks followed) leaves
    it. Relative paths count from that root (else from the cwd). With a
    root, an absolute path is a workspace path as _shown() writes it ("/" is
    the root), unless it already lies inside the root (a server-side path).
    None stays None."""
    if raw is None:
        return None
    root = current_workspace().root
    path = Path(raw).expanduser()
    if root is not None:
        if not path.is_absolute():
            path = root / path
        elif not path.is_relative_to(root):
            path = root / path.relative_to(path.anchor)
    path = path.resolve()
    if root is not None and not path.is_relative_to(root):
        raise HTTPException(403, "that path is outside your workspace")
    return path


def _shown(path: Path | str | None) -> str | None:
    """A server path as the client sees it (Workspace.shown)."""
    return current_workspace().shown(path)


def _scrubbed(message: str) -> str:
    """An error message without the workspace root's server path."""
    return current_workspace().scrubbed(message)


def _check_project_links(folder: Path) -> None:
    """With a workspace root: refuse a project folder holding a symlink that
    leads outside it (one can arrive with a git pull), since loading and
    saving read and write files inside the folder."""
    root = current_workspace().root
    if root is None or not folder.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(folder):
        if ".git" in dirnames:
            dirnames.remove(".git")
        for name in [*dirnames, *filenames]:
            entry = Path(dirpath) / name
            if entry.is_symlink() and not entry.resolve().is_relative_to(root):
                raise HTTPException(403, f"{entry.relative_to(folder)} links outside your workspace")


@contextmanager
def workspace_context(ws: Workspace) -> Iterator[Workspace]:
    """Make current_workspace() return `ws` inside the block, outside of a
    request -- for scripts and tests driving the module's helpers
    directly."""
    token = _REQUEST.set({"scope": None, "workspace": ws})
    try:
        yield ws
    finally:
        _REQUEST.reset(token)


class _WorkspaceScope:
    """ASGI middleware: records the request for current_workspace(). Pure
    ASGI (not @app.middleware) so it adds no task hop of its own."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        token = _REQUEST.set({"scope": scope, "workspace": None})
        try:
            await self.app(scope, receive, send)
        finally:
            _REQUEST.reset(token)


def _session() -> ProjectSession:
    return current_workspace().session


def _llm_settings():
    return current_workspace().llm_settings


def _agent():
    return current_workspace().agent


_ENV_VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


# How long a run endpoint waits for its run before answering "still
# running" -- module-level so the test suite can raise it: a heavily loaded
# test machine can take longer than this for a cold block run.
RUN_WAIT_SECONDS = 20.0


def _start_background_run(fn: Callable[[ProjectSession], Any], wait_seconds: float | None = None) -> Any:
    """Runs fn(session) in the request's workspace's run slot. Returns its
    return value if it finishes within wait_seconds (default
    RUN_WAIT_SECONDS; the common case -- callers that don't care, like the
    single-block run endpoints, can just ignore it and re-read block
    state), else None to mean "still running" (poll GET /api/graph). The
    session is bound here, on the request thread: the run thread can't
    look up the request's workspace itself."""
    ws = current_workspace()
    session = ws.session
    try:
        return ws.run_slot.start_background(
            lambda: fn(session), RUN_WAIT_SECONDS if wait_seconds is None else wait_seconds
        )
    except (RunBusy, RunFailed) as e:
        raise HTTPException(409, str(e))

# Static curated list -- the `claude` CLI has no scriptable "list models"
# command, so this is what the model dropdown offers for the claude_cli
# provider instead of a live query. The aliases come first: the CLI
# resolves each to the newest model of that family the login can run.
CLAUDE_CLI_KNOWN_MODELS = [
    "sonnet",
    "opus",
    "haiku",
    "claude-fable-5-1",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
]

# ---- schemas -----------------------------------------------------------


class BlockCreate(BaseModel):
    # A built-in's id; ignored when `library` is given.
    category: str = ""
    # {"file": ..., "id": ...}: place this library block (it embeds a copy
    # of its definition -- see BlockInstance.definition).
    library: dict[str, str] | None = None
    name: str | None = None
    lane: str | None = None
    x: float = 0
    y: float = 0
    params: dict[str, Any] = {}


class BlockUpdate(BaseModel):
    name: str | None = None
    lane: str | None = None
    position: dict[str, float] | None = None
    params: dict[str, Any] | None = None
    # Column to run this block once per distinct value of, instead of once
    # overall (see BlockInstance.group_by) -- like `lane`, an explicit null
    # in the request body clears it (session.update_block applies it
    # whenever the key is present at all, not only when non-None).
    group_by: str | None = None
    max_workers: int | None = None


class ColumnRoleUpdate(BaseModel):
    column: str
    role: str


class WireCreate(BaseModel):
    from_block: str
    from_port: str
    to_block: str
    to_port: str


class PortNameUpdate(BaseModel):
    port: str
    name: str | None = None


class LaneUpsert(BaseModel):
    id: str
    name: str
    order: int
    height: float | None = None


class PreflightRequest(BaseModel):
    # Which run is about to start: run_all, force_run_all,
    # run_all_streaming, run_block or run_to_here (the last two with
    # block_id).
    mode: Literal["run_all", "force_run_all", "run_all_streaming", "run_block", "run_to_here"]
    block_id: str | None = None


class SampleModeUpdate(BaseModel):
    # None turns sample mode off; an int is the row cap applied to every
    # input block's output (see Runner.sample_rows).
    rows: int | None = None


class LoadRequest(BaseModel):
    # A project *folder* -- valid only if it holds project.PROJECT_FILENAME.
    path: str


class SaveRequest(BaseModel):
    # A project *folder* to save into (created if it doesn't exist yet);
    # None reuses whatever folder the session is already saved to.
    path: str | None = None


class GitRemoteRequest(BaseModel):
    url: str


class GitCommitRequest(BaseModel):
    message: str


class CompileRequest(BaseModel):
    output_blocks: list[str] | None = None
    strict: bool = True
    # Mirrors Runner.run_all_streaming for the compiled script itself (see
    # compile_graph's `stream` param): fuses whatever connected stretch of
    # compatible blocks it safely can into one polars lazy plan per group.
    # Default False keeps every existing "Compile" click's output unchanged.
    stream: bool = False


class DraftRequest(BaseModel):
    instruction: str = ""
    provider: str | None = None


class AnalyzeDataRequest(BaseModel):
    port: str | None = None
    provider: str | None = None
    # Also have the AI propose a role (target, id, feature, ...) for each
    # column that doesn't have one yet, and apply it -- see analyze_data.
    assign_roles: bool = False


class SuggestNamesRequest(BaseModel):
    provider: str | None = None


class ArtifactRename(BaseModel):
    title: str


class LLMSettingsUpdate(BaseModel):
    active_provider: str | None = None
    # Global toggle for including the Polars API reference in the system
    # prompt -- applies across every provider (see DraftContext.include_reference).
    include_reference: bool | None = None
    # Per-provider fields, e.g. {"lmstudio": {"model": "...", "base_url": "..."}}
    # or {"openai": {"model": "...", "base_url": "...", "api_key": "sk-..."}}.
    # Unrecognized keys for a given provider are ignored by get_provider. An
    # explicit null for a field (e.g. {"openai": {"api_key": null}}) clears
    # a previously-set override -- see LLMSettingsStore.update. API keys are
    # write-only: GET/PUT never echo a raw key back, only whether one is set
    # (see _redacted_provider_settings).
    settings: dict[str, dict[str, Any]] | None = None
    # The AI builder's plan and build LLMs: {"provider": ..., "model": ...};
    # a null/empty field resets it to the default (active provider / its model).
    agent_plan: dict[str, Any] | None = None
    agent_build: dict[str, Any] | None = None
    # Each build stage in a fresh conversation (see BuildOptions.small_context).
    agent_small_context: bool | None = None
    # Rule-based next-step hints in run results (see BuildOptions.decision_hints).
    agent_decision_hints: bool | None = None
    # Seconds to wait for an AI response; 0 = each provider's own.
    timeout_seconds: float | None = None


# ---- helpers -------------------------------------------------------------


def _definition_or_none(block):
    try:
        return block.resolve()
    except KeyError:
        return None


def _source_for_block(block) -> str | None:
    """Read-only source of the code the block runs (the function plus any
    helpers it uses), for display."""
    definition = _definition_or_none(block)
    return definition.code if definition is not None else None


def _views_for_block(block) -> dict[str, Any]:
    definition = _definition_or_none(block)
    return definition.views if definition is not None else {}


def _form_for_block(block) -> dict[str, Any] | None:
    """The block's params form (see forms.block_form)."""
    definition = _definition_or_none(block)
    if definition is None:
        return None
    try:
        return block_form(definition)
    except Exception:  # noqa: BLE001 -- a library block whose code doesn't define shows no form
        return None


def _definition_info(block) -> dict[str, Any] | None:
    """Where the block's definition came from and whether it's current --
    drives the inspector's "From library: X v2", "Update to v3" and
    "built-in changed since saved" (see library_updates.status_for)."""
    from .library_updates import status_for

    return status_for(block)


# A display block's node shows at most this much of its table -- enough for
# a results table, small enough to send with every graph poll. The node says
# how many rows and columns there are in all; "view full table" has the rest.
DISPLAY_ROWS = 10
DISPLAY_COLUMNS = 8
DISPLAY_ITEMS = 12
DISPLAY_TEXT = 600


def _display_scalar(v: Any) -> Any:
    """One cell or metric value, made JSON-safe for the graph response:
    NaN/inf (which plain JSON can't carry) become null, anything that isn't
    a plain scalar is shown as text."""
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, (datetime, date, time)):
        return v.isoformat()
    return str(v)


def _display_table(packet: DataFramePacket) -> dict[str, Any]:
    df = packet.data
    columns = df.columns[:DISPLAY_COLUMNS]
    return {
        "kind": "table",
        "columns": [{"name": c, "dtype": str(df.schema[c])} for c in columns],
        "rows": [[_display_scalar(v) for v in row] for row in df.head(DISPLAY_ROWS).select(columns).iter_rows()],
        "row_count": df.height,
        "column_count": df.width,
    }


def _display_out(block_id: str, definition, status: str) -> dict[str, Any] | None:
    """What a display block's canvas node shows (see BlockDefinition.display):
    its last result, small enough to ride along on every graph poll. None
    for any other block, or one with nothing to show yet."""
    if definition is None or not definition.display or status not in ("green", "orange"):
        return None
    st = _session().runner.state.get(block_id)
    entry = _session().runner.cache.get(st.last_successful_key) if st and st.last_successful_key else None
    port = definition.outputs[0].name if definition.outputs else None
    if entry is None or port not in entry.outputs:
        return None
    value = entry.outputs[port]
    if definition.display == "kpi" and isinstance(value, dict):
        return {"kind": "kpi", **{k: _display_scalar(v) for k, v in value.items()}}
    if isinstance(value, DataFramePacket):
        return _display_table(value)
    if isinstance(value, (bytes, bytearray)):
        return {"kind": "image", "port": port}
    if isinstance(value, dict) and 0 < len(value) <= DISPLAY_ITEMS and all(
        v is None or isinstance(v, (bool, int, float, str)) for v in value.values()
    ):
        return {"kind": "value", "items": [[str(k), _display_scalar(v)] for k, v in value.items()]}
    if value is None or isinstance(value, (bool, int, float, str)):
        return {"kind": "value", "items": [["value", _display_scalar(value)]]}
    text = json.dumps(value, default=str, indent=1)
    return {"kind": "value", "text": text if len(text) <= DISPLAY_TEXT else text[:DISPLAY_TEXT] + "…"}


def _block_out(block_id: str) -> dict[str, Any]:
    block = _session().graph.blocks[block_id]
    st = _session().runner.state.get(block_id)
    status = _session().runner.status(block_id)
    return {
        # Why a stale block is stale (see Runner.stale_reason) -- only ever
        # asked for an orange block, since that's the state whose cause isn't
        # self-evident: grey has never run and red carries its error.
        "stale_reason": _session().runner.stale_reason(block_id) if status == "orange" else None,
        "id": block.id,
        "block_type": block.block_type,
        "category": block.category,
        "name": block.name,
        "lane": block.lane,
        "position": {"x": block.position.x, "y": block.position.y},
        "code_version": block.code_version,
        "params": block.params,
        "source": _source_for_block(block),
        "form": _form_for_block(block),
        "definition_info": _definition_info(block),
        "inputs": [asdict(p) for p in block.inputs],
        "outputs": [asdict(p) for p in block.outputs],
        # How to lay out each JSON-shaped output (see BlockDefinition.views).
        "output_views": _views_for_block(block),
        "port_names": block.port_names,
        "group_by": block.group_by,
        "max_workers": block.max_workers,
        "provenance": block.provenance,
        "status": status,
        "last_error": st.last_error if st else None,
        # Ran inside the last successful streaming query, with no cached
        # output of its own (see Runner.ran_fused).
        "ran_fused": _session().runner.ran_fused(block_id),
        # For a block stopped for running out of memory: whether Run all
        # (streaming) would take its output lazily, and the blocks that
        # take it whole (see preflight.memory_advice). None otherwise.
        "memory_advice": (
            preflight.memory_advice(_session().graph, block_id)
            if status == "red" and preflight.is_out_of_memory_error(st.last_error if st else None)
            else None
        ),
        "last_successful_read_at": st.last_successful_read_at if st else None,
        "last_attempt_at": st.last_attempt_at if st else None,
        # A crude heartbeat while a block (or a whole fused streaming
        # group, for its every exit -- see Runner.running_elapsed) is
        # mid-dispatch -- polars gives no finer-grained progress for a
        # single collect() call, so this is "how long has this been
        # running", not "how far along is it".
        "running_seconds": _session().runner.running_elapsed(block_id) if status == "running" else None,        # A display block's result, shown on its node (see _display_out).
        "display": _display_out(block_id, _definition_or_none(block), status),
    }


def _graph_out() -> dict[str, Any]:
    run_error = current_workspace().run_slot.take_error()
    return {
        "project_name": _session().project_name,
        # The project *folder*, not the PROJECT_FILENAME inside it -- that's
        # the unit Save/Load/the Git panel all operate on; _session().project_path
        # itself stays the full file path internally (see project.py).
        "project_path": _shown(_session().project_path.parent) if _session().project_path else None,
        "dirty": _session().dirty,
        "can_undo": _session().can_undo,
        "can_redo": _session().can_redo,
        "sample_rows": _session().runner.sample_rows,
        # True only while a Run all/Force run all sweep is actually in
        # flight (see Runner._sweep) -- keeps the frontend polling through
        # the gaps between one block's dispatch ending and the next one
        # starting, so per-block status colors visibly progress through the
        # sweep instead of jumping straight from all-grey to done.
        "sweep_running": _session().runner.sweep_running,
        "lanes": {lid: {"name": l.name, "order": l.order, "height": l.height} for lid, l in _session().graph.lanes.items()},
        "blocks": {bid: _block_out(bid) for bid in _session().graph.blocks},
        "run_error": run_error,
        "wires": {
            wid: {
                "from_block": w.from_block,
                "from_port": w.from_port,
                "to_block": w.to_block,
                "to_port": w.to_port,
                "valid": wire_is_valid(_session().graph, w),
            }
            for wid, w in _session().graph.wires.items()
        },
    }


def _packet_preview(
    packet: DataFramePacket, rows: int, with_summary: bool, tags: dict[str, list[str]] | None = None
) -> dict[str, Any]:
    if with_summary:
        packet = packet.compute_summary()
    columns = [
        {
            "name": name,
            "dtype": meta.dtype,
            "role": meta.role.value if hasattr(meta.role, "value") else meta.role,
            "description": meta.description,
            "tags": (tags or {}).get(name, []),
        }
        for name, meta in packet.schema_meta.items()
    ]
    summary = None
    if with_summary and packet.summary:
        summary = {
            name: {
                "count": s.count,
                "null_count": s.null_count,
                "n_unique": s.n_unique,
                "mean": s.mean,
                "std": s.std,
                "min": s.min,
                "max": s.max,
            }
            for name, s in packet.summary.items()
        }
    return {
        "columns": columns,
        "rows": packet.data.head(rows).to_dicts(),
        "row_count": packet.data.height,
        "lineage": packet.lineage,
        "summary": summary,
    }


def _input_schema_for_block(block_id: str) -> dict[str, list[ColumnInfo]]:
    result: dict[str, list[ColumnInfo]] = {p.name: [] for p in _session().graph.blocks[block_id].inputs}
    for port, wire in _session().graph.input_wires(block_id).items():
        result.setdefault(port, [])
        if _session().runner.status(wire.from_block) not in ("green", "orange"):
            continue
        st = _session().runner.state.get(wire.from_block)
        if st is None or st.last_successful_key is None:
            continue
        entry = _session().runner.cache.get(st.last_successful_key)
        if entry is None:
            continue
        packet = entry.outputs.get(wire.from_port)
        if not isinstance(packet, DataFramePacket):
            continue
        result[port] = [column_info_for_llm(name, meta) for name, meta in packet.schema_meta.items()]
    return result


# ---- routes ----------------------------------------------------------


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/registry")
def registry() -> list[dict[str, Any]]:
    return [
        {
            "category": spec.category,
            "block_type": spec.block_type,
            "summary": spec.summary,
            "origin": spec.origin,
            "version": spec.version,
            "sha": spec.sha,
            "group": spec.group or spec.block_type,
            "tags": list(spec.tags),
            "display_name": spec.display_name,
            "inputs": [asdict(p) for p in spec.inputs],
            "outputs": [asdict(p) for p in spec.outputs],
            "form": block_form(spec),
        }
        for spec in BLOCK_REGISTRY.values()
        # Blocks the workspace's capabilities don't allow (e.g. the
        # path-based readers without `filesystem`) aren't offered.
        if capabilities.allowed(spec)
    ]


@app.get("/api/capabilities")
def capabilities_ep() -> dict[str, list[str]]:
    """What this workspace's blocks may reach (see capabilities.py) and
    which of the app's tools it offers (see features.py), so the UI shows
    only what works here."""
    ws = current_workspace()
    return {"capabilities": sorted(ws.capabilities), "features": sorted(ws.features)}


@app.get("/api/datasets")
def list_datasets_ep() -> list[dict[str, Any]]:
    """The workspace's datasets, for a `dataset` field's picker -- empty
    when the embedding application gives it none (the local app). Never
    their files' locations."""
    provider = current_workspace().data.datasets
    if provider is None:
        return []
    return [d.public() for d in provider.list_datasets()]


@app.get("/api/sources")
def list_sources_ep() -> list[dict[str, str]]:
    """The data sources a `source` field can pick from (names only)."""
    provider = current_workspace().data.sources
    if provider is None:
        return []
    return [{"name": s.name, "description": s.description} for s in provider.list_sources()]


@app.get("/api/registry/tags")
def registry_tags() -> list[dict[str, str]]:
    """The block tags, in display order, for the palette's tag filter."""
    return [{"tag": tag, "about": about} for tag, about in BLOCK_TAGS.items()]


@app.get("/api/graph")
def get_graph() -> dict[str, Any]:
    return _graph_out()


@app.get("/api/graph/stamp")
def graph_stamp() -> dict[str, Any]:
    """A cheap marker that changes whenever the graph or a block's status
    does, so an open canvas can notice edits made from elsewhere -- an
    assistant over MCP (see assistant_mcp.py), another tab -- by polling
    this instead of the whole graph."""
    session = _session()
    runner = session.runner
    statuses = ",".join(f"{bid}:{runner.status(bid)}" for bid in session.graph.blocks)
    raw = f"{session.project_path}|{id(session.graph)}|{session.revision}|{runner.sample_rows}|{statuses}"
    return {"stamp": hashlib.sha1(raw.encode()).hexdigest()[:16]}


@app.get("/api/browse")
def browse(path: str | None = None, ext: str | None = None) -> dict[str, Any]:
    """List a server-side directory so the UI can offer a file picker for
    params like read_csv's `path` -- the frontend runs in a regular browser,
    which can't hand back an absolute filesystem path from <input type=file>,
    so this stands in for a native file dialog. Local dev tool, run by the
    user against their own machine, so no extra path sandboxing beyond
    resolving `..`/symlinks -- unless the workspace has a `root`, which
    browsing then stays inside (and starts at)."""
    root = current_workspace().root
    home = root if root is not None else Path.cwd()
    base = _confined(path) if path else home
    if not base.exists():
        base = home
    if base.is_file():
        base = base.parent

    entries = []
    try:
        for e in sorted(base.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if e.name.startswith("."):
                continue
            if not e.is_dir() and ext and not e.name.lower().endswith(ext.lower()):
                continue
            entry: dict[str, Any] = {"name": e.name, "path": _shown(e), "is_dir": e.is_dir()}
            # Flagged so a project-folder picker (Save/Load) can tell a
            # folder that already holds a project from one that's just a
            # plain directory to browse into -- harmless, and ignored, for
            # every other use of this endpoint (e.g. read_csv's path picker).
            if e.is_dir():
                entry["is_project"] = project.is_project_dir(e)
            entries.append(entry)
    except PermissionError:
        pass

    parent = base.parent
    if root is not None and base == root:
        parent = base
    return {
        "path": _shown(base),
        "parent": _shown(parent) if parent != base else None,
        "entries": entries,
    }


@app.get("/api/project/default_dir")
def project_default_dir() -> dict[str, str]:
    projects_dir = current_workspace().projects_dir
    projects_dir.mkdir(parents=True, exist_ok=True)
    return {"path": _shown(projects_dir)}


@app.get("/api/project/disk_state")
def project_disk_state() -> dict[str, bool]:
    """Whether model.json was changed on disk by something other than this
    backend (`changed`), and whether the canvas has edits not yet saved
    (`dirty`): lets the VS Code extension reload quietly after an outside
    edit, ask only when that would discard work, and ignore its own saves."""
    session = _session()
    return {"changed": session.disk_changed(), "dirty": session.dirty}


@app.post("/api/project/new")
def new_project_ep() -> dict[str, Any]:
    """The 'New' toolbar button: discards the in-memory graph in favor of a
    blank one. Nothing is written to disk -- an existing project file on
    disk is untouched, and the crash-recovery snapshot for the discarded
    graph is cleared so it isn't offered back on the next reload."""
    _session().new()
    return _graph_out()


@app.post("/api/project/load")
def load_project_ep(req: LoadRequest) -> dict[str, Any]:
    folder = _confined(req.path)
    assert folder is not None
    _check_project_links(folder)
    if not project.is_project_dir(folder):
        raise HTTPException(404, f"not a project folder (no {project.PROJECT_FILENAME} in it): {req.path}")
    try:
        _session().load(folder / project.PROJECT_FILENAME)
    except FileNotFoundError:
        raise HTTPException(404, f"project file not found: {req.path}")
    except capabilities.CapabilityError as e:
        raise HTTPException(400, str(e))
    return _graph_out()


@app.post("/api/project/save")
def save_project_ep(req: SaveRequest) -> dict[str, Any]:
    folder = _confined(req.path) if req.path else None
    if folder is None and _session().project_path is not None:
        folder = _confined(_session().project_path.parent)
    if folder is not None:
        _check_project_links(folder)
    target = folder / project.PROJECT_FILENAME if req.path and folder is not None else None
    try:
        path = _session().save(target)
    except ValueError as e:
        raise HTTPException(400, _scrubbed(str(e)))
    return {"path": _shown(path.parent)}


def _project_dir() -> Path:
    if _session().project_path is None:
        raise HTTPException(400, "save the project first -- git needs a project folder to work in")
    return _session().project_path.parent


@app.get("/api/project/git/status")
def git_status_ep() -> dict[str, Any]:
    """Whether the currently-open project's folder is a git repo, its
    branch/remote, uncommitted changes, and how far ahead/behind its
    upstream it is -- backs the Toolbar's Git panel. Never raises for "no
    project open yet" (unlike the write endpoints below): the panel wants to
    show "not a repo" rather than an error in that case."""
    if _session().project_path is None:
        return {"is_repo": False, "branch": None, "remote": None, "changes": [], "ahead": 0, "behind": 0}
    return gitops.status(_project_dir())


@app.post("/api/project/git/init")
def git_init_ep() -> dict[str, Any]:
    try:
        gitops.init(_project_dir())
    except gitops.GitError as e:
        raise HTTPException(400, _scrubbed(str(e)))
    return gitops.status(_project_dir())


@app.post("/api/project/git/remote")
def git_remote_ep(req: GitRemoteRequest) -> dict[str, Any]:
    if not req.url.strip():
        raise HTTPException(400, "a remote URL is required")
    try:
        gitops.set_remote(_project_dir(), req.url.strip())
    except gitops.GitError as e:
        raise HTTPException(400, _scrubbed(str(e)))
    return gitops.status(_project_dir())


@app.post("/api/project/git/commit")
def git_commit_ep(req: GitCommitRequest) -> dict[str, Any]:
    if not req.message.strip():
        raise HTTPException(400, "a commit message is required")
    try:
        gitops.commit(_project_dir(), req.message.strip())
    except gitops.GitError as e:
        raise HTTPException(400, _scrubbed(str(e)))
    return gitops.status(_project_dir())


@app.post("/api/project/git/push")
def git_push_ep() -> dict[str, Any]:
    try:
        gitops.push(_project_dir())
    except gitops.GitError as e:
        raise HTTPException(502, _scrubbed(str(e)))
    return gitops.status(_project_dir())


@app.post("/api/project/git/pull")
def git_pull_ep() -> dict[str, Any]:
    try:
        gitops.pull(_project_dir())
    except gitops.GitError as e:
        raise HTTPException(502, _scrubbed(str(e)))
    return gitops.status(_project_dir())


@app.get("/api/project/recovery")
def recovery_info_ep() -> dict[str, Any]:
    """Metadata about the crash-recovery snapshot, if there is one. Offered
    to the user on a fresh start; never applied on its own."""
    info = _session().recovery_info()
    if info is not None and info.get("project_path"):
        info["project_path"] = _shown(info["project_path"])
    return {"recovery": info}


@app.post("/api/project/recover")
def recover_ep() -> dict[str, Any]:
    try:
        _session().recover()
    except capabilities.CapabilityError as e:
        raise HTTPException(400, str(e))
    except ValueError as e:
        raise HTTPException(404, str(e))
    return _graph_out()


@app.post("/api/project/recovery/dismiss")
def dismiss_recovery_ep() -> dict[str, str]:
    """Discard the crash-recovery snapshot without applying it -- called
    when the user declines the restore prompt, so the same stale snapshot
    doesn't keep coming back on every future startup."""
    _session().clear_recovery()
    return {"status": "ok"}


@app.post("/api/undo")
def undo_ep() -> dict[str, Any]:
    if not _session().undo():
        raise HTTPException(409, "nothing to undo")
    return _graph_out()


@app.post("/api/redo")
def redo_ep() -> dict[str, Any]:
    if not _session().redo():
        raise HTTPException(409, "nothing to redo")
    return _graph_out()


@app.put("/api/sample_mode")
def set_sample_mode(req: SampleModeUpdate) -> dict[str, Any]:
    """Turn sample mode on (rows=N) or off (rows=null). Changes every
    block's cache key, so statuses shift immediately -- nothing re-runs
    until asked. Safe mid-run: a run in flight is pinned to the sample
    setting it started with (see Runner.pin)."""
    try:
        _session().set_sample_rows(req.rows)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return _graph_out()


@app.post("/api/blocks")
def create_block(req: BlockCreate) -> dict[str, Any]:
    try:
        with _session().edit():
            definition = library_ref = None
            if req.library is not None:
                from . import library_store

                if features.CUSTOM_BLOCKS not in current_workspace().features:
                    raise HTTPException(403, features.refusal(features.CUSTOM_BLOCKS))

                definition, library_ref = library_store.placeable(req.library["file"], req.library["id"])
            block = _session().add_block(
                category=req.category,
                name=req.name,
                lane=req.lane,
                x=req.x,
                y=req.y,
                params=req.params,
                definition=definition,
                library_ref=library_ref,
            )
    except ValueError as e:
        raise HTTPException(400, str(e))
    return _block_out(block.id)


@app.patch("/api/blocks/{block_id}")
def update_block(block_id: str, req: BlockUpdate) -> dict[str, Any]:
    if block_id not in _session().graph.blocks:
        raise HTTPException(404, f"no such block: {block_id}")
    with _session().edit():
        _session().update_block(block_id, **req.model_dump(exclude_unset=True))
    return _block_out(block_id)


@app.post("/api/blocks/{block_id}/column_role")
def set_column_role(block_id: str, req: ColumnRoleUpdate) -> dict[str, Any]:
    """Hand-tag a column's role (id/target/weight/feature/date/segment/
    excluded, or "unassigned" to clear it) on this block -- see
    ProjectSession.set_column_role. Changing it is a normal block edit: it
    changes the block's cache key, so this block and everything downstream
    go stale like any other param change, rather than needing separate
    invalidation."""
    _require_block(block_id)
    try:
        with _session().edit():
            _session().set_column_role(block_id, req.column, req.role)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return _block_out(block_id)


@app.get("/api/blocks/{block_id}/input_schema")
def input_schema_ep(block_id: str) -> dict[str, list[dict[str, Any]]]:
    """Column names/dtypes/roles available on each of a block's input ports
    (empty for a port whose upstream hasn't produced output yet) -- lets the
    UI offer column dropdowns for params instead of free-text entry."""
    _require_block(block_id)
    return {port: [asdict(c) for c in cols] for port, cols in _input_schema_for_block(block_id).items()}


@app.delete("/api/blocks/{block_id}")
def delete_block(block_id: str) -> dict[str, str]:
    with _session().edit():
        _session().delete_block(block_id)
    return {"deleted": block_id}


def _get_cached_output(block_id: str, port: str | None, want_type: str | None = None) -> Any:
    """Look up a block's cached output value on the given port (defaulting
    to its declared port of `want_type`, or its first output port). Raises
    the appropriate HTTPException if the block isn't runnable, has no
    matching port, or nothing is cached yet."""
    if block_id not in _session().graph.blocks:
        raise HTTPException(404, f"no such block: {block_id}")
    status = _session().runner.status(block_id)
    if status not in ("green", "orange"):
        raise HTTPException(409, f"block '{block_id}' has no output to view (status={status})")
    st = _session().runner.state[block_id]
    entry = _session().runner.cache.get(st.last_successful_key)  # type: ignore[arg-type]
    if entry is None:
        raise HTTPException(409, "cached output missing")
    block = _session().graph.blocks[block_id]
    if port is None and want_type is not None:
        port = next((p.name for p in block.outputs if p.type == want_type), None)
    port = port or (block.outputs[0].name if block.outputs else None)
    if port is None or port not in entry.outputs:
        raise HTTPException(404, f"no such output port: {port}")
    return entry.outputs[port]


@app.get("/api/blocks/{block_id}/preview")
def preview_block(block_id: str, port: str | None = None, rows: int = 20, summary: bool = False) -> dict[str, Any]:
    value = _get_cached_output(block_id, port)
    if not isinstance(value, DataFramePacket):
        raise HTTPException(400, "output port is not a dataframe")
    return _packet_preview(value, rows=rows, with_summary=summary, tags=_session().graph.blocks[block_id].column_tags)


@app.get("/api/blocks/{block_id}/image")
def block_image(block_id: str, port: str | None = None) -> Response:
    value = _get_cached_output(block_id, port, want_type="image")
    if not isinstance(value, (bytes, bytearray)):
        raise HTTPException(400, "output port is not an image")
    return Response(content=bytes(value), media_type="image/png")


@app.get("/api/blocks/{block_id}/value")
def block_value(block_id: str, port: str | None = None) -> Any:
    """Raw JSON-shaped output (a scalar_metric or model port's dict, or any
    other plain value) for ports that aren't a dataframe or an image --
    those have their own endpoints above."""
    value = _get_cached_output(block_id, port)
    if isinstance(value, DataFramePacket):
        raise HTTPException(400, "output port is a dataframe -- use /preview")
    if isinstance(value, (bytes, bytearray)):
        raise HTTPException(400, "output port is binary (e.g. an image) -- use /image")
    return value


@app.post("/api/wires")
def create_wire(req: WireCreate) -> dict[str, Any]:
    for bid in (req.from_block, req.to_block):
        if bid not in _session().graph.blocks:
            raise HTTPException(404, f"no such block: {bid}")
    try:
        with _session().edit():
            wire = _session().add_wire(req.from_block, req.from_port, req.to_block, req.to_port)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {
        "id": wire.id,
        "from_block": wire.from_block,
        "from_port": wire.from_port,
        "to_block": wire.to_block,
        "to_port": wire.to_port,
        "valid": wire_is_valid(_session().graph, wire),
    }


@app.delete("/api/wires/{wire_id}")
def delete_wire(wire_id: str) -> dict[str, str]:
    with _session().edit():
        _session().delete_wire(wire_id)
    return {"deleted": wire_id}


@app.patch("/api/blocks/{block_id}/port_name")
def rename_port(block_id: str, req: PortNameUpdate) -> dict[str, Any]:
    """Name (or clear the name of) the data on one of this block's output
    ports -- see BlockInstance.port_names. Set by clicking that port's data
    in the UI (PortInspector); used, when set, as the compiled script's
    variable name for it (see compiler.compile_graph)."""
    _require_block(block_id)
    try:
        with _session().edit():
            _session().rename_port(block_id, req.port, req.name)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return _block_out(block_id)


@app.put("/api/lanes")
def upsert_lane(req: LaneUpsert) -> dict[str, Any]:
    with _session().edit():
        _session().set_lane(req.id, req.name, req.order, height=req.height)
    return _graph_out()["lanes"]


@app.delete("/api/lanes/{lane_id}")
def delete_lane(lane_id: str) -> dict[str, Any]:
    with _session().edit():
        _session().delete_lane(lane_id)
    return _graph_out()["lanes"]


def _require_block(block_id: str) -> None:
    if block_id not in _session().graph.blocks:
        raise HTTPException(404, f"no such block: {block_id}")


@app.post("/api/blocks/{block_id}/run")
def run_block_ep(block_id: str) -> dict[str, Any]:
    _require_block(block_id)
    _start_background_run(lambda session: session.runner.run_block(block_id))
    return _block_out(block_id)


@app.post("/api/blocks/{block_id}/run_to_here")
def run_to_here_ep(block_id: str) -> dict[str, Any]:
    _require_block(block_id)
    _start_background_run(lambda session: session.runner.run_to_here(block_id))
    return _block_out(block_id)


@app.post("/api/blocks/{block_id}/refresh")
def refresh_ep(block_id: str) -> dict[str, Any]:
    _require_block(block_id)
    if _session().graph.blocks[block_id].block_type != "input":
        raise HTTPException(400, "refresh is only valid for input blocks")
    _start_background_run(lambda session: session.runner.refresh(block_id))
    return _block_out(block_id)


@app.post("/api/blocks/{block_id}/check_changes")
def check_changes(block_id: str) -> dict[str, Any]:
    _require_block(block_id)
    return {"block_id": block_id, "changed": _session().runner.check_for_changes(block_id)}


@app.post("/api/run_all")
def run_all() -> dict[str, Any]:
    report = _start_background_run(lambda session: session.runner.run_all())
    return report if report is not None else {"started": True}


@app.post("/api/force_run_all")
def force_run_all() -> dict[str, Any]:
    report = _start_background_run(lambda session: session.runner.force_run_all())
    return report if report is not None else {"started": True}


@app.post("/api/run_all_streaming")
def run_all_streaming() -> dict[str, Any]:
    """Opt-in streaming run (see Runner.run_all_streaming): fuses whatever
    contiguous stretch of compatible blocks it safely can into a single
    polars query per group, so a source larger than memory doesn't fully
    materialize at every block boundary. A precondition failure (sample
    mode is on) surfaces the same way run_to_here's does -- see
    _start_background_run."""
    report = _start_background_run(lambda session: session.runner.run_all_streaming())
    return report if report is not None else {"started": True}


@app.post("/api/refresh_all")
def refresh_all() -> dict[str, Any]:
    report = _start_background_run(lambda session: session.runner.refresh_all())
    return report if report is not None else {"started": True}


@app.post("/api/run_preflight")
def run_preflight(req: PreflightRequest) -> dict[str, Any]:
    """Before a run starts: the input blocks it would collect whole that are
    bigger than the memory the machine can spare, each with an estimated
    size and whether Run all (streaming) would avoid it (see preflight.py).
    Reads only file metadata and a few MB of text -- no block runs. An empty
    `blocks` list means go ahead."""
    if req.block_id is not None:
        _require_block(req.block_id)
    return preflight.preflight(_session().graph, _session().runner, req.mode, req.block_id)


@app.post("/api/run/cancel")
def cancel_run() -> dict[str, bool]:
    """Stop whatever's currently running -- a single block, a run_to_here
    cascade, a run_all/force_run_all/refresh_all/run_all_streaming sweep,
    or one streaming run's fused group. The in-flight block's own
    subprocess(es) are terminated immediately (see Runner._dispatch/
    _dispatch_fused_group); a cascade also stops issuing further blocks rather
    than continuing on to the next one."""
    return {"cancelled": _session().runner.cancel()}


@app.post("/api/check_all_sources")
def check_all_sources() -> dict[str, bool]:
    return _session().runner.check_all_sources()


@app.post("/api/compile")
def compile_ep(req: CompileRequest) -> dict[str, str]:
    try:
        source = compile_graph(
            _session().graph,
            runner=_session().runner,
            output_blocks=req.output_blocks,
            strict=req.strict,
            stream=req.stream,
        )
    except (CompileError, ValueError) as e:
        raise HTTPException(409, str(e))
    return {"source": source}


# Env vars (beyond the per-provider override stored in the workspace's
# LLM settings) each key-requiring provider's API key can fall back to:
# _API_KEY_ENV_VARS, from workspace.py.


def _resolve_api_key(provider_name: str) -> str | None:
    """The API key that would actually be used for this provider right now
    (the workspace's Settings override, else the first set env var) --
    never exposed to the client, only used server-side to call the
    provider or check liveness (e.g. for /api/llm/models)."""
    return current_workspace().resolve_api_key(provider_name)


def _redacted_provider_settings(provider_name: str, **fields: Any) -> dict[str, Any]:
    """Build one provider's entry for GET/PUT /api/llm/settings: the given
    resolved (non-secret) fields, plus an api_key_set/api_key_source pair
    that reports *whether* a key is configured and where it came from --
    never the key itself. This is the only place a stored key's presence is
    surfaced to the client."""
    result: dict[str, Any] = dict(fields)
    kind = current_workspace().kind_of(provider_name)
    if kind in _API_KEY_ENV_VARS:
        override = _llm_settings().for_provider(provider_name).get("api_key")
        if override:
            result["api_key_set"] = True
            result["api_key_source"] = "override"
        else:
            env_value = next(
                (os.environ.get(var) for var in _API_KEY_ENV_VARS[kind] if os.environ.get(var)), None
            )
            result["api_key_set"] = bool(env_value)
            result["api_key_source"] = "env" if env_value else None
    return result


def _capable_providers() -> list[str]:
    """Providers that can drive an AI build: the capable kinds, then named
    connections of a capable kind."""
    ws = current_workspace()
    named = [n for n, e in ws.llm_settings.per_provider.items() if e.get("kind") and ws.kind_of(n) in AGENT_CAPABLE_PROVIDERS]
    capable = [*AGENT_CAPABLE_PROVIDERS, *sorted(n for n in named if n not in AGENT_CAPABLE_PROVIDERS)]
    if "llm_settings" not in ws.features:
        # Users who can't set providers up get only the ones that are.
        capable = [n for n in capable if n in ws.llm_settings.per_provider]
    return capable


# The relay's answer to "any Copilot models?", for a few seconds: the
# library tab asks for the settings every couple of seconds.
_COPILOT_MODELS_TTL = 5.0
_copilot_models_seen: dict[str, tuple[float, bool | None]] = {}


def _copilot_has_models() -> bool | None:
    """Whether the extension's Copilot relay offers any models right now --
    it asks vscode.lm each time, so this follows Copilot loading late or
    the user signing in. None when the relay can't be asked (no relay, or
    it didn't answer): unknown, so not reported as a problem."""
    relay = _copilot_provider.relay()
    if relay is None:
        return None
    now = monotonic()
    seen = _copilot_models_seen.get(relay[0])
    if seen and now - seen[0] < _COPILOT_MODELS_TTL:
        return seen[1]
    try:
        found: bool | None = bool(_copilot_provider.relay_models(*relay, timeout=2))
    except RuntimeError:
        found = None
    _copilot_models_seen[relay[0]] = (now, found)
    return found


def _provider_problem(name: str) -> str | None:
    """Why `name` can't take a call right now, or None when it looks ready.
    A cheap check that doesn't call the provider itself: a provider whose
    server is up but whose model is missing still reads as ready. For
    copilot it asks the extension's relay on localhost for its models (up
    to 2 s, cached 5 s), so call it for one provider, not in a loop over
    all of them. The VS Code canvas uses it
    to hand an AI button over to the chat assistant instead of failing."""
    ws = current_workspace()
    kind = ws.kind_of(name)
    if kind not in LLM_PROVIDER_REGISTRY:
        return f"the {name} provider isn't available -- install its extra"
    if kind == "copilot" and _copilot_provider.relay() is None:
        return "GitHub Copilot is only reachable inside VS Code, through the extension"
    if kind == "copilot" and _copilot_has_models() is False:
        return "GitHub Copilot has no models in this editor -- sign in to Copilot"
    if kind == "claude_cli" and shutil.which("claude") is None:
        return "the Claude Code CLI (claude) isn't on PATH"
    if kind in _API_KEY_ENV_VARS and not ws.resolve_api_key(name):
        return f"no API key is set for {name}"
    return None


def _effective_llm_settings() -> dict[str, Any]:
    """The Settings panel's view of LLM config: every field resolved to what
    would actually be used right now (a UI override, else the env var each
    provider itself falls back to, else its hardcoded default) -- so text
    fields and checkboxes always show a real value instead of blank. API
    keys are the exception: only their presence/source is reported, never
    the value (see _redacted_provider_settings)."""
    lmstudio_override = _llm_settings().for_provider("lmstudio")
    claude_cli_override = _llm_settings().for_provider("claude_cli")
    openai_override = _llm_settings().for_provider("openai")
    gemini_override = _llm_settings().for_provider("gemini")
    settings: dict[str, Any] = {
        "lmstudio": _redacted_provider_settings(
            "lmstudio",
            base_url=lmstudio_override.get("base_url")
            or os.environ.get("MODELMAKER_LLM_BASE_URL", _lmstudio_provider.DEFAULT_BASE_URL),
            model=lmstudio_override.get("model") or os.environ.get("MODELMAKER_LLM_MODEL"),
        ),
        "claude_cli": _redacted_provider_settings(
            "claude_cli",
            model=claude_cli_override.get("model")
            or os.environ.get("MODELMAKER_LLM_MODEL")
            or _claude_cli_provider.DEFAULT_MODEL,
        ),
        "openai": _redacted_provider_settings(
            "openai",
            base_url=openai_override.get("base_url")
            or os.environ.get("MODELMAKER_OPENAI_BASE_URL", _openai_provider.DEFAULT_BASE_URL),
            model=openai_override.get("model") or os.environ.get("MODELMAKER_LLM_MODEL"),
        ),
        "gemini": _redacted_provider_settings(
            "gemini",
            model=gemini_override.get("model") or os.environ.get("MODELMAKER_LLM_MODEL"),
        ),
        # Only usable inside VS Code, whose extension relays Copilot to us.
        "copilot": {
            "model": _llm_settings().for_provider("copilot").get("model") or os.environ.get("MODELMAKER_COPILOT_MODEL"),
            "available": _copilot_provider.relay() is not None,
        },
    }
    if _anthropic_provider is not None:
        anthropic_override = _llm_settings().for_provider("anthropic")
        settings["anthropic"] = _redacted_provider_settings(
            "anthropic",
            model=anthropic_override.get("model")
            or os.environ.get("MODELMAKER_LLM_MODEL")
            or _anthropic_provider.DEFAULT_MODEL,
        )
    # Named connections (a settings entry with a "kind": e.g. an
    # OpenAI-compatible service under its own name), and the models each
    # provider's users may pick from ("models"; absent: any, typed in).
    ws = current_workspace()
    for name, entry in _llm_settings().per_provider.items():
        if entry.get("kind") and name not in settings:
            settings[name] = _redacted_provider_settings(name, model=entry.get("model"), base_url=entry.get("base_url"))
            settings[name]["kind"] = entry["kind"]
        if entry.get("models") and name in settings:
            settings[name]["models"] = ws.connection_models(name)
    active = _llm_settings().active_provider or os.environ.get("MODELMAKER_LLM_PROVIDER", "claude_cli")

    def agent_choice(stored: dict[str, Any]) -> dict[str, Any]:
        provider = stored.get("provider") or active
        model = stored.get("model") or settings.get(provider, {}).get("model")
        return {"provider": provider, "model": model, "provider_set": "provider" in stored, "model_set": "model" in stored}

    return {
        "providers": sorted(LLM_PROVIDER_REGISTRY),
        "active_provider": active,
        # Whether the active provider can take a call (see _provider_problem).
        "active_problem": _provider_problem(active),
        # Tri-state: null means "each provider's own default" (on for LM
        # Studio, off elsewhere) rather than an explicit choice.
        "include_reference": _llm_settings().include_reference,
        # Seconds to wait for an AI response; null = each provider's own.
        # timeout_env: MODELMAKER_LLM_TIMEOUT_SECONDS, set where the app
        # started, which wins.
        "timeout_seconds": _llm_settings().timeout_seconds,
        "timeout_env": os.environ.get(LLM_TIMEOUT_ENV) or None,
        "settings": settings,
        # The AI builder's two LLMs, resolved (see agent_llm_choice), plus
        # which providers can drive a build at all (tool calling).
        "agent": {
            "plan": agent_choice(_llm_settings().agent_plan),
            "build": agent_choice(_llm_settings().agent_build),
            "capable_providers": _capable_providers(),
            "small_context": _llm_settings().agent_small_context,
            "decision_hints": _llm_settings().agent_decision_hints,
        },
    }


class MemorySettingsUpdate(BaseModel):
    # Percentages, as the Settings panel shows them (0-100).
    free_pct: float | None = None
    total_pct: float | None = None
    # A fixed limit in MB; 0 = no limit. Sent as null with fixed=false
    # to go back to the shares.
    limit_mb: int | None = None
    fixed: bool | None = None
    # Share of installed memory the result cache keeps in memory; 0 = no limit.
    cache_pct: float | None = None
    # Spare worker processes; -1 = back to the default.
    warm_workers: int | None = None


def _memory_settings_out() -> dict[str, Any]:
    """The Memory section of Settings, with what it comes to on this
    machine right now (the limit a block starting now would get)."""
    from .cache import MEMORY_ENV, memory_budget_bytes
    from .run_worker import COLLECT_COMMIT_SHARE, COLLECT_LIMIT_ENV, collect_limit, commit_free_bytes, memory_bytes
    from .worker_pool import pool_size_from_env

    settings = memory_settings.load()
    free, total = memory_bytes()
    found = collect_limit()
    env = os.environ.get(COLLECT_LIMIT_ENV, "").strip()
    return {
        "free_pct": round(settings.free_share * 100),
        "total_pct": round(settings.total_share * 100),
        "limit_mb": settings.limit_mb,
        "commit_pct": round(COLLECT_COMMIT_SHARE * 100),
        "free_bytes": free,
        "total_bytes": total,
        "commit_free_bytes": commit_free_bytes(),
        "limit_bytes": None if found is None else found[0],
        "limit_basis": None if found is None else found[1],
        # Set where the app started: it wins over everything here.
        "env_override": f"{COLLECT_LIMIT_ENV}={env}" if env else None,
        "cache_pct": round(settings.cache_share * 100),
        "cache_bytes": memory_budget_bytes(),
        "cache_env": f"{MEMORY_ENV}={os.environ[MEMORY_ENV]}" if os.environ.get(MEMORY_ENV, "").strip() else None,
        "warm_workers": settings.warm_workers if settings.warm_workers is not None else memory_settings.DEFAULT_WARM_WORKERS,
        # What this app started with (a change takes effect at the next start).
        "warm_workers_now": _WARM_WORKERS_AT_START,
        "warm_workers_env": f"MODELMAKER_WARM_WORKERS={os.environ['MODELMAKER_WARM_WORKERS']}"
        if os.environ.get("MODELMAKER_WARM_WORKERS", "").strip()
        else None,
    }


# How many spare workers this app started with (worker_pool.pool_size_from_env
# at import, as runner.WORKER_POOL was).
from .worker_pool import pool_size_from_env as _pool_size  # noqa: E402

_WARM_WORKERS_AT_START = _pool_size()


@app.get("/api/memory/settings")
def get_memory_settings() -> dict[str, Any]:
    return _memory_settings_out()


@app.put("/api/memory/settings")
def update_memory_settings(req: MemorySettingsUpdate) -> dict[str, Any]:
    for name, value in (("free_pct", req.free_pct), ("total_pct", req.total_pct), ("cache_pct", req.cache_pct)):
        if value is not None and not 0 <= value <= 100:
            raise HTTPException(400, f"{name} must be between 0 and 100")
    if req.fixed is not False and req.limit_mb is not None and req.limit_mb < 0:
        raise HTTPException(400, "limit_mb must be 0 (no limit) or more")
    if req.warm_workers is not None and not -1 <= req.warm_workers <= 16:
        raise HTTPException(400, "warm_workers must be from 0 to 16 (-1: the default)")

    def change(settings: memory_settings.MemorySettings) -> None:
        if req.free_pct is not None:
            settings.free_share = req.free_pct / 100
        if req.total_pct is not None:
            settings.total_share = req.total_pct / 100
        if req.fixed is False:
            settings.limit_mb = None
        elif req.limit_mb is not None:
            settings.limit_mb = req.limit_mb
        if req.cache_pct is not None:
            settings.cache_share = req.cache_pct / 100
        if req.warm_workers is not None:
            settings.warm_workers = None if req.warm_workers < 0 else req.warm_workers

    try:
        # Read, changed and written under the file's lock, so two updates
        # at once can't lose either.
        memory_settings.update(change)
    except OSError as e:
        # These live only in the file (block workers read it), so unsaved
        # they don't apply: say so rather than pretend.
        raise HTTPException(
            503,
            f"couldn't save the memory settings to {memory_settings.settings_path()}: {e.strerror or e} -- "
            "MODELMAKER_COLLECT_LIMIT_MB, MODELMAKER_CACHE_MEMORY_MB and MODELMAKER_WARM_WORKERS set them instead",
        ) from e
    if req.cache_pct is not None:
        from .cache import memory_budget_bytes

        # The open project's cache takes the new budget now, moving results
        # out of memory at once when it shrank.
        _session().runner.cache.set_memory_budget(memory_budget_bytes())
    return _memory_settings_out()


@app.get("/api/llm/settings")
def get_llm_settings() -> dict[str, Any]:
    return _effective_llm_settings()


@app.put("/api/llm/settings")
def update_llm_settings(req: LLMSettingsUpdate) -> dict[str, Any]:
    if req.active_provider is not None and req.active_provider not in LLM_PROVIDER_REGISTRY:
        raise HTTPException(400, f"unknown LLM provider: {req.active_provider}")
    for choice in (req.agent_plan, req.agent_build):
        provider = (choice or {}).get("provider")
        if provider and current_workspace().kind_of(provider) not in AGENT_CAPABLE_PROVIDERS:
            raise HTTPException(400, f"{provider} can't drive an AI build; use one of {', '.join(_capable_providers())}")
    _llm_settings().update(
        req.active_provider,
        req.include_reference,
        req.settings,
        req.agent_plan,
        req.agent_build,
        req.agent_small_context,
        req.agent_decision_hints,
        req.timeout_seconds,
    )
    return _effective_llm_settings()


class EnvVarUpdate(BaseModel):
    value: str


def _env_var_status(name: str) -> dict[str, Any]:
    """Whether-and-where a given env var is set -- never the value itself.
    Same write-only shape as an LLM provider's api_key_set/api_key_source
    (see _redacted_provider_settings): 'override' means it was set through
    this endpoint, for this workspace; 'env' means it's present in the
    server process's own environment (shell env or .env)."""
    if name in current_workspace().env_vars:
        return {"name": name, "is_set": True, "source": "override"}
    if name in os.environ:
        return {"name": name, "is_set": True, "source": "env"}
    return {"name": name, "is_set": False, "source": None}


@app.get("/api/env_vars/{name}")
def get_env_var(name: str) -> dict[str, Any]:
    return _env_var_status(name)


@app.put("/api/env_vars/{name}")
def set_env_var(name: str, req: EnvVarUpdate) -> dict[str, Any]:
    """Sets an env var for this workspace's blocks -- e.g. a Read SQL
    block's connection string -- until it's cleared or the server stops.
    Stored in the workspace (Workspace.env_vars), never in this process's
    os.environ: several workspaces can share one process, and each must
    see only its own. Every task the workspace runs gets it on top of the
    process's environment (see execution.base.Task.env), and so does its
    "check for changes" probe -- minus the secrets in execution/env.py, so
    a variable on that denylist set here never reaches a block. It
    overrides a variable of the same name from the process environment for
    this workspace's blocks only. Never written to disk, never persisted
    in a project file, and never echoed back by any endpoint -- gone on
    restart, exactly like an LLM API key override."""
    if not _ENV_VAR_NAME_RE.match(name):
        raise HTTPException(400, f"not a valid environment variable name: {name!r}")
    current_workspace().env_vars.set(name, req.value)
    return _env_var_status(name)


@app.delete("/api/env_vars/{name}")
def clear_env_var(name: str) -> dict[str, Any]:
    # Drops this workspace's override, if any: a variable of the same name
    # in the process environment (shell/.env) applies again, and is never
    # touched itself.
    current_workspace().env_vars.unset(name)
    return _env_var_status(name)


@app.get("/api/llm/models")
def list_llm_models(provider: str, base_url: str | None = None) -> dict[str, list[str]]:
    """Query a provider for the models it currently has available -- used by
    the Settings panel's "Fetch models" so the user can pick one instead of
    typing an id from memory. `base_url` (LM Studio and openai only) lets
    the panel query a not-yet-saved address before committing it via
    PUT /llm/settings. A provider with a list of models its users may pick
    (a hosted server's allowlist) answers with that list; a named
    connection is queried as its kind."""
    ws = current_workspace()
    if offered := ws.connection_models(provider):
        return {"models": offered}
    if (kind := ws.kind_of(provider)) != provider:
        entry = ws.llm_settings.for_provider(provider)
        conn_url, conn_key = base_url or entry.get("base_url"), _resolve_api_key(provider)
        try:
            if kind in ("openai", "lmstudio") and not conn_url:
                raise HTTPException(400, f"{provider} has no base URL")
            if kind == "openai":
                return {"models": _openai_provider.list_models(conn_url, conn_key or "")}
            if kind == "lmstudio":
                return {"models": _lmstudio_provider.list_models(conn_url)}
            if kind == "gemini":
                return {"models": _gemini_provider.list_models(conn_url or _gemini_provider.DEFAULT_BASE_URL, conn_key or "")}
            if kind == "anthropic" and _anthropic_provider is not None:
                client = _anthropic_provider.anthropic.Anthropic(api_key=conn_key, base_url=conn_url)
                return {"models": [m.id for m in client.models.list()]}
        except RuntimeError as e:
            raise HTTPException(502, str(e))
        raise HTTPException(400, f"{provider} ({kind}) can't list its models")
    if provider == "lmstudio":
        effective_base_url = base_url or _effective_llm_settings()["settings"]["lmstudio"]["base_url"]
        try:
            return {"models": _lmstudio_provider.list_models(effective_base_url)}
        except RuntimeError as e:
            raise HTTPException(502, str(e))
    if provider == "claude_cli":
        return {"models": CLAUDE_CLI_KNOWN_MODELS}
    if provider == "anthropic":
        if _anthropic_provider is None:
            raise HTTPException(400, "the anthropic provider is unavailable -- install the `anthropic` package")
        api_key = _resolve_api_key("anthropic")
        try:
            client = _anthropic_provider.anthropic.Anthropic(api_key=api_key) if api_key else _anthropic_provider.anthropic.Anthropic()
            return {"models": [m.id for m in client.models.list()]}
        except Exception as e:
            raise HTTPException(502, f"could not list Anthropic models: {e}")
    if provider == "openai":
        api_key = _resolve_api_key("openai")
        if not api_key:
            raise HTTPException(400, "no OpenAI API key configured -- set one in Settings first")
        effective_base_url = base_url or _effective_llm_settings()["settings"]["openai"]["base_url"]
        try:
            return {"models": _openai_provider.list_models(effective_base_url, api_key)}
        except RuntimeError as e:
            raise HTTPException(502, str(e))
    if provider == "gemini":
        api_key = _resolve_api_key("gemini")
        if not api_key:
            raise HTTPException(400, "no Gemini API key configured -- set one in Settings first")
        try:
            return {"models": _gemini_provider.list_models(_gemini_provider.DEFAULT_BASE_URL, api_key)}
        except RuntimeError as e:
            raise HTTPException(502, str(e))
    if provider == "copilot":
        endpoint = _copilot_provider.relay()
        if endpoint is None:
            raise HTTPException(400, _copilot_provider.UNAVAILABLE)
        try:
            return {"models": [m["id"] for m in _copilot_provider.relay_models(*endpoint)]}
        except RuntimeError as e:
            raise HTTPException(502, str(e))
    if provider == "stub":
        return {"models": []}
    raise HTTPException(400, f"unknown LLM provider: {provider}")


def _provider_for(name: str | None) -> LLMProvider:
    """Resolve a provider for a draft/suggest_fix call: an explicit request
    override if given, else the Settings panel's active provider, else the
    env var default -- configured with whatever overrides (model, base_url)
    are on file for it."""
    return current_workspace().provider(name)


def _draft_context_for_block(block, block_id: str, instruction: str, error: str | None = None) -> DraftContext:
    """Build the DraftContext for suggesting a placed block's param values:
    a block's code is fixed on the canvas (code is written in the block
    library -- see /api/library/ai/draft), so the model only chooses values
    for its existing parameters ("params_only" mode)."""
    input_ports = _input_schema_for_block(block_id)
    param_names = list(block.params)
    include_reference = _llm_settings().include_reference if _llm_settings().include_reference is not None else False
    definition = _definition_or_none(block)
    if definition is None:
        raise HTTPException(400, f"unknown block category: {block.category}")
    fixed_source = definition.code
    return DraftContext(
        instruction=instruction,
        function_name=block.category,
        input_ports=input_ports,
        param_names=param_names,
        fixed_source=fixed_source,
        error=error,
        mode="params_only",
        include_reference=include_reference,
    )


@app.post("/api/blocks/{block_id}/draft")
def draft_block(block_id: str, req: DraftRequest) -> dict[str, Any]:
    """Suggest a block's param values from a natural-language instruction.
    Never applied automatically -- returns the proposal for the caller to
    review and save via PATCH /api/blocks/{id}."""
    _require_block(block_id)
    block = _session().graph.blocks[block_id]
    if not req.instruction.strip():
        raise HTTPException(400, "instruction is required")

    ctx = _draft_context_for_block(block, block_id, req.instruction)
    try:
        provider = _provider_for(req.provider)
        result = provider.draft(ctx)
    except Exception as e:
        raise HTTPException(502, f"LLM draft failed: {e}")
    return {"params": result.params, "explanation": result.explanation}


@app.post("/api/blocks/{block_id}/suggest_fix")
def suggest_fix(block_id: str, req: DraftRequest = DraftRequest()) -> dict[str, Any]:
    """AI-assisted fix of a red block's params: sends the block's (fixed)
    code, params, actual error, and input schema; returns proposed params,
    never auto-applied. A fix to the code itself is made in the library
    (Fix with AI, /api/library/ai/draft)."""
    _require_block(block_id)
    block = _session().graph.blocks[block_id]
    st = _session().runner.state.get(block_id)
    if st is None or not st.last_error:
        raise HTTPException(400, "block has no recorded error to fix")

    ctx = _draft_context_for_block(block, block_id, req.instruction.strip() or "Fix the error.", error=st.last_error)
    try:
        provider = _provider_for(req.provider)
        result = provider.draft(ctx)
    except Exception as e:
        raise HTTPException(502, f"LLM suggest_fix failed: {e}")
    return {"params": result.params, "explanation": result.explanation}


def _slug(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name).strip("_") or "block"


ROLE_PARAM_PREFIX = "role:"
ANALYZE_ROLES_INSTRUCTION = (
    "\n\nAlso propose a role for each column whose current role is \"unassigned\": add a `params` entry "
    f"keyed \"{ROLE_PARAM_PREFIX}<exact column name>\" whose value is exactly one of: id, target, weight, date, "
    "feature, segment, excluded. id, target, weight and date may each go on at most one column. Only include "
    "a column when its name and statistics make the role reasonably clear; omit it otherwise."
)


def _apply_suggested_roles(block_id: str, packet: DataFramePacket, params: dict[str, Any]) -> dict[str, str]:
    """Apply the AI's "role:<column>" proposals from an analyze_data
    response, only to columns that have no role yet -- a role the user (or
    the block itself) already set is never overwritten. A proposal that
    set_column_role rejects (unknown role, or a unique role already taken)
    is skipped rather than failing the whole analysis. Returns what was
    actually applied."""
    block = _session().graph.blocks[block_id]
    applied: dict[str, str] = {}
    for key, role in params.items():
        if not key.startswith(ROLE_PARAM_PREFIX) or not isinstance(role, str):
            continue
        column = key[len(ROLE_PARAM_PREFIX) :]
        meta = packet.schema_meta.get(column)
        if meta is None or meta.role != ColumnRole.UNASSIGNED or column in block.column_role_overrides:
            continue
        role = role.strip().lower()
        if role in (ColumnRole.UNASSIGNED.value, ColumnRole.PREDICTED.value):
            continue
        try:
            _session().set_column_role(block_id, column, role, actor="agent")
        except ValueError:
            continue
        applied[column] = role
    return applied


@app.post("/api/blocks/{block_id}/analyze_data")
def analyze_data(block_id: str, req: AnalyzeDataRequest = AnalyzeDataRequest()) -> dict[str, Any]:
    """AI-assisted data profiling: looks at this block's own output columns
    (names, dtypes, current roles, summary stats -- never row data, see
    DraftContext.mode="analyze_data") and proposes per-column tags plus a
    written description of the dataset.

    Tags are applied immediately rather than returned for review-then-save
    like a code draft: they're purely descriptive (see
    BlockInstance.column_tags), so there's nothing to validate or risk
    breaking a run over. The document itself is always returned, and also
    written into the project's files/ folder when one has been saved, so
    it's there to reopen later rather than only living in this one response."""
    _require_block(block_id)
    block = _session().graph.blocks[block_id]
    packet = _get_cached_output(block_id, req.port)
    if not isinstance(packet, DataFramePacket):
        raise HTTPException(400, "output port is not a dataframe")
    packet = packet.compute_summary()
    summary = packet.summary or {}

    columns = [column_info_for_llm(name, meta, summary.get(name)) for name, meta in packet.schema_meta.items()]
    instruction = "Analyze these columns as described in the system prompt: write the document and propose tags."
    if req.assign_roles:
        instruction += ANALYZE_ROLES_INSTRUCTION
    ctx = DraftContext(
        instruction=instruction,
        function_name="(not applicable to this action -- see the system prompt)",
        input_ports={"columns": columns},
        mode="analyze_data",
    )
    try:
        provider = _provider_for(req.provider)
        result = provider.draft(ctx)
    except Exception as e:
        raise HTTPException(502, f"LLM analyze_data failed: {e}")

    tags = {
        column: [t.strip() for t in value.split(",") if t.strip()]
        for column, value in (result.params or {}).items()
        if isinstance(value, str) and column in packet.schema_meta
    }
    port = req.port or block.outputs[0].name
    artifact_title = f"{block.name} :: {port} -- data analysis"
    roles: dict[str, str] = {}
    with _session().edit():
        _session().set_column_tags(block_id, tags)
        if req.assign_roles:
            roles = _apply_suggested_roles(block_id, packet, result.params or {})
        artifact = _session().upsert_data_analysis_artifact(block_id, port, artifact_title, result.explanation)

    document_path = None
    if _session().project_path is not None and result.explanation.strip():
        files_dir = _session().project_path.parent / "files"
        files_dir.mkdir(parents=True, exist_ok=True)
        doc_file = files_dir / f"{_slug(block.name)}_data_analysis.md"
        doc_file.write_text(result.explanation, encoding="utf-8")
        document_path = str(doc_file)

    return {
        "document": result.explanation,
        "tags": tags,
        "roles": roles,
        "document_path": document_path,
        "artifact_id": artifact.id,
    }


@app.get("/api/artifacts")
def list_artifacts() -> list[dict[str, Any]]:
    """Every generated document attached to a block's output (today: AI
    data-analysis write-ups -- see analyze_data above), newest-updated
    first, each flagged `stale` when its source block has since changed."""
    return _session().list_artifacts()


def _require_artifact(artifact_id: str) -> None:
    if artifact_id not in _session().graph.artifacts:
        raise HTTPException(404, f"no such artifact: {artifact_id}")


@app.get("/api/artifacts/{artifact_id}")
def get_artifact(artifact_id: str) -> dict[str, Any]:
    _require_artifact(artifact_id)
    artifact = _session().graph.artifacts[artifact_id]
    block = _session().graph.blocks.get(artifact.block_id)
    return {
        "id": artifact.id,
        "kind": artifact.kind,
        "title": artifact.title,
        "block_id": artifact.block_id,
        "block_name": block.name if block else None,
        "port": artifact.port,
        "document": artifact.document,
        "created_at": artifact.created_at,
        "updated_at": artifact.updated_at,
        "stale": _session().artifact_is_stale(artifact),
    }


@app.patch("/api/artifacts/{artifact_id}")
def rename_artifact(artifact_id: str, req: ArtifactRename) -> dict[str, Any]:
    _require_artifact(artifact_id)
    title = req.title.strip()
    if not title:
        raise HTTPException(400, "title must not be empty")
    with _session().edit():
        _session().rename_artifact(artifact_id, title)
    return get_artifact(artifact_id)


@app.delete("/api/artifacts/{artifact_id}")
def delete_artifact(artifact_id: str) -> None:
    _require_artifact(artifact_id)
    with _session().edit():
        _session().delete_artifact(artifact_id)


@app.post("/api/blocks/{block_id}/suggest_names")
def suggest_names(block_id: str, req: SuggestNamesRequest = SuggestNamesRequest()) -> dict[str, Any]:
    """AI-assisted naming: proposes a better display name for this block
    and a name for each of its output ports (see DraftContext.mode="rename"),
    from its category and -- once it's been run -- its actual output
    schema(s). Applied immediately, same as analyze_data: names are purely
    descriptive, so there's nothing to review before accepting the way a
    code change needs. Every proposed port name still goes through
    ProjectSession.rename_port's collision check; a colliding proposal gets
    a numeric suffix appended until it's unique rather than being dropped,
    so this can never silently fail to apply or clash with a name already
    used elsewhere in the graph."""
    _require_block(block_id)
    block = _session().graph.blocks[block_id]

    entry = None
    st = _session().runner.state.get(block_id)
    if st and st.last_successful_key:
        entry = _session().runner.cache.get(st.last_successful_key)

    input_ports: dict[str, list[ColumnInfo]] = {}
    for port_spec in block.outputs:
        packet = entry.outputs.get(port_spec.name) if entry else None
        input_ports[port_spec.name] = (
            [column_info_for_llm(name, meta) for name, meta in packet.schema_meta.items()]
            if isinstance(packet, DataFramePacket)
            else []
        )

    used_elsewhere = sorted(
        {name for bid, other in _session().graph.blocks.items() if bid != block_id for name in other.port_names.values()}
    )
    ctx = DraftContext(
        instruction=(
            f"Current block name: {block.name!r} (category: {block.category!r}). "
            f"Current output port names: {block.port_names or '(none set)'}. "
            f"Names already in use elsewhere in this graph -- never propose any of these: "
            f"{used_elsewhere or '(none)'}."
        ),
        function_name=block.category,
        input_ports=input_ports,
        mode="rename",
    )
    try:
        provider = _provider_for(req.provider)
        result = provider.draft(ctx)
    except Exception as e:
        raise HTTPException(502, f"LLM suggest_names failed: {e}")

    proposed_name = result.params.get("name")
    with _session().edit():
        if isinstance(proposed_name, str) and proposed_name.strip():
            _session().update_block(block_id, name=proposed_name.strip())
        for port_spec in block.outputs:
            proposal = result.params.get(port_spec.name)
            if not isinstance(proposal, str) or not proposal.strip():
                continue
            base = proposal.strip()
            candidate = base
            suffix = 2
            while suffix <= 50:
                try:
                    _session().rename_port(block_id, port_spec.name, candidate)
                    break
                except ValueError:
                    candidate = f"{base}_{suffix}"
                    suffix += 1

    return {**_block_out(block_id), "explanation": result.explanation}


# ---- AI model builder (see /agent-builder-proposal.md) ----------------------


def agent_llm_choice(stored: dict[str, Any], override: dict[str, Any] | None) -> LLMChoice:
    """Resolve the plan or build LLM for the current workspace (see
    Workspace.agent_llm_choice)."""
    return current_workspace().agent_llm_choice(stored, override)


def _agent_loop_factory(choice: LLMChoice, phase: str) -> AgentLoop:
    """A loop factory for a BuildController made outside a Workspace (the
    test suite's): the current workspace's (see Workspace.agent_loop).
    Called from the build's own thread, where that is DEFAULT_WORKSPACE --
    a Workspace's own controller uses its bound agent_loop instead."""
    return current_workspace().agent_loop(choice, phase)


def _set_agent_callback(ws: Workspace, request: Request) -> None:
    """Where the claude CLI loop's MCP bridge calls back to -- this server's
    own address, taken from the request that started the build (the Vite
    proxy rewrites Host to it; see vite.config.ts), overridable for unusual
    setups."""
    ws.agent_callback_url = os.environ.get("MODELMAKER_AGENT_CALLBACK_URL") or str(request.base_url)

# Mutating endpoints that stay open while a build is changing the graph:
# the agent's own routes, and things that don't touch the graph.
_AGENT_LOCK_ALLOWED = ("/api/agent/", "/api/llm/", "/api/env_vars/", "/api/project/save", "/api/check_all_sources")


@app.middleware("http")
async def _feature_gate(request: Request, call_next):
    """Restricted mode (features.py): a request for a feature the
    workspace has switched off gets a 403, whatever the UI shows."""
    path = request.url.path
    if path.startswith("/api/") and request.method != "OPTIONS" and features.needed(request.method, path):
        try:
            have = current_workspace().features
        except HTTPException:
            # The resolver refused the request: let the route raise it again.
            have = None
        problem = None if have is None else features.denied(request.method, path, have)
        if problem is not None:
            return JSONResponse({"detail": problem}, status_code=403)
    return await call_next(request)


@app.middleware("http")
async def _agent_canvas_lock(request: Request, call_next):
    """§7: while an AI build is building, the graph is the build's -- user
    edits (and user-started runs, undo, loading another project) get a
    409 until it ends or is stopped. Reads always go through."""
    if (
        request.method in ("POST", "PUT", "PATCH", "DELETE")
        and request.url.path.startswith("/api/")
        and not request.url.path.startswith(_AGENT_LOCK_ALLOWED)
        and _canvas_locked()
    ):
        return JSONResponse({"detail": "an AI build is in progress -- stop it to edit the graph"}, status_code=409)
    return await call_next(request)


def _canvas_locked() -> bool:
    try:
        return current_workspace().agent.canvas_locked()
    except HTTPException:
        # The resolver refused the request: let the route raise it again,
        # through FastAPI's own error handling.
        return False


# Added after the canvas lock, so it wraps it: the lock checks the
# request's workspace's build.
app.add_middleware(_WorkspaceScope)


class AgentLLMChoice(BaseModel):
    provider: str | None = None
    model: str | None = None


class AgentBuildStart(BaseModel):
    goal: str
    # Empty: the build starts from sample data it adds itself.
    anchors: list[str]
    plan_llm: AgentLLMChoice | None = None
    build_llm: AgentLLMChoice | None = None
    final_full_run: bool = True
    # None = decide from the data size; 0 = never sample.
    sample_rows: int | None = None
    # Build straight after planning, without waiting for approval.
    auto_build: bool = False
    # Let the build create new blocks (saved to the library as AI drafts).
    allow_new_blocks: bool = True
    # Let the build use the user's library blocks alongside the built-ins.
    use_library_blocks: bool = True
    # A fresh conversation per stage; None = Settings' AI-builder choice.
    small_context: bool | None = None
    # Next-step hints in run results; None = Settings' AI-builder choice.
    decision_hints: bool | None = None


class AgentText(BaseModel):
    text: str


class AgentToolCall(BaseModel):
    name: str
    args: dict[str, Any] = {}


def _agent_call(fn: Callable[[], Any], cursor: int = 0) -> dict[str, Any]:
    try:
        build = fn()
    except BuildError as e:
        raise HTTPException(409, str(e))
    return build.to_dict(cursor)


@app.post("/api/agent/builds")
def agent_start(req: AgentBuildStart, request: Request) -> dict[str, Any]:
    ws = current_workspace()
    plan = agent_llm_choice(ws.llm_settings.agent_plan, req.plan_llm.model_dump() if req.plan_llm else None)
    build = agent_llm_choice(ws.llm_settings.agent_build, req.build_llm.model_dump() if req.build_llm else None)
    for label, choice in (("plan", plan), ("build", build)):
        if ws.kind_of(choice.provider) not in AGENT_CAPABLE_PROVIDERS:
            raise HTTPException(
                400, f"{choice.provider} can't drive an AI build; pick one of {', '.join(_capable_providers())} in Settings"
            )
        offered = ws.connection_models(choice.provider)
        if offered and choice.model and choice.model not in offered:
            raise HTTPException(400, f"{choice.model} isn't offered for {choice.provider}; pick one of {', '.join(offered)}")
        # Construct the loop once up front (no network call) so a missing
        # API key / model / CLI is a clear 400 now, not a failed build later.
        try:
            ws.agent.loop_factory(choice, label)
        except Exception as e:  # noqa: BLE001 -- each SDK raises its own type for a missing key
            raise HTTPException(400, f"{label} LLM ({choice.provider}): {e}")
    _set_agent_callback(ws, request)
    custom_ok = features.CUSTOM_BLOCKS in ws.features
    options = BuildOptions(
        final_full_run=req.final_full_run,
        sample_rows=req.sample_rows,
        auto_build=req.auto_build,
        # Without custom block code the build sticks to the built-ins.
        allow_new_blocks=req.allow_new_blocks and custom_ok,
        use_library_blocks=req.use_library_blocks and custom_ok,
        small_context=ws.llm_settings.agent_small_context if req.small_context is None else req.small_context,
        decision_hints=ws.llm_settings.agent_decision_hints if req.decision_hints is None else req.decision_hints,
    )
    return _agent_call(lambda: ws.agent.start(req.goal, req.anchors, plan, build, options, token=secrets.token_urlsafe(24)))


@app.get("/api/agent/builds/current")
def agent_current(cursor: int = 0) -> dict[str, Any]:
    agent = _agent()
    if agent.build is None:
        return {"build": None}
    return {"build": agent.build.to_dict(cursor), "busy": agent._busy(), "canvas_locked": agent.canvas_locked()}


@app.get("/api/agent/builds/{build_id}/log")
def agent_build_log(build_id: str) -> dict[str, Any]:
    """A build's persisted log (see AgentBuild.save_log): models, timings,
    plan rounds, outcome, usage and every event."""
    if not re.fullmatch(r"build_[0-9a-f]+", build_id):
        raise HTTPException(400, "bad build id")
    current = _agent().build
    if current is not None and current.id == build_id:
        return current.log_record()
    session = _session()
    candidates = [build_log_dir(session) / f"{build_id}.json", session.cache_dir / BUILD_LOG_DIRNAME / f"{build_id}.json"]
    for path in candidates:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise HTTPException(404, f"no saved log for {build_id}")


def _saved_build_logs() -> list[Path]:
    """Every saved build log the open project can see -- its own folder's
    and the cache's (builds started before the project was saved) --
    newest first."""
    paths: dict[str, Path] = {}
    session = _session()
    for directory in (session.cache_dir / BUILD_LOG_DIRNAME, build_log_dir(session)):
        if directory.is_dir():
            for path in directory.glob("build_*.json"):
                paths[path.name] = path
    return sorted(paths.values(), key=lambda p: p.stat().st_mtime, reverse=True)


CONTINUABLE_PHASES = ("done", "done_with_errors", "stopped", "failed")


@app.get("/api/agent/builds/continuable")
def agent_continuable() -> list[dict[str, Any]]:
    """Ended builds whose blocks are in the open project -- ones the user
    can pick up again with a message (POST .../continue), even after the
    server that ran them is gone. Newest first."""
    out = []
    for path in _saved_build_logs():
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if record.get("phase") not in CONTINUABLE_PHASES or not record.get("stages"):
            continue
        blocks = [b for b in record.get("owned_blocks") or [] if b in _session().graph.blocks]
        if not blocks:
            continue
        out.append(
            {
                "id": record["id"],
                "goal": record.get("goal"),
                "phase": record["phase"],
                "ended_at": record.get("ended_at"),
                "blocks": len(blocks),
                "stages": [{"name": st.get("name"), "status": st.get("status")} for st in record["stages"]],
            }
        )
    return out


@app.post("/api/agent/builds/{build_id}/continue")
def agent_continue(build_id: str, req: AgentText, request: Request) -> dict[str, Any]:
    """Carry on with an ended build from the user's message (see
    BuildController.reopen) -- the current build, or one brought back from
    its saved log."""
    if not re.fullmatch(r"build_[0-9a-f]+", build_id):
        raise HTTPException(400, "bad build id")
    ws = current_workspace()
    _set_agent_callback(ws, request)
    current = ws.agent.build
    if current is not None and current.id == build_id:
        return _agent_call(lambda: ws.agent.reopen(req.text))
    path = next((p for p in _saved_build_logs() if p.stem == build_id), None)
    if path is None:
        raise HTTPException(404, f"no saved log for {build_id}")
    record = json.loads(path.read_text(encoding="utf-8"))
    build = AgentBuild.from_record(ws.session, ws.run_slot, record, path)
    try:
        ws.agent.loop_factory(build.build_llm, "build")
    except Exception as e:  # noqa: BLE001 -- see agent_start
        raise HTTPException(400, f"build LLM ({build.build_llm.provider}): {e}")
    return _agent_call(lambda: ws.agent.reopen(req.text, build=build, token=secrets.token_urlsafe(24)))


@app.post("/api/agent/builds/current/recheck")
def agent_recheck() -> dict[str, Any]:
    return _agent_call(_agent().recheck)


@app.post("/api/agent/builds/current/run_upstream")
def agent_run_upstream() -> dict[str, Any]:
    return _agent_call(_agent().run_upstream)


@app.post("/api/agent/builds/current/proceed")
def agent_proceed() -> dict[str, Any]:
    return _agent_call(_agent().proceed)


@app.post("/api/agent/builds/current/feedback")
def agent_feedback(req: AgentText) -> dict[str, Any]:
    agent = _agent()
    return _agent_call(lambda: agent.feedback(req.text))


@app.post("/api/agent/builds/current/approve")
def agent_approve() -> dict[str, Any]:
    return _agent_call(_agent().approve)


@app.post("/api/agent/builds/current/stop")
def agent_stop() -> dict[str, Any]:
    return _agent_call(_agent().stop)


@app.post("/api/agent/builds/current/discard")
def agent_discard() -> dict[str, Any]:
    return _agent_call(_agent().discard)


def _require_agent_token(token: str | None) -> AgentBuild:
    agent = _agent()
    build = agent.build
    if build is None or not agent.token or not secrets.compare_digest(token or "", agent.token):
        raise HTTPException(403, "not the current AI build's token")
    return build


@app.get("/api/agent/mcp/tools")
def agent_mcp_tools(x_agent_token: str | None = Header(default=None)) -> list[dict[str, Any]]:
    """The MCP bridge's tool list (see agent/mcp_server.py): the tools for
    the build's current phase."""
    build = _require_agent_token(x_agent_token)
    return [t.definition() for t in tools_for_phase(build.phase, allow_new=build.options.allow_new_blocks)]


@app.post("/api/agent/mcp/call")
def agent_mcp_call(req: AgentToolCall, x_agent_token: str | None = Header(default=None)) -> dict[str, Any]:
    build = _require_agent_token(x_agent_token)
    return build.call_tool(req.name, req.args)


from .library_api import router as _library_router  # noqa: E402 -- reads _session() from this module at call time

app.include_router(_library_router)

from .assistant_api import router as _assistant_router  # noqa: E402 -- likewise

app.include_router(_assistant_router)


# ---- version, auth and CORS (opt-in for embedding, e.g. the VS Code extension)

# Bumped when a change to the HTTP API would break an older client (the VS
# Code extension refuses a backend whose level it doesn't know).
API_COMPAT_LEVEL = 1


@app.get("/api/version")
def version_ep() -> dict[str, Any]:
    from importlib import metadata

    try:
        version = metadata.version("quantology-modelmaker")
    except metadata.PackageNotFoundError:
        version = "0+unknown"
    return {"version": version, "api": API_COMPAT_LEVEL}


# Paths the auth token doesn't cover: liveness, and the claude CLI agent's
# MCP bridge, which carries its own per-build X-Agent-Token instead.
_AUTH_EXEMPT = ("/api/health", "/api/agent/mcp/")


def _token_matches(given: str, token: str) -> bool:
    # As bytes: compare_digest rejects non-ASCII str, which a header can be.
    return secrets.compare_digest(given.encode(), token.encode())


def _auth_ok(request: Request, token: str) -> bool:
    header = request.headers.get("authorization", "")
    if header.startswith("Bearer ") and _token_matches(header[7:], token):
        return True
    # <img src> and file downloads can't send a header, so a GET may carry
    # the token in the query string instead -- never a mutating request.
    query = request.query_params.get("token")
    return request.method in ("GET", "HEAD") and query is not None and _token_matches(query, token)


@app.middleware("http")
async def _auth_token(request: Request, call_next):
    """With MODELMAKER_AUTH_TOKEN set (the VS Code extension sets a random
    one per backend), every /api request needs it; unset -- the default --
    nothing is checked, exactly as before."""
    token = os.environ.get("MODELMAKER_AUTH_TOKEN")
    if (
        token
        and request.method != "OPTIONS"  # CORS preflights never carry credentials
        and request.url.path.startswith("/api/")
        and not request.url.path.startswith(_AUTH_EXEMPT)
        and not _auth_ok(request, token)
    ):
        return JSONResponse({"detail": "missing or invalid auth token"}, status_code=401)
    return await call_next(request)


def _cors_kwargs() -> dict[str, Any]:
    """The Vite dev server's origins, plus MODELMAKER_CORS_ORIGIN_REGEX when
    set (the VS Code extension sets it to match its webview origin)."""
    kwargs: dict[str, Any] = {
        "allow_origins": ["http://localhost:5173", "http://127.0.0.1:5173"],
        "allow_methods": ["*"],
        "allow_headers": ["*"],
    }
    regex = os.environ.get("MODELMAKER_CORS_ORIGIN_REGEX")
    if regex:
        kwargs["allow_origin_regex"] = regex
        # A cross-origin download reads its filename from this header.
        kwargs["expose_headers"] = ["Content-Disposition"]
    return kwargs


# Added last so it's outermost: 401s and 409s carry CORS headers too, which
# a cross-origin client needs to read them.
app.add_middleware(CORSMiddleware, **_cors_kwargs())


# Serve the built frontend (from `npm run build` in frontend/, which emits
# into this directory) if present, so `modelmaker-api` alone can serve the
# whole app on one port. Mounted last so it never shadows the /api routes
# above. Absent in a dev checkout that hasn't built the frontend -- run the
# Vite dev server separately in that case.
_STATIC_DIR = Path(__file__).parent / "static"
if _STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=_STATIC_DIR, html=True), name="frontend")


# ---- compatibility aliases --------------------------------------------------
#
# Before workspaces, the per-user state was these module globals; code and
# tests built on this module still read and replace them (api.SESSION = ...,
# monkeypatch.setattr(api, "AGENT", ...)). They stay, as aliases for the
# *default* workspace's objects -- never the current request's: reading or
# assigning one is the same as doing it on DEFAULT_WORKSPACE. Module
# attributes can't be properties, so the module's class is swapped for a
# subclass that has them (the documented way to customise attribute access
# on a module).


def _default_alias(attr: str, doc: str) -> property:
    def fget(module: types.ModuleType) -> Any:
        return getattr(DEFAULT_WORKSPACE, attr)

    def fset(module: types.ModuleType, value: Any) -> None:
        setattr(DEFAULT_WORKSPACE, attr, value)

    return property(fget, fset, doc=doc)


class _ApiModule(types.ModuleType):
    SESSION = _default_alias("session", "DEFAULT_WORKSPACE.session")
    RUN_SLOT = _default_alias("run_slot", "DEFAULT_WORKSPACE.run_slot")
    AGENT = _default_alias("agent", "DEFAULT_WORKSPACE.agent")
    LLM_SETTINGS = _default_alias("llm_settings", "DEFAULT_WORKSPACE.llm_settings")


sys.modules[__name__].__class__ = _ApiModule


def main() -> None:
    """Entry point for the `modelmaker-api` console script."""
    import uvicorn

    from .runner import WORKER_POOL

    # Here, not at import: spawned workers re-import this module.
    WORKER_POOL.prewarm()
    uvicorn.run(
        "modelmaker.api:app",
        host=os.environ.get("MODELMAKER_HOST", "127.0.0.1"),
        port=int(os.environ.get("MODELMAKER_PORT", "8001")),
    )


if __name__ == "__main__":
    main()
