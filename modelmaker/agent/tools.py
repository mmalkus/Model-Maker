"""The tools an AI build calls, as plain functions of (build, **args) with a
hand-written JSON schema each. The same table backs every loop -- the
in-process API loops and the MCP server the claude CLI talks to -- so the
guards here (ownership, excluded columns, no rows) hold whichever model
or provider is driving. See /agent-builder-proposal.md §5-§6."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from typing import Any, Callable

import polars as pl

from .. import block_library, library_store
from ..blocks.base import BLOCK_REGISTRY, BlockDefinition
from ..llm.redact import column_info_for_llm
from ..packet import ColumnRole, DataFramePacket
from ..runslot import RunBusy, RunFailed
from ..session import new_id, wire_is_valid
from . import catalogue, leakage
from .build import AWAITING_APPROVAL, AWAITING_INPUT, BUILDING, PLANNING, STAGE_ACTIVE, STAGE_DONE, STAGE_SKIPPED, AgentBuild, ToolError
from .hint_rules import REFITTED, duplicated, kept_hints, next_drop
from .hints import decision_hints, size_hints
from .layout import Placer, next_lane_order

READ = frozenset({PLANNING, BUILDING})
WRITE = frozenset({BUILDING})


@dataclass
class Tool:
    name: str
    description: str
    schema: dict[str, Any]
    fn: Callable[..., dict[str, Any]]
    phases: frozenset[str]

    def definition(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "input_schema": self.schema}


TOOLS: dict[str, Tool] = {}


def tool(name: str, description: str, properties: dict[str, Any], required: list[str], phases: frozenset[str]):
    def reg(fn):
        TOOLS[name] = Tool(
            name=name,
            description=description,
            schema={"type": "object", "properties": properties, "required": required, "additionalProperties": False},
            fn=fn,
            phases=phases,
        )
        return fn

    return reg


# The tools that write new blocks (library drafts) -- left out when a build
# has new blocks turned off (BuildOptions.allow_new_blocks).
NEW_BLOCK_TOOLS = frozenset({"create_library_block", "update_library_block"})


def tools_for_phase(phase: str, allow_new: bool = True) -> list[Tool]:
    return [t for t in TOOLS.values() if phase in t.phases and (allow_new or t.name not in NEW_BLOCK_TOOLS)]


# ---- shared helpers ----------------------------------------------------------

_STR = {"type": "string"}
_BLOCK = {"type": "string", "description": "A block id, as returned by get_graph/add_block."}


def _strip_none(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None}


def _json_preview(value: Any, limit: int = 6000) -> Any:
    """A JSON-safe copy of `value`, or a truncated JSON string when big."""
    try:
        text = json.dumps(value, default=str)
    except (TypeError, ValueError):
        return repr(value)[:limit]
    if len(text) > limit:
        return {"truncated_json": text[:limit] + "..."}
    return json.loads(text)


def summarize_value(value: Any, with_stats: bool = True) -> dict[str, Any]:
    """What the model sees of one output value. Dataframes: schema, roles,
    row count and redacted summary statistics -- never rows. Everything
    else (metrics, model summaries, simulation results) is already an
    aggregate and goes through as truncated JSON; images only by size."""
    if isinstance(value, DataFramePacket):
        packet = value.compute_summary() if with_stats else value
        summary = packet.summary or {}
        columns = []
        for name, meta in packet.schema_meta.items():
            info = column_info_for_llm(name, meta, summary.get(name) if with_stats else None)
            entry = _strip_none(
                {
                    "name": info.name,
                    "dtype": info.dtype,
                    "role": info.role,
                    "nulls": info.null_count or None,
                    "distinct": info.n_unique,
                    "mean": info.mean,
                    "std": info.std,
                    "min": info.min,
                    "max": info.max,
                }
            )
            if meta.tags:
                entry["tags"] = meta.tags
            columns.append(entry)
        return {"type": "dataframe", "row_count": packet.data.height, "columns": columns}
    if isinstance(value, (bytes, bytearray)):
        return {"type": "image", "bytes": len(value), "note": "images aren't shown to the build"}
    return {"type": type(value).__name__, "value": _json_preview(value)}


# A statistics table's rows (see BlockSpec.aggregate_outputs): at most this
# many, and at most this much JSON -- a bins table for 30 features is a
# few hundred rows.
TABLE_ROW_LIMIT = 200
TABLE_CHAR_LIMIT = 20_000


# What run_to (and so plan_stage, per step) reports of a block that ran:
# enough to check the step without a get_output_summary round trip, which
# re-sends the whole conversation. A statistics table comes whole when its
# rows fit REPORT_TABLE_CHARS; a dataframe brings its target rate and the
# statistics of the columns the block added (a split's samples, WoE
# columns, a score) -- not all of them, which get_output_summary has.
REPORT_TABLE_CHARS = 6_000
REPORT_NEW_COLUMNS = 8


def _input_columns(b: AgentBuild, block_id: str) -> set[str] | None:
    """The columns of the dataframes wired into a block; None when one
    can't be read (then nothing counts as new)."""
    cols: set[str] = set()
    for wire in b.session.graph.input_wires(block_id).values():
        try:
            _, value = b.current_output(wire.from_block, wire.from_port)
        except ToolError:
            return None
        if isinstance(value, DataFramePacket):
            cols.update(value.data.columns)
    return cols


def _dataframe_report(b: AgentBuild, block_id: str, packet: DataFramePacket) -> dict[str, Any]:
    columns = list(packet.data.columns)
    out: dict[str, Any] = {"type": "dataframe", "row_count": packet.data.height, "columns": columns}
    targets = [n for n, m in packet.schema_meta.items() if m.role == ColumnRole.TARGET and n in columns]
    seen = _input_columns(b, block_id)
    new = [] if seen is None else [c for c in columns if c not in seen]
    if not new and not targets:
        return out
    full = summarize_value(packet)
    by_name = {c["name"]: c for c in full["columns"]}
    for t in targets:
        if "mean" in by_name.get(t, {}):
            out[f"{t}_mean"] = by_name[t]["mean"]
    if new:
        out["new_columns"] = [by_name[c] for c in new[:REPORT_NEW_COLUMNS] if c in by_name]
        if len(new) > REPORT_NEW_COLUMNS:
            out["new_columns_note"] = f"{len(new) - REPORT_NEW_COLUMNS} more new columns -- get_output_summary has them"
    return out


def run_report(b: AgentBuild, block_id: str) -> dict[str, Any]:
    """Each output of a block that just ran green (see REPORT_TABLE_CHARS)."""
    blk = b.session.graph.blocks[block_id]
    outputs: dict[str, Any] = {}
    for p in blk.outputs:
        try:
            _, value = b.current_output(block_id, p.name)
        except ToolError:
            continue
        if isinstance(value, DataFramePacket) and is_statistics_table(b, block_id, p.name):
            table = table_rows(value, char_limit=REPORT_TABLE_CHARS)
            if table.get("rows_shown"):
                table = {
                    "type": "statistics_table",
                    "row_count": table["row_count"],
                    "columns": table["columns"],
                    "note": "too big to show here -- get_output_summary shows its rows",
                }
            outputs[p.name] = table
        elif isinstance(value, DataFramePacket):
            outputs[p.name] = _dataframe_report(b, block_id, value)
        else:
            outputs[p.name] = summarize_value(value, with_stats=False)
    return outputs


def is_statistics_table(b: AgentBuild, block_id: str, port: str) -> bool:
    return is_statistics_output(b.session.graph, block_id, port)


def is_statistics_output(graph, block_id: str, port: str) -> bool:
    """Whether a block's output port is one its definition declares a
    statistics table. Honored for built-ins only: a library block's flag
    is its author's claim (or the build's own, for a draft), which can't
    vouch for its rows."""
    block = graph.blocks.get(block_id)
    if block is None or block.definition is not None:
        return False
    spec = BLOCK_REGISTRY.get(block.category)
    return spec is not None and port in spec.aggregate_outputs


def _round(value: Any) -> Any:
    if isinstance(value, float):
        return float(f"{value:.6g}")
    return value


def table_rows(packet: DataFramePacket, char_limit: int | None = None) -> dict[str, Any]:
    """A statistics table as the model sees it: its rows, rounded, within
    TABLE_ROW_LIMIT and char_limit (default TABLE_CHAR_LIMIT) -- id-role
    columns left out even here."""
    char_limit = TABLE_CHAR_LIMIT if char_limit is None else char_limit
    df = packet.data
    keep = [n for n, m in packet.schema_meta.items() if m.role != ColumnRole.ID and n in df.columns]
    rows = [{k: _round(v) for k, v in r.items()} for r in df.select(keep).head(TABLE_ROW_LIMIT).iter_rows(named=True)]
    while rows and len(json.dumps(rows, default=str)) > char_limit:
        rows = rows[: len(rows) * 3 // 4]
    rows = json.loads(json.dumps(rows, default=str))
    out: dict[str, Any] = {"type": "statistics_table", "row_count": df.height, "columns": keep, "rows": rows}
    if len(rows) < df.height:
        out["rows_shown"] = f"the first {len(rows)} of {df.height} rows -- the rest are left out"
    return out


_FEATURE_PARAM = re.compile(r"^(features?|cols?|columns?|risk_factors|by|on|x|y)$|_cols?$|_columns?$")


def check_excluded(b: AgentBuild, params: dict[str, Any], where: str) -> None:
    excluded = b.excluded_columns()
    if not excluded:
        return
    for name, value in (params or {}).items():
        if not _FEATURE_PARAM.search(name):
            continue
        values = value if isinstance(value, list) else [value]
        hits = sorted({v for v in values if isinstance(v, str) and v in excluded})
        if hits:
            raise ToolError(
                f"{where}: param {name!r} names {hits}, which the user tagged 'excluded' -- excluded columns "
                "must not be used. Leave them out."
            )


SUSPICIOUS_BAND = "suspicious"  # fit_binning's iv_band for IV >= 0.5


def block_hints(b: AgentBuild, block_id: str) -> list[str]:
    """Decision hints (see hints.py) for a block that just ran green."""
    blk = b.session.graph.blocks[block_id]
    outputs = {}
    for p in blk.outputs:
        try:
            outputs[p.name] = b.current_output(block_id, p.name)[1]
        except ToolError:
            continue
    # Size applies to every block: a large table is worth reducing before
    # whatever comes next, whichever block made it.
    return decision_hints(blk.resolve(), outputs) + size_hints(outputs, b.sample_scale)


def suspicious_features(b: AgentBuild) -> dict[str, float | None]:
    """{feature: IV} for every feature a fit_binning in the graph banded
    'suspicious' -- an IV that high can mean leakage (the column is measured
    after the snapshot date or is partly the outcome), or a legitimate strong
    driver known at the snapshot."""

    def summary(bid: str) -> Any:
        try:
            return b.current_output(bid, "summary")[1]
        except ToolError:
            return None

    return suspicious_in_graph(b.session.graph, summary)


def suspicious_in_graph(graph, summary_of: Callable[[str], Any]) -> dict[str, float | None]:
    """suspicious_features for any graph: `summary_of(block_id)` is that
    fit_binning's last `summary` output, or None when it has none -- so the
    VS Code chat tools (assistant_api) get the same check without a build."""
    out: dict[str, float | None] = {}
    for bid, blk in graph.blocks.items():
        if blk.definition is not None or blk.category != "fit_binning":
            continue
        value = summary_of(bid)
        if not isinstance(value, DataFramePacket) or not {"feature", "iv_band"} <= set(value.data.columns):
            continue
        for row in value.data.filter(pl.col("iv_band") == SUSPICIOUS_BAND).iter_rows(named=True):
            out[row["feature"]] = row.get("iv")
    return out


def flag_suspicious(b: AgentBuild, category: str, params: dict[str, Any], where: str) -> str | None:
    """When a model-fitting block's features include one fit_binning banded
    'suspicious' (directly or as its _woe column), record a concern the
    user will see at the stage review and in the report -- whatever the
    model says about it -- and return a warning for the tool result."""
    spec = catalogue.lookup(category)
    if spec is None or "regression" not in spec.tags:
        return None
    suspicious = suspicious_features(b)
    if not suspicious:
        return None
    used = set()
    for name, value in (params or {}).items():
        if _FEATURE_PARAM.search(name):
            used |= {v for v in (value if isinstance(value, list) else [value]) if isinstance(v, str)}
    hits = sorted({base for v in used for base in (v, v.removesuffix("_woe")) if base in suspicious})
    if not hits:
        return None
    for feature in hits:
        iv = suspicious[feature]
        b.add_concern(
            f"{where} uses {feature}{f' (IV {iv:.2f})' if isinstance(iv, float) else ''}, which fit_binning banded "
            "'suspicious' -- an IV that high can mean leakage: confirm it is known at the snapshot date."
        )
    return (
        f"{', '.join(hits)} {'was' if len(hits) == 1 else 'were'} banded 'suspicious' by fit_binning (IV >= 0.5): "
        "very strong, which can mean leakage (measured after the snapshot, or partly the outcome) or a legitimate "
        "driver known at the snapshot. This is recorded as a concern for the user. Unless they have already agreed "
        "to it or it is clearly known at the snapshot date, ask_user before keeping it in the model."
    )


def check_code_excluded(b: AgentBuild, code: str) -> None:
    hits = sorted(c for c in b.excluded_columns() if f'"{c}"' in code or f"'{c}'" in code)
    if hits:
        raise ToolError(f"the block's code references {hits}, which the user tagged 'excluded' -- leave them out")


def resolve_lane(b: AgentBuild, lane: str) -> str:
    """A lane argument may be an existing lane id, an existing lane's name
    (case-insensitive), a plan stage key, or a new name (creates a lane)."""
    graph = b.session.graph
    lane_map = b.lane_map
    if lane in lane_map and lane_map[lane] in graph.lanes:
        return lane_map[lane]
    if lane in graph.lanes:
        return lane
    for lane_id, l in graph.lanes.items():
        if l.name.strip().lower() == lane.strip().lower():
            return lane_id
    stage = next((st for st in (b.plan or {}).get("stages", []) if st.get("key") == lane), None)
    name = stage["name"] if stage else lane
    lane_id = new_id("lane")
    with b.session.edit():
        b.session.set_lane(lane_id, name, next_lane_order(graph))
    lane_map[lane] = lane_id
    b.owned_lanes.add(lane_id)
    b.log("lane", lane=lane_id, name=name)
    return lane_id


def _block_brief(b: AgentBuild, bid: str) -> dict[str, Any]:
    block = b.session.graph.blocks[bid]
    runner = b.session.runner
    status = runner.status(bid)
    st = runner.state.get(bid)
    out = {
        "id": bid,
        "name": block.name,
        "category": block.category,
        "lane": block.lane,
        "status": status,
        "params": block.params,
        "inputs": [f"{p.name}:{p.type}" for p in block.inputs],
        "outputs": [f"{p.name}:{p.type}" for p in block.outputs],
        "owned_by_this_build": b.is_owned(bid),
    }
    if block.definition is not None:
        out["library_block"] = True
    if bid in b.anchors:
        out["anchor"] = True
    if bid in b.approved_changes:
        out["approved_change"] = [c.get("change") for c in b.approved_changes[bid]]
    if block.column_role_overrides:
        out["column_roles"] = block.column_role_overrides
    if status == "red" and st and st.last_error:
        out["error"] = st.last_error[-600:]
    if status == "orange":
        out["stale_reason"] = runner.stale_reason(bid)
    return out


# ---- read-only tools -----------------------------------------------------


@tool(
    "list_block_types",
    "List the blocks with a given tag (e.g. pd, regression, calibration; 'library' lists the user's own "
    "library blocks): category and a one-sentence summary. Without a tag, lists the tags. Call "
    "describe_block_type for a block's ports and parameters before adding it.",
    {"tag": _STR},
    [],
    READ,
)
def list_block_types(b: AgentBuild, tag: str | None = None) -> dict[str, Any]:
    if not tag:
        return {"tags": catalogue.list_tags(_lib(b)), "next": "call list_block_types with one of these tags"}
    try:
        return {"tag": tag, "blocks": catalogue.list_blocks_for_tag(tag, _lib(b))}
    except KeyError as e:
        raise ToolError(str(e.args[0])) from None


@tool(
    "describe_block_type",
    "Full documentation for one block (built-in or from the user's library): docstring, parameters "
    "(types, defaults, which auto-fill from a column role), and ports.",
    {"category": _STR},
    ["category"],
    READ,
)
def describe_block_type(b: AgentBuild, category: str) -> dict[str, Any]:
    try:
        return catalogue.describe_block_type(category, _lib(b))
    except KeyError as e:
        raise ToolError(str(e)) from None


@tool(
    "get_graph",
    "The current graph: lanes, every block (id, name, category, lane, status, params, ports, whether this "
    "build created it, errors) and every wire. Anchors are the blocks the user asked you to build from.",
    {},
    [],
    READ,
)
def get_graph(b: AgentBuild) -> dict[str, Any]:
    graph = b.session.graph
    return {
        "lanes": [
            {"id": lid, "name": l.name, "order": l.order}
            for lid, l in sorted(graph.lanes.items(), key=lambda kv: kv[1].order)
        ],
        "blocks": [_block_brief(b, bid) for bid in graph.topo_order()],
        "wires": [
            {
                "id": wid,
                "from": f"{w.from_block}.{w.from_port}",
                "to": f"{w.to_block}.{w.to_port}",
                "valid": wire_is_valid(graph, w),
                "owned_by_this_build": wid in b.owned_wires,
            }
            for wid, w in graph.wires.items()
        ],
    }


@tool(
    "get_output_summary",
    "Summary of a block's last successful output on one port: for a dataframe the columns (dtype, role, "
    "null count, distinct count, mean/std/min/max) and row count -- never the rows themselves; for a "
    "statistics table (e.g. fit_binning's summary, compare_samples' table -- one row per feature, bin or "
    "sample) its rows; for a metric or model the value. Defaults to the block's first output port.",
    {"block": _BLOCK, "port": _STR},
    ["block"],
    READ,
)
def get_output_summary(b: AgentBuild, block: str, port: str | None = None) -> dict[str, Any]:
    port, value = b.current_output(block, port)
    status = b.session.runner.status(block)
    if isinstance(value, DataFramePacket) and is_statistics_table(b, block, port):
        summary = table_rows(value)
    else:
        summary = summarize_value(value)
    out = {"block": block, "port": port, "status": status, **summary}
    if status == "orange":
        out["note"] = "this output is stale (the block or its upstream changed since it ran) -- run_to it for a current one"
    return out


@tool(
    "get_block_error",
    "A block's last error, with its params -- and its code, for a library block.",
    {"block": _BLOCK},
    ["block"],
    READ,
)
def get_block_error(b: AgentBuild, block: str) -> dict[str, Any]:
    blk = b.require_block(block)
    st = b.session.runner.state.get(block)
    out = {"status": b.session.runner.status(block), "error": st.last_error if st else None, "params": blk.params}
    if blk.definition is not None:
        d = blk.resolve()
        out["code"] = d.code
        out["meta"] = d.metadata
    return out


# ---- planning ------------------------------------------------------------------
#
# Two levels (see /agent-builder-proposal.md §4.2): the plan phase submits
# an outline of stages for the user to approve (submit_plan); the build
# then plans each stage's blocks (plan_stage) just before building it,
# with the earlier stages' real results in hand, and reports back when the
# stage is done (complete_stage).

_PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "description": "One or two sentences: what you'll build."},
        "assumptions": {"type": "array", "items": _STR},
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": _STR,
                    "options": {
                        "type": "array",
                        "items": _STR,
                        "description": "Short likely answers the user can pick with one click (they can still "
                        "type their own). Leave out for open questions.",
                    },
                },
                "required": ["question"],
            },
            "description": "Anything you need the user to decide before building. Non-empty blocks approval until answered.",
        },
        "stages": {
            "type": "array",
            "description": "The modelling stages, in build order. Each is built into one lane.",
            "items": {
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "Plan-local id, e.g. prep, est, val."},
                    "name": {"type": "string", "description": "The lane name, e.g. Estimation."},
                    "goal": {
                        "type": "string",
                        "description": "What this stage does and produces, with the decisions that shape it "
                        "(e.g. split design, model family, which metrics). Not individual blocks.",
                    },
                    "lane": {"type": "string", "description": "An existing lane id to build into, instead of a new lane."},
                    "blocks": {
                        "type": "array",
                        "items": _STR,
                        "description": "The registry categories this stage will most likely use -- their docs are "
                        "handed to the build when the stage starts.",
                    },
                },
                "required": ["key", "name", "goal", "blocks"],
            },
        },
        "changes_to_existing": {
            "type": "array",
            "description": "Changes to blocks that already exist (params, or wiring into their inputs). Each needs user approval.",
            "items": {
                "type": "object",
                "properties": {"block": _STR, "change": _STR, "why": _STR},
                "required": ["block", "change", "why"],
            },
        },
    },
    "required": ["summary", "stages"],
}

_STEP_SCHEMA = {
    "type": "object",
    "properties": {
        "ref": {"type": "string", "description": "Plan-local id, e.g. s1 -- unique across the whole build."},
        "category": {"type": "string", "description": "The block's own name, e.g. train_test_split (not its tag, e.g. sampling), or 'custom'."},
        "instruction": {"type": "string", "description": "For custom steps: what the code will do."},
        "lane": {"type": "string", "description": "A stage key or an existing lane id. Defaults to this stage's lane."},
        "name": _STR,
        "inputs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "port": _STR,
                    "from": {"type": "string", "description": "The ref of a step (of this call, or one already built, in any stage) or an existing block id."},
                    "from_port": _STR,
                },
                "required": ["port", "from", "from_port"],
            },
        },
        "params": {"type": "object"},
        "keep": {
            "type": "array",
            "items": _STR,
            "description": "Required for a regression fit: the drivers the user said the model has, which the app then never drops when it refits (see plan_stage). [] if they left the choice to you.",
        },
        "why": _STR,
    },
    "required": ["ref", "category", "name", "inputs", "why"],
}


def _lib(b: AgentBuild | None) -> bool:
    """Whether this build may use the user's library blocks (yes, for a
    catalogue read outside a build)."""
    return b is None or b.options.use_library_blocks


def _step_ports(step: dict[str, Any]) -> tuple[dict[str, str] | None, dict[str, str] | None]:
    """(inputs, outputs) as {port: type} for a plan step, or None when not
    knowable (custom steps' inputs are whatever they declare)."""
    if step.get("category") == "custom":
        return None, {"out": "dataframe"}
    spec = catalogue.lookup(step["category"])
    return {p.name: p.type for p in spec.inputs}, {p.name: p.type for p in spec.outputs}


def validate_plan(b: AgentBuild, plan: dict[str, Any]) -> list[str]:
    """The outline: stages with unique keys, each a new lane or an existing
    one; changes_to_existing naming real blocks."""
    graph = b.session.graph
    errors: list[str] = []
    stages = plan.get("stages") or []
    if not stages:
        errors.append("plan has no stages")
    keys: set[str] = set()
    for i, stage in enumerate(stages):
        key = stage.get("key")
        where = f"stage {key or i}"
        if not key or key in keys or key in graph.lanes:
            errors.append(f"{where}: key must be unique and not an existing lane id")
        keys.add(key)
        if not (stage.get("goal") or "").strip():
            errors.append(f"{where}: needs a goal")
        if not stage.get("blocks"):
            errors.append(f"{where}: list the registry blocks it will most likely use in `blocks`")
        known = catalogue.available(_lib(b))
        unknown = [c for c in stage.get("blocks") or [] if c not in known or c in catalogue.AGENT_DISALLOWED]
        if unknown:
            hints = "; ".join(f"{c!r}{catalogue.unknown_category_hint(c, _lib(b))}" for c in unknown)
            errors.append(f"{where}: blocks {unknown} aren't blocks an AI build can add ({hints})")
        lane = stage.get("lane")
        if lane is not None and lane not in graph.lanes:
            errors.append(f"{where}: lane {lane!r} isn't an existing lane id -- leave it out to create a new lane")
    errors += leakage.outline_order_problems(stages, catalogue.available(_lib(b)))
    for change in plan.get("changes_to_existing") or []:
        if change.get("block") not in graph.blocks:
            errors.append(f"changes_to_existing: no such block {change.get('block')!r}")
    return errors


def validate_steps(b: AgentBuild, steps: list[dict[str, Any]]) -> list[str]:
    """One stage's steps: real categories and ports, lanes that exist (or a
    stage key), inputs from an earlier step of this call, a step already
    built (in any stage) or an existing block, refs unique across the
    whole build. Fills in a missing lane with the current stage's, and the
    block id for an input naming a step built earlier."""
    graph = b.session.graph
    malformed = [f"step {i}: ref must be text, not {step['ref']!r}" for i, step in enumerate(steps) if not isinstance(step.get("ref"), str | None)]
    if malformed:  # refs tie the steps together: nothing else can be checked
        return malformed
    built = _step_blocks(b)
    listed = {step.get("ref") for step in steps}
    errors: list[str] = []
    stage = b.current_stage
    stage_keys = {st["key"] for st in b.stages}
    taken = {
        s["ref"] for st in b.stages if st is not stage and st.get("plan") for s in st["plan"]["steps"]
    }
    if not steps:
        errors.append("the stage plan has no steps")
    refs: dict[str, dict[str, Any]] = {}
    for i, step in enumerate(steps):
        where = f"step {step.get('ref') or i}"
        ref = step.get("ref")
        if not ref or ref in refs or ref in graph.blocks:
            errors.append(f"{where}: ref must be unique and not an existing block id")
        elif ref in taken:
            errors.append(f"{where}: ref {ref!r} was used by an earlier stage -- pick a new one")
        cat = step.get("category")
        if cat != "custom" and catalogue.lookup(cat, _lib(b)) is None:
            errors.append(f"{where}: unknown category {cat!r}{catalogue.unknown_category_hint(cat, _lib(b))}")
            refs[ref] = step
            continue
        if cat in catalogue.AGENT_DISALLOWED:
            errors.append(f"{where}: {cat} can't be added by an AI build ({catalogue.AGENT_DISALLOWED[cat]})")
        if cat == "custom" and not b.options.allow_new_blocks:
            errors.append(f"{where}: new blocks are turned off for this build -- use registry blocks")
        elif cat == "custom" and not step.get("instruction"):
            errors.append(f"{where}: custom steps need an instruction")
        if not step.get("lane") and stage is not None:
            step["lane"] = stage["key"]
        lane = step.get("lane")
        if lane not in stage_keys and lane not in graph.lanes:
            errors.append(f"{where}: lane {lane!r} is neither a stage key nor an existing lane id")
        in_ports, _ = _step_ports(step)
        for inp in step.get("inputs") or []:
            src = inp.get("from")
            if src not in listed and src not in graph.blocks and src in built:
                src = inp["from"] = built[src]
            if src in refs:
                src_step = refs[src]
                valid_src = src_step.get("category") == "custom" or catalogue.lookup(src_step.get("category"), _lib(b)) is not None
                src_out = _step_ports(src_step)[1] if valid_src else None
            elif src in graph.blocks:
                src_out = {p.name: p.type for p in graph.blocks[src].outputs}
            elif src in taken:
                errors.append(f"{where}: {src!r} is an earlier stage's step whose block isn't there any more")
                continue
            elif src in listed:
                errors.append(f"{where}: {src!r} comes later in this plan -- list it before the steps that use it")
                continue
            else:
                errors.append(f"{where}: input from {src!r} is neither a step ref nor an existing block id")
                continue
            if src_out is not None and inp.get("from_port") not in src_out:
                errors.append(f"{where}: {src!r} has no output port {inp.get('from_port')!r} (has {sorted(src_out)})")
                continue
            if in_ports is not None and inp.get("port") not in in_ports:
                errors.append(f"{where}: {cat} has no input port {inp.get('port')!r} (has {sorted(in_ports)})")
                continue
            if src_out is not None and in_ports is not None:
                a, bt = src_out[inp["from_port"]], in_ports[inp["port"]]
                if a != bt and "any" not in (a, bt):
                    errors.append(f"{where}: can't wire {a} output {src}.{inp['from_port']} into {bt} input {inp['port']}")
        refs[ref] = step
    if not errors:
        errors += _plan_leaks(b, steps)
    return errors


def leak_graph(graph) -> tuple[dict[str, leakage.Node], list[leakage.Edge]]:
    """A graph as leakage.find_leaks sees it: its blocks and wires."""
    nodes = {
        bid: leakage.Node(bid, blk.name, blk.category, {p.name: p.type for p in blk.inputs}, {p.name: p.type for p in blk.outputs})
        for bid, blk in graph.blocks.items()
    }
    edges = [leakage.Edge(w.from_block, w.from_port, w.to_block, w.to_port) for w in graph.wires.values()]
    return nodes, edges


def _leak_graph(
    b: AgentBuild, steps: list[dict[str, Any]] | None = None, wire: tuple[str, str, str, str] | None = None
) -> tuple[dict[str, leakage.Node], list[leakage.Edge], dict[str, str]]:
    """The graph as leakage.find_leaks sees it -- the real one, plus a
    stage's planned steps (each step's planned inputs replacing whatever
    its built block is wired to) or one wire about to be connected.
    Returns (nodes, edges, node id -> step ref)."""
    nodes, edges = leak_graph(b.session.graph)
    planned: dict[str, str] = {}
    if steps:
        built = _step_blocks(b)
        for step in steps:
            cat = step.get("category")
            if cat != "custom" and catalogue.lookup(cat, _lib(b)) is None:
                continue
            nid = built.get(step["ref"], step["ref"])
            planned[nid] = step["ref"]
            if nid not in nodes:
                ins, outs = _step_ports(step)
                nodes[nid] = leakage.Node(nid, step.get("name") or step["ref"], cat, ins or {}, outs or {})
            edges = [e for e in edges if e.dst != nid]
            for inp in step.get("inputs") or []:
                edges.append(leakage.Edge(built.get(inp["from"], inp["from"]), inp["from_port"], nid, inp["port"]))
    if wire is not None:
        src, src_port, dst, dst_port = wire
        edges = [e for e in edges if not (e.dst == dst and e.dst_port == dst_port)]
        edges.append(leakage.Edge(src, src_port, dst, dst_port))
    return nodes, edges, planned


def _plan_leaks(b: AgentBuild, steps: list[dict[str, Any]]) -> list[str]:
    """Holdout leakage a stage plan would create (see agent/leakage.py)."""
    nodes, edges, planned = _leak_graph(b, steps=steps)
    out = []
    for leak in leakage.find_leaks(nodes, edges):
        step = planned.get(leak.block) or planned.get(leak.fitter)
        if step:
            out.append(f"step {step}: {leak.message} (If the user wants it anyway, they can wire it themselves.)")
    return out


def flag_leaks(b: AgentBuild) -> None:
    """Record any holdout leakage left in the graph -- e.g. among the
    user's own blocks -- as a concern for the stage summary and report."""
    nodes, edges, _ = _leak_graph(b)
    for leak in leakage.find_leaks(nodes, edges):
        b.add_concern(leak.message)


def layout_plan(b: AgentBuild, plan: dict[str, Any]) -> None:
    """Attach the ghost bands (see §4.2) of the lanes the outline would
    create, one per stage that doesn't name an existing lane."""
    graph = b.session.graph
    new_lanes = [(st["key"], st["name"]) for st in plan["stages"] if not st.get("lane")]
    placer = Placer(graph, new_lanes)
    plan["lane_layout"] = {
        key: {"name": g.name, "top": g.top, "height": g.height}
        for key, g in placer.lanes.items()
        if key not in graph.lanes
    }


def layout_steps(b: AgentBuild, steps: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Ghost positions for one stage's steps -- computed by the same Placer
    add_block uses, after whatever the earlier stages built, so a real
    block lands where its ghost was."""
    placer = Placer(b.session.graph)
    layout = {}
    for step in steps:
        lane_id = b.lane_map.get(step["lane"], step["lane"])
        x, y = placer.place(lane_id)
        layout[step["ref"]] = {"lane": lane_id, "x": x, "y": y}
    return layout


def _question(q: Any) -> dict[str, Any]:
    """A plan question as {question, options} -- a bare string is a
    question without suggested answers."""
    if isinstance(q, str):
        return {"question": q, "options": []}
    return {"question": str(q.get("question") or ""), "options": _options(q.get("options"))}


def _options(options: Any) -> list[str]:
    return [o.strip() for o in options or [] if isinstance(o, str) and o.strip()]


@tool(
    "submit_plan",
    "Submit your outline plan -- the stages, in order -- for the user's review. This ends the planning "
    "phase: after it succeeds, end your turn. If it returns errors, fix them and submit again.",
    {"plan": _PLAN_SCHEMA},
    ["plan"],
    frozenset({PLANNING}),
)
def submit_plan(b: AgentBuild, plan: dict[str, Any]) -> dict[str, Any]:
    if b.plan is not None and b.phase != PLANNING:
        raise ToolError("a plan was already submitted -- end your turn")
    errors = validate_plan(b, plan)
    if errors:
        raise ToolError("plan has problems, fix and resubmit:\n- " + "\n- ".join(errors))
    plan["questions"] = [_question(q) for q in plan.get("questions") or []]
    layout_plan(b, plan)
    b.plan = plan
    b.set_phase(AWAITING_APPROVAL)
    b.turn_over = True
    return {"ok": True, "message": "Plan submitted for the user's review. End your turn now."}


def _require_active_stage(b: AgentBuild) -> dict[str, Any]:
    stage = b.current_stage
    if stage is None:
        raise ToolError("this build has no stages to plan")
    if stage["status"] != STAGE_ACTIVE:
        raise ToolError(f"stage {stage['key']!r} is already complete -- end your turn")
    return stage


@tool(
    "plan_stage",
    "Plan the current stage's blocks, now that you can see what the earlier stages produced -- and, by "
    "default, build them: the app adds each registry step in order, wires it as planned, runs it and "
    "reports back, stopping at the first step that fails or needs custom code. Steps wire from other steps by "
    "ref (of this call, or built earlier in any stage) or from existing blocks by id. Call it again to add to or "
    "change the stage, with only the new and changed steps: a built step listed again gets its changed params "
    "and inputs applied, and built steps you leave out stay as they are. A logistic_regression or lgd_regression "
    "step is refitted for you: while a feature has the wrong sign or isn't significant, the app drops the worst one "
    "and fits again; `refits` lists what it dropped and why, and the features left. build=false only plans.",
    {"steps": {"type": "array", "items": _STEP_SCHEMA}, "build": {"type": "boolean"}},
    ["steps"],
    WRITE,
)
def plan_stage(b: AgentBuild, steps: list[dict[str, Any]], build: bool = True) -> dict[str, Any]:
    stage = _require_active_stage(b)
    # The plan follows later fixes and refits; the logged call must not.
    steps = copy.deepcopy(steps)
    errors = validate_steps(b, steps)
    if all(isinstance(s.get("ref"), str | None) for s in steps):
        errors += _unstated_keep(b, stage, steps)
    if errors:
        raise ToolError("stage plan has problems -- none of this call was planned or built, so fix them and send all its steps again:\n- " + "\n- ".join(errors))
    kept = _kept_steps(b, stage, steps)
    still_listed = {s["ref"] for s in kept + steps}
    dropped = [s["ref"] for s in (stage.get("plan") or {}).get("steps", []) if s["ref"] not in still_listed]
    stage["plan"] = {"steps": kept + steps, "kept": [s["ref"] for s in kept], "layout": layout_steps(b, kept + steps)}
    b.log("stage", key=stage["key"], name=stage["name"], status="planned", steps=len(steps))
    if build:
        out = _build_stage_plan(b, stage, apply_changes=True)
    else:
        out = {"ok": True, "next": "build the steps in order (build_stage, or add_block with plan_step, connect, run_to)"}
    if dropped:
        out["dropped"] = (
            f"{', '.join(dropped)}: failed or not built yet, and not in this call, so no longer planned. Still wanted: "
            "plan_stage with them. A failed one's block is still on the canvas: delete_block it."
        )
    return out


def _unstated_keep(b: AgentBuild, stage: dict[str, Any], steps: list[dict[str, Any]]) -> list[str]:
    """A fit the app refits must say which drivers are the user's choice:
    told only in its prompt, a model often lets the refit drop a driver the
    goal named. A step planned before keeps the answer it had."""
    if not b.options.decision_hints:
        return []
    before = {s["ref"]: s["keep"] for s in (stage.get("plan") or {}).get("steps", []) if s.get("keep") is not None}
    errors = []
    for step in steps:
        ref = step.get("ref")
        if step.get("keep") is None and ref in before:
            step["keep"] = before[ref]
        # As _refit decides it: a library block can be such a fit too.
        spec = catalogue.lookup(step.get("category"), _lib(b))
        if spec is not None and spec.hints in REFITTED and step.get("keep") is None:
            errors.append(
                f"{ref or 'a step without a ref'}: set `keep` -- the app drops unsound drivers from this fit, so it must know which ones "
                "the user said the model has: those named as the model's drivers in the goal, the plan or an answer. "
                "[] if they were only candidates, or the choice was left to you"
            )
    return errors


def _kept_steps(b: AgentBuild, stage: dict[str, Any], steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The steps of the stage's previous plan that a new plan_stage call
    leaves out but whose blocks stand: still part of the stage. One that
    failed, or was never built, is taken as given up on."""
    listed = {s["ref"] for s in steps}
    built = _step_blocks(b)
    return [
        s
        for s in (stage.get("plan") or {}).get("steps", [])
        if s["ref"] not in listed and s["ref"] in built and b.session.runner.status(built[s["ref"]]) != "red"
    ]


@tool(
    "build_stage",
    "Build (the rest of) the current stage's plan: adds, wires and runs every step not built yet in plan "
    "order, and re-runs any built step that isn't green -- e.g. after you fixed a failed step's params, or "
    "added a custom step with create_library_block(plan_step=...). Stops at the first step that fails or needs "
    "custom code.",
    {},
    [],
    WRITE,
)
def build_stage(b: AgentBuild) -> dict[str, Any]:
    stage = _require_active_stage(b)
    if not stage.get("plan"):
        raise ToolError("call plan_stage for this stage first")
    return _build_stage_plan(b, stage)


def _sync_plan_params(b: AgentBuild, block, params: dict[str, Any]) -> None:
    """A fix to a planned step's params (set_params) goes into the stage
    plan too, so the plan stays what was built -- and build_stage never
    puts the old values back."""
    ref = (block.provenance or {}).get("plan_step")
    plan = (b.current_stage or {}).get("plan")
    if not ref or not plan:
        return
    for step in plan["steps"]:
        if step["ref"] == ref:
            merged = {**(step.get("params") or {}), **params}
            step["params"] = {k: v for k, v in merged.items() if v is not None}


def _step_blocks(b: AgentBuild) -> dict[str, str]:
    """Plan step ref -> the block this build created for it."""
    out = {}
    for bid in b.owned_blocks:
        block = b.session.graph.blocks.get(bid)
        ref = (block.provenance or {}).get("plan_step") if block is not None else None
        if ref:
            out[ref] = bid
    return out


def with_block_ids(b: AgentBuild, args: dict[str, Any]) -> dict[str, Any]:
    """A tool call's arguments, with a built step's ref where a block id
    goes replaced by its block's id."""
    named = [k for k in ("block", "from_block", "to_block") if isinstance(args.get(k), str) and args[k] not in b.session.graph.blocks]
    if not named:
        return args
    built = _step_blocks(b)
    return {**args, **{k: built[args[k]] for k in named if args[k] in built}}


def _rewire(b: AgentBuild, step: dict[str, Any], bid: str, built: dict[str, str]) -> None:
    """Connect a step's planned inputs that aren't wired that way yet."""
    wired = {port: (w.from_block, w.from_port) for port, w in b.session.graph.input_wires(bid).items()}
    for inp in step.get("inputs") or []:
        src = built.get(inp["from"], inp["from"])
        if wired.get(inp["port"]) != (src, inp["from_port"]):
            connect(b, src, inp["from_port"], bid, inp["port"])


def _kept(features: list[str], named: set[str]) -> list[str]:
    """The features `keep` names, by their own name or their driver's
    (interest_rate for interest_rate_woe)."""
    return [f for f in features if f in named or re.sub(r"_(woe|tm)$", "", f) in named]


def _refit(b: AgentBuild, step: dict[str, Any], bid: str, ran: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Refit a regression until it's sound: while a feature has the wrong
    sign or isn't significant, drop the worst one (hint_rules.next_drop)
    and run the block again, the way a modeller would -- here rather than
    by the model, since each refit would cost it a round trip. The block
    ends up with the final feature list in its params. Features in the
    step's `keep` stay, and the run's hints then say what is wrong with
    them instead of advising to drop them. Returns the last run and what
    was dropped, in order."""
    dropped: list[dict[str, str]] = []
    block = b.session.graph.blocks[bid]
    rule = getattr(block.resolve(), "hints", None)
    if not b.options.decision_hints or rule not in REFITTED:
        return ran, dropped
    named = set(step.get("keep") or [])
    while True:
        b.check_stop()
        if ran["status"] == "green":
            outputs = {}
            for port in ("model", "predictions"):
                try:
                    outputs[port] = b.current_output(bid, port)[1]
                except ToolError:
                    return ran, dropped
            features = list((outputs["model"] or {}).get("features") or [])
            keep = _kept(features, named)
            drop = next_drop(rule, outputs, keep)
            if drop is None and keep:
                ran = {**ran, "next": kept_hints(rule, outputs, ran.get("next") or [])}
        elif "singular matrix" in (ran.get("error") or "").lower():
            # Two features that are the same one: no fit to judge by.
            features = list(block.params.get("features") or [])
            wire = b.session.graph.input_wires(bid).get("df")
            try:
                data = b.current_output(wire.from_block, wire.from_port)[1] if wire else None
            except ToolError:
                data = None
            drop = duplicated(data, features, _kept(features, named))
        else:
            return ran, dropped
        if drop is None or drop[0] not in features or len(features) < 2:
            return ran, dropped
        set_params(b, bid, {"features": [f for f in features if f != drop[0]]})
        dropped.append({"feature": drop[0], "why": drop[1]})
        ran = run_to(b, bid)


def _build_stage_plan(b: AgentBuild, stage: dict[str, Any], apply_changes: bool = False) -> dict[str, Any]:
    """Build the stage's plan in order -- the same add_block / connect /
    run_to a model would call, in one tool call instead of three or four
    per step. Each step's outcome is logged as a `step` event and reported
    back briefly; the first failure (or custom step) stops the run and
    hands back to the model. `apply_changes` (a re-plan): a built step whose
    planned params or inputs changed gets them set. Steps kept from an
    earlier plan_stage call come last, only to re-run any the new ones
    made stale: they aren't added back if deleted, nor reported if
    nothing happened to them."""
    built = _step_blocks(b)
    report: list[dict[str, Any]] = []

    def stop(entry: dict[str, Any], **extra: Any) -> dict[str, Any]:
        report.append(entry)
        b.log("step", ref=entry["ref"], block=entry.get("block"), status=entry["status"], error=entry.get("error"))
        return {"ok": False, "stopped_at": entry["ref"], "steps": report, **extra}

    kept = set(stage["plan"].get("kept") or [])
    for step in sorted(stage["plan"]["steps"], key=lambda s: s["ref"] in kept):
        b.check_stop()
        ref = step["ref"]
        entry: dict[str, Any] = {"ref": ref}
        bid = built.get(ref)
        if ref in kept and (bid is None or b.session.runner.status(bid) == "green"):
            continue
        if bid is None:
            if step["category"] == "custom":
                entry["status"] = "needs_code"
                return stop(
                    entry,
                    next=f"write it with create_library_block (plan_step {ref!r}, lane {step['lane']!r}) and connect its "
                    "inputs, then call build_stage to build the rest",
                )
            try:
                added = add_block(b, step["category"], step["lane"], step.get("name"), step.get("params"), ref)
                bid = built[ref] = added["block"]
                entry["block"] = bid
                if added.get("warning"):
                    entry["warning"] = added["warning"]
                _rewire(b, step, bid, built)
            except ToolError as e:
                entry.update(status="error", error=str(e))
                return stop(entry, next="fix it (set_params / connect / delete_block), then call build_stage")
        entry["block"] = bid
        block = b.session.graph.blocks[bid]
        if apply_changes and ref not in kept:
            # A re-plan may have changed a built step's params or inputs.
            changed = {k: v for k, v in (step.get("params") or {}).items() if block.params.get(k) != v}
            try:
                if changed:
                    set_params(b, bid, changed)
                _rewire(b, step, bid, built)
            except ToolError as e:
                entry.update(status="error", error=str(e))
                return stop(entry, next="fix the step's params or inputs, then call plan_stage again")
        if b.session.runner.status(bid) != "green":
            try:
                ran, refits = _refit(b, step, bid, run_to(b, bid))
            except ToolError as e:
                entry.update(status="error", error=str(e))
                return stop(entry, next="fix it, then call build_stage")
            entry["status"] = ran["status"]
            if refits:
                entry["refits"] = {"dropped": refits, "features": block.params.get("features")}
            if ran["status"] != "green":
                entry.update({k: ran[k] for k in ("error", "upstream_failures", "must_ask_user") if k in ran})
                return stop(entry, next="read the error, fix the step (set_params, or plan_stage with changed steps), then call build_stage")
            entry["outputs"] = ran.get("outputs")
            if ran.get("next"):
                entry["next"] = ran["next"]
        else:
            entry["status"] = "green"
        report.append(entry)
        dropped = (entry.get("refits") or {}).get("dropped")
        b.log("step", ref=ref, block=bid, status=entry["status"], **({"dropped": dropped} if dropped else {}))
    flag_leaks(b)
    return {
        "ok": True,
        "steps": report,
        "next": "check the results above (get_output_summary only for what they leave out), then complete_stage -- or finish on the last stage",
    }


def _points(value: Any) -> list[str]:
    """A handover list, from a model that may send one string or null."""
    items = value if isinstance(value, list) else [value]
    return [text for item in items if item is not None and (text := str(item).strip())]


@tool(
    "complete_stage",
    "Report the current stage as built and checked. `summary` is Markdown for the user: what you built and "
    "what the results show (headline numbers, and decisions you made from them, e.g. features dropped for "
    "low IV). The other three are the handover: the later stages may see only these of this stage's "
    "work, so put in what they need and the canvas doesn't show, one short sentence each, with the number "
    "behind it; an empty list if there's nothing. After calling it, end your turn -- the user reviews the "
    "stage before the next one starts. On the last stage, call finish instead.",
    {
        "summary": _STR,
        "decisions": {"type": "array", "items": _STR, "description": "What you settled and why, that later stages must keep to."},
        "rejected": {"type": "array", "items": _STR, "description": "What you tried or ruled out and why, so it isn't tried again."},
        "open_points": {"type": "array", "items": _STR, "description": "Doubts, caveats and checks still to make."},
    },
    ["summary", "decisions", "rejected", "open_points"],
    WRITE,
)
def complete_stage(
    b: AgentBuild,
    summary: str,
    decisions: list[str] | None = None,
    rejected: list[str] | None = None,
    open_points: list[str] | None = None,
) -> dict[str, Any]:
    stage = _require_active_stage(b)
    if b.is_last_stage():
        raise ToolError("this is the last stage -- call finish instead")
    if not stage.get("plan"):
        raise ToolError("call plan_stage for this stage (and build it) first")
    stage["status"] = STAGE_DONE
    stage["summary"] = summary
    stage["handover"] = {
        "decisions": _points(decisions),
        "rejected": _points(rejected),
        "open_points": _points(open_points),
    }
    b.log("stage", key=stage["key"], name=stage["name"], status="done", summary=summary)
    b.turn_over = True
    return {"ok": True, "message": "Stage complete. End your turn now -- you'll be resumed for the next stage."}


# ---- building ------------------------------------------------------------------


def _finish_add(b: AgentBuild, block, plan_step: str | None) -> dict[str, Any]:
    block.provenance = b.provenance_for(plan_step)
    b.owned_blocks.add(block.id)
    return {
        "block": block.id,
        "name": block.name,
        "inputs": [f"{p.name}:{p.type}" for p in block.inputs],
        "outputs": [f"{p.name}:{p.type}" for p in block.outputs],
        "next": "connect its inputs, then run_to it",
    }


@tool(
    "add_block",
    "Add a block -- a built-in, or one from the user's block library. It's placed automatically in the given "
    "lane. Params you leave out keep their defaults; params that auto-fill from a column role (e.g. "
    "target_col) can usually be left out.",
    {
        "category": _STR,
        "lane": {"type": "string", "description": "An existing lane id or name, or a plan lane key."},
        "name": _STR,
        "params": {"type": "object"},
        "plan_step": {"type": "string", "description": "The plan step ref this implements, if any."},
    },
    ["category", "lane"],
    WRITE,
)
def add_block(
    b: AgentBuild, category: str, lane: str, name: str | None = None, params: dict | None = None, plan_step: str | None = None
) -> dict[str, Any]:
    spec = catalogue.lookup(category, _lib(b))
    if spec is None:
        custom = " (or create_library_block for a new block)" if b.options.allow_new_blocks else ""
        raise ToolError(f"unknown category {category!r}{catalogue.unknown_category_hint(category, _lib(b))}{custom}")
    if category in catalogue.AGENT_DISALLOWED:
        raise ToolError(f"{category} can't be added by an AI build: {catalogue.AGENT_DISALLOWED[category]}")
    params = params or {}
    known = {p["name"] for p in catalogue.block_params(spec)}
    unknown = sorted(set(params) - known)
    if unknown:
        raise ToolError(f"{category} has no params {unknown}; its params are {sorted(known)}")
    check_excluded(b, params, category)
    definition = ref = None
    if spec.source == "library":
        # A library block is placed like the user would: with its own copy
        # of the definition, linked back to its library file.
        try:
            definition, ref = library_store.placeable(spec.origin, category)
        except library_store.LibraryError as e:
            raise ToolError(str(e)) from None
    lane_id = resolve_lane(b, lane)
    x, y = Placer(b.session.graph).place(lane_id)
    with b.session.edit():
        block = b.session.add_block(
            category, name=name or (spec.display_name if definition else None), lane=lane_id, x=x, y=y,
            params=params, definition=definition, library_ref=ref,
        )
    out = _finish_add(b, block, plan_step)
    if ref is not None:
        out["library_block"] = ref["file"]
    warning = flag_suspicious(b, category, params, block.name)
    if warning:
        out["warning"] = warning
    return out


def _drafts_file(b: AgentBuild) -> str:
    """The library file this build's new blocks go to (see library_store:
    listed under "AI drafts" until the user keeps or discards them)."""
    stem = re.sub(r"[^A-Za-z0-9_]", "_", str(b.id))
    return f"{library_store.DRAFTS_DIR}/build_{stem}.py"


# What a sample data block's code may import, and the calls it may not make:
# it makes its rows up, it never reads them from somewhere. A guard against
# a model loading the user's files by this route, not a sandbox.
_SAMPLE_IMPORTS = frozenset({"polars", "numpy", "math", "random", "datetime", "statistics", "itertools", "string"})
_READ_NAMES = frozenset({"open", "exec", "eval", "compile", "__import__", "getattr", "globals", "vars", "__builtins__"})
_READ_ATTRS = re.compile(r"^(read_\w+|scan_\w+|load|loadtxt|genfromtxt|fromfile|fromregex|memmap|open|deserialize|DataSource|SQLContext|sql|__\w+__)$")


def _check_sample_code(code: str) -> None:
    """Refuse a sample data block that reads data instead of generating it."""
    import ast

    for n in ast.walk(ast.parse(code)):
        bad = None
        if isinstance(n, ast.Import):
            bad = next((a.name for a in n.names if a.name.split(".")[0] not in _SAMPLE_IMPORTS), None)
        elif isinstance(n, ast.ImportFrom):
            if n.level or (n.module or "").split(".")[0] not in _SAMPLE_IMPORTS:
                bad = n.module or "."
            else:
                bad = next((a.name for a in n.names if a.name == "*" or _READ_ATTRS.match(a.name)), None)
        elif isinstance(n, ast.Name) and (n.id in _READ_NAMES or _READ_ATTRS.match(n.id) and n.id.startswith("__")):
            bad = n.id
        elif isinstance(n, ast.Attribute) and _READ_ATTRS.match(n.attr):
            bad = n.attr
        if bad:
            raise ToolError(
                f"a sample data block generates its rows and reads nothing: {bad!r} isn't allowed (imports: "
                f"{', '.join(sorted(_SAMPLE_IMPORTS))}). Loading the user's data is theirs to do -- ask_user."
            )


def _draft_definition(
    b: AgentBuild, code: str, inputs: list[str], meta: dict[str, Any] | None, name: str, version: int, own_id: str | None = None
) -> tuple[BlockDefinition, dict[str, Any], dict[str, Any]]:
    """Check a new block's code and build its BLOCKS entry; returns (the
    definition, its entry, its extra params' defaults)."""
    import ast

    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise ToolError(f"code doesn't parse: {e}") from None
    public = [n.name for n in tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]
    if len(public) != 1:
        raise ToolError(f"the code must define exactly one public function (the block); helpers start with _ -- got {public}")
    if any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in tree.body):
        raise ToolError("import modules inside the function, not at the top of the code (pl is already available)")
    block_id = public[0]
    if block_id in BLOCK_REGISTRY:
        raise ToolError(f"function name {block_id!r} is a registry block's -- pick another")
    hit = library_store.find_by_id(block_id)
    if hit is not None and block_id != own_id:
        raise ToolError(
            f"the library already has a block named {block_id!r} ({hit[0].name}) -- add it with add_block "
            "if it does the job, or rename the function"
        )
    entry = {
        "display_name": name,
        "version": version,
        "block_type": "standard" if inputs else "input",
        "inputs": [{"name": n} for n in inputs],
        "outputs": [{"name": "out"}],
    }
    if not inputs:
        _check_sample_code(code)
        entry["tags"] = [catalogue.SAMPLE_DATA_TAG]
    if meta:
        entry["meta"] = meta
    definition = BlockDefinition(
        id=block_id, meta=entry, code=code, source="library", origin=_drafts_file(b),
        sha=block_library._sha(entry, code), description="",
    )
    errors = block_library.validate_definition(definition)
    if errors:
        raise ToolError("; ".join(errors))
    # The static signature: checking an AI-drafted block never runs it. A
    # default that isn't a literal stays out of `defaults` (and so out of
    # the placed block's params): the function's own default applies.
    sig = definition.signature
    names = list(sig.names)
    if names[: len(inputs)] != inputs:
        raise ToolError(f"the function's first parameters must be the input ports {inputs} in order; got {names}")
    if not inputs and (bare := [p.name for p in sig.params if not p.has_default and not p.variadic]):
        raise ToolError(f"a sample data block takes no dataframes, so its params need defaults: {bare} (or name its dataframes in `inputs`)")
    defaults = {n: v for n, v in sig.literal_defaults().items() if n not in inputs}
    check_code_excluded(b, code)
    return definition, entry, defaults


def _write_draft(b: AgentBuild, entry: dict[str, Any], block_id: str, code: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Save a block to this build's drafts file; returns (embedded
    definition, library_ref) for placing it."""
    try:
        library_store.add_block(_drafts_file(b), entry, block_id, code, doc=f"Blocks AI build {b.id} created.")
        return library_store.placeable(_drafts_file(b), block_id)
    except library_store.LibraryError as e:
        raise ToolError(str(e)) from None


_NEW_BLOCK_PROPS = {
    "code": {
        "type": "string",
        "description": "One public polars function (the block), plus optional _helpers (see the new block contract).",
    },
    "meta": {
        "type": "object",
        "description": "Column metadata rules: {inherit?: 'all'|'none', new_role?: role, roles?: [{column, role}]}.",
    },
    "params": {"type": "object", "description": "Values for the function's extra parameters."},
}


@tool(
    "create_library_block",
    "Create a new block for a step no registry block covers: it's saved to the user's block library (as an AI "
    "draft) and placed in the lane. The function's first parameters are its dataframe inputs (named as in "
    "`inputs`, default ['df']); it returns one dataframe on output port 'out'. inputs: [] makes a sample data "
    "block: its code generates synthetic rows.",
    {
        "lane": _STR,
        "name": _STR,
        "inputs": {"type": "array", "items": _STR},
        **_NEW_BLOCK_PROPS,
        "plan_step": _STR,
    },
    ["lane", "name", "code"],
    WRITE,
)
def create_library_block(
    b: AgentBuild,
    lane: str,
    name: str,
    code: str,
    meta: dict[str, Any] | None = None,
    inputs: list[str] | None = None,
    params: dict | None = None,
    plan_step: str | None = None,
) -> dict[str, Any]:
    limit = b.options.limits.new_blocks
    if b.counters["new_blocks"] >= limit:
        raise ToolError(f"this build already created {limit} blocks (the limit) -- use a registry block or ask_user")
    inputs = ["df"] if inputs is None else inputs
    definition, entry, defaults = _draft_definition(b, code, inputs, meta, name, version=1)
    params = {**defaults, **(params or {})}
    check_excluded(b, params, name)
    embedded, ref = _write_draft(b, entry, definition.id, code)
    lane_id = resolve_lane(b, lane)
    x, y = Placer(b.session.graph).place(lane_id)
    with b.session.edit():
        block = b.session.add_block(definition.id, name=name, lane=lane_id, x=x, y=y, params=params, definition=embedded, library_ref=ref)
    b.counters["new_blocks"] += 1
    return _finish_add(b, block, plan_step)


@tool(
    "update_library_block",
    "Replace a block this build created -- its code, meta and/or params -- e.g. to fix an error. Saves a new "
    "version to the library draft and updates the placed block. The input ports stay as they are.",
    {"block": _BLOCK, **_NEW_BLOCK_PROPS},
    ["block"],
    WRITE,
)
def update_library_block(
    b: AgentBuild, block: str, code: str | None = None, meta: dict | None = None, params: dict | None = None
) -> dict[str, Any]:
    blk = b.require_modifiable(block, "update")
    if blk.definition is None or not (blk.library_ref or {}).get("file", "").startswith(f"{library_store.DRAFTS_DIR}/"):
        raise ToolError("not a block this build created -- use set_params")
    current = blk.resolve()
    inputs = [p.name for p in blk.inputs]
    new_code = code or current.code
    new_meta = meta if meta is not None else current.metadata
    definition, entry, defaults = _draft_definition(
        b, new_code, inputs, new_meta, current.display_name, version=current.version + 1, own_id=current.id
    )
    if definition.id != current.id:
        raise ToolError(f"keep the function name {current.id!r} when updating")
    new_params = {**{k: v for k, v in defaults.items() if k not in blk.params}, **blk.params, **(params or {})}
    check_excluded(b, new_params, blk.name)
    embedded, ref = _write_draft(b, entry, definition.id, new_code)
    with b.session.edit():
        b.session.set_definition(block, embedded, library_ref=ref, params=new_params)
    b.record_approved_change(block, "updated its code")
    b.failures.pop(block, None)
    return {"ok": True, "block": block, "version": definition.version}


@tool(
    "connect",
    "Wire an output port into an input port. An input port takes one wire; connecting replaces any "
    "existing wire into it.",
    {"from_block": _BLOCK, "from_port": _STR, "to_block": _BLOCK, "to_port": _STR},
    ["from_block", "from_port", "to_block", "to_port"],
    WRITE,
)
def connect(b: AgentBuild, from_block: str, from_port: str, to_block: str, to_port: str) -> dict[str, Any]:
    src = b.require_block(from_block)
    dst = b.require_modifiable(to_block, "wire into")
    src_port = next((p for p in src.outputs if p.name == from_port), None)
    dst_port = next((p for p in dst.inputs if p.name == to_port), None)
    if src_port is None:
        raise ToolError(f"{src.name!r} has no output port {from_port!r}; outputs: {[p.name for p in src.outputs]}")
    if dst_port is None:
        raise ToolError(f"{dst.name!r} has no input port {to_port!r}; inputs: {[p.name for p in dst.inputs]}")
    if src_port.type != dst_port.type and "any" not in (src_port.type, dst_port.type):
        raise ToolError(f"type mismatch: {from_port} is {src_port.type}, {to_port} expects {dst_port.type}")
    before = {(lk.block, lk.fitter, lk.split) for lk in leakage.find_leaks(*_leak_graph(b)[:2])}
    new = [
        lk
        for lk in leakage.find_leaks(*_leak_graph(b, wire=(from_block, from_port, to_block, to_port))[:2])
        if (lk.block, lk.fitter, lk.split) not in before
    ]
    if new:
        raise ToolError(new[0].message + " (If the user wants it anyway, they can wire it themselves.)")
    try:
        with b.session.edit():
            wire = b.session.add_wire(from_block, from_port, to_block, to_port)
    except ValueError as e:
        raise ToolError(str(e)) from None
    b.owned_wires.add(wire.id)
    b.record_approved_change(to_block, f"wired {src.name}.{from_port} into {to_port}")
    return {"wire": wire.id}


@tool("disconnect", "Remove a wire this build created.", {"wire": _STR}, ["wire"], WRITE)
def disconnect(b: AgentBuild, wire: str) -> dict[str, Any]:
    w = b.session.graph.wires.get(wire)
    if w is None:
        raise ToolError(f"no such wire {wire!r}")
    if wire not in b.owned_wires:
        b.require_modifiable(w.to_block, "unwire")
    with b.session.edit():
        b.session.delete_wire(wire)
    b.owned_wires.discard(wire)
    b.record_approved_change(w.to_block, f"removed wire into {w.to_port}")
    return {"ok": True}


@tool("delete_block", "Delete a block this build created (and its wires).", {"block": _BLOCK}, ["block"], WRITE)
def delete_block(b: AgentBuild, block: str) -> dict[str, Any]:
    blk = b.require_block(block)
    if not b.is_owned(block):
        raise ToolError(f"{blk.name!r} belongs to the user -- an AI build can only delete blocks it created")
    with b.session.edit():
        b.session.delete_block(block)
    b.owned_blocks.discard(block)
    b.owned_wires &= set(b.session.graph.wires)
    return {"ok": True}


@tool(
    "set_params",
    "Set some of a block's params (merged into the existing ones; a null value resets that param to its "
    "default).",
    {"block": _BLOCK, "params": {"type": "object"}},
    ["block", "params"],
    WRITE,
)
def set_params(b: AgentBuild, block: str, params: dict[str, Any]) -> dict[str, Any]:
    blk = b.require_modifiable(block, "change params of")
    known = {p["name"] for p in catalogue.block_params(blk.resolve())}
    unknown = sorted(set(params) - known)
    if unknown:
        raise ToolError(f"{blk.category} has no params {unknown}; its params are {sorted(known)}")
    merged = {**blk.params, **params}
    merged = {k: v for k, v in merged.items() if v is not None}
    check_excluded(b, merged, blk.name)
    with b.session.edit():
        b.session.update_block(block, actor="agent", params=merged)
    b.record_approved_change(block, f"set params {sorted(params)}")
    b.failures.pop(block, None)
    _sync_plan_params(b, blk, params)
    out = {"ok": True, "params": merged}
    warning = flag_suspicious(b, blk.category, merged, blk.name)
    if warning:
        out["warning"] = warning
    return out


@tool(
    "set_column_role",
    "Tag columns' roles on a block this build created (id, target, weight, feature, date, segment, "
    "excluded, unassigned), all of them in one call. The user's own role tags are read-only.",
    {"block": _BLOCK, "roles": {"type": "object", "description": "Column name -> role.", "additionalProperties": _STR}},
    ["block", "roles"],
    WRITE,
)
def set_column_role(
    b: AgentBuild, block: str, roles: dict[str, str] | None = None, column: str | None = None, role: str | None = None
) -> dict[str, Any]:
    if column and role:  # one column, the way the tool used to take it
        roles = {**(roles or {}), column: role}
    if not roles or not isinstance(roles, dict):
        raise ToolError("give `roles`: column name -> role")
    blk = b.require_block(block)
    if not b.is_owned(block):
        raise ToolError(f"{blk.name!r} belongs to the user, and the user's role tags are read-only")
    failed = []
    with b.session.edit():
        for name, value in roles.items():
            try:
                b.session.set_column_role(block, name, value, actor="agent")
            except ValueError as e:
                failed.append(f"{name}: {e}")
    if failed:
        rest = " (the other columns are tagged)" if len(failed) < len(roles) else ""
        raise ToolError("; ".join(failed) + rest)
    return {"ok": True}


@tool(
    "run_to",
    "Run a block, and whatever upstream of it isn't current. Returns its status, a short summary of its "
    "outputs when it succeeded, and the error when it failed.",
    {"block": _BLOCK},
    ["block"],
    WRITE,
)
def run_to(b: AgentBuild, block: str) -> dict[str, Any]:
    blk = b.require_block(block)
    if blk.block_type == "input" and not b.is_owned(block):
        raise ToolError("input blocks are the user's to (re)read -- run_to a block downstream of it instead")
    runner = b.session.runner

    def work() -> str:
        # A cascade never reads input blocks, so bring the sample data this
        # build added up to date first (e.g. after tagging its target).
        for bid in b.session.graph.topo_order():
            if bid in upstream and b.is_owned(bid) and b.session.graph.blocks[bid].block_type == "input" and runner.status(bid) != "green":
                runner.run_block(bid)
        return runner.run_to_here(block)

    upstream = b.session.graph.ancestors([block]) - {block}
    try:
        status = b.run_slot.run_sync(work)
    except RunBusy:
        raise ToolError("another run is in progress -- try again shortly") from None
    except (RunFailed, RuntimeError) as e:
        raise ToolError(f"couldn't run: {e}") from None
    out: dict[str, Any] = {"block": block, "status": status}
    if status == "green":
        b.failures.pop(block, None)
        out["outputs"] = run_report(b, block)
        if b.options.decision_hints:
            hints = block_hints(b, block)
            if hints:
                out["next"] = hints
        return out
    st = runner.state.get(block)
    out["error"] = (st.last_error or "")[-1500:] if st else None
    upstream_red = [
        {"block": a, "name": b.session.graph.blocks[a].name, "error": (runner.state[a].last_error or "")[-400:]}
        for a in b.session.graph.ancestors([block]) - {block}
        if runner.status(a) == "red" and a in runner.state
    ]
    if upstream_red:
        out["upstream_failures"] = upstream_red
    if b.is_owned(block) and status == "red":
        b.failures[block] = b.failures.get(block, 0) + 1
        if b.failures[block] >= b.options.limits.consecutive_failures_per_block:
            out["must_ask_user"] = (
                f"{blk.name!r} has failed {b.failures[block]} times in a row. Stop retrying: call ask_user "
                "with what you tried and what you need."
            )
    return out


@tool(
    "note_deviation",
    "Record a small deviation from the stage plan or the approved outline (e.g. a param changed to make a "
    "fit converge, or an extra cleaning step). Structural changes need ask_user instead.",
    {"plan_step": _STR, "what": _STR, "why": _STR},
    ["what", "why"],
    WRITE,
)
def note_deviation(b: AgentBuild, what: str, why: str, plan_step: str | None = None) -> dict[str, Any]:
    b.deviations.append(_strip_none({"plan_step": plan_step, "what": what, "why": why}))
    return {"ok": True}


@tool(
    "ask_user",
    "Pause the build and ask the user something you can't decide yourself (a structural change to the "
    "approved outline, a change to one of their blocks that wasn't approved, or repeated failures). After calling "
    "it, end your turn -- you'll be resumed with their answer. `options`: short likely answers the user can "
    "pick with one click (they can still type their own); leave out for open questions.",
    {"question": _STR, "options": {"type": "array", "items": _STR}},
    ["question"],
    WRITE,
)
def ask_user(b: AgentBuild, question: str, options: list[str] | None = None) -> dict[str, Any]:
    b.pending_question = question
    b.pending_options = _options(options)
    b.last_question = question
    b.set_phase(AWAITING_INPUT)
    b.turn_over = True
    return {"ok": True, "message": "Question sent to the user. End your turn now."}


@tool(
    "finish",
    "Finish the build, once the last stage is built and checked. `report` is the model document, in Markdown: "
    "purpose and data, then one section per stage in build order explaining each step and the choices made "
    "(with the numbers behind them), deviations, results, limitations and next checks. `key_outputs` lists the blocks/ports holding the "
    "headline metrics, so they can be refreshed after the final full-data run. If the user agreed (through "
    "ask_user) to drop the remaining stages, say why in `dropped_stages_reason`. After calling it, end your turn.",
    {
        "report": _STR,
        "key_outputs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"block": _STR, "port": _STR, "label": _STR},
                "required": ["block"],
            },
        },
        "dropped_stages_reason": _STR,
    },
    ["report"],
    WRITE,
)
def finish(
    b: AgentBuild, report: str, key_outputs: list[dict[str, Any]] | None = None, dropped_stages_reason: str | None = None
) -> dict[str, Any]:
    stage = b.current_stage
    remaining = b.stages[b.stage_index + 1 :] if stage is not None else []
    if remaining and not dropped_stages_reason:
        names = ", ".join(st["name"] for st in remaining)
        raise ToolError(
            f"stages still to build after this one: {names}. Finish this stage with complete_stage -- or, if the "
            "user agreed to drop them, pass dropped_stages_reason."
        )
    built = _step_blocks(b)
    for k in key_outputs or []:
        if k["block"] not in b.session.graph.blocks:
            k["block"] = built.get(k["block"], k["block"])
        b.require_block(k["block"])
    if stage is not None:
        stage["status"] = STAGE_DONE
        b.log("stage", key=stage["key"], name=stage["name"], status="done")
    for st in remaining:
        st["status"] = STAGE_SKIPPED
        b.deviations.append({"what": f"dropped stage {st['name']}", "why": dropped_stages_reason})
        b.log("stage", key=st["key"], name=st["name"], status="skipped")
    b.report = report
    b.key_outputs = list(key_outputs or [])
    b.finished = True
    b.turn_over = True
    return {"ok": True, "message": "Build finished. End your turn now."}
