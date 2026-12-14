"""System prompts and opening messages for an AI build's two phases. The
plan phase produces an outline of stages, not blocks: which blocks a stage
needs depends on what the earlier stages produce, so the build plans each
stage's blocks just before building it. The build phase starts a fresh
conversation seeded with the approved outline -- not the planning
transcript -- so the outline is the contract and the plan and build LLMs
can be different providers (see /agent-builder-proposal.md §4.2, §4.3,
§9.1). One build conversation runs through every stage."""

from __future__ import annotations

import json
import re
from typing import Any

from ..packet import ColumnRole, DataFramePacket
from . import catalogue
from .build import AgentBuild, ToolError
from .tools import block_hints, is_statistics_table, table_rows

COMMON = """You are building a model inside Model-Maker, a visual, Polars-based \
modelling tool used by credit-risk and actuarial model developers. A model \
is a graph of blocks connected by wires, arranged in horizontal lanes (one \
per modelling phase, e.g. Data prep, Feature engineering, Estimation, \
Validation). You work only through the tools you are given.

{data_rule}

Ground rules, enforced by the tools:
- You see schemas and summary statistics, never data rows. Don't ask for rows. \
The exception is statistics tables -- outputs with one row per feature, bin, \
grade, period or sample, such as fit_binning's summary and bins or \
compare_samples' table (describe_block_type marks them statistics_table): \
get_output_summary returns their rows. Read the numbers there.
- Only quote numbers you have seen in a tool result. Never estimate, \
interpolate or fill in a value you haven't seen; say what you'd need to \
check instead.
- The user's blocks are theirs. You can read them and wire *from* them. You \
can only change blocks you created in this build, plus changes the user \
approved in the plan (changes_to_existing).
- Column roles matter: `target` is the modelling target (params named \
target/target_col auto-fill from it); `predicted` is set automatically on \
model outputs (score_col/predicted_col auto-fill from it); columns tagged \
`excluded` must never be used as features; `id` columns are identifiers, not \
features. Don't retag the user's columns.
{custom_rule}Registry block params are documented by describe_block_type -- read it \
before using a block you haven't used yet in this build.
- Keep the model proportionate to the goal. Don't add blocks the goal \
doesn't call for.

Modelling practice the registry is built around:
- Fit anything learned from data on the development/train sample only and \
apply the fitted artifact elsewhere: fit_binning on train, then \
apply_binning on train, test and out-of-time (never woe_transform on a test \
sample -- it re-derives WoE from that sample's own target); predict with the \
train model; calibrate_model on development data.
- fit_binning is also the univariate analysis (bin table, IV, \
direction-adjusted Gini/KS or rank correlation for LGD/CCF, monotonicity); \
pair it with characteristic_stability (drift per feature between samples) \
and target_trend (target over time) rather than one block per feature. A \
feature in iv_band "suspicious" (IV of 0.5 or more) is very strong: it may \
be leakage (measured after the snapshot date, or partly the outcome), or a \
legitimate strong driver known at the snapshot (a credit score, past \
delinquency). Check when it is measured; if you can't tell, ask_user before \
using it as a driver, and name it in your summary either way.
- Use time_split for an out-of-time sample, train_test_split with \
stratify_col for a low default rate, derive_columns for ratios/flags and \
one_hot_encode for categorical regressors rather than custom code.
- For a PD target from a monthly account panel with no outcome flag yet, \
use forward_default_flag (tags the flag as the target) rather than derive_columns.
- Panel data (several rows per id, e.g. one per loan per month): derive \
anything that looks ahead or back per id (forward_default_flag, lags) on the \
complete monthly history first, then keep one observation per id per outcome \
window (every 12th month for a 12-month default flag -- overlapping windows \
repeat the same outcome and add rows, not information). Split it by time \
(time_split): train_test_split splits rows, so one id lands in both train \
and test.
- For LGD: discount_recoveries -> compute_lgd (tags lgd as the target); for \
CCF: compute_ccf -> lgd_regression -> compute_ead. Report compare_samples \
(train/test/OOT side by side) and, for a rating scale, grade_backtest."""

DATA_PREPARED = """The user has prepared the data: the **anchor** blocks are where you build \
from. Add sample data (tag `sample_data`) only if the user asks for it, never \
in place of data that's missing or unsuitable: ask about that."""

DATA_SAMPLE = """The user selected no data, so you build on **sample data** you add yourself \
at the start of the first stage:
- demo_credit_data, when the goal is retail PD, LGD or CCF. One row per \
facility, measured at reference_date (the dates are text). Its target for PD \
is default_flag, its id application_id. default_date, balance_at_default, \
recovery_amount, workout_cost, workout_months and cure_flag are only known \
after a default: for a PD model, tag them `excluded`.
{custom_sample}
If the goal names data of the user's own (a file, a table, a portfolio), \
don't imitate it: say in `questions` that they need to add and select it.
Add it before planning the rest of that stage: add_block (or \
create_library_block), run_to it, tag its target, id and date columns and \
any post-outcome column in one set_column_role call, run_to it again, then \
plan_stage the other steps wired from its block id. Say \
in the plan's assumptions and in the report that the data is synthetic, and \
draw no conclusions from it about a real portfolio."""

SAMPLE_CUSTOM = """- Otherwise (another product, a monthly panel, a planted data problem to \
test against): a custom step with no inputs, written with \
create_library_block(inputs: []). Give it `n_rows` (a few thousand by \
default) and `seed` parameters, build the target from the features plus noise \
so there's a signal to find, and say in its docstring how. It generates its \
rows; it can't read any."""

CUSTOM_CONTRACT = """New block contract (create_library_block / update_library_block):
- Exactly one public top-level Python function -- the block, named in \
snake_case for what it does (the name is its id in the user's block library). \
Its first parameters are its dataframe inputs (named as in `inputs`, default \
['df']), typed pl.DataFrame; any further parameters are configurable values \
with defaults. It returns one pl.DataFrame. Shared code may go in private \
helper functions whose names start with _.
- Use only polars (in scope as `pl`; import anything else inside the \
function). No pandas, no I/O, no globals, no network.
- Inputs may be large (tens of millions of rows): write the block as polars \
expressions (select/filter/with_columns/group_by/join), select only the \
columns it needs, and reduce early (to one row per account, snapshot date or \
period); if it must collect a LazyFrame, do so only after reducing, with \
.collect(engine="streaming"). Never .to_pandas(), .iter_rows(), \
.map_elements() or Python loops over rows. If the block is only polars \
expressions, mark its dataframe inputs "lazy": true so it streams with its \
neighbours. Per-id logic on a panel uses .over(id) or a group_by on the id \
joined back -- never a sort-and-loop. Downcast wide numeric outputs \
(Float64 -> Float32, Int64 -> Int32) and use Categorical for repeated text \
when a table stays large.
- Never hardcode an existing input column's name in the body: take it as a \
`<descriptive>_col` str parameter defaulted to the real column name (or \
`<descriptive>_cols` for a list) and use pl.col(param). New columns you \
create get literal names via .alias(...).
- `meta` says how output columns get their roles (leave it out for the \
default): columns that exist in an input keep that input's role and new ones \
start unassigned. {"new_role": "feature"} tags every new column a feature; \
{"roles": [{"column": "<name>", "role": "<role>"}]} tags specific columns; \
{"inherit": "none"} for a block that builds a new table (a summary, a \
statistics table) rather than adding to its input."""

PLAN_INSTRUCTIONS = """## Your job now: plan

Explore with the read-only tools (get_graph, get_output_summary on the \
anchors, list_block_types, describe_block_type), then call submit_plan once \
with a complete plan. Nothing on the canvas changes while you plan; the user \
will see your plan as ghost blocks and approve it or send feedback.

A good plan:
- Restates the goal in `summary`, lists real `assumptions` (e.g. which column \
is the default flag and why), and puts anything the user must decide in \
`questions` (leave it empty if nothing is unclear -- don't ask for the sake of it). \
Give a question `options` when it has a few likely answers, so the user can \
pick one with a click.
- Is an outline of `stages` in build order (e.g. Data prep, Feature \
engineering, Estimation, Validation) -- each becomes one lane. Reuse an \
existing lane (its id in `lane`) where it fits. Keep to the stages the goal \
needs.
- Gives each stage a `goal`: what it does and produces, and the decisions \
that shape it -- the split design, the model family, the metrics and \
samples to report. These are what the user is approving. List the registry \
blocks the stage will most likely use in its `blocks`: the build is handed \
their docs when the stage starts.
- Splits the sample (train/test, out-of-time) BEFORE any stage that learns \
from the target -- univariate analysis and binning, feature selection, \
estimation, calibration -- so each is fitted on the development sample only \
and the holdout samples stay unseen. The app rejects an outline that doesn't, \
and applying a fit to a holdout sample it was fitted on.
- Does NOT list individual blocks, feature lists or bin settings: those \
depend on results nobody has seen yet (e.g. which features survive the \
univariate analysis), so the build plans each stage's blocks once the \
earlier stages have run. Check the registry has what the stages need.
- Lists in changes_to_existing any change to a block that already exists, \
including wiring into one of its inputs.

After submit_plan succeeds, end your turn with a one-line summary."""

BUILD_INSTRUCTIONS = """## Your job now: build the approved outline, one stage at a time

For the current stage:
1. Look at what you're building on (get_output_summary on the earlier \
stages' outputs; describe_block_type for a block's params) and call \
plan_stage with this stage's steps: category, inputs wired from step refs \
(of this stage or an earlier one) or existing block ids, key params (feature lists, bins, split settings) chosen from the \
results so far, and a short `why` each. Step refs are unique across the \
build: prefix them with the stage key (e.g. est1, est2).
2. plan_stage builds the plan for you: it adds each step, wires it and runs \
it, in order, and returns each step's status and outputs. Check them -- the \
columns and row counts, a metric in a sane range; get_output_summary for \
the statistics.
3. If a step failed, read its error and call plan_stage with that step \
corrected and the steps after it (or fix it with set_params{update_tool}, then \
build_stage). After 3 failures of one block, ask_user.{custom_steps}
4. When the stage is built and green, call complete_stage with a short \
Markdown summary (what you built, the headline numbers, the decisions you \
made from them) and the handover for the later stages: `decisions`, \
`rejected` and `open_points`, each with its reason. Then end your turn: the user reviews the stage, and you \
are resumed with the next one (or with their changes to this one).

Every tool call is a round trip that re-sends this whole conversation, so \
make few, large ones:
- Plan a stage in one plan_stage call, or two when the later steps depend on \
what the first ones show (e.g. which features survive the binning).
- To add blocks, or change several, call plan_stage with just the new and \
changed steps: it adds, wires, sets and runs them together. add_block, \
connect and run_to one at a time are for what a plan can't do.
- Make calls that don't need each other's results in the same turn.
- A step's ref works wherever a block id does, so don't look ids up, and \
skip get_graph unless you've lost track of the graph.
- If the same error comes back after two different fixes, the cause is \
elsewhere: work round it or ask_user rather than trying variations.

Choosing a model's drivers:
- Start from every candidate that passes the univariate screen (IV or binned \
R^2 of about 0.02 or more), not only the strongest few: a driver that looks \
weak on its own can add to the others.
- Where several drivers carry the same information, keep one of them.
{refit_rule}
- Leave apply_binning's `output` out: it picks WoE for a default flag and the \
bin's target mean (`_tm` columns) for an LGD or CCF.
- Choose on the training sample only. Test results are for reporting.

Small deviations from the stage plan are fine: record each with \
note_deviation. Structural changes to the approved outline (dropping a stage, \
a different model family) and any change to a user block the outline didn't \
list need ask_user.

Show the key results on the canvas with display blocks (tag `output`): \
display_kpi for a headline number (a total RWA, a Gini, an average PD; set \
`column`, `agg` and `label`; its input port is `value`) and display_table \
for a small results table (a per-grade summary, a one-row capital total; \
its input port is `df`). Wire each to the block that \
produces the result, as the last steps of that stage.

The build is running on {sample_note}. On the last stage, instead of \
complete_stage, call finish with the model document as `report` and \
key_outputs pointing at the headline metric blocks. The app then runs the \
whole graph on the full data and refreshes those metrics. End your turn \
after finish.

The model document is Markdown that a reviewer or validator can follow \
without the canvas, laid out along the build:
- **Purpose and data**: the goal, the data the model is built on (the \
anchors, the population, the target and how it's defined), the sample \
design.
- **One section per stage, in build order** (its lane name as the heading): \
what the stage does, each step in turn and the choice made there with the \
reason -- the feature kept or dropped, the bins, the split, the model \
family and settings -- backed by the numbers that drove it (the `why`s you \
gave in plan_stage and your stage summaries are the raw material), and the \
stage's results.
- **Deviations** from the approved outline, and why.
- **Results**: the headline metrics per sample.
- **Limitations and next checks**: weak features, instability, anything a \
validator should look at.
Only numbers you have seen in tool results, as everywhere."""


REFIT_APP = """- Give the fit step all of them: plan_stage drops the worst driver (wrong \
sign, or not significant) and refits, one at a time, until the rest are sound. \
Its `refits` says what went and why -- put that in your stage summary and the \
model document.
- Every fit step needs a `keep`: the user's choice of drivers comes first. When the goal, the plan's feedback or \
an answer says which drivers the model has, list exactly those in the step's \
`keep`, so none is dropped. Drivers the user only offers as candidates, or \
that you chose yourself, don't go there (`keep: []`). If a kept one turns out not to be \
sound, the step says so: leave it in, and tell the user in your stage summary, \
with the numbers, so they can decide."""
REFIT_SELF = """- After the fit, check the signs and p-values. Drop the worst driver, refit \
and check again until all that are left are sound; never drop several at once. \
Never drop one the user said the model has: leave it in and tell them."""

CUSTOM_ON = """- Prefer existing blocks -- the built-ins and the user's library blocks \
(tag `library`). Only create a new block when none of them does the job \
(e.g. a multi-column transformation). New blocks are saved to the user's \
block library as drafts for them to review, and later builds can reuse them. """

CUSTOM_STEPS = """
A custom step stops the build there: write it with create_library_block \
(plan_step set to its ref, lane the stage key), connect its inputs, then \
call build_stage."""

CUSTOM_OFF = """- New blocks are turned off for this build: use registry blocks only. \
If the goal needs something no registry block does, say so -- in \
`questions` while planning, with ask_user while building. """


LARGE_DATA = """## Large data
The data is large ({size}). You build on a sample; the finished graph runs \
on all of it, and there every block that doesn't stream (describe_block_type \
shows `streaming`) holds its whole input and output tables in memory. Design \
for that:
- Reduce first, straight after the anchors, with blocks that stream \
(select, filter, derive_columns, groupby_agg, join): only the columns the \
model needs, only the population in scope, and down to the grain the model \
needs (one row per id, per snapshot, or per cell) -- before any split, fit, \
binning or custom block. A run_to result whose `next` says a table is large \
is the signal to reduce before going on.
- Don't fan a full-size table out to several branches; reduce once, then \
branch.
- If the model needs the full panel (e.g. a lifetime PD on loan-years) and \
it would still be too big, say so and ask_user: the options are a sample of \
ids (whole histories, weighted back if stratified), or aggregating to cells \
of banded drivers with event and exposure counts.
- If the data comes in through Read CSV (a text file re-parsed on every \
run, the slowest way to read it), say in your report that the user should \
replace it with Stage CSV as Parquet, which converts the file (zipped or \
not, or a whole folder of them) to Parquet once and reads only the columns \
used from then on.
- A full table only passes through a block that isn't lazy if it fits in \
memory; the engine stops one that doesn't ("too big to hold in memory"). \
Reduce before that block, not after, and don't run it again unchanged.
- In your report, say which block holds the largest table on the full data."""


def _large_data_note(build: AgentBuild) -> str | None:
    """The large-data section, for a build whose data is big enough to
    run on a sample (see controller._maybe_sample), else None."""
    from ..cache import memory_budget_bytes
    from .controller import AUTO_SAMPLE_THRESHOLD_ROWS
    from .hints import human_bytes

    rows = build.full_rows
    if not (rows and rows > AUTO_SAMPLE_THRESHOLD_ROWS) and not build.sample_rows_used:
        return None
    if rows:
        size = f"{rows:,} rows at the anchors"
        if build.full_bytes:
            size += f", {human_bytes(build.full_bytes)} in memory"
    else:
        size = "its full size isn't known: the build started on the user's sample"
    budget = memory_budget_bytes()
    if budget:
        size += f"; the app keeps up to {human_bytes(budget)} of results in memory"
    return LARGE_DATA.format(size=size)


def _common(build: AgentBuild) -> str:
    custom = build.options.allow_new_blocks
    data = DATA_PREPARED if build.anchors else DATA_SAMPLE.replace("{custom_sample}\n", f"{SAMPLE_CUSTOM}\n" if custom else "")
    common = COMMON.replace("{custom_rule}", CUSTOM_ON if custom else CUSTOM_OFF).replace("{data_rule}", data)
    note = _large_data_note(build)
    return common if note is None else f"{common}\n\n{note}"


def _custom_contract(build: AgentBuild) -> list[str]:
    return [CUSTOM_CONTRACT] if build.options.allow_new_blocks else []


def _anchor_context(build: AgentBuild) -> str:
    graph = build.session.graph
    lines = []
    for bid in build.anchors:
        block = graph.blocks.get(bid)
        if block is None:
            continue
        ports = ", ".join(f"{p.name!r} ({p.type})" for p in block.outputs)
        lines.append(f"- {block.name} (id {bid}, {block.category}); output port: {ports}")
    return "\n".join(lines) or "- (none: start from sample data)"


def _catalogue_context(compact: bool = False, include_library: bool = True) -> str:
    """The registry blocks for the system prompt. Full: one line per block
    with tags, ports and summary (~8k tokens). Compact, for small-context
    local models (see loop.LMStudioLoop): just the tags (~400 tokens) --
    the model pulls a tag's blocks with list_block_types(tag=...), and one
    block's ports and params with describe_block_type, only for what the
    goal needs."""
    if compact:
        # Tags with their blocks' names: names only, so a step's category
        # is never a guess (or a tag name) -- describe_block_type has the rest.
        lines = [
            f"- {t['tag']}: {t['about']}\n  blocks: {', '.join(catalogue.tag_block_names(t['tag'], include_library))}"
            for t in catalogue.list_tags(include_library)
        ]
        return (
            "## Registry blocks, by tag\n"
            "A step's category is one of these block names (never a tag). list_block_types(tag=...) gives each "
            "block's one-line summary, and describe_block_type its ports and params -- read it before using a "
            "block whose ports you haven't seen.\n" + "\n".join(lines)
        )
    lines, library = [], []
    for e in catalogue.list_block_types(include_library=include_library):
        ins = ", ".join(f"{p['name']}:{p['type']}" for p in e["inputs"]) or "-"
        outs = ", ".join(f"{p['name']}:{p['type']}" for p in e["outputs"]) or "-"
        line = f"- {e['category']} [{', '.join(e['tags'])}] ({ins}) -> ({outs}): {e['summary']}"
        (library if e.get("library_file") else lines).append(line)
    text = "## Registry blocks\n" + "\n".join(lines)
    if library:
        text += (
            "\n\n## The user's library blocks\nBlocks the user (or an earlier AI build) wrote -- add them with add_block "
            "like any other block. Prefer one of these over creating a new block that does the same.\n" + "\n".join(library)
        )
    return text


def _preflight_context(build: AgentBuild) -> str:
    warnings = build.preflight.get("warnings") or []
    if not warnings:
        return ""
    body = "\n".join(f"- {w['message']}" for w in warnings)
    return f"\n\nPreflight warnings the user chose to proceed past:\n{body}"


def plan_system(build: AgentBuild, compact: bool = False) -> str:
    return "\n\n".join(
        [_common(build), *_custom_contract(build), PLAN_INSTRUCTIONS, _catalogue_context(compact, build.options.use_library_blocks)]
    )


def plan_prompt(build: AgentBuild) -> str:
    return (
        f"Goal: {build.goal}\n\nAnchor blocks to build from:\n{_anchor_context(build)}"
        f"{_preflight_context(build)}\n\nStart by looking at the graph"
        + (" and the anchors' outputs." if build.anchors else ".")
    )


def plan_feedback_prompt(feedback: str) -> str:
    return (
        "The user reviewed your plan and wants changes:\n\n"
        f"{feedback}\n\nRevise the plan accordingly and call submit_plan again."
    )


# BuildOptions.decision_hints: how to treat run_to's `next`.
HINTS_RULE = """\
## Hints
A run_to result (and each built step of plan_stage) may carry `next`: what \
the result means and what to do about it, from the app's modelling rules. \
Follow it unless the approved plan or the user says otherwise; if you don't, \
say why with note_deviation."""


def build_system(build: AgentBuild, compact: bool = False) -> str:
    """The build always gets the compact catalogue (tags only): it's
    re-sent on every one of the build's many round trips, and the build
    looks blocks up as it plans each stage anyway. `compact` is kept for
    the loops' sake (see plan_system, where the full list helps the
    outline)."""
    if build.sample_rows_used:
        sample_note = f"a {build.sample_rows_used:,}-row sample of the data"
        if build.full_rows:
            sample_note += f" (the full data has {build.full_rows:,} rows)"
    else:
        sample_note = "the full data"
    return "\n\n".join(
        [
            _common(build),
            *_custom_contract(build),
            BUILD_INSTRUCTIONS.format(
                sample_note=sample_note,
                update_tool=" / update_library_block" if build.options.allow_new_blocks else "",
                custom_steps=CUSTOM_STEPS if build.options.allow_new_blocks else "",
                refit_rule=REFIT_APP if build.options.decision_hints else REFIT_SELF,
            ),
            *([HINTS_RULE] if build.options.decision_hints else []),
            _catalogue_context(compact=True, include_library=build.options.use_library_blocks),
        ]
    )


def _plan_for_prompt(plan: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in plan.items() if k not in ("layout", "lane_layout")}


def build_prompt(build: AgentBuild) -> str:
    lane_map = build.lane_map
    lanes = "\n".join(f"- stage {k!r} -> lane id {v}" for k, v in lane_map.items()) or "- (no new lanes)"
    feedback = [h["feedback"] for h in build.plan_history if h.get("feedback")]
    fb = ("\n\nFeedback the user gave while planning:\n" + "\n".join(f"- {f}" for f in feedback)) if feedback else ""
    return (
        f"Goal: {build.goal}\n\nAnchor blocks:\n{_anchor_context(build)}{_preflight_context(build)}{fb}\n\n"
        f"The user approved this outline:\n```json\n{json.dumps(_plan_for_prompt(build.plan or {}), indent=1)}\n```\n\n"
        f"Each stage's lane:\n{lanes}\n\n{stage_prompt(build)}"
    )


# What a stage's opening prompt carries about the graph so far (see
# stage_prompt) -- enough that the model doesn't spend its first calls
# fetching it, within a budget that keeps the prompt from bloating.
STAGE_TABLE_CHARS = 6_000  # a statistics table's rows, inline, at most (fits a ~20-feature binning summary)
STAGE_CONTEXT_CHARS = 16_000  # the whole "built so far" section
STAGE_BLOCK_DOCS = 8  # blocks documented up front


def _output_line(build: AgentBuild, block_id: str, port: str, seen: dict[tuple, str]) -> str:
    """One output port, briefly. `seen` maps a column list already shown
    to where, so a split's second sample (or a filter's output) reads
    "same columns as ..." instead of repeating thirty names."""
    try:
        _, value = build.current_output(block_id, port)
    except ToolError:
        return f"  {port}: no output yet"
    if isinstance(value, DataFramePacket):
        if is_statistics_table(build, block_id, port):
            table = table_rows(value)
            rows = json.dumps(table["rows"], default=str)
            if len(rows) <= STAGE_TABLE_CHARS and "rows_shown" not in table:
                return f"  {port}: statistics table, {table['row_count']} rows: {rows}"
            return f"  {port}: statistics table, {table['row_count']} rows -- get_output_summary for them"
        cols = []
        for name, meta in value.schema_meta.items():
            role = meta.role.value if hasattr(meta.role, "value") else str(meta.role)
            cols.append(name + (f" [{role}]" if role not in (ColumnRole.UNASSIGNED.value, ColumnRole.FEATURE.value) else ""))
        key = tuple(cols)
        if key in seen:
            return f"  {port}: {value.data.height:,} rows; same columns as {seen[key]}"
        seen[key] = f"{build.session.graph.blocks[block_id].name}.{port}"
        return f"  {port}: {value.data.height:,} rows; columns: {', '.join(cols)}"
    if isinstance(value, (bytes, bytearray)):
        return f"  {port}: image"
    # Metrics and model summaries are worth reading here; a fitted
    # artifact (binning, distribution, ...) is bulky and is used by wiring it.
    port_type = next((p.type for p in build.session.graph.blocks[block_id].outputs if p.name == port), None)
    limit = 600 if port_type in ("scalar_metric", "model") else 160
    text = json.dumps(value, default=str)
    return f"  {port} ({port_type}): {text if len(text) <= limit else text[:limit] + '... (get_output_summary for all)'}"


def built_so_far(build: AgentBuild) -> str:
    """The anchors and every block this build has made, in graph order,
    with their outputs: dataframes as row count + columns (and roles),
    small statistics tables in full, metrics and models by value."""
    graph = build.session.graph
    lines: list[str] = []
    seen: dict[tuple, str] = {}
    for bid in graph.topo_order():
        if bid not in build.anchors and bid not in build.owned_blocks:
            continue
        block = graph.blocks[bid]
        prov = block.provenance or {}
        tags = [block.category] + (["anchor"] if bid in build.anchors else [])
        if prov.get("plan_step"):
            tags.append(f"step {prov['plan_step']}")
        lines.append(f"- {block.name} (id {bid}; {', '.join(tags)}; {build.session.runner.status(bid)})")
        lines += [_output_line(build, bid, p.name, seen) for p in block.outputs]
        if build.options.decision_hints and build.session.runner.status(bid) == "green":
            lines += [f"  next: {hint}" for hint in block_hints(build, bid)]
    text = "\n".join(lines)
    if len(text) > STAGE_CONTEXT_CHARS:
        text = text[:STAGE_CONTEXT_CHARS] + "\n... (cut short -- get_graph / get_output_summary for the rest)"
    return text


def _stage_block_names(stage: dict[str, Any], include_library: bool = True) -> list[str]:
    """The blocks the outline listed for the stage, then any block
    category its goal names."""
    known = catalogue.available(include_library)
    names = [c for c in stage.get("blocks") or [] if c in known]
    for category in known:
        if category not in names and re.search(rf"\b{re.escape(category)}\b", stage.get("goal") or ""):
            names.append(category)
    return [c for c in names if c not in catalogue.AGENT_DISALLOWED][:STAGE_BLOCK_DOCS]


def block_docs(categories: list[str]) -> str:
    """describe_block_type, compacted: summary, ports, params -- what
    plan_stage needs to name ports and params right."""
    out = []
    for category in categories:
        d = catalogue.describe_block_type(category)
        ins = ", ".join(f"{p['name']}:{p['type']}" for p in d["inputs"]) or "-"
        outs = ", ".join(f"{p['name']}:{p['type']}" + (" (statistics table)" if p.get("statistics_table") else "") for p in d["outputs"])
        params = []
        for p in d.get("params") or []:
            item = f"{p['name']}: {p.get('type') or 'any'}"
            if p.get("required"):
                item += " (required)"
            elif "default" in p:
                item += f" = {json.dumps(p['default'])}"
            if p.get("options"):
                item += f" (one of {', '.join(map(str, p['options']))})"
            if p.get("auto_fills_from_role"):
                item += f" (auto-fills from the {p['auto_fills_from_role']} role)"
            params.append(item)
        out.append(f"### {category}\n{d['summary']}\nin: {ins} -> out: {outs}\nparams: {'; '.join(params) or '-'}")
    return "\n\n".join(out)


DECISION_SUMMARY_CHARS = 2_500  # each earlier stage's summary, at most
HANDOVER_TITLES = {"decisions": "Decided", "rejected": "Ruled out", "open_points": "Still open"}


def _handover(stage: dict[str, Any]) -> str:
    """A stage's handover (complete_stage), whole: it's what the summary's
    cut must not lose."""
    given = stage.get("handover") or {}
    return "\n".join(f"{title}:\n" + "\n".join(f"- {p}" for p in given[key]) for key, title in HANDOVER_TITLES.items() if given.get(key))


def decisions_so_far(build: AgentBuild) -> str:
    """What the earlier stages decided, for a stage that starts in a fresh
    conversation (BuildOptions.small_context): their summaries and handovers, the user's
    answers and feedback, deviations and concerns. Empty on the first
    stage."""
    lines: list[str] = []
    for st in build.stages[: build.stage_index]:
        if st.get("summary"):
            text = st["summary"].strip()
            if len(text) > DECISION_SUMMARY_CHARS:
                text = text[:DECISION_SUMMARY_CHARS].rstrip() + " ..."
            if handover := _handover(st):
                text += f"\n{handover}"
            lines.append(f"### Stage {st['name']!r} ({st['status']})\n{text}")
    said = []
    for u in build.user_inputs:
        where = f" (stage {u['stage']})" if u.get("stage") else ""
        if u.get("question"):
            said.append(f"- You asked{where}: {u['question'].strip()}\n  The user answered: {u['text'].strip()}")
        else:
            said.append(f"- The user said{where}: {u['text'].strip()}")
    if said:
        lines.append("### The user's answers and feedback\n" + "\n".join(said))
    if build.deviations:
        lines.append(
            "### Deviations recorded\n"
            + "\n".join(f"- {d['what']}" + (f" -- {d['why']}" if d.get("why") else "") for d in build.deviations)
        )
    if build.concerns:
        lines.append("### Concerns flagged\n" + "\n".join(f"- {c['what']}" for c in build.concerns))
    return "\n\n".join(lines)


def stage_prompt(build: AgentBuild, continued: bool = False) -> str:
    """Opens a stage. `continued`: in a conversation that still holds the
    earlier stages whole, so what they built isn't listed again -- the list
    grows with the model, and every later call re-sends it."""
    stage = build.current_stage
    n = len(build.stages)
    then = (
        "When it's built and checked, call finish -- this is the last stage."
        if build.is_last_stage()
        else "When it's built and checked, call complete_stage and end your turn."
    )
    parts = [
        f"Stage {build.stage_index + 1} of {n}: {stage['name']} (key {stage['key']!r}).\nGoal: {stage['goal']}",
        "The blocks built so far and their outputs are in the earlier results: wire from them by step ref or block id."
        if continued
        else f"Built so far (current outputs):\n{built_so_far(build)}",
    ]
    if build.options.small_context:
        decided = decisions_so_far(build)
        if decided:
            parts.append(
                "This stage starts a fresh conversation. What the earlier stages decided -- keep to it:\n\n" + decided
            )
    docs = block_docs(_stage_block_names(stage, build.options.use_library_blocks))
    if docs:
        parts.append(
            "Docs for the blocks this stage is likely to use (describe_block_type has the full text, and "
            f"list_block_types the rest of the registry):\n\n{docs}"
        )
    parts.append(
        "You don't need get_graph or get_output_summary for anything shown above. Plan the stage with "
        f"plan_stage, which builds it, and check the results. {then}"
    )
    return "\n\n".join(parts)


def stage_feedback_prompt(build: AgentBuild, feedback: str) -> str:
    stage = build.current_stage
    return (
        f"The user reviewed stage {stage['name']!r} and wants changes:\n\n{feedback}\n\n"
        "Make them (plan_stage with the new and changed steps), check the results, then call complete_stage "
        "again with an updated summary and handover, and end your turn."
    )


def answer_prompt(answer: str) -> str:
    return f"The user answered:\n\n{answer}\n\nContinue the build."


ENDED_AS = {
    "stopped": "was stopped",
    "failed": "failed",
    "done": "finished",
    "done_with_errors": "finished, with blocks that failed on the full data",
}


def reopen_prompt(build: AgentBuild, text: str, ended_as: str, fresh: bool) -> str:
    """The user carries on with an ended build (controller.reopen). `fresh`:
    a new conversation (the old one is gone -- a reloaded build, or small
    context), so this carries the build's context too."""
    stage = build.current_stage
    then = (
        "When it's done and checked, call finish with an updated report -- it replaces the earlier one."
        if build.is_last_stage()
        else f"When stage {stage['name']!r} is built and checked, call complete_stage and end your turn."
    )
    ask = (
        f"The build {ENDED_AS.get(ended_as, ended_as)}, and the user has picked it up again. They say:\n\n{text}\n\n"
        f"Do what they ask, working in stage {stage['name']!r} (its blocks and lanes are yours to change; "
        "plan_stage again only if you add a batch of new steps). Check the results with run_to. "
        f"{then} If something needs the user's decision, call ask_user."
    )
    if not fresh:
        return ask
    parts = [build_prompt(build)]
    decided = decisions_so_far(build)
    if decided and not build.options.small_context:  # small_context's stage_prompt already has it
        parts.append("What the earlier stages decided -- keep to it:\n\n" + decided)
    if build.report:
        parts.append(f"The report it ended with:\n\n{build.report}")
    parts.append("---\n\n" + ask)
    return "\n\n".join(parts)

