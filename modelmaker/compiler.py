from __future__ import annotations

import ast
import builtins
import keyword
import textwrap
from datetime import datetime, timezone
from importlib import metadata

from .blocks.base import BlockDefinition
from .graph import Graph
from .packet import ColumnRole, DataFramePacket, resolve_role_column
from .runner import FusionGroup, _fusable_block
from .signature import SignatureError, function_node
from .util import ROLE_PARAM_NAMES, accepts_param, find_role_param


class CompileError(Exception):
    pass


def _sanitize(name: str) -> str:
    """Turn a display name into an identifier: every run of non-identifier
    characters collapses to a single underscore ("KS - test b" ->
    "KS_test_b", not "KS___test_b"), with none left dangling at either end."""
    out = "".join(c if c.isalnum() or c == "_" else "_" for c in name)
    out = "_".join(part for part in out.split("_") if part)
    if not out:
        return "x"
    return out if not out[0].isdigit() else f"_{out}"


# Names the compiled script itself already binds at module level (imports,
# OUTPUT_DIR, the group_by helper) -- a block or port name that sanitizes to
# one of these must not rebind it.
_SCRIPT_GLOBALS = frozenset({"os", "pl", "OUTPUT_DIR", "ThreadPoolExecutor", "_combine_group_results"})
_RESERVED_FN_NAMES = frozenset(keyword.kwlist) | _SCRIPT_GLOBALS
# Variables additionally stay off builtins (a block named "Input" or "Sum"
# shouldn't shadow input()/sum() for every block body below it). Function
# names deliberately don't: registry functions like `filter` have always
# been emitted under their plain category name.
_RESERVED_VAR_NAMES = _RESERVED_FN_NAMES | frozenset(dir(builtins))


def _unique_name(base: str, used: set[str]) -> str:
    """`base` itself if free, else the first free `base_2`, `base_3`, ...
    -- claimed in `used` before returning."""
    name = base
    n = 2
    while name in used:
        name = f"{base}_{n}"
        n += 1
    used.add(name)
    return name


def _claim_custom_port_names(graph: Graph, order: list[str], used_var_names: set[str]) -> dict[tuple[str, str], str]:
    """Reserve every user-chosen port name (see BlockInstance.port_names)
    up front, before any auto-generated name is handed out -- otherwise an
    earlier block's auto name ("WoE") could take the name the user
    explicitly gave a later block's output. A custom name that collides
    with a reserved name or an earlier custom one falls back to the auto
    scheme (session.rename_port already rejects duplicates up front)."""
    claimed: dict[tuple[str, str], str] = {}
    for bid in order:
        block = graph.blocks[bid]
        for port in block.outputs:
            custom = block.port_names.get(port.name)
            if not custom:
                continue
            var = _sanitize(custom)
            if var not in used_var_names:
                used_var_names.add(var)
                claimed[(bid, port.name)] = var
    return claimed


def _alloc_output_vars(
    bid: str,
    block,
    out_ports: list[str],
    var_names: dict[tuple[str, str], str],
    used_var_names: set[str],
    claimed: dict[tuple[str, str], str],
) -> list[str]:
    """Pick the compiled script's variable name(s) for `bid`'s output
    port(s) -- the user-chosen port name when one was claimed (see
    _claim_custom_port_names), else the block's name (plus the port name,
    for a multi-output block), numbered `_2`, `_3`, ... only when that's
    already taken. Shared between the ordinary per-block call emission and
    a fused group's exit(s) (see _fused_group_call_lines) so a name picked
    for a streaming exit reads exactly like any other block's output would."""
    varlist = []
    for p in out_ports:
        var = claimed.get((bid, p))
        if var is None:
            plain = len(out_ports) == 1
            base = _sanitize(block.name) if plain else _sanitize(f"{block.name}_{p}")
            var = _unique_name(base, used_var_names)
        var_names[(bid, p)] = var
        varlist.append(var)
    return varlist


def _is_lazy_annotation(node: ast.expr | None) -> bool:
    """Whether an annotation says "a pl.LazyFrame and nothing else" (None
    aside). `pl.DataFrame | pl.LazyFrame` isn't: either works there, so a
    DataFrame, what every block gets by default, is the safe choice."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):  # a quoted annotation
        try:
            node = ast.parse(node.value, mode="eval").body
        except SyntaxError:
            return False
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        sides = [n for n in (node.left, node.right) if not (isinstance(n, ast.Constant) and n.value is None)]
        return bool(sides) and all(_is_lazy_annotation(n) for n in sides)
    if isinstance(node, ast.Subscript) and ast.unparse(node.value).split(".")[-1] == "Optional":
        return _is_lazy_annotation(node.slice)
    return node is not None and ast.unparse(node).split(".")[-1] == "LazyFrame"


def _lazy_ports(definition: BlockDefinition) -> tuple[set[str], set[str]]:
    """(inputs that must be handed a LazyFrame, outputs that come back as
    one). An input's `lazy` flag isn't enough for the first: it says the
    function *also* works on a LazyFrame, while a `df: pl.LazyFrame`
    annotation says it needs one. An output counts by flag or annotation."""
    node = function_node(definition.code, definition.id)
    args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
    inputs = {a.arg for a in args if _is_lazy_annotation(a.annotation)} & {p.name for p in definition.inputs}
    returns: list[ast.expr | None] = [node.returns]
    if len(definition.outputs) > 1:
        ret = node.returns
        is_tuple = isinstance(ret, ast.Subscript) and isinstance(ret.slice, ast.Tuple)
        returns = list(ret.slice.elts) if is_tuple else []
    returns += [None] * (len(definition.outputs) - len(returns))
    outputs = {p.name for p, ann in zip(definition.outputs, returns) if p.lazy or _is_lazy_annotation(ann)}
    return inputs, outputs


def _build_compile_fusion_groups(graph: Graph, order: list[str], must_exit: set[str]) -> list[FusionGroup]:
    """Compiler-side counterpart of Runner._build_fusion_groups (see
    runner.py for the full design): groups `order` (the whole reachable
    compile set -- a compiled script unconditionally (re)executes
    everything it emits, so there's no "not yet current" subset the way a
    live run has) into fusion groups exactly as FusionGroup describes,
    using dataframe wires restricted to `order` itself -- a block outside
    what this compile emits doesn't exist as far as the script is
    concerned, unlike the live engine where an already-cached consumer
    outside the run still matters for a future run.

    `must_exit` (an explicitly requested `output_blocks` entry) forces a
    real, individually-named exit even when the block's only consumer is
    also being compiled -- the whole point of naming a block in
    `output_blocks` is to get its own variable in the script."""
    candidate_set = set(order)
    fusable: dict[str, BlockDefinition] = {}
    for bid in order:
        spec = _fusable_block(graph.blocks[bid])
        if spec is not None:
            fusable[bid] = spec

    parent: dict[str, str] = {bid: bid for bid in fusable}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    port_types_cache: dict[str, dict[str, str]] = {}

    def port_types(bid: str) -> dict[str, str]:
        if bid not in port_types_cache:
            port_types_cache[bid] = {p.name: p.type for p in graph.blocks[bid].inputs}
        return port_types_cache[bid]

    for bid in fusable:
        for port, wire in graph.input_wires(bid).items():
            if port_types(bid).get(port) != "dataframe":
                continue
            if wire.from_block in fusable:
                union(bid, wire.from_block)

    groups_by_root: dict[str, list[str]] = {}
    for bid in order:  # preserves topo order
        key = find(bid) if bid in fusable else bid
        groups_by_root.setdefault(key, []).append(bid)

    groups: list[FusionGroup] = []
    for members in groups_by_root.values():
        member_set = set(members)
        if len(members) == 1 and members[0] not in fusable:
            groups.append(FusionGroup(members=list(members), exits=set(member_set)))
            continue
        exits: set[str] = set()
        for bid in members:
            out_ports = {p.name for p in graph.blocks[bid].outputs if p.type == "dataframe"}
            df_consumers = [
                w
                for w in graph.wires.values()
                if w.from_block == bid
                and w.from_port in out_ports
                and w.to_block in candidate_set
                and port_types(w.to_block).get(w.to_port) == "dataframe"
            ]
            if not df_consumers or any(w.to_block not in member_set for w in df_consumers) or bid in must_exit:
                exits.add(bid)
        groups.append(FusionGroup(members=list(members), exits=exits))
    return groups


def _lazy_expr(
    source: tuple[str, str], var_names: dict[tuple[str, str], str], lazy_vars: dict[tuple[str, str], str]
) -> str:
    """The script expression for an output as a LazyFrame: its uncollected
    variable when there is one, else its DataFrame made lazy."""
    return lazy_vars.get(source) or f"{var_names[source]}.lazy()"


def _fused_group_call_lines(
    group: FusionGroup,
    graph: Graph,
    fn_names: dict[str, str],
    var_names: dict[tuple[str, str], str],
    used_var_names: set[str],
    claimed: dict[tuple[str, str], str],
    lazy_vars: dict[tuple[str, str], str],
    lazy_only: set[str],
) -> list[str]:
    """Emit one fusion group (see _build_compile_fusion_groups) as a
    single polars lazy plan: every member becomes a `_lz_<id> = fn(...)`
    assignment (chained inputs referencing another member's own `_lz_`
    variable directly; anything else -- an already-compiled eager
    DataFrame from outside the group -- wrapped in `.lazy()` so it joins
    the same unbroken plan), and the group's exit(s) are collected
    together in one `pl.collect_all(..., engine="streaming")` call, which
    applies common-subplan elimination across them so a shared upstream
    stretch (fan-out) is computed once even when it feeds two exits.

    An exit in `lazy_only` (everything it feeds outside the group takes a
    LazyFrame) isn't collected; its consumers get its `_lz_` variable,
    recorded in `lazy_vars` like every member's."""
    member_set = set(group.members)
    lines: list[str] = [f"# --- Fused (streaming): {', '.join(group.members)} ---"]
    lazy_var = {bid: f"_lz_{_sanitize(bid)}" for bid in group.members}

    for bid in group.members:
        block = graph.blocks[bid]
        kwarg_pairs: list[tuple[str, str]] = []
        for port, wire in sorted(graph.input_wires(bid).items()):
            if wire.from_block in member_set:
                kwarg_pairs.append((port, lazy_var[wire.from_block]))
            else:
                kwarg_pairs.append((port, _lazy_expr((wire.from_block, wire.from_port), var_names, lazy_vars)))
        for pname, pval in block.params.items():
            kwarg_pairs.append((pname, repr(pval)))
        call = f"{fn_names[bid]}({', '.join(f'{k}={v}' for k, v in kwarg_pairs)})"
        lines.append(f"{lazy_var[bid]} = {call}")
        # .lazy(): a member may hand back a DataFrame; a no-op otherwise.
        lazy_vars[(bid, block.outputs[0].name)] = f"{lazy_var[bid]}.lazy()"

    exits = [bid for bid in group.members if bid in group.exits and bid not in lazy_only]
    if not exits:
        return lines
    exit_vars = [
        _alloc_output_vars(bid, graph.blocks[bid], [graph.blocks[bid].outputs[0].name], var_names, used_var_names, claimed)[0]
        for bid in exits
    ]
    collect_call = f"pl.collect_all([{', '.join(lazy_var[bid] for bid in exits)}], engine='streaming')"
    if len(exit_vars) == 1:
        lines.append(f"({exit_vars[0]},) = {collect_call}")
    else:
        lines.append(f"{', '.join(exit_vars)} = {collect_call}")
    return lines


def _resolve_role_value(graph: Graph, runner, block_id: str, role: ColumnRole) -> str | None:
    """Same dynamic default as Runner.run_block (see packet.resolve_role_column),
    computed here from the already-cached, already-green upstream packets
    `runner` holds (compiling requires every reachable block to be green
    first -- see the not_ready check above) rather than re-running anything.
    Retagging a column's role changes the block's cache key (see
    Runner.compute_key), so a block whose target/predicted column just moved
    is grey again and (in strict mode) blocks compilation until it's re-run
    -- by the time this runs, the cached packet always reflects the current
    tag."""
    if runner is None:
        return None
    schema_metas = []
    for wire in graph.input_wires(block_id).values():
        st = runner.state.get(wire.from_block)
        if st is None or st.last_successful_key is None:
            continue
        entry = runner.cache.get(st.last_successful_key)
        if entry is None:
            continue
        packet = entry.outputs.get(wire.from_port)
        if isinstance(packet, DataFramePacket):
            schema_metas.append(packet.schema_meta)
    return resolve_role_column(schema_metas, role)


def _try_resolve_definition(block):
    try:
        return block.resolve()
    except KeyError:
        return None


def compile_graph(
    graph: Graph,
    runner=None,
    output_blocks: list[str] | None = None,
    strict: bool = True,
    stream: bool = False,
) -> str:
    """Compile the graph to a single, self-contained Python script (plan
    section 7, default/clean mode — DataFramePacket/ColumnMeta scaffolding
    is absent by construction, since block bodies are plain-dataframe
    functions to begin with). `--with-metadata` verbose mode is not yet
    implemented.

    `stream=True` mirrors Runner.run_all_streaming for a compiled script:
    whatever connected stretch of fusable blocks (lazy port flags -- see
    runner._fusable_block, and
    _build_compile_fusion_groups for the exact same grouping rule the
    live engine uses) is emitted as one polars lazy plan, collected once
    via `pl.collect_all(..., engine="streaming")`, instead of one eager
    call per block -- so a compiled script's source, not just the live
    engine, can process a source larger than memory. Default False keeps
    every existing compiled script byte-for-byte identical to before this
    existed."""
    targets = output_blocks or list(graph.blocks)
    reachable = graph.ancestors(targets)

    if runner is not None:
        # A block that ran fused into a streaming query has no cached output
        # of its own, so it stays grey -- but it did run, at this version
        # (Runner.ran_fused), so it's ready.
        not_ready = sorted(
            b for b in reachable if runner.status(b) in ("grey", "red") and not runner.ran_fused(b)
        )
        if not_ready and strict:
            raise CompileError(f"blocks not ready to compile (grey/red): {not_ready}")

    # Graph fan-out (see blocks/stochastic.py's 'iterate'/'collect' and
    # Runner._run_region_iterations) has no compiled form yet -- a
    # 'collect' block's real behavior is "re-run this region N times",
    # which the live engine drives at runtime, not the flat topological
    # call-sequence this compiler emits. Refuse cleanly rather than emit a
    # script that silently only runs one iteration.
    fan_out = sorted(b for b in reachable if graph.blocks[b].category in ("iterate", "collect"))
    if fan_out:
        raise CompileError(
            f"compiling a graph containing a fan-out region isn't supported yet (iterate/collect block(s): {fan_out})"
        )

    # Datasets, sources and exports only exist inside the application that
    # provides them (see datasets.py): a standalone script has nothing to
    # resolve a dataset's name against, or to send an export to.
    from .capabilities import DATASETS, EXPORTS, SOURCES, required

    app_data = sorted(
        b
        for b in reachable
        if (d := _try_resolve_definition(graph.blocks[b])) is not None and required(d) & {DATASETS, SOURCES, EXPORTS}
    )
    if app_data:
        raise CompileError(
            "compiling a graph that reads datasets or sources, or makes exports, isn't supported "
            f"(they live in the application, not in a script): {app_data}"
        )

    order = [b for b in graph.topo_order() if b in reachable]

    # Streaming mode groups the compile set up front so both passes below
    # (function defs, then call sites) can tell a fused member from an
    # ordinary one -- must_exit only applies when output_blocks was given
    # explicitly (an unscoped compile has no extra "name this variable"
    # requirement beyond normal graph consumption, which the grouping's
    # own no-consumers-outside-the-group rule already covers).
    fusion_groups = _build_compile_fusion_groups(graph, order, set(output_blocks or [])) if stream else []
    fused_group_of: dict[str, FusionGroup] = {}
    for group in fusion_groups:
        if len(group.members) > 1:
            for bid in group.members:
                fused_group_of[bid] = group

    fn_names: dict[str, str] = {}
    wants_output_dir: dict[str, bool] = {}
    wants_block_id: dict[str, bool] = {}
    wants_role_params: dict[str, dict[ColumnRole, str]] = {}
    lazy_inputs: dict[str, set[str]] = {}
    lazy_outputs: dict[str, set[str]] = {}
    def_lines: list[str] = []
    helper_lines: list[str] = []
    requirements: dict[str, None] = {}
    # Two blocks that run the same definition get exactly one function
    # definition, shared across every instance's call site below -- e.g.
    # two WoE blocks compile to one `woe_transform` function called twice
    # with each instance's own params. A library block's private helpers
    # are emitted once each, ahead of the block functions.
    seen_fns: dict[str, str] = {}
    seen_helpers: dict[str, str] = {}
    used_fn_names: set[str] = set(_RESERVED_FN_NAMES)
    for bid in order:
        block = graph.blocks[bid]
        definition = block.resolve()
        # The static signature: compiling a graph never runs block code.
        try:
            sig = definition.signature
        except SignatureError as e:
            raise CompileError(f"block {bid!r}: {e}") from None
        wants_output_dir[bid] = accepts_param(sig, "output_dir")
        wants_block_id[bid] = accepts_param(sig, "block_id")
        wants_role_params[bid] = {
            role: role_param for role in ROLE_PARAM_NAMES if (role_param := find_role_param(sig, role)) is not None
        }
        lazy_inputs[bid], lazy_outputs[bid] = _lazy_ports(definition)
        requirements.update(dict.fromkeys(definition.requires))
        existing_fn_name = seen_fns.get(definition.sha)
        if existing_fn_name is not None:
            fn_names[bid] = existing_fn_name
            continue

        main_src, helpers = _split_code(definition)
        for name, helper_src in helpers:
            if name in seen_helpers:
                if seen_helpers[name] != helper_src:
                    raise CompileError(f"two blocks bring different helpers named {name!r} -- rename one of them")
                continue
            seen_helpers[name] = helper_src
            used_fn_names.add(name)
            helper_lines += [helper_src, "", ""]
        fn_name = _unique_name(_sanitize(definition.id), used_fn_names)
        seen_fns[definition.sha] = fn_name
        fn_names[bid] = fn_name
        main_src = main_src.replace(f"def {definition.id}(", f"def {fn_name}(", 1)
        def_lines.append(f"# === Function: {fn_name} | type={block.block_type} | category={block.category} ===")
        def_lines.append(f"# {_provenance(definition)}")
        def_lines.append(main_src)
        def_lines.append("")
        def_lines.append("")

    # Which outputs are read as a LazyFrame, and which as a DataFrame: a lazy
    # output is collected only for the latter. A grouped block always reads
    # a DataFrame (it partitions it, see _grouped_call_lines).
    read_lazy: set[tuple[str, str]] = set()
    read_eager: set[tuple[str, str]] = set()
    for bid in order:
        for port, wire in graph.input_wires(bid).items():
            takes_lazy = bid in fused_group_of or (port in lazy_inputs[bid] and not graph.blocks[bid].group_by)
            # Wires inside one fused group never need a variable of their own.
            if bid in fused_group_of and fused_group_of[bid] is fused_group_of.get(wire.from_block):
                continue
            (read_lazy if takes_lazy else read_eager).add((wire.from_block, wire.from_port))
    lazy_only_exits = {b for b, _ in read_lazy - read_eager} - set(output_blocks or [])

    call_lines: list[str] = []
    # An output left uncollected for its LazyFrame consumers is in
    # `lazy_vars`; `var_names` holds the variable DataFrame consumers read.
    lazy_vars: dict[tuple[str, str], str] = {}
    var_names: dict[tuple[str, str], str] = {}
    # Seeded with every function name too, so an output variable can never
    # rebind a function a later call site still needs.
    used_var_names: set[str] = set(_RESERVED_VAR_NAMES) | set(fn_names.values())
    claimed_port_names = _claim_custom_port_names(graph, order, used_var_names)
    current_lane: str | None = "__unset__"
    uses_group_by = any(graph.blocks[bid].group_by for bid in order)
    emitted_groups: set[int] = set()
    for bid in order:
        block = graph.blocks[bid]
        # Lanes group the pipeline into modeling phases (Data Prep -> Feature
        # Engineering -> ...); a banner marks each phase's calls in the
        # compiled script, purely for readability -- lane membership plays no
        # role in execution order (see graph.topo_order).
        lane_name = graph.lanes[block.lane].name if block.lane in graph.lanes else None
        if lane_name != current_lane:
            current_lane = lane_name
            if lane_name:
                call_lines.append(f"# ===== Lane: {lane_name} =====")

        group = fused_group_of.get(bid)
        if group is not None:
            if id(group) in emitted_groups:
                continue  # already emitted in full when we reached the group's first member
            emitted_groups.add(id(group))
            call_lines.extend(
                _fused_group_call_lines(
                    group, graph, fn_names, var_names, used_var_names, claimed_port_names, lazy_vars, lazy_only_exits
                )
            )
            call_lines.append("")
            continue

        # (kwarg name, source-code expression for its value) pairs -- kept
        # apart instead of pre-joined into "name=value" text so grouped
        # blocks (below) can split dataframe-typed wired inputs (candidates
        # for partitioning) from everything else (params, role defaults,
        # output_dir/block_id -- unchanged across groups).
        dataframe_ports = {p.name for p in block.inputs if p.type == "dataframe"}
        kwarg_pairs: list[tuple[str, str]] = []
        for port, wire in sorted(graph.input_wires(bid).items()):
            source = (wire.from_block, wire.from_port)
            if port in lazy_inputs[bid] and not block.group_by:
                kwarg_pairs.append((port, _lazy_expr(source, var_names, lazy_vars)))
            else:
                kwarg_pairs.append((port, var_names[source]))
        for pname, pval in block.params.items():
            kwarg_pairs.append((pname, repr(pval)))
        for role, role_param in wants_role_params[bid].items():
            if role_param not in block.params:
                resolved = _resolve_role_value(graph, runner, bid, role)
                if resolved is not None:
                    kwarg_pairs.append((role_param, repr(resolved)))
        if block.block_type == "output" and wants_output_dir[bid]:
            kwarg_pairs.append(("output_dir", "OUTPUT_DIR"))
        # Not restricted to output blocks (unlike output_dir above) -- see
        # the matching widening in runner.run_block: a stochastic "standard"
        # block derives its RNG from block_id (stochastic.seed.spawn_rng),
        # so a compiled script has to pass the same block_id the live run
        # did, or its output would silently stop matching the graph's.
        if wants_block_id[bid]:
            kwarg_pairs.append(("block_id", repr(bid)))

        out_ports = [p.name for p in block.outputs]
        call_lines.append(f'# --- Call: {bid} | name="{block.name}" ---')

        # A port the user's named (see BlockInstance.port_names, settable
        # by clicking that output's data in the UI) becomes the variable
        # holding it here, so the compiled script reads with the same
        # names the user gave the data -- falling back to the block's own
        # name (numbered only when needed) for any port left unnamed or
        # whose chosen name collides with another one in this script.
        varlist = _alloc_output_vars(bid, block, out_ports, var_names, used_var_names, claimed_port_names)

        if block.group_by:
            call_lines.extend(
                _grouped_call_lines(
                    bid, block, fn_names[bid], dataframe_ports, kwarg_pairs, varlist, lazy_inputs[bid], lazy_outputs[bid]
                )
            )
        else:
            call = f"{fn_names[bid]}({', '.join(f'{k}={v}' for k, v in kwarg_pairs)})"
            if not out_ports:
                call_lines.append(call)
            else:
                call_lines.append(f"{', '.join(varlist)} = {call}" if len(varlist) > 1 else f"{varlist[0]} = {call}")
            # A lazy output (e.g. read_csv's scan) stays lazy for the blocks
            # that take a LazyFrame, and is collected for those that take a
            # DataFrame -- into a variable of its own when it feeds both.
            # One nothing reads is a result, so it's collected too.
            for port, var in zip(out_ports, varlist):
                if port not in lazy_outputs[bid]:
                    continue
                source = (bid, port)
                if source in read_lazy:
                    lazy_vars[source] = var
                    if source not in read_eager:
                        continue
                    var_names[source] = _unique_name(f"{var}_df", used_var_names)
                call_lines.append(f"{var_names[source]} = {var}.collect()")
        call_lines.append("")

    header = [
        "# Generated by Model-Maker. Do not edit function bodies here directly --",
        "# edit the source blocks in the project and recompile.",
        f"# Compiled: {datetime.now(timezone.utc).isoformat()} with Model-Maker {_version()}",
    ]
    if requirements:
        header.append(f"# Requires: {', '.join(requirements)}")
    header += [
        "",
        "import os",
        "import polars as pl",
    ]
    if uses_group_by:
        header.append("from concurrent.futures import ThreadPoolExecutor")
    header += [
        "",
        'OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "./output")',
        "os.makedirs(OUTPUT_DIR, exist_ok=True)",
        "",
        "",
    ]
    if uses_group_by:
        header.append(_COMBINE_GROUP_RESULTS_SRC)
        header.append("")

    return "\n".join(header + helper_lines + def_lines + call_lines) + "\n"


def _version() -> str:
    try:
        return metadata.version("quantology-modelmaker")
    except metadata.PackageNotFoundError:
        return "dev"


def _provenance(definition: BlockDefinition) -> str:
    """Where an emitted function came from, for whoever reads the script."""
    if definition.source == "builtin":
        return f"built-in, Model-Maker {_version()} | sha {definition.sha}"
    return f"library {definition.origin or '(embedded)'} v{definition.version} | sha {definition.sha}"


def _split_code(definition: BlockDefinition) -> tuple[str, list[tuple[str, str]]]:
    """A definition's code as (the block function's source, [(helper name,
    helper source)]) -- helpers are a library file's private functions and
    constants the block uses (see block_library.parse_source)."""
    code = textwrap.dedent(definition.code)
    lines = code.splitlines()
    main = ""
    helpers: list[tuple[str, str]] = []
    for node in ast.parse(code).body:
        start = node.decorator_list[0].lineno if getattr(node, "decorator_list", None) else node.lineno
        src = "\n".join(lines[start - 1 : node.end_lineno])
        name = getattr(node, "name", None) or next(
            (t.id for t in getattr(node, "targets", []) if isinstance(t, ast.Name)), None
        )
        if name == definition.id:
            main = src
        else:
            helpers.append((name or src, src))
    return main, helpers


# A grouped block's per-group calls each return whatever the block normally
# returns (a single value, or a tuple for a multi-output block) -- this
# reshapes {group_value: that return value} into the single/tuple result
# the rest of the script expects, exactly mirroring Runner._combine_group_results
# so a compiled script's grouped output matches the live engine's. Emitted
# once, only when at least one block in the graph uses group_by.
_COMBINE_GROUP_RESULTS_SRC = '''def _combine_group_results(group_col, group_values, raw_by_group, out_names):
    if not out_names:
        return None
    per_group = {}
    for gval in group_values:
        raw = raw_by_group[gval]
        per_group[gval] = (raw,) if len(out_names) == 1 else tuple(raw)
    combined = []
    for i in range(len(out_names)):
        values = [per_group[g][i] for g in group_values]
        if all(isinstance(v, pl.DataFrame) for v in values):
            parts = [
                v if group_col in v.columns else v.with_columns(pl.lit(gval).alias(group_col))
                for gval, v in zip(group_values, values)
            ]
            combined.append(pl.concat(parts, how="diagonal_relaxed"))
        elif all(isinstance(v, dict) for v in values):
            combined.append(pl.DataFrame([{group_col: gval, **v} for gval, v in zip(group_values, values)]))
        else:
            combined.append(dict(zip(group_values, values)))
    return combined[0] if len(combined) == 1 else tuple(combined)
'''


def _grouped_call_lines(
    bid: str,
    block,
    fn_name: str,
    dataframe_ports: set[str],
    kwarg_pairs: list[tuple[str, str]],
    varlist: list[str],
    lazy_inputs: set[str],
    lazy_outputs: set[str],
) -> list[str]:
    """Emit a group_by block's call as a partition/dispatch/recombine
    sequence instead of a single call -- mirrors Runner._run_grouped, but
    threaded (ThreadPoolExecutor) rather than process-isolated: this is a
    one-shot batch script the user runs themselves, not a long-lived server
    process other work needs protecting from, so the extra isolation the
    live app pays for isn't worth the portability cost here (a compiled
    script using real subprocesses would need every grouped block wrapped
    in `if __name__ == "__main__":` to be safe under Windows' default
    "spawn" start method)."""
    df_pairs = [(k, v) for k, v in kwarg_pairs if k in dataframe_ports]
    other_pairs = [(k, v) for k, v in kwarg_pairs if k not in dataframe_ports]
    group_col = block.group_by
    max_workers = block.max_workers or 4
    suffix = bid

    # Partitions are DataFrames, and so is what gets recombined: a function
    # written for LazyFrames is converted to and from at each group's call.
    task_call = [f"    _kwargs[{k!r}] = _kwargs[{k!r}].lazy()" for k, _ in df_pairs if k in lazy_inputs]
    lazy_at = [i for i, p in enumerate(block.outputs) if p.name in lazy_outputs]
    if not lazy_at:
        task_call.append(f"    return {fn_name}(**_kwargs)")
    elif len(block.outputs) == 1:
        task_call.append(f"    return {fn_name}(**_kwargs).collect()")
    else:
        task_call.append(f"    _out = list({fn_name}(**_kwargs))")
        task_call += [f"    _out[{i}] = _out[{i}].collect()" for i in lazy_at]
        task_call.append("    return tuple(_out)")

    lines = [
        f"_df_kwargs_{suffix} = {{{', '.join(f'{k!r}: {v}' for k, v in df_pairs)}}}",
        f"_fixed_kwargs_{suffix} = {{{', '.join(f'{k!r}: {v}' for k, v in other_pairs)}}}",
        f"_groupable_{suffix} = {{k: v for k, v in _df_kwargs_{suffix}.items() if {group_col!r} in v.columns}}",
        f"if not _groupable_{suffix}:",
        f"    raise RuntimeError({f'group_by column {group_col!r} not found in any dataframe input of block {bid!r}'!r})",
        f"_primary_port_{suffix} = next(iter(_groupable_{suffix}))",
        f"_n_groups_{suffix} = _groupable_{suffix}[_primary_port_{suffix}].select(pl.col({group_col!r}).n_unique()).item() or 0",
        f"if _n_groups_{suffix} == 0:",
        f"    raise RuntimeError({f'no groups found for group_by column {group_col!r}'!r})",
        f"if _n_groups_{suffix} > 500:",
        f"    raise RuntimeError(f\"grouping by {group_col!r} would produce {{_n_groups_{suffix}}} groups, over the 500-group safety limit\")",
        f"_partitions_{suffix} = {{"
        f"port: {{k[0]: v for k, v in frame.partition_by({group_col!r}, as_dict=True).items()}} "
        f"for port, frame in _groupable_{suffix}.items()}}",
        f"_group_values_{suffix} = list(_partitions_{suffix}[_primary_port_{suffix}].keys())",
        "",
        f"def _task_{suffix}(_gval):",
        f"    _kwargs = dict(_df_kwargs_{suffix})",
        f"    _kwargs.update(_fixed_kwargs_{suffix})",
        f"    for _port, _parts in _partitions_{suffix}.items():",
        "        if _gval in _parts:",
        "            _kwargs[_port] = _parts[_gval]",
        *task_call,
        "",
        f"with ThreadPoolExecutor(max_workers=min({max_workers}, _n_groups_{suffix})) as _ex:",
        f"    _raw_{suffix} = dict(zip(_group_values_{suffix}, _ex.map(_task_{suffix}, _group_values_{suffix})))",
        "",
        f"_combined_{suffix} = _combine_group_results({group_col!r}, _group_values_{suffix}, _raw_{suffix}, {varlist!r})",
    ]
    if varlist:
        lines.append(f"{', '.join(varlist)} = _combined_{suffix}" if len(varlist) > 1 else f"{varlist[0]} = _combined_{suffix}")
    return lines
