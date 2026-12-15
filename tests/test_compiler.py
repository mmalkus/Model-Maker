import pytest

from modelmaker.cache import CacheStore
from modelmaker.blocks.base import PortSpec
from modelmaker.compiler import CompileError, compile_graph
from modelmaker.graph import Graph, Wire
from modelmaker.runner import Runner

from .helpers import make_block


def _csv_graph(tmp_path):
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("a,b\n1,10\n2,20\n3,30\n")

    read = make_block("b_read", "read_csv", params={"path": str(csv_path)})
    filt = make_block("b_filter", "filter", params={"expr": "a > 1"}, x=1)
    select = make_block("b_select", "select", params={"cols": ["a"]}, x=2)
    graph = Graph(
        blocks={"b_read": read, "b_filter": filt, "b_select": select},
        wires={
            "w1": Wire("w1", "b_read", "out", "b_filter", "df"),
            "w2": Wire("w2", "b_filter", "out", "b_select", "df"),
        },
    )
    return graph, csv_path


def test_compile_refuses_when_a_block_is_grey(tmp_path):
    graph, _ = _csv_graph(tmp_path)
    runner = Runner(graph, CacheStore())
    with pytest.raises(CompileError):
        compile_graph(graph, runner=runner)


def test_compiled_script_runs_and_matches_engine_output(tmp_path):
    graph, _ = _csv_graph(tmp_path)
    runner = Runner(graph, CacheStore())
    runner.refresh("b_read")
    runner.run_all()

    source = compile_graph(graph, runner=runner)
    assert "# === Function: read_csv | type=input | category=read_csv ===" in source
    assert '# --- Call: b_select | name="b_select" ---' in source
    assert "OUTPUT_DIR" in source

    ns = {}
    exec(compile(source, "<compiled>", "exec"), ns)

    engine_out = runner.cache.get(runner.state["b_select"].last_successful_key).outputs["out"]
    compiled_out = ns["b_select"]
    assert compiled_out.to_dicts() == engine_out.data.to_dicts()


def test_compile_scopes_to_requested_output_only(tmp_path):
    graph, _ = _csv_graph(tmp_path)
    runner = Runner(graph, CacheStore())
    runner.refresh("b_read")
    runner.run_all()

    source = compile_graph(graph, runner=runner, output_blocks=["b_filter"])
    assert "b_select = " not in source
    assert "b_filter" in source


def test_output_blocks_only_get_output_dir_kwarg_when_their_signature_wants_it(tmp_path, monkeypatch):
    # compiled write_csv writes a real file under OUTPUT_DIR when exec'd below
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "compiled_output"))
    # write_csv takes output_dir; display_kpi doesn't. Mixing them exercises
    # the compiler's per-block check rather than a blanket "block_type ==
    # output" assumption, which would crash display_kpi with an
    # unexpected-keyword TypeError at runtime.
    graph, _ = _csv_graph(tmp_path)
    graph.blocks["b_kpi"] = make_block("b_kpi", "display_kpi", params={"column": "a", "agg": "sum"}, x=3)
    graph.blocks["b_write"] = make_block("b_write", "write_csv", params={"filename": "out.csv"}, x=4)
    graph.wires["w3"] = Wire("w3", "b_select", "out", "b_kpi", "value")
    graph.wires["w4"] = Wire("w4", "b_select", "out", "b_write", "df")

    runner = Runner(graph, CacheStore())
    runner.refresh("b_read")
    report = runner.run_all()
    assert report["b_kpi"] == "green"
    assert report["b_write"] == "green"

    source = compile_graph(graph, runner=runner)
    assert "display_kpi(value=" in source
    assert "output_dir=OUTPUT_DIR" in source
    # the display_kpi call site must not have picked up output_dir too
    kpi_call_line = next(line for line in source.splitlines() if "display_kpi(" in line and "=" in line)
    assert "output_dir" not in kpi_call_line

    ns = {}
    exec(compile(source, "<compiled>", "exec"), ns)  # would raise TypeError if the bug regressed


def test_compiled_generate_image_calls_get_a_distinct_block_id(tmp_path):
    # Regression: generate_image's compiled call site must carry block_id
    # (like output_dir) so two image blocks in one script don't collide on
    # the same output filename.
    graph, _ = _csv_graph(tmp_path)
    graph.blocks["b_img"] = make_block("b_img", "generate_image", params={"kind": "hist", "x": "a"}, x=3)
    graph.wires["w3"] = Wire("w3", "b_select", "out", "b_img", "df")

    runner = Runner(graph, CacheStore())
    runner.refresh("b_read")
    assert runner.run_all()["b_img"] == "green"

    source = compile_graph(graph, runner=runner)
    call_line = next(line for line in source.splitlines() if "generate_image(" in line and "=" in line)
    assert "block_id='b_img'" in call_line


def test_two_blocks_of_the_same_type_compile_to_one_shared_function(tmp_path):
    # Two "filter" blocks (same registry category => identical source) must
    # produce exactly one function definition, called twice with each
    # instance's own params -- not two near-duplicate function bodies.
    graph, _ = _csv_graph(tmp_path)
    graph.blocks["b_filter2"] = make_block("b_filter2", "filter", params={"expr": "a > 2"}, x=3)
    graph.wires["w3"] = Wire("w3", "b_read", "out", "b_filter2", "df")

    runner = Runner(graph, CacheStore())
    runner.refresh("b_read")
    runner.run_all()

    source = compile_graph(graph, runner=runner)
    assert source.count("# === Function: filter |") == 1
    assert source.count("def filter(") == 1
    assert '# --- Call: b_filter | name="b_filter" ---' in source
    assert '# --- Call: b_filter2 | name="b_filter2" ---' in source

    shared_fn = next(line for line in source.splitlines() if line.startswith("def filter(")).split("(")[0][len("def ") :]
    assert f"{shared_fn}(df=" in source
    assert source.count(f"{shared_fn}(df=") == 2

    ns = {}
    exec(compile(source, "<compiled>", "exec"), ns)
    assert ns["b_filter"].to_dicts() != ns["b_filter2"].to_dicts()


def test_compiled_calls_are_sectioned_by_lane(tmp_path):
    from modelmaker.graph import Lane

    graph, _ = _csv_graph(tmp_path)
    graph.lanes["prep"] = Lane("Data Prep", 0)
    graph.lanes["report"] = Lane("Reporting", 1)
    graph.blocks["b_read"].lane = "prep"
    graph.blocks["b_filter"].lane = "prep"
    graph.blocks["b_select"].lane = "report"

    runner = Runner(graph, CacheStore())
    runner.refresh("b_read")
    runner.run_all()

    source = compile_graph(graph, runner=runner)
    assert "# ===== Lane: Data Prep =====" in source
    assert "# ===== Lane: Reporting =====" in source
    assert source.index("# ===== Lane: Data Prep =====") < source.index("# ===== Lane: Reporting =====")


def test_compile_bakes_in_the_role_tagged_target_when_param_left_unset(tmp_path):
    # target is never in logreg's own params -- it's resolved from the
    # upstream role=target tag, same as the live runner does (see
    # test_runner.test_target_param_auto_fills_from_role_tagged_upstream_column),
    # and baked into the generated call as a literal, same as output_dir/block_id.
    csv_path = tmp_path / "clf.csv"
    csv_path.write_text("x,y\n1,0\n2,1\n3,0\n4,1\n5,0\n6,1\n")
    read = make_block("b_read", "read_csv", params={"path": str(csv_path)})
    read.column_role_overrides = {"y": "target"}
    logreg = make_block("b_logreg", "logistic_regression", params={"features": ["x"]}, x=1)
    graph = Graph(
        blocks={"b_read": read, "b_logreg": logreg},
        wires={"w1": Wire("w1", "b_read", "out", "b_logreg", "df")},
    )

    runner = Runner(graph, CacheStore())
    runner.refresh("b_read")
    assert runner.run_block("b_logreg") == "green"

    source = compile_graph(graph, runner=runner)
    call_line = next(line for line in source.splitlines() if "logistic_regression(" in line and "=" in line)
    assert "target='y'" in call_line


def test_compile_bakes_in_the_role_tagged_predicted_column_when_param_left_unset(tmp_path):
    # score_col is never in auc_gini's own params -- it's resolved from the
    # upstream role=predicted tag left by logistic_regression, same as the
    # live runner (see test_runner.test_predicted_param_auto_fills_from_role_tagged_upstream_column).
    csv_path = tmp_path / "clf.csv"
    csv_path.write_text("x,y\n1,0\n2,1\n3,0\n4,1\n5,0\n6,1\n")
    read = make_block("b_read", "read_csv", params={"path": str(csv_path)})
    read.column_role_overrides = {"y": "target"}
    logreg = make_block("b_logreg", "logistic_regression", params={"features": ["x"]}, x=1)
    gini = make_block("b_gini", "auc_gini", x=2)
    graph = Graph(
        blocks={"b_read": read, "b_logreg": logreg, "b_gini": gini},
        wires={
            "w1": Wire("w1", "b_read", "out", "b_logreg", "df"),
            "w2": Wire("w2", "b_logreg", "predictions", "b_gini", "df"),
        },
    )

    runner = Runner(graph, CacheStore())
    runner.refresh("b_read")
    assert runner.run_block("b_logreg") == "green"
    assert runner.run_block("b_gini") == "green"

    source = compile_graph(graph, runner=runner)
    call_line = next(line for line in source.splitlines() if "auc_gini(" in line and "=" in line)
    assert "target_col='y'" in call_line
    assert "score_col='predicted_proba'" in call_line


def test_library_block_compiles_under_its_id_with_its_helpers_and_provenance(tmp_path):
    graph, _ = _csv_graph(tmp_path)
    code = (
        "_FACTOR = 3\n\n\n"
        "def _scale(col):\n    return pl.col(col) * _FACTOR\n\n\n"
        "def triple_a(df):\n    return df.with_columns(_scale('a').alias('a3'))\n"
    )
    graph.blocks["b_custom"] = make_block("b_custom", "x", code=code, x=3, inputs=[PortSpec("df")], outputs=[PortSpec("out")])
    graph.blocks["b_custom"].name = "Score bucketer"
    graph.wires["w3"] = Wire("w3", "b_select", "out", "b_custom", "df")

    runner = Runner(graph, CacheStore())
    runner.refresh("b_read")
    assert runner.run_all()["b_custom"] == "green"

    source = compile_graph(graph, runner=runner)
    assert "def triple_a(" in source
    assert "def _scale(" in source and "_FACTOR = 3" in source
    assert source.index("def _scale(") < source.index("def triple_a(")
    assert "# library (embedded) v1 | sha" in source
    assert "# built-in, Model-Maker" in source
    ns = {}
    exec(compile(source, "<compiled>", "exec"), ns)
    assert ns["Score_bucketer"]["a3"].to_list() == [6, 9]


def test_compiled_grouped_block_matches_engine_output(tmp_path):
    # A group_by block compiles to a partition/dispatch/recombine sequence
    # (see compiler._grouped_call_lines) instead of a single call -- the
    # exec'd script's result must match what the live engine already
    # computed for the same grouped run (see
    # test_runner.test_group_by_produces_one_metric_row_per_group).
    csv_path = tmp_path / "scores.csv"
    csv_path.write_text(
        "region,score,target\n"
        "north,0.9,1\nnorth,0.1,0\nnorth,0.8,1\nnorth,0.2,0\n"
        "south,0.7,1\nsouth,0.3,0\nsouth,0.6,1\nsouth,0.4,0\n"
    )
    read = make_block("b_read", "read_csv", params={"path": str(csv_path)})
    gini = make_block("b_gini", "auc_gini", params={"score_col": "score", "target_col": "target"}, x=1)
    gini.group_by = "region"
    graph = Graph(
        blocks={"b_read": read, "b_gini": gini},
        wires={"w1": Wire("w1", "b_read", "out", "b_gini", "df")},
    )
    runner = Runner(graph, CacheStore())
    runner.refresh("b_read")
    assert runner.run_block("b_gini") == "green"

    source = compile_graph(graph, runner=runner)
    assert "ThreadPoolExecutor" in source
    assert "_combine_group_results" in source

    ns = {}
    exec(compile(source, "<compiled>", "exec"), ns)

    engine_out = runner.cache.get(runner.state["b_gini"].last_successful_key).outputs["metric"]
    compiled_out = ns["b_gini"]
    assert compiled_out.sort("region").to_dicts() == engine_out.data.sort("region").to_dicts()


def test_naming_a_port_uses_that_name_as_the_compiled_variable(tmp_path):
    graph, _ = _csv_graph(tmp_path)
    graph.blocks["b_select"].port_names = {"out": "clean_rows"}

    runner = Runner(graph, CacheStore())
    runner.refresh("b_read")
    runner.run_all()

    source = compile_graph(graph, runner=runner)
    assert "clean_rows = " in source
    assert "b_select = " not in source


def test_compiled_variables_are_named_after_blocks_and_numbered_only_on_collision(tmp_path):
    graph, _ = _csv_graph(tmp_path)
    graph.blocks["b_read"].name = "Read CSV"
    graph.blocks["b_filter"].name = "KS - test b"
    graph.blocks["b_select"].name = "KS - test b"
    # A later block's user-chosen name wins over an earlier block's auto name.
    graph.blocks["b_filter2"] = make_block("b_filter2", "filter", params={"expr": "a > 2"}, x=3)
    graph.blocks["b_filter2"].name = "Filter"
    graph.blocks["b_filter3"] = make_block("b_filter3", "filter", params={"expr": "a > 0"}, x=4)
    graph.blocks["b_filter3"].port_names = {"out": "Filter"}
    graph.wires["w3"] = Wire("w3", "b_read", "out", "b_filter2", "df")
    graph.wires["w4"] = Wire("w4", "b_read", "out", "b_filter3", "df")

    runner = Runner(graph, CacheStore())
    runner.refresh("b_read")
    runner.run_all()

    source = compile_graph(graph, runner=runner)
    assert "Read_CSV = read_csv(" in source
    assert "KS_test_b = filter(" in source
    assert "KS_test_b_2 = select(" in source
    assert "Filter = filter(df=Read_CSV, expr='a > 0')" in source
    assert "Filter_2 = filter(df=Read_CSV, expr='a > 2')" in source

    ns = {}
    exec(compile(source, "<compiled>", "exec"), ns)
    assert ns["KS_test_b_2"].to_dicts() == [{"a": 2}, {"a": 3}]


def test_a_block_name_never_shadows_a_function_or_builtin(tmp_path):
    graph, _ = _csv_graph(tmp_path)
    graph.blocks["b_filter"].name = "select"  # the next block's function
    graph.blocks["b_select"].name = "len"

    runner = Runner(graph, CacheStore())
    runner.refresh("b_read")
    runner.run_all()

    source = compile_graph(graph, runner=runner)
    assert "select_2 = filter(" in source
    assert "len_2 = select(df=select_2" in source

    ns = {}
    exec(compile(source, "<compiled>", "exec"), ns)
    assert ns["len_2"].to_dicts() == [{"a": 2}, {"a": 3}]


def test_stream_false_by_default_leaves_compiled_output_unchanged(tmp_path):
    graph, _ = _csv_graph(tmp_path)
    runner = Runner(graph, CacheStore())
    runner.refresh("b_read")
    runner.run_all()

    source = compile_graph(graph, runner=runner)
    assert "Fused (streaming)" not in source
    assert "collect_all" not in source


def test_stream_true_fuses_a_chain_into_one_collect_all_and_matches_engine_output(tmp_path):
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("a,b\n" + "".join(f"{i},{'x' if i % 2 == 0 else 'y'}\n" for i in range(1, 21)))
    read = make_block("b_read", "read_csv", params={"path": str(csv_path)})
    filt = make_block("b_filter", "filter", params={"expr": "a > 5"}, x=1)
    select = make_block("b_select", "select", params={"cols": ["a", "b"]}, x=2)
    agg = make_block("b_agg", "groupby_agg", params={"by": ["b"], "aggs": {"a": "sum"}}, x=3)
    graph = Graph(
        blocks={"b_read": read, "b_filter": filt, "b_select": select, "b_agg": agg},
        wires={
            "w1": Wire("w1", "b_read", "out", "b_filter", "df"),
            "w2": Wire("w2", "b_filter", "out", "b_select", "df"),
            "w3": Wire("w3", "b_select", "out", "b_agg", "df"),
        },
    )

    runner = Runner(graph, CacheStore())
    runner.refresh("b_read")
    runner.run_all()

    source = compile_graph(graph, runner=runner, stream=True)
    assert "# --- Fused (streaming): b_read, b_filter, b_select, b_agg ---" in source
    assert source.count("pl.collect_all(") == 1
    # filter/select/groupby_agg's lazy_fn is literally the same function
    # object as their eager fn (see BlockSpec.lazy_fn) -- a single fused
    # chain should still get exactly one def each, not a duplicate.
    assert source.count("def filter(") == 1
    assert source.count("def select(") == 1
    assert source.count("def groupby_agg(") == 1

    ns = {}
    exec(compile(source, "<compiled>", "exec"), ns)

    engine_out = runner.cache.get(runner.state["b_agg"].last_successful_key).outputs["out"]
    compiled_out = ns["b_agg"]
    assert compiled_out.sort("b").to_dicts() == engine_out.data.sort("b").to_dicts()


def test_stream_true_fan_out_uses_a_single_collect_all_for_both_exits(tmp_path):
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("a,b\n" + "".join(f"{i},{'x' if i % 2 == 0 else 'y'}\n" for i in range(1, 11)))
    read = make_block("b_read", "read_csv", params={"path": str(csv_path)})
    filt = make_block("b_filter", "filter", params={"expr": "a > 3"}, x=1)
    sel1 = make_block("b_sel1", "select", params={"cols": ["a"]}, x=2, y=0)
    sel2 = make_block("b_sel2", "select", params={"cols": ["b"]}, x=2, y=1)
    graph = Graph(
        blocks={"b_read": read, "b_filter": filt, "b_sel1": sel1, "b_sel2": sel2},
        wires={
            "w1": Wire("w1", "b_read", "out", "b_filter", "df"),
            "w2": Wire("w2", "b_filter", "out", "b_sel1", "df"),
            "w3": Wire("w3", "b_filter", "out", "b_sel2", "df"),
        },
    )
    runner = Runner(graph, CacheStore())
    runner.refresh("b_read")
    runner.run_all()

    source = compile_graph(graph, runner=runner, stream=True)
    # One fused group covering all four blocks, one collect_all producing
    # both exits -- b_filter is never independently collected.
    assert source.count("pl.collect_all(") == 1
    assert "b_sel1, b_sel2 = pl.collect_all(" in source or (
        "b_sel2, b_sel1 = pl.collect_all(" in source
    )

    ns = {}
    exec(compile(source, "<compiled>", "exec"), ns)
    assert sorted(ns["b_sel1"]["a"].to_list()) == [4, 5, 6, 7, 8, 9, 10]
    assert sorted(ns["b_sel2"]["b"].to_list()) == sorted(
        ["x" if i % 2 == 0 else "y" for i in range(4, 11)]
    )


def test_stream_true_output_blocks_forces_an_interior_member_to_be_named(tmp_path):
    graph, _ = _csv_graph(tmp_path)
    runner = Runner(graph, CacheStore())
    runner.refresh("b_read")
    runner.run_all()

    # b_filter's only consumer (b_select) is in the same fusable stretch,
    # so it wouldn't normally need its own exit -- requesting it as an
    # explicit output_blocks target forces one anyway.
    source = compile_graph(graph, runner=runner, stream=True, output_blocks=["b_filter"])
    assert "(b_filter,) = pl.collect_all(" in source

    ns = {}
    exec(compile(source, "<compiled>", "exec"), ns)
    assert ns["b_filter"].to_dicts() == [{"a": 2, "b": 20}, {"a": 3, "b": 30}]


def test_stream_true_splits_around_a_non_fusable_custom_block(tmp_path):
    from modelmaker.blocks.base import PortSpec

    graph, _ = _csv_graph(tmp_path)
    custom_code = "def double_a(df: pl.DataFrame) -> pl.DataFrame:\n    return df.with_columns((pl.col('a') * 2).alias('a'))\n"
    graph.blocks["b_custom"] = make_block(
        "b_custom",
        "ai_double",
        params={},
        code=custom_code,
        block_type="standard",
        x=3,
        inputs=[PortSpec("df")],
        outputs=[PortSpec("out")],
    )
    graph.wires["w3"] = Wire("w3", "b_select", "out", "b_custom", "df")

    runner = Runner(graph, CacheStore())
    runner.refresh("b_read")
    runner.run_all()

    source = compile_graph(graph, runner=runner, stream=True)
    # b_custom's input isn't lazy, so it never fuses -- it stays a plain
    # eager call, wired to the fused stretch's own exit variable exactly as
    # an ordinary, non-streaming compile would.
    assert "def double_a(" in source
    assert "pl.collect_all(" in source

    ns = {}
    exec(compile(source, "<compiled>", "exec"), ns)
    engine_out = runner.cache.get(runner.state["b_custom"].last_successful_key).outputs["out"]
    assert ns["b_custom"].to_dicts() == engine_out.data.to_dicts()


# A block written for a LazyFrame only, like the one in a real project whose
# compiled script crashed: handed a DataFrame, its own .collect() fails.
_LAZY_ONLY = (
    "def {name}(df: pl.LazyFrame) -> pl.LazyFrame:\n"
    "    top = df.select(pl.col('a').max()).collect(engine='streaming').item()\n"
    "    return df.with_columns(top=pl.lit(top))\n"
)
_EAGER_ONLY = "def {name}(df: pl.DataFrame) -> pl.DataFrame:\n    return df.head(df.height - 1)\n"


def _frame_block(bid, code, lazy_out=False, **kw):
    return make_block(
        bid, "x", code=code.format(name=f"fn_{bid}"), inputs=[PortSpec("df")], outputs=[PortSpec("out", lazy=lazy_out)], **kw
    )


def _scan_feeding(tmp_path, *blocks):
    """read_csv (a lazy output) wired to each of `blocks`."""
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("a,g\n1,x\n2,x\n3,y\n")
    graph = Graph(blocks={"src": make_block("src", "read_csv", params={"path": str(csv_path)})})
    for b in blocks:
        graph.blocks[b.id] = b
        graph.wires[f"w_{b.id}"] = Wire(f"w_{b.id}", "src", "out", b.id, "df")
    return graph


def _exec(source):
    ns = {}
    exec(compile(source, "<compiled>", "exec"), ns)
    return ns


@pytest.mark.parametrize("stream", [False, True])
def test_lazy_output_is_not_collected_for_a_lazyframe_input(tmp_path, stream):
    graph = _scan_feeding(tmp_path, _frame_block("lz", _LAZY_ONLY, lazy_out=True))
    source = compile_graph(graph, stream=stream)
    assert "src.collect()" not in source
    assert "fn_lz(df=src)" in source
    assert _exec(source)["lz"]["top"].to_list() == [3, 3, 3]


def test_lazy_output_is_collected_for_a_dataframe_input(tmp_path):
    source = compile_graph(_scan_feeding(tmp_path, _frame_block("eg", _EAGER_ONLY)))
    assert "src = src.collect()" in source
    assert _exec(source)["eg"].height == 2


def test_lazy_output_feeding_both_kinds_of_input_gets_a_separate_collected_variable(tmp_path):
    graph = _scan_feeding(tmp_path, _frame_block("eg", _EAGER_ONLY), _frame_block("lz", _LAZY_ONLY, lazy_out=True))
    source = compile_graph(graph)
    assert "src_df = src.collect()" in source
    assert "fn_eg(df=src_df)" in source and "fn_lz(df=src)" in source
    ns = _exec(source)
    assert ns["eg"].height == 2
    assert ns["lz"].height == 3


def test_dataframe_output_is_made_lazy_for_a_lazyframe_input_and_back(tmp_path):
    # eager -> lazy-only -> eager. The lazy block's output port carries no
    # `lazy` flag: its return annotation is what says it needs collecting.
    graph = _scan_feeding(tmp_path, _frame_block("eg", _EAGER_ONLY))
    graph.blocks["lz"] = _frame_block("lz", _LAZY_ONLY)
    graph.blocks["last"] = _frame_block("last", _EAGER_ONLY)
    graph.wires["w2"] = Wire("w2", "eg", "out", "lz", "df")
    graph.wires["w3"] = Wire("w3", "lz", "out", "last", "df")
    source = compile_graph(graph)
    assert "fn_lz(df=eg.lazy())" in source
    assert _exec(source)["last"].to_dicts() == [{"a": 1, "g": "x", "top": 2}]


def test_grouped_lazyframe_block_compiles_to_a_working_script(tmp_path):
    block = _frame_block("lz", _LAZY_ONLY, lazy_out=True)
    block.group_by = "g"
    out = _exec(compile_graph(_scan_feeding(tmp_path, block)))["lz"]
    assert out.sort("a")["top"].to_list() == [2, 2, 3]


def test_stream_true_hands_a_fused_stretch_on_uncollected_to_a_lazyframe_input(tmp_path):
    graph = _scan_feeding(tmp_path, make_block("filt", "filter", params={"expr": "a > 1"}))
    graph.blocks["lz"] = _frame_block("lz", _LAZY_ONLY, lazy_out=True)
    graph.wires["w2"] = Wire("w2", "filt", "out", "lz", "df")
    source = compile_graph(graph, stream=True)
    assert "collect_all" not in source
    assert _exec(source)["lz"]["a"].to_list() == [2, 3]


def test_stream_true_reuses_a_collected_exit_for_a_lazyframe_input(tmp_path):
    # `filt` is collected for `eg` anyway, so `lz` must not re-run its plan.
    graph = _scan_feeding(tmp_path, make_block("filt", "filter", params={"expr": "a > 1"}))
    graph.blocks["eg"] = _frame_block("eg", _EAGER_ONLY)
    graph.blocks["lz"] = _frame_block("lz", _LAZY_ONLY, lazy_out=True)
    graph.wires["w2"] = Wire("w2", "filt", "out", "eg", "df")
    graph.wires["w3"] = Wire("w3", "filt", "out", "lz", "df")
    source = compile_graph(graph, stream=True)
    assert "fn_lz(df=filt.lazy())" in source
    ns = _exec(source)
    assert ns["eg"].height == 1
    assert ns["lz"]["a"].to_list() == [2, 3]


def test_a_block_named_in_output_blocks_is_collected_even_for_a_lazyframe_input(tmp_path):
    graph = _scan_feeding(tmp_path, _frame_block("lz", _LAZY_ONLY, lazy_out=True))
    source = compile_graph(graph, output_blocks=["src", "lz"])
    assert "src = src.collect()" in source and "fn_lz(df=src.lazy())" in source
    ns = _exec(source)
    assert ns["src"].height == ns["lz"].height == 3


@pytest.mark.parametrize(
    "annotation, lazy",
    [
        ("pl.LazyFrame", True),
        ("LazyFrame", True),
        ("'pl.LazyFrame'", True),
        ("pl.LazyFrame | None", True),
        ("Optional[pl.LazyFrame]", True),
        ("Union[pl.LazyFrame, None]", True),
        ("Union[pl.DataFrame, pl.LazyFrame]", False),
        ("pl.DataFrame", False),
        ("pl.DataFrame | pl.LazyFrame", False),
        ("list[pl.LazyFrame]", False),
    ],
)
def test_lazyframe_annotations_are_recognised(annotation, lazy):
    import ast

    from modelmaker.signature import is_lazy_annotation

    assert is_lazy_annotation(ast.parse(annotation, mode="eval").body) is lazy
