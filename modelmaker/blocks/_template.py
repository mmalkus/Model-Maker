"""What the blocks in this file are about -- one line, shown as the file's
heading in the block library. Group related blocks in one file (e.g. all
PD backtests in pd_backtests.py).

This is the template "New block" starts from, and the reference for every
key a block may use. See docs/block-authoring.md for the full guide.
"""

# Only polars at module level: import anything else inside the function
# that uses it, so each block stays a self-contained unit in a compiled
# script.
import polars as pl

# A plain literal -- read without running this file. One entry per block;
# the key is the block's id and must be the name of a function below.
BLOCKS = {
    "flag_outliers": {
        # Shown on the canvas and in the palette.
        "display_name": "Flag outliers",
        # Bump when you change the block: placed copies offer "Update to vN".
        "version": 1,
        # "input" (no upstream; refresh / change detection), "standard", or
        # "output" (may take the engine's output_dir).
        "block_type": "standard",
        # Palette group (optional) and catalogue tags (from the fixed list).
        "group": "preprocessing",
        "tags": ["data_prep"],
        # pip requirements beyond Model-Maker's own (optional).
        "requires": [],
        # Ports. Each input port is a parameter of the function, by name.
        # "lazy": True on an input means the function also works on a
        # pl.LazyFrame there (a streaming run may fuse it); on an output it
        # means the function returns a pl.LazyFrame (the engine collects it).
        # "aggregate": True marks an output as a statistics table (one row
        # per feature/bin/grade/..., never per record).
        # "view": {...} on a scalar_metric/model output says how the app
        # lays out its dict: headline keys, number formats, status columns,
        # charts. See "Output views" in docs/block-authoring.md.
        # Large sources: an input block returns pl.scan_csv/scan_parquet
        # (lazy output), select only the needed columns and reduce early;
        # a big CSV (zipped or not) is staged to Parquet once -- the
        # built-in stage_csv_parquet does it, a folder of zips included,
        # with `columns` for a slim stage -- not re-parsed every run, and
        # not with a staging script of your own; an input block hands on
        # only what the model needs (select, filter, sample, aggregate);
        # collect inside a block only after reducing, with
        # .collect(engine="streaming"). A block that consumes a large
        # source declares its dataframe input "lazy": True and stays lazy
        # (polars expressions, no collect), so a streaming run fuses it
        # with the source instead of collecting the whole table first.
        # See "Large data" in docs/block-authoring.md.
        "inputs": [{"name": "df", "type": "dataframe", "lazy": True}],
        "outputs": [{"name": "out", "type": "dataframe"}],
        # Params form fields worth a label, placeholder or options; every
        # other param gets a field inferred from the signature. Kinds: text,
        # number, select, column, columns, checkbox, path (a file the block
        # reads -- its changes are detected), sql, env (an env var name).
        "form": [
            {"key": "column", "label": "Column", "kind": "column"},
            {"key": "z", "label": "Z-score threshold", "kind": "number", "step": 0.5},
        ],
        # How output columns get their metadata (optional). Columns from an
        # input keep its role; new ones get "new_role"; "roles" tags named
        # columns. {"inherit": "none"} for a block that builds a new table.
        "meta": {"new_role": "feature"},
        # The decision-hint rule that judges this block's result for an AI
        # build (optional; see agent/hint_rules.py for the names).
        # "hints": "auc_gini",
        # Show the result right on the canvas node (optional): "table" (first
        # rows + row count of the first output), "kpi" (a {"label", "value"}
        # dict as one headline number) or "value" (whatever comes through).
        # "display": "table",
        # Param renamed since an earlier version: Update carries the value.
        # "renamed": {"threshold": "z"},
    },
}


def flag_outliers(df: pl.DataFrame, column: str, z: float = 3.0) -> pl.DataFrame:
    """Adds `<column>_outlier`: true where `column` is more than `z`
    standard deviations from its mean.

    The first line is the block's summary; the whole docstring is its
    description in the library and the AI catalogue."""
    score = (pl.col(column) - pl.col(column).mean()) / pl.col(column).std()
    return df.with_columns((score.abs() > z).alias(f"{column}_outlier"))


def _example_flag_outliers():
    # Optional self-check, run by "Try it" and `modelmaker check-blocks`.
    df = pl.DataFrame({"x": [1.0, 1.1, 0.9, 1.0, 9.0]})
    out = flag_outliers(df, "x", z=1.5)
    assert out["x_outlier"].to_list() == [False, False, False, False, True]
