# Model-Maker

A visual pipeline builder for financial model development in Python, with
both a web GUI and a terminal UI, a block library you can extend (by hand or
with AI), and an embedded, pluggable AI provider that can draft and fix
blocks for you. Blocks contain functional Python
code, are wired together via Polars DataFrames carrying metadata,
organized visually into phase-labelled swimlanes, and compile down to a
single, human-readable, self-contained Python script.

See [`modelmaker-v2-plan.md`](modelmaker-v2-plan.md) for the full design.

The project has two parts:

- **`modelmaker/`** — the Python backend: block files and the block library, graph/session
  model, execution runner, single-file compiler, pluggable AI-assisted
  block drafting, a FastAPI HTTP API, and a Textual-based terminal UI
  (`modelmaker-tui`, see [Terminal UI](#terminal-ui)).
- **`frontend/`** — a React + Vite web UI for building and running
  pipelines against that API.

The [`quantology-modelmaker`](https://pypi.org/project/quantology-modelmaker/)
package on PyPI ships both: the frontend's built bundle is baked into the
wheel, so `modelmaker-api` alone serves the whole app on one port with no
separate frontend build or Node.js install required.

## Install

```bash
pip install quantology-modelmaker
modelmaker-api
```

Then open `http://127.0.0.1:8001` in a browser. Requires Python >= 3.11.

Optional extras:

```bash
pip install "quantology-modelmaker[anthropic]"  # call the Anthropic API directly
pip install "quantology-modelmaker[tui]"        # terminal UI, see below
pip install "quantology-modelmaker[excel]"      # the Read Excel block
pip install "quantology-modelmaker[db]"         # the Read SQL block (Postgres, MySQL, SQL Server, Oracle, ...)
```

(Optional) the [Claude Code](https://claude.com/claude-code) CLI (`claude`)
on `PATH` and logged in enables AI-assisted block drafting with no extra
install — it's the default LLM provider. See [LLM provider](#llm-provider)
for alternatives that don't need it.

## Quick start (Windows)

Download [`run.bat`](run.bat) by itself (no clone needed) and double-click
it. It creates a `.venv` next to itself if missing, installs/upgrades
`quantology-modelmaker` into it, and starts `modelmaker-api` at
`http://127.0.0.1:8001`. Safe to re-run any time to pick up updates.

## VS Code

The extension in [`vscode/`](vscode/README.md) opens a project's
`model.json` as the canvas in an editor tab, one backend per open project.
Model-Maker ships inside the extension, which runs it in a Python
environment of its own: all it needs is Python 3.11+ and access to PyPI or
a company mirror for the open-source requirements. It can also offer your
GitHub Copilot models as the `copilot` AI provider. Copilot Chat, Claude
Code, Cursor and Windsurf can build models on the canvas with their own
model, and with no AI provider set up, the canvas's AI buttons hand their
request to that assistant, so no API key is needed.
The pip package works on its own exactly as described here; the extension
is another way to run it. See
[`vscode-extension-plan.md`](vscode-extension-plan.md) for the design and
[`docs/releasing.md`](docs/releasing.md) for how a release ships both.

Develop it with:

```bash
pip install -e .
(cd frontend && npm ci && npm run build:vscode)   # the canvas, into vscode/media/webview
cd vscode && npm ci && npm run build
code --extensionDevelopmentPath="$PWD" path/to/workspace
```

A development build has no bundled Model-Maker and runs the installed
package (`pip install -e .` above). To try the bundled one, run
`pip install build && python scripts/bundle-python.py` in `vscode/`.

## Claude Code and other MCP clients

`modelmaker-mcp` gives an MCP client the tools to build a model on an open
canvas: open or create a project, find the data, add lanes and blocks,
wire, run, check for leakage and compile. Each edit goes into the canvas's
undo history and shows up on the canvas within a couple of seconds.
Assistants see schemas and summary statistics, never your data's rows.

```bash
modelmaker-api                                           # the canvas, in a browser
claude mcp add modelmaker -- modelmaker-mcp --url http://127.0.0.1:8001
```

Inside VS Code, the extension's **Model-Maker: Set Up Claude Code** does
the setup, and the tools work on the canvas you used last.

## Projects

A project is a folder, not a file: **Save**/**Load** browse for a folder
rather than a filename, and a folder is a project once it holds a
`model.json` (everything else in it -- `files/`, a `.gitignore`, the code
of the library blocks it uses in `blocks/` -- is the project's own working area, versioned
alongside it). Saving for the first time scaffolds that folder (see
[The demo project](#the-demo-project) for an example) and git-inits it, so
it's ready to commit and push right away from the **Git** panel.

## The demo project

[`projects/demo_pd_model/`](projects/demo_pd_model) is a complete, runnable
PD pipeline: load demo data → clean → weight-of-evidence → train/test
split → logistic regression → Gini, KS and PSI. Open it with **Load** (it's
what the folder dialog opens on), then **Run all**.

It's the quickest way to see what a finished graph looks like, and the test
suite runs it end to end so it can't rot.

Its data comes from the **Demo credit data (PD/LGD/CCF)** input block,
which generates a synthetic retail book of term loans and credit cards in
memory: no file to find, and it works the same from a repo clone or a
`pip install`. It is built to support all three credit-risk parameters: a
12-month default flag for **PD**, EAD / discounted recoveries / workout
costs on every default for **LGD** (`compute_lgd`), and limit plus balance
at reference and at default on defaulted cards for **CCF**
(`compute_ccf`). Set **n_rows** for the number of records (default 5,000)
and **seed** to get different data; the same seed always gives the same
rows. The generator is [`modelmaker/demo_data.py`](modelmaker/demo_data.py),
whose docstring describes every column. To get the data as a CSV instead:

```bash
python -m modelmaker.demo_data credit_risk_data.csv --rows 10000
```

After a `pip install`, copy the demo projects somewhere writable (projects
save back into their own folder) with:

```bash
modelmaker-demo            # creates ./modelmaker-demo/projects/
```

then run `modelmaker-api` (or `modelmaker-tui`) from inside that folder.
`modelmaker-tui --demo` does both steps in one go.

## Working in the tool

A few things worth knowing beyond the canvas itself.

- **Sample mode** — the `Sample` toggle in the top bar caps *every* source at
  N rows, so a whole pipeline stays fast to iterate on. A source with a
  column tagged as the ID (on the input block itself) keeps whole IDs
  instead of the first N rows: about N rows, every row of each kept ID, so
  a panel's histories stay complete and the sample spans the whole file. It changes
  every block's cache key, so sampled and full results never mix; a banner
  keeps it obvious that what you're looking at isn't the full population.
  Switching back off needs the sources re-read.
- **Why a block is orange** — a stale block says what made it stale (a param
  it names, a code edit, a re-read source, sample mode), following a cascade
  back to the edit that started it rather than blaming its neighbour.
- **Undo/redo** — `Ctrl`/`Cmd-Z` and `Ctrl`/`Cmd-Shift-Z`, or the arrows in
  the top bar, over graph edits: adding, deleting, rewiring, renaming,
  retagging and param/code changes. Text fields and the code editor keep
  their own undo. Undo restores the graph, not what you've run: reverting a
  param lands back on a cache key that's already computed, so results you
  already have aren't thrown away.
- **Unsaved work** — once a project has a folder to save into, a dirty edit
  autosaves back to it a couple of seconds after you stop typing/dragging (a
  `•` on the Save button marks the brief window before that happens; the bar
  says "autosaved HH:MM:SS" once it has). Every edit is also snapshotted to
  `.modelmaker-cache/recovery.json` regardless -- crash recovery doesn't wait
  on the debounce, and it's what covers a project that's never been saved at
  all yet. After a crash or a closed browser, the app offers to restore it on
  next start. Autosave only ever writes to your project's own `model.json`;
  it never stages or commits anything -- git stays entirely manual, via the
  Git panel.
- **Editing during a run** — a run is pinned to the graph as it stood when
  it started, so you can keep editing (or undo, or toggle sample mode) while
  a long sweep executes. The run finishes against its own version; anything
  you changed in the meantime simply shows as stale afterwards, saying so.
- **Block library** — **Library** in the palette opens your own blocks
  (`~/.modelmaker/blocks/`, or `MODELMAKER_BLOCK_LIBRARY`): plain `.py`
  files, one or more blocks each. Browse, edit (a real code editor with a
  live validity check and **Try it**), import and export them, or
  **✦ Create with AI** from a description. Placed blocks keep their own
  copy and offer **Update** when the library moves on. See
  [docs/block-authoring.md](docs/block-authoring.md); `modelmaker
  check-blocks` validates a library and runs its self-checks (for CI).

## Terminal UI

`modelmaker-tui` (installed by the `tui` extra, see [Install](#install)) is a
[Textual](https://textual.textualize.io/)-based terminal alternative to the
web UI, talking to the same backend over the same HTTP API. Lanes render as
titled, horizontally-scrolling rows of block chips (a free 2D canvas
doesn't map to a character grid at a readable size) colored by status; a
Wires panel lists connections as `from.port → to.port` rather than drawn
ASCII lines. Charts (`generate_image` blocks) render as ANSI plots via
[plotext](https://github.com/piccolomo/plotext) instead of matplotlib, and
can be saved to a `.txt`/`.html` file alongside the block's own PNG.

```bash
modelmaker-tui                          # spawns its own modelmaker-api, zero setup
modelmaker-tui projects/demo_pd_model   # ...and loads a project (a folder) on startup
modelmaker-tui --demo                   # ...or sets up ./modelmaker-demo and opens the demo there
modelmaker-tui --host 127.0.0.1 --port 8001  # attach to an already-running modelmaker-api instead
```

Standalone mode spawns a real `modelmaker-api` subprocess on a loopback
port rather than importing the backend in-process -- block execution
spawns its own `multiprocessing` subprocesses (see `runner.py`), and
running that inside the same process as the terminal driver risks fd-table
conflicts between the two. `--host`/`--port` skips spawning and attaches
to a server you already started (e.g. so the TUI and the web UI can drive
the same session live).

Key bindings (also shown in the footer): arrow keys move block selection;
`a` adds a block, `Delete` removes the focused block or wires-list row,
`w` starts/completes a wire (select the source block, `w`, select the
target block, `w` again); `r` runs the selected block, `Shift+R` runs to
it, `g`/`Ctrl+G` refresh the selected/all input sources, `Ctrl+R` runs
all, `Ctrl+T` runs all streaming, `x` cancels a run, `m` toggles sample
mode; `f` toggles a fullscreen preview; `t` tags a column's role;
`i` exports the selected block's chart/image; `c` compiles; `Ctrl+D`/
`Ctrl+F` draft with AI / suggest a fix for the selected block (`Ctrl+A`
applies the proposal, `Esc` discards it); `Ctrl+S` saves (the project, or
the block being edited if the inspector has focus), `Ctrl+O` opens,
`Ctrl+Z`/`Ctrl+Y` undo/redo, `q` quits.

## LLM provider

AI-assisted block drafting ("Draft with AI", suggest-a-fix) is pluggable:

| Provider | Value | Requirements |
|---|---|---|
| Claude Code CLI (default) | `claude_cli` | `claude` binary on `PATH`, logged in (`claude` or `claude /login`) |
| Anthropic API | `anthropic` | The `anthropic` extra (see [Install](#install)) and an API key (Settings, or `ANTHROPIC_API_KEY` / an `ant auth login` profile) |
| OpenAI API / OpenAI-compatible endpoint | `openai` | An API key (Settings, or `OPENAI_API_KEY`) and a model id. Defaults to `https://api.openai.com/v1`, but the base URL is configurable — point it at Groq, Together, OpenRouter, Fireworks, Azure OpenAI's `/openai` surface, or a self-hosted vLLM/text-generation-webui server instead |
| Google Gemini API | `gemini` | An API key (Settings, or `GEMINI_API_KEY` / `GOOGLE_API_KEY`) and a model id, e.g. `gemini-2.5-pro` |
| LM Studio (local) | `lmstudio` | LM Studio running with its local server started (Developer tab → Start Server) and a model loaded |
| GitHub Copilot | `copilot` | Only inside VS Code, through the [extension](#vs-code)'s relay, with Copilot signed in |
| Stub (no network, deterministic) | `stub` | none — used by default in tests |

The `openai` and `gemini` providers talk plain HTTPS via the standard
library, so they need no extra `pip install`.

The **Settings** menu in the app's top bar picks the active provider and,
per provider, its model, base URL (`lmstudio`/`openai`), and API key
(`anthropic`/`openai`/`gemini`) — "Fetch" queries the endpoint for the
models it has available, so you can pick one instead of typing an id by
hand. A "Include Polars reference examples in prompts" toggle there applies
to every provider; it's mainly useful for smaller/local models that know
Polars' shape but not its exact syntax.

These are in-memory server settings (no restart needed) that override the
env vars below when set — including API keys: a key entered in Settings is
held only in the running server process's memory, is never written to
disk, and is never sent back to the browser (the settings endpoint reports
only whether a key is currently set and whether it came from Settings or
an env var, never the value itself). Like every other setting here, it
does not survive a server restart — set the corresponding env var instead
for a value that should.

Env vars are still honored as defaults (useful for headless/CI use, or to
set a starting point before the server starts) -- copy
[`.env.example`](.env.example) to `.env` and fill in what you need; it's
loaded automatically on startup (and gitignored, so keys never get
committed) and a real exported environment variable always overrides it.
`MODELMAKER_LLM_PROVIDER`
picks the provider, `MODELMAKER_LLM_MODEL` pins a model, and
`MODELMAKER_LLM_INCLUDE_REFERENCE` (default on) controls the Polars
reference toggle. Per provider: `lmstudio` reads `MODELMAKER_LLM_BASE_URL`
(default `http://localhost:1234/v1`); `openai` reads
`MODELMAKER_OPENAI_API_KEY`, else `OPENAI_API_KEY`, and
`MODELMAKER_OPENAI_BASE_URL`; `gemini` reads `MODELMAKER_GEMINI_API_KEY`,
else `GEMINI_API_KEY`, else `GOOGLE_API_KEY`.

```bash
export MODELMAKER_LLM_PROVIDER=openai
export OPENAI_API_KEY=sk-...
export MODELMAKER_LLM_MODEL=gpt-5.1
modelmaker-api
```

## Build with AI

Beyond drafting one block at a time, an AI can plan and build a whole model
graph for you (design: [agent-builder-proposal.md](agent-builder-proposal.md)):

1. **Prepare the data yourself.** Add your input block(s), run them, and tag
   column roles in the port inspector: at least `target`, plus `excluded`
   for anything that must never become a feature (leaky or post-outcome
   columns). The AI never picks files or touches credentials.
2. **Select** those blocks (shift-click for several), click **Build with AI**
   and describe the goal.
3. **Preflight** checks the selected blocks and everything upstream of them.
   Blocks that aren't up to date get a warning, with **Run upstream** to fix
   them or **Proceed anyway**.
4. **Review the plan.** It appears as ghost blocks on the canvas and as a
   list in the panel. Nothing changes until you approve. Send feedback to
   have it re-plan.
5. **Watch it build.** It adds blocks, runs each one, reads their summary
   statistics, fixes failures, and asks you when it's stuck. The canvas is
   read-only for you meanwhile. A large dataset is built on a sample, then
   the whole graph runs once on the full data.
6. **Read the report** with **Open full report** in the panel. Every
   build keeps its own report, listed under **Build reports**. AI-built
   blocks carry an **AI** badge; click it to see the provenance record
   (build, LLMs, time, whether a person has edited the block since) and
   open the report of each build that made or changed it. **One Undo
   reverts the whole build**, its report included.

Guardrails are enforced by the tools, not just the prompt:
- **No rows.** The AI only ever sees column names, dtypes, roles and
  summary statistics. The min/max of text and id columns are withheld too,
  for every AI feature.
- **Your blocks stay yours.** It can read and wire *from* your blocks, but
  it only changes blocks it created, plus changes to existing blocks that
  the plan listed and you approved.
- **Excluded means excluded.** Columns tagged `excluded` are refused as
  features.
- **Your library is part of the toolbox.** The build can use your library
  blocks, including ones earlier builds created, alongside the built-ins.
  When nothing fits, it writes a new block to `drafts/` in your block
  library, where you keep or discard it.
- **Limits.** Tool calls, new blocks, repeated failures and wall time
  are all capped.
- **Data loading stays with you.** The one exception is made-up data: with
  nothing selected on the canvas, the AI builds on the demo credit data, or
  on a sample data block it writes itself, and its report says so. A sample
  data block that tries to read a file is refused.

Builds run on `claude_cli` (your existing Claude login, via a small MCP
bridge), `anthropic`, `openai` (or any OpenAI-compatible endpoint that
supports tool calling, via its base URL), `gemini`, or `lmstudio`. They use
the same keys, models and base URLs as in the LLM provider settings above.
**Settings → AI builder** picks a separate plan LLM and build LLM, and each
build can override them.

`lmstudio` covers any local OpenAI-compatible server: LM Studio, or
llama.cpp's `llama-server` (start it with `--jinja`, which tool calling
needs), Ollama's `/v1`, or vLLM. The model is auto-detected when unset.
Local models get a compact prompt, where the block catalogue is block names
per category and details are fetched on demand. They also get length caps
on tool results, and older results are dropped when the conversation nears
the context window. The window size is read from the server (llama.cpp
reports it) or set with `MODELMAKER_LLM_CONTEXT_TOKENS`. Expect a local
build to take a while; `MODELMAKER_LLM_TIMEOUT_SECONDS` (default 900 for
local models) caps a single request.

Two **Settings → AI builder** switches:
- **Small context** (off by default, for small models) starts each build stage in a fresh conversation,
  carrying only the outline, what's built and the decisions so far.
- **Decision hints** (on by default) adds a short, rule-based recommendation (`next`) to the
  results the build has to judge, so it checks its models and refits them
  where needed. For example:
  - **Data:** empty, constant or id-like columns; exclusion rules that drop
    a lot or nothing; failed data-quality rules; samples with too few
    events or a different event rate.
  - **Features:** candidates, no-signal and very strong (possible leakage) features by IV;
    correlated pairs and high VIFs; unstable features; an immature last
    period.
  - **Fits:** wrong-sign or insignificant coefficients, which of them
    overlap, and the one to drop before refitting; a fit that
    didn't converge; the stepwise selection to use; a large calibration
    shift; non-monotonic or thin rating grades; a short long-run history.
  - **Validation:** Gini, KS, Hosmer-Lemeshow, LGD/CCF accuracy and bucket
    calibration, PSI, train/test drops and the grade back-test each get a
    verdict.
  - **Stochastic:** a poor distribution fit; an inaccurate proxy. Departing
  from a hint is allowed, but the model must say why with a recorded
  deviation. The thresholds are the usual credit-risk rules of thumb, in
  [`modelmaker/agent/hints.py`](modelmaker/agent/hints.py).

## Project structure

```
modelmaker/
  api.py              FastAPI app and HTTP routes
  assistant_api.py    /api/assistant/*: what chat assistants see (graph, catalogue, redacted summaries, leakage check)
  assistant_mcp.py    modelmaker-mcp: the MCP server for Claude Code and other MCP clients
  cli.py              The `modelmaker` command (check-blocks)
  blocks/             Built-in block files (data, modelling, stat tests, ...) and the new-block template
  block_library.py    Parses and validates block files (BLOCKS literal + functions)
  library_store.py    The user's block library folder: list, save, import/export, AI drafts
  library_api.py      Library HTTP routes and block architecture summaries
  library_updates.py  Update / Accept for placed library blocks and changed built-ins
  library_ai.py       Create with AI: drafts a library block through the validator
  sources.py          Change detection for input blocks, from their form fields
  metadata_transforms.py  Column roles for every block, from its declared "meta" rules
  llm/                Pluggable LLM providers for AI-assisted drafting
  agent/              AI model builder: tools, guards, build lifecycle, loops, MCP bridge
  stochastic/         Stochastic engine: distributions, dependency, proxies, credit and VaR
  graph.py            Graph/block/wire data model
  session.py          Mutable project session wrapping the graph + runner
  workspace.py        Isolated workspaces (project, settings, capabilities) for hosting several users
  capabilities.py, features.py  What a workspace's blocks may reach, and which app features it has
  datasets.py         Dataset, source and export providers for embedding applications
  runner.py           Block execution + caching engine
  execution/          Where block code runs: local worker processes, the runner agent, RemoteExecutor
  run_worker.py, worker_pool.py  What a worker process runs (incl. the too-big-for-memory check), and the pool of pre-started workers
  cache.py            Result cache (in memory up to a budget, spilling to disk)
  compiler.py         Compiles a graph to a single Python script
  demo_data.py        Fixed-seed generator for the PD/LGD/CCF demo dataset
  packet.py           DataFramePacket: the typed value flowing over wires
  project.py          Load/save project files (JSON + block source files)
  gitops.py           The Git panel: status, commit, push, pull
  tui/                Textual terminal UI (modelmaker-tui)
  static/             Built frontend bundle (generated, gitignored)
frontend/             React + Vite UI (npm run build -> modelmaker/static; npm run build:vscode -> vscode/media/webview)
vscode/               VS Code extension: custom editor, backend manager, Copilot relay
tests/                Pytest suite for the backend
sample_data/          Example CSVs (tests also write a generated credit_risk_data.csv here, gitignored)
```
