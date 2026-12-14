# Changelog

The extension's version follows the `quantology-modelmaker` Python package
it runs (see vscode-extension-plan.md §8.2).

## Unreleased

- **The Model-Maker agent has its own view** in the side bar (the
  Model-Maker icon, **Build with AI** on the canvas, or **Model-Maker: Open
  Agent**). It plans and builds a model from the blocks you select, stops
  for your review after each stage, and keeps going when you close the
  canvas.
- **The AI builder keeps the drivers you name.** When your goal says which
  drivers a model has, refitting no longer drops one for being insignificant;
  the agent leaves it in and tells you. Drivers you only offer as candidates
  are still chosen on the data.

## 0.4.0

The stable release of the changes previewed in 0.3.8, 0.3.9 and 0.3.10:
same code as 0.3.10. If you're coming from 0.3.7, read those three entries
below.

- **Upgrading from 0.3.7: requires polars 1.40.0 or newer** (from 0.3.8).

## 0.3.10

- **Metric outputs are shown as views, not raw JSON.** Blocks can declare
  a `"view"` on an output port: headline number tiles, formats (percent,
  p-value, …), status pills, and bar or line charts. The built-in
  back-testing and validation blocks use them. Outputs without a view are
  laid out by shape (key/value rows, tables, bars, matrices). **Raw JSON**
  and **Expand** are on every view.
- **Run saves unsaved param edits.** With unsaved edits in the Inspector,
  Run reads **Save & run** and saves first, instead of silently using the
  saved params. Params changed elsewhere (undo, the assistant) reload the
  box, or offer **Discard my edits** if you've edited it too.
- **Settings → Memory.** A block's output may use up to half of installed
  RAM (bounded by what the OS can still hand out), instead of a share of
  whatever was free. The result cache share and spare workers are set
  here too. On Windows the result cache now has a memory limit.
- **AI settings are kept across restarts** (API keys are never written to
  disk), with a new **AI response timeout** setting.
- **The canvas recovers its backend** after an extension update or crash,
  instead of showing "Reconnecting…" forever, and offers **Restart
  backend** if that fails.
- **The block side panel closes** on a click inside a lane, on clicking the
  open block again, or with its new **Close** button.

## 0.3.9

- **A project's `model.json` opens in the canvas.** Opening it from the
  Explorer, Quick Open or the command line no longer shows the JSON:
  Model-Maker's own `model.json` files go to the canvas, and other
  `model.json` files still open as text. Diffs stay diffs. **Reopen Editor With… →
  Text Editor** keeps the JSON until the canvas is opened again, and
  `modelmaker.openProjectsInCanvas` turns it off.
- **The "open the canvas?" offer finds real projects.** It looked for the
  project marker only in a file's first 4 KB, where a project with a few
  blocks doesn't have it, so it rarely appeared.
- **Less memory with several projects open.** The new
  `modelmaker.backend.warmWorkers` setting sets how many spare worker
  processes each project's backend keeps started (default 2). `1` or `0`
  saves memory, at the cost of a slower first run of each block.
- **Blocks that ran inside a streaming run count as run.** Compile no
  longer refuses them as "not ready", an AI build no longer re-reads such
  a source into memory, and the canvas shows them with a dashed green
  border instead of grey.
- **The chat assistant places data-source blocks** instead of handing
  that step back to you, and can describe library data-source blocks.

## 0.3.8

- **The canvas's AI buttons work without an API key.** With no LLM the
  canvas can call (no Copilot, no key, no `claude` CLI), Create, Edit and
  Fix with AI, Draft and Suggest fix become **Ask the assistant**: the
  request goes to Copilot Chat (agent mode) or a new Claude Code chat, or
  is copied for Cursor or Windsurf, which do it with the Model-Maker tools and their own
  model.
- **A warning before a run that won't fit in memory.** Run all, Run, Run
  to here and the streaming run estimate the size of each source they
  would load whole. If one is over the memory limit, a dialog offers
  **Run all (streaming)** instead, when that would avoid loading it.
- **The memory limit works on macOS.** Free memory was unreadable there,
  so the limit was silently off.
- **Assistants can run streaming and wait for runs.** The `run` tool takes
  `streaming: true`, queues behind a run already in progress, and a new
  `wait_for_run` tool waits for one started on the canvas.
- **Outdated library blocks are flagged.** A placed block whose library
  file has changed is marked in the graph, in `check_block_file` and after
  a run, and the new `update_block` tool previews and applies the update.
- **Train/test split keeps each ID on one side** (`group_col`), so a
  panel's loan never lands in both train and test.
- **Stage CSV as Parquet stages files in parallel** (`workers`) and picks
  columns of a header-less file by position (`2:loan_id`).
- **Streaming runs clear stale errors.** A block that ran fused in a
  successful streaming run is no longer left red from an earlier attempt,
  and long errors on a node are clamped to three lines.
- **Fewer false leakage warnings.** The stratify hint appears only on
  random splits, and a very strong feature (IV ≥ 0.5) is no longer called
  "usually leakage": the hint asks to confirm it's known at the snapshot
  date.
- **Requires polars 1.40.0 or newer.** Filter, Derive columns and Apply
  exclusions now reject a malformed SQL expression instead of misreading
  it.

## 0.3.7

- **No more out-of-memory crashes from a too-big table.** A block's output
  is read in streamed batches and stopped, red, with a clear "too big to
  hold in memory" message once it passes the memory the machine can spare,
  instead of the worker taking the machine down. The message (and the
  assistants' next-step hint) says how to fix it: reduce the data in the
  source block, or let the next block take it lazily and run streaming.
  `MODELMAKER_COLLECT_LIMIT_MB` sets the limit; 0 turns the check off.
- **The canvas recovers.** Its update requests time out and never pile up,
  it catches up as soon as it's shown again, and it says when it's
  reconnecting to the backend -- no more canvas stuck on "running".
- **Stage CSV as Parquet takes a folder or glob** (e.g. a set of quarterly
  zips) and a `columns` list for a slim stage. Guidance tells assistants
  to use it rather than a staging script of their own, and to reduce big
  sources inside the source block.

## 0.3.6

- **The canvas follows what assistants do.** When Copilot, Claude Code or
  the AI build adds blocks, the canvas zooms out to show them; when a run
  starts, it brings the running blocks into view (zooming out only as
  needed). Your own panning or zooming pauses this for a few seconds.
- **The AI build ends with a model document**: purpose and data, each stage
  in build order with the choices made and the numbers behind them,
  deviations, results per sample, limitations and next checks. Outside
  assistants are told to offer the same document as Markdown in the
  project folder.
- **Stage CSV as Parquet**, a new block: converts large text sources (a
  .csv/.txt, a .gz of one, or the text members of a .zip) to Parquet once,
  streaming straight from the archive in 8 MB blocks to keep memory low,
  and rebuilds only the parts whose source changed. Block-writing guidance
  now says to stage large text sources this way.

## 0.3.5

- **Cursor and Windsurf.** **Model-Maker: Set Up AI Agent Tools** registers
  the Model-Maker tools (`modelmaker-mcp`) with Cursor's or Windsurf's agent,
  which can't use the Copilot Chat tools. When an assistant opens or creates
  a project, the canvas now opens in the editor it works for, not always in
  VS Code. The extension also starts cleanly in editors without VS Code's
  language model API; the canvas's AI then uses a provider from its Settings.

## 0.3.4

- **Claude Code finds the open canvas again.** When VS Code started, the
  Python extension's interpreter report restarted Model-Maker's backend
  even in the managed environment, which doesn't use that interpreter.
  The canvas's first render could then finish after the restart and leave
  Claude Code (and the canvas) pointed at the backend that was stopped,
  so every Model-Maker tool answered "no Model-Maker canvas is open". Only
  backends that run on the selected interpreter restart now, and a render
  for a backend that was replaced meanwhile is dropped.

## 0.3.3

- **The block library opens in a tab of its own**, beside the canvas: the
  toolbar's new **Library** button, **Model-Maker: Open Block Library**, or
  the library icon in the editor title bar. Placing a block from it puts it
  on the canvas, in the canvas's undo history, and brings the canvas back.
- **Build with AI** is gone from the canvas in VS Code: the assistant beside
  it (Copilot Chat, Claude Code) builds models there.
- The Quantology mark is back on the toolbar, and **More** links to the
  Quantology site, GitHub and the license.
- **"model.json changed on disk"** only asks when the file really changed
  outside the canvas *and* the canvas has unsaved edits. A change with no
  unsaved edits reloads quietly; the canvas's own saves are recognised and
  ignored.
- **Set Up Claude Code** can register the tools for all your projects
  (`claude mcp add --scope user`), not just the workspace's `.mcp.json`.
- Blocks drafted by AI read large sources lazily and reduce them with
  Polars' streaming engine, instead of loading a table bigger than memory.
- New chat tools `get_block_guide` and `check_block_file` (Copilot and
  Claude Code): an assistant writing a block file for your library gets the
  rules and template first, then validates the file and runs its examples.
  Your library's data-source blocks can now be placed from chat too.

## 0.3.2

The first stable release: install it from the Marketplace without opting
in to pre-releases. Releases are stable from here on. (0.3.1 was never
released; its changes are here.)

- **Model-Maker ships inside the extension.** No `quantology-modelmaker`
  package to install: the extension runs its own copy, which always
  matches its version.
- **Its own Python environment.** The first time a canvas opens, the
  extension makes a Python environment in its storage folder, from any
  Python 3.11+ on the machine. It installs Model-Maker's open-source
  requirements there, from PyPI or the company mirror pip is configured for.
  Your other environments are never touched.
- `modelmaker.python.environment`: `managed` (the default), `interpreter`
  (your interpreter, with the bundled Model-Maker; missing requirements are
  offered for install) or `installedPackage` (the previous behaviour, for
  developing Model-Maker). New `modelmaker.basePython` and **Model-Maker:
  Repair Python Environment**.
- **Set Up Claude Code** points `.mcp.json` at the same Python and
  Model-Maker, at paths that survive extension updates.
- **Run all** re-reads a data source after its settings change (for example
  when a column role is tagged), so a chat assistant's run no longer leaves
  the pipeline red.

## 0.3.0 (pre-release)

The first release, on the Marketplace's pre-release channel. Needs
`quantology-modelmaker` 0.3.0 or newer, the first version with the backend
switches the extension uses.

- The Model-Maker canvas as a custom editor for a project's `model.json`.
- One local, token-protected backend per open project, started from the
  selected Python interpreter. The extension offers to install the package.
- GitHub Copilot as an AI provider, through a relay over VS Code's Language
  Model API.
- Native dialogs for saving, picking paths, confirmations and downloads.
  Compiled scripts open in an editor tab.
- The canvas follows the VS Code colour theme (light, dark, high contrast).
- Copilot Chat tools that can build a model from an empty canvas: open or
  create a project, find data files, add lanes, add, configure, rename,
  wire, unwire and delete blocks, tag column roles, run, check for holdout
  leakage and suspicious features (with the AI builder's decision hints),
  and compile.
- Claude Code can use the same tools on the canvas you used last, through
  `modelmaker-mcp` from the Python package. **Model-Maker: Set Up Claude
  Code** adds it to the workspace's `.mcp.json`.
- A compact canvas inside VS Code: one toolbar row with the rarer run modes
  under **More**, a palette that folds to a rail, and an inspector that
  appears only for a selected block.
