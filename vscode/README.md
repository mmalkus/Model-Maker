# Model-Maker for VS Code

The [Model-Maker](https://github.com/mmalkus/Model-Maker) canvas inside VS
Code. Build financial model pipelines visually, run them block by block,
and compile them to a single readable Python script, next to your code.
GitHub Copilot can be the AI that drafts blocks and runs AI model builds.

## What you need

- **Python 3.11 or newer** on the machine, and access to a package index:
  PyPI, or your company's mirror (whatever `pip` is configured for).
  Model-Maker itself ships inside the extension. The first time a canvas
  opens, the extension makes its own Python environment with Model-Maker's
  open-source requirements (polars, scikit-learn, scipy, numpy, matplotlib,
  fastapi and a few more; about 500 MB). It never installs a Model-Maker
  package and never touches your other Python environments.
- Optional: an AI assistant. **Copilot Chat** (agent mode) gets the
  Model-Maker tools automatically; **Claude Code**, **Cursor** and
  **Windsurf** get them from one setup command (see below). They use their
  own model, so no API key is needed.
- The canvas's own AI buttons (Create, Edit and Fix with AI, Draft) use
  Copilot when it's signed in, or a provider set up in the canvas's
  Settings (Anthropic, OpenAI, Gemini, a local LM Studio, the Claude Code
  CLI). With neither, they hand the request to your chat assistant (see
  [AI buttons without a provider](#ai-buttons-without-a-provider)).

## Use it

- **Open a project:** open its `model.json`: a project's opens in the
  canvas, while unrelated `model.json` files open as text. You can also
  run **Model-Maker: Open Project…**. When a workspace contains a project,
  the extension offers to open it. To see a project's JSON, use **Reopen
  Editor With… → Text Editor** (it stays text until you open its canvas
  again), or turn
  off `modelmaker.openProjectsInCanvas`.
- **Start a project:** run **Model-Maker: New Project…**.
- **Try the demo:** run `modelmaker-demo .` in a terminal, then open
  `projects/demo_pd_model/model.json`.

The canvas autosaves to `model.json` a couple of seconds after each edit,
and **Ctrl/Cmd+S** saves straight away. Git works through VS Code's
Source Control. **Compile** opens the generated script in a new editor
tab.

## The Model-Maker agent

The **Model-Maker** icon in the activity bar opens the agent: Model-Maker's
own AI builder, in a view beside the canvas. The canvas's **Build with AI**
button and **Model-Maker: Open Agent** open it too.

1. Select the block(s) to build from on the canvas. With nothing selected,
   it builds on made-up sample data.
2. Describe the model, and review the plan it comes back with.
3. It builds one stage at a time and stops for your review. The canvas
   shows the planned blocks, then the real ones, and is read-only while the
   agent edits.

The view follows the canvas you're on. While a build isn't over it stays on
that build's project, also when you close its canvas, and the view's badge
says when it's waiting for you. If you switch the view to another project,
keep the building project's canvas open: closing it then stops the build. Drag the view to the secondary side bar to
have it on the right, next to your other chats.

It runs on Copilot when that's signed in, or on a provider from the
canvas's Settings (**Models and options** picks one per build). Copilot Chat
and Claude Code can still work on the canvas with the tools below.

## Theme and layout

Inside VS Code the canvas uses your colour theme, whether light, dark or
high contrast, and switches when you switch theme. It's laid out for an
editor tab: one toolbar row (the rarer run modes are under **More**), a
block palette that folds to a rail (**Blocks ›** opens it), an inspector
that appears when you select a block, and the block library in a tab of its
own (**Library**). Saving is VS Code's: Ctrl/Cmd+S, and
edits autosave.

## How it works

Each open project gets its own local backend: `python -m modelmaker.api`
on a random `127.0.0.1` port with a random access token, started in the
project folder and stopped when the canvas closes.

Which Python runs it is `modelmaker.python.environment`:

- `managed` (the default): the extension's own environment, in its storage
  folder. It's made once from a Python 3.11+ (`modelmaker.basePython`, else
  `py -3`, `python3` or `python`), and its requirements are reinstalled only
  when a new version of the extension needs different ones. **Model-Maker:
  Repair Python Environment** reinstalls them.
- `interpreter`: the interpreter you select (the Python extension's choice,
  or `modelmaker.pythonPath`). The extension offers to install whatever
  requirements it lacks. Use it to add your own packages for library blocks.
- `installedPackage`: the `quantology-modelmaker` package installed in the
  selected interpreter, for working on Model-Maker itself (`pip install -e`).

The first two run the Model-Maker that ships with the extension, so it
always matches the extension's version. The canvas is the same
app `modelmaker-api` serves in a browser. The extension declares
`extensionKind: workspace`, so over Remote-SSH, WSL, Dev Containers and
Codespaces the backend runs next to your files.

Copilot is offered to the backend through a small relay inside the
extension, an OpenAI-compatible endpoint over VS Code's Language Model
API. The first AI call asks you to allow Model-Maker to use Copilot.

## Copilot Chat tools

In Copilot Chat's agent mode, Copilot can work on the open canvas with these
tools. Mention them with `#` (for example `#mmGraph`) or let agent mode pick
them:

| Tool | Does |
|---|---|
| `#mmOpenProject` | Opens a project's canvas, or creates a new project |
| `#mmGraph` | Reads the blocks, wires, statuses and errors |
| `#mmFiles` | Finds data files (and the workspace's datasets, if any) |
| `#mmBlockTypes`, `#mmDescribeBlock` | Browse and read the block catalogue, including data sources and your library |
| `#mmOutput`, `#mmColumns` | Summarize a block's output, or list the columns it receives: schema and statistics, never rows |
| `#mmAddLane`, `#mmAddBlock`, `#mmSetParams`, `#mmColumnRole` | Lay out and configure the pipeline |
| `#mmConnect`, `#mmDisconnect`, `#mmDeleteBlock` | Wire, unwire and remove blocks |
| `#mmRun` | Runs the pipeline, or up to one block, and reports errors and leakage |
| `#mmWaitForRun` | Waits for a run in progress (started from chat or on the canvas) to finish and reports its outcome |
| `#mmCheck` | Checks for holdout leakage and suspicious features, with each block's decision hints |
| `#mmCompile` | Returns the compiled Python script |
| `#mmBlockGuide`, `#mmCheckBlockFile` | Write a new block for your library: the rules (including data too big for memory) and template, then validate the file and run its examples |
| `#mmUpdateBlock` | Moves a placed library block to its file's current version, with a preview first |

Copilot can start from nothing: ask agent mode to "create a project in
`models/pd` and build a PD scorecard from `data/loans.csv`". It opens the
canvas and you watch the model take shape.

Every edit asks you first, lands in the canvas's undo history, and shows up
on the canvas straight away. Copilot sees the same data the AI builder
does: column names, types, roles and summary statistics, never your rows.

## Claude Code

Claude Code can use the same tools through a small MCP server that ships
with Model-Maker (`modelmaker-mcp`), on the canvas you used last:

1. Run **Model-Maker: Set Up Claude Code** and pick **All my projects**
   (registers it with `claude mcp add --scope user`) or **This workspace
   only** (adds it to the workspace's `.mcp.json`).
2. Start a new Claude Code conversation, in the panel or the terminal, and
   check `/mcp`: `modelmaker` should be listed. For a workspace's
   `.mcp.json`, approve the server when asked.
3. Open a canvas, or ask Claude to create a project. Its edits show up on
   the canvas as it works.

Both point at the extension's own Python and copy of Model-Maker, at paths
that stay put across extension updates. Before committing a workspace's
`.mcp.json` for others, change its `command` to a path that works for them.
The server finds the canvases through small files in
`~/.modelmaker/vscode-backends/` (each backend's local address and access
token, readable by you only). Turn this off with `modelmaker.mcp.discovery`.
That API is private to the tools: the server's instructions (and a note in
each file) tell the assistant to use the tools and never call the backend
directly with that token.

The same server works with the browser app: `modelmaker-mcp --url
http://127.0.0.1:8001`.

## AI buttons without a provider

When the canvas has no LLM it can call (Copilot isn't signed in, no API
key is set, the `claude` CLI isn't on `PATH`), its AI buttons (Create,
Edit and Fix with AI in the library, Draft and Suggest fix in the
inspector) become **Ask the assistant**. The canvas writes the request as
a prompt, with the block, its error and the project it's in, and hands it
to your chat assistant, which does the work with the Model-Maker tools:

- **Copilot Chat**, when it's available: the chat opens in agent mode and
  the request is sent.
- **Claude Code**, when its extension is installed: a new Claude Code chat
  opens with the request in the input box, for you to review and send. It
  is on the clipboard too.
- **Anything else** (Cursor, Windsurf): the request is copied, to paste
  into the assistant's chat.

When there's more than one, you pick. The notification afterwards offers
the setup command that gives the assistant the Model-Maker tools.

The assistant writes and checks the block in your library and updates the
canvas, asking before each edit. Set up a provider in the canvas's
Settings to draft on the canvas itself again.

## Cursor and Windsurf

The extension installs from Open VSX in Cursor, Windsurf and other VS
Code-compatible editors. Copilot isn't there, so:

- **Canvas AI** (Create with AI, Fix with AI) uses a provider from the
  canvas's Settings: an Anthropic or OpenAI key, a gateway, or the Claude
  Code CLI.
- **The editor's agent** gets the Model-Maker tools through `modelmaker-mcp`.
  Run **Model-Maker: Set Up AI Agent Tools (Cursor, Windsurf)** and pick the
  editor: it adds a `modelmaker` server to `~/.cursor/mcp.json` (or the
  workspace's `.cursor/mcp.json`), or to Windsurf's
  `~/.codeium/windsurf/mcp_config.json`, leaving the other servers there
  alone. Then switch it on in Cursor Settings → MCP, or refresh Cascade's
  MCP servers panel. When the agent opens or creates a project, the canvas
  opens in that editor.

## Commands

| Command | |
|---|---|
| Model-Maker: Open Project… | Open a project folder's canvas |
| Model-Maker: New Project… | Create a project folder (model.json, files/, git) |
| Model-Maker: Open Agent | Open the Model-Maker agent, which plans and builds a model on the canvas |
| Model-Maker: Set Up Claude Code | Register the Model-Maker tools with Claude Code (all projects, or this workspace) |
| Model-Maker: Set Up AI Agent Tools (Cursor, Windsurf) | Register the Model-Maker tools with Cursor's or Windsurf's agent (MCP) |
| Model-Maker: Open Block Library | The block library, in a tab beside the canvas |
| Model-Maker: Save Project | Save the active canvas (Ctrl/Cmd+S) |
| Model-Maker: Restart Backend | Restart every running backend |
| Model-Maker: Show Backend Log | Backend output, pip installs, relay errors |
| Model-Maker: Repair Python Environment | Reinstall the managed environment's requirements |
| Model-Maker: Select Python Interpreter | Choose the interpreter for the `interpreter` and `installedPackage` environments |
| Model-Maker: Install / Upgrade Python Package | `installedPackage` only: `pip install -U` the package into the interpreter |

## Settings

| Setting | Default | |
|---|---|---|
| `modelmaker.python.environment` | `managed` | `managed`, `interpreter` or `installedPackage` (see How it works) |
| `modelmaker.basePython` | (empty) | The Python the managed environment is made from |
| `modelmaker.pythonPath` | (empty) | Interpreter for `interpreter`/`installedPackage`; empty uses the Python extension's selection |
| `modelmaker.autoInstall` | `ask` | `ask`, `always` or `never` install what a selected interpreter is missing |
| `modelmaker.packageSpec` | `quantology-modelmaker>=0.3.2` | `installedPackage` only: what gets installed, e.g. `-e /path/to/checkout` |
| `modelmaker.llm.useCopilot` | `true` | Offer Copilot to the backend and make it the default provider |
| `modelmaker.backend.extraEnv` | `{}` | Extra environment variables for the backend, e.g. API keys |
| `modelmaker.backend.warmWorkers` | (empty: 2) | Spare worker processes each project's backend keeps started; `1` or `0` saves memory with several projects open |
| `modelmaker.openProjectsInCanvas` | `true` | Open a project's `model.json` in the canvas; other `model.json` files stay text |
| `modelmaker.mcp.discovery` | `true` | Let `modelmaker-mcp` (Claude Code) find the open canvases |

## License

Apache-2.0
