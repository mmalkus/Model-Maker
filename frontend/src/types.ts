export type Status = 'grey' | 'green' | 'orange' | 'red' | 'running'
export type PortType =
  | 'dataframe'
  | 'model'
  | 'scalar_metric'
  | 'image'
  | 'master_scale'
  | 'binning'
  | 'any'
  // Stochastic engine port types (see /stochastic-engine-proposal.md) --
  // each is a plain JSON-shaped dict, rendered by PortDataView's generic
  // JSON fallback view exactly like 'model'/'scalar_metric' already are.
  | 'distribution'
  | 'dependency'
  | 'proxy_function'
  | 'simulation_result'
export type BlockType = 'input' | 'standard' | 'output'

export interface PortSpec {
  name: string
  type: PortType
  required: boolean
  // Input: the function also works on a LazyFrame (streaming runs may fuse
  // it). Output: the function returns a LazyFrame (the engine collects it).
  lazy?: boolean
  // Output: a statistics table (one row per feature/bin/grade/...).
  aggregate?: boolean
}

// How the app lays out a JSON-shaped output (an output port's `view` in a
// block's BLOCKS entry; see docs/block-authoring.md and MetricView.tsx).
export type ViewFormat = 'number' | 'integer' | 'percent' | 'p_value' | 'compact'
export interface ViewChart {
  type: 'bar' | 'line'
  data: string
  x?: string
  y: string | string[]
  title?: string
  format?: ViewFormat
  diagonal?: boolean
}
export interface OutputView {
  headline?: string[]
  formats?: Record<string, ViewFormat>
  status?: string[]
  charts?: ViewChart[]
  hide?: string[]
}

// One params form field, as the API serves it (see modelmaker/forms.py:
// a block's own BlockSpec.form fields, then fields inferred from its
// function's signature).
export interface FormField {
  key: string
  label: string
  kind:
    | 'text'
    | 'number'
    | 'select'
    | 'column'
    | 'columns'
    | 'checkbox'
    | 'path'
    | 'sql'
    | 'env'
    | 'dataset'
    | 'source'
  placeholder: string
  step: number | null
  options: string[]
  // A 'column' field that defaults to whichever input column currently
  // carries this role (see packet.resolve_role_column) when the param is
  // left out of `params` entirely -- the field then offers an "Auto" option
  // that clears the key rather than setting it to ''.
  auto_role: 'target' | 'predicted' | null
  // The function's own default for the param -- what leaving it unset means.
  default: unknown
}

// Params with no flat field (dicts, rule lists) are in other_params, edited
// as JSON.
export interface BlockForm {
  fields: FormField[]
  other_params: string[]
}

export interface RegistryEntry {
  category: string
  block_type: BlockType
  summary: string
  // The built-in block file it comes from (e.g. modelmaker/blocks/library.py)
  origin: string | null
  version: number
  sha: string
  group: string
  // What the block does and which risk model it's for (its BLOCKS "tags")
  // -- the palette filters on these
  tags: string[]
  display_name: string
  inputs: PortSpec[]
  outputs: PortSpec[]
  form: BlockForm
}

export interface BlockTag {
  tag: string
  about: string
}

export interface BlockOut {
  id: string
  block_type: BlockType
  category: string
  name: string
  lane: string | null
  position: { x: number; y: number }
  code_version: number
  params: Record<string, unknown>
  // The code the block runs (its function plus any helpers), read-only --
  // code is written in the block library, never on a placed block.
  source: string | null
  form: BlockForm | null
  // Where the block's definition came from and whether it's current (see
  // library_updates.status_for).
  definition_info: DefinitionInfo | null
  inputs: PortSpec[]
  outputs: PortSpec[]
  // Each JSON-shaped output port's view, by port name (absent: laid out by shape).
  output_views?: Record<string, OutputView>
  port_names: Record<string, string>
  // Column to run this block once per distinct value of (see
  // BlockInstance.group_by in graph.py) -- null means plain, ungrouped
  // execution. max_workers caps concurrent group workers; null means "use
  // the runner's default".
  group_by: string | null
  max_workers: number | null
  // Audit record for AI-built blocks (see BlockInstance.provenance): who
  // built it, in which AI build, from which LLMs -- and whether a person
  // has changed it since. null for hand-built blocks.
  provenance: Provenance | null
  status: Status
  last_error: string | null
  // Ran inside the last successful streaming query, with no cached output
  // of its own (see Runner.ran_fused); optional for older backends.
  ran_fused?: boolean
  // Set only on a red block stopped for running out of memory (see
  // preflight.memory_advice); optional for older backends.
  memory_advice?: MemoryAdvice | null
  last_successful_read_at: string | null
  last_attempt_at: string | null
  // Why an orange block's cached output is no longer current, in one phrase
  // (see Runner.stale_reason) -- null for every other status, since grey has
  // never run and red carries its error instead.
  stale_reason: string | null
  // Seconds since this block's (or its whole fused streaming group's --
  // see Runner.running_elapsed) current dispatch started; null unless
  // status is "running". A crude heartbeat, not real progress -- polars
  // gives no finer-grained signal for one collect() call.
  running_seconds: number | null
  // A display block's last result, shown right on its node (see
  // api._display_out); null for every other block and before a first run.
  display: BlockDisplay | null
}

export type DisplayCell = string | number | boolean | null

// A table display carries at most a few rows and columns; row_count and
// column_count are the full table's.
export type BlockDisplay =
  | {
      kind: 'table'
      columns: { name: string; dtype: string }[]
      rows: DisplayCell[][]
      row_count: number
      column_count: number
    }
  | {
      kind: 'kpi'
      label: string
      value: number | null
      column?: string
      agg?: string
      number_format?: 'number' | 'compact' | 'percent'
      decimals?: number
      unit?: string
    }
  | { kind: 'value'; items?: [string, DisplayCell][]; text?: string }
  | { kind: 'image'; port: string }

export interface WireOut {
  from_block: string
  from_port: string
  to_block: string
  to_port: string
  valid: boolean
}

export interface LaneOut {
  name: string
  order: number
  height: number
}

export interface RecoveryInfo {
  saved_at: string | null
  project_name: string | null
  project_path: string | null
  block_count: number
}

export interface GraphOut {
  project_name: string
  project_path: string | null
  // Whether there are edits the project file doesn't have yet. Edits are
  // always snapshotted for crash recovery, and autosave catches the project
  // file itself up a couple of seconds later once it has somewhere to save
  // to (see App.tsx) -- this is true in the gap before that happens.
  dirty: boolean
  can_undo: boolean
  can_redo: boolean
  // Row cap applied to every input block, or null when off (see
  // Runner.sample_rows).
  sample_rows: number | null
  lanes: Record<string, LaneOut>
  blocks: Record<string, BlockOut>
  // A precondition failure from the most recently *started* run (e.g. "Run"
  // clicked on a block whose upstream isn't green) that had nothing else to
  // attach to, since runs execute in the background -- see api.py's
  // _start_background_run. Present at most once: the server clears it as
  // soon as a GET /api/graph reads it.
  run_error: string | null
  wires: Record<string, WireOut>
  // True only while a Run all/Force run all sweep is in flight (see
  // Runner._sweep) -- see App.tsx's polling effect for why this matters
  // beyond the per-block `running` status.
  sweep_running: boolean
}

export interface PreviewColumn {
  name: string
  dtype: string
  role: string
  description: string | null
  // Free-text tags, hand-set or AI-suggested (see api.analyzeData) --
  // BlockInstance.column_tags.
  tags: string[]
}

export interface PreviewSummary {
  count: number
  null_count: number
  n_unique: number | null
  mean: number | null
  std: number | null
  min: unknown
  max: unknown
}

export interface PreviewOut {
  columns: PreviewColumn[]
  rows: Record<string, unknown>[]
  row_count: number
  lineage: string[]
  summary: Record<string, PreviewSummary> | null
}

export interface SchemaColumn {
  name: string
  dtype: string
  role: string
}

export type InputSchemaOut = Record<string, SchemaColumn[]>

export interface BrowseEntry {
  name: string
  path: string
  is_dir: boolean
  // Set (true/false) for directory entries only: whether this folder
  // already holds a saved project (see project.PROJECT_FILENAME).
  is_project?: boolean
}

export interface BrowseOut {
  path: string
  parent: string | null
  entries: BrowseEntry[]
}

export interface DraftOut {
  params: Record<string, unknown>
  explanation: string
}

export type DefinitionInfo =
  | { source: 'builtin'; sha?: string; changed_since_saved?: boolean; missing?: boolean }
  | {
      source: 'library'
      file: string | null
      version: number
      sha: string
      in_library: boolean
      update_available: boolean
      latest_version?: number
    }

// What the architecture does for a block, derived from what it declares
// (see library_api.architecture).
export interface BlockArchitecture {
  change_detection: string[]
  streaming: string | null
  hints: string | null
  statistics_tables: string[]
  sampling: boolean
}

export interface LibraryBlock {
  id: string
  display_name: string
  summary: string
  description: string
  version: number
  sha: string
  block_type: BlockType
  group: string
  tags: string[]
  requires: string[]
  inputs: PortSpec[]
  outputs: PortSpec[]
  output_views?: Record<string, OutputView>
  errors: string[]
  unmet_requirements: string[]
  architecture: BlockArchitecture
  source: 'builtin' | 'library'
  origin: string | null
  form?: BlockForm | null
}

export interface LibraryFile {
  name: string
  doc: string
  sha: string
  is_draft: boolean
  file_errors: string[]
  examples: string[]
  blocks: LibraryBlock[]
  source?: string
}

export interface LibraryOut {
  dir: string
  generation: number
  files: LibraryFile[]
  builtin_files: { name: string; blocks: LibraryBlock[] }[]
  usage: Record<string, string[]>
}

export interface LibraryCheck {
  file_errors: string[]
  blocks: LibraryBlock[]
  examples: string[]
  ok: boolean
}

export interface ExampleResult {
  ok: boolean | null
  error: string | null
  line?: number | null
}

export interface TryValue {
  type: 'dataframe' | 'image' | 'value'
  rows?: number
  columns?: { name: string; dtype: string }[]
  head?: Record<string, unknown>[]
  bytes?: number
  value?: unknown
}

export type TryOut =
  | { examples: Record<string, ExampleResult> }
  | { ok: true; outputs: Record<string, TryValue> }
  | { ok: false; error: string }

export interface AIDraftOut {
  file: string
  block: string
  source: string
  base_sha: string | null
  explanation: string
  check: { ok: boolean; file_errors: string[]; errors: string[]; has_example: boolean }
  diff: string
  code: string
  entry: Record<string, unknown>
}

export interface UpdatePreview {
  block: string
  from_version: number
  to_version: number
  code_diff: string
  meta_changed: boolean
  params_carried: string[]
  params_renamed: Record<string, string>
  params_dropped: string[]
  params_newly_required: string[]
  wires_kept: string[]
  wires_renamed: Record<string, string>
  wires_disconnected: { wire: string; side: string; port: string; reason: string }[]
}

export interface ImportPreviewBlock {
  id: string
  display_name: string
  version: number
  summary: string
  errors: string[]
  unmet_requirements: string[]
  clash: null | { kind: 'builtin' } | { kind: 'library'; file: string; version: number }
  code: string
}

export interface ImportPreview {
  files: { file: string; file_errors: string[]; blocks: ImportPreviewBlock[] }[]
}

export interface AnalyzeDataOut {
  document: string
  tags: Record<string, string[]>
  // Column -> role the AI set, when asked to (assign_roles). Only columns
  // that had no role yet; empty otherwise.
  roles: Record<string, string>
  // Where the document was written under the project's files/ folder, or
  // null when no project has been saved yet.
  document_path: string | null
  // The persistent Artifact this analysis was saved/updated as -- see
  // ArtifactSummary/Artifact below.
  artifact_id: string
}

export interface ArtifactSummary {
  id: string
  kind: string
  title: string
  block_id: string
  block_name: string | null
  port: string
  created_at: string
  updated_at: string
  // True once the source block has changed (re-run with different
  // params/code/upstream data) since this artifact was generated -- see
  // session.artifact_is_stale.
  stale: boolean
}

export interface Artifact extends ArtifactSummary {
  document: string
}

export interface SuggestNamesOut {
  name: string
  port_names: Record<string, string>
  explanation: string
}

export interface LLMProviderSettings {
  model?: string | null
  base_url?: string
  // Whether an API key is currently configured for this provider, and
  // where it came from -- the key's value is never sent to the client.
  api_key_set?: boolean
  api_key_source?: 'override' | 'env' | null
  // copilot only: whether the VS Code extension's relay is reachable.
  available?: boolean
  // A named connection's provider kind (e.g. an OpenAI-compatible service
  // under its own name is kind "openai").
  kind?: string
  // The models users may pick for this provider (a hosted server's
  // allowlist); absent: any model, typed in.
  models?: string[]
}

export interface AgentLLMChoice {
  provider: string
  model: string | null
  // Whether Settings sets this explicitly, vs. falling back to the active
  // provider / that provider's model.
  provider_set?: boolean
  model_set?: boolean
}

export interface LLMSettingsOut {
  providers: string[]
  active_provider: string
  // Why the active provider can't take a call right now (no key, Copilot
  // outside VS Code, no claude CLI), or null when it looks ready.
  active_problem?: string | null
  include_reference: boolean | null
  // Seconds to wait for an AI response; null = each provider's own.
  timeout_seconds?: number | null
  // MODELMAKER_LLM_TIMEOUT_SECONDS where the app started (it wins).
  timeout_env?: string | null
  settings: Record<string, LLMProviderSettings>
  // The AI builder's plan and build LLMs (see agent-builder-proposal.md §9.1).
  agent: { plan: AgentLLMChoice; build: AgentLLMChoice; capable_providers: string[]; small_context?: boolean; decision_hints?: boolean }
}

export interface Provenance {
  source?: 'agent'
  build_id?: string
  at?: string
  goal?: string
  plan_llm?: string
  build_llm?: string
  plan_step?: string | null
  // The outline stage it was built in.
  stage?: string | null
  modified_by_user?: boolean
  // Approved changes AI builds made to a pre-existing (user) block.
  changes?: { build_id: string; at: string; change: string }[]
}

// ---- AI model builder ------------------------------------------------------

export type BuildPhase =
  | 'preflight'
  | 'planning'
  | 'awaiting_approval'
  | 'building'
  | 'awaiting_input'
  | 'awaiting_stage_review'
  | 'final_run'
  | 'done'
  | 'done_with_errors'
  | 'stopped'
  | 'failed'
  | 'discarded'

export interface PreflightIssue {
  code: string
  message: string
  blocks: string[]
}

export interface PlanStep {
  ref: string
  category: string
  instruction?: string
  lane: string
  name: string
  inputs: { port: string; from: string; from_port: string }[]
  params?: Record<string, unknown>
  why: string
}

// The outline the user approves (see agent/tools.submit_plan): stages,
// not blocks -- the build plans each stage's blocks as it gets to it.
export interface PlanStage {
  key: string
  name: string
  goal: string
  // An existing lane to build into, instead of a new one.
  lane?: string
}

export interface PlanQuestion {
  question: string
  // Likely answers, offered as one-click buttons.
  options?: string[]
}

export interface BuildPlan {
  summary: string
  assumptions?: string[]
  // Plain strings in builds saved before questions had options.
  questions?: (PlanQuestion | string)[]
  stages: PlanStage[]
  changes_to_existing?: { block: string; change: string; why: string }[]
  // The bands of the lanes the outline would create (see agent/tools.layout_plan).
  lane_layout: Record<string, { name: string; top: number; height: number }>
}

// A stage as the build works through it (see AgentBuild.stages).
export interface BuildStage extends PlanStage {
  status: 'pending' | 'active' | 'done' | 'skipped'
  // Its steps (agent/tools.plan_stage), with ghost-block positions.
  plan: { steps: PlanStep[]; layout: Record<string, { lane: string; x: number; y: number }> } | null
  // What the build reported when it completed the stage.
  summary: string | null
  // What it passed on to the later stages (missing in older builds).
  handover?: { decisions: string[]; rejected: string[]; open_points: string[] } | null
}

export interface BuildEvent {
  seq: number
  at: string
  kind: string
  [key: string]: unknown
}

export interface BuildOut {
  id: string
  goal: string
  anchors: string[]
  phase: BuildPhase
  created_at: string
  ended_at: string | null
  plan_llm: { provider: string | null; model: string | null }
  build_llm: { provider: string | null; model: string | null }
  options: { final_full_run: boolean; sample_rows: number | null; auto_build: boolean; allow_new_blocks: boolean; use_library_blocks?: boolean; small_context?: boolean; decision_hints?: boolean }
  // Where the build's full log is saved (see AgentBuild.save_log).
  log_path: string | null
  preflight: { blocking: PreflightIssue[]; warnings: PreflightIssue[]; max_rows?: number | null }
  plan: BuildPlan | null
  plan_rounds: number
  stages: BuildStage[]
  stage_index: number
  pending_question: string | null
  // One-click answers to pending_question.
  pending_options?: string[]
  report: string | null
  results: { block: string; port: string | null; label?: string | null; value?: unknown; row_count?: number; error?: string }[]
  deviations: { plan_step?: string; what: string; why: string }[]
  // Problems the app spotted itself, e.g. a 'suspicious'-IV feature in a model.
  concerns: { stage: string | null; what: string }[]
  owned_blocks: string[]
  sample_rows_used: number | null
  counters: Record<string, number>
  usage: { input_tokens: number; output_tokens: number; cost_usd?: number }
  error: string | null
  events: BuildEvent[]
  next_cursor: number
}

// An ended build whose blocks are in the open project -- one the user can
// pick up again with a message (see api.agent_continuable).
export interface ContinuableBuild {
  id: string
  goal: string
  phase: BuildPhase
  ended_at: string | null
  blocks: number
  stages: { name: string; status: BuildStage['status'] }[]
}

export interface BuildStateOut {
  build: BuildOut | null
  busy?: boolean
  canvas_locked?: boolean
}

export interface EnvVarStatus {
  name: string
  // Whether the var is currently set -- the value itself is never sent to
  // the client (see api.EnvVarUpdate). 'override' means it was set via
  // PUT /api/env_vars/{name} for this server process; 'env' means it was
  // already present (shell env or .env) before that.
  is_set: boolean
  source: 'override' | 'env' | null
}

export interface GitChange {
  status: string
  path: string
}

export interface GitStatusOut {
  is_repo: boolean
  branch: string | null
  remote: string | null
  changes: GitChange[]
  ahead: number
  behind: number
}

// One of the workspace's datasets, as GET /api/datasets lists them for a
// 'dataset' field's picker (see modelmaker/datasets.py). The embedding
// application supplies them; the local app has none.
export interface DatasetEntry {
  name: string
  version: string
  format: string
  size: number
  updated_at: string
  origin: string
  description: string
}

// A data source the administrator defined, for a 'source' field's picker.
export interface SourceEntry {
  name: string
  description: string
}

// What a block stopped for running out of memory could do instead (see
// modelmaker/preflight.py).
export interface MemoryAdvice {
  // Every block it feeds takes it lazily: Run all (streaming) never loads it whole.
  can_stream: boolean
  // The blocks that take its output whole (their input isn't lazy).
  whole_consumers: string[]
  // Rows sample mode is offered with.
  sample_rows: number
}

export type RunMode = 'run_all' | 'force_run_all' | 'run_all_streaming' | 'run_block' | 'run_to_here'

// An input block a run would load whole that won't fit (see /api/run_preflight).
export interface PreflightBlock extends MemoryAdvice {
  id: string
  name: string
  rows: number
  bytes: number
  // Rows counted from Parquet metadata, rather than scaled from a sample.
  exact: boolean
  size: string
}

export interface PreflightOut {
  limit_bytes: number | null
  limit_basis: string | null
  limit?: string
  sample_rows: number
  blocks: Omit<PreflightBlock, 'sample_rows'>[]
}
