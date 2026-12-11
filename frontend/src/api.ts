import type {
  AIDraftOut,
  AnalyzeDataOut,
  Artifact,
  ArtifactSummary,
  BlockOut,
  BlockTag,
  BrowseOut,
  BuildOut,
  BuildStateOut,
  ContinuableBuild,
  DatasetEntry,
  DraftOut,
  EnvVarStatus,
  GitStatusOut,
  GraphOut,
  ImportPreview,
  InputSchemaOut,
  LibraryCheck,
  LibraryFile,
  LibraryOut,
  LLMSettingsOut,
  PreflightOut,
  PreviewOut,
  RecoveryInfo,
  RegistryEntry,
  RunMode,
  SourceEntry,
  SuggestNamesOut,
  TryOut,
  UpdatePreview,
} from './types'
import { host } from './host'

async function request<T>(path: string, init?: RequestInit & { timeoutMs?: number }): Promise<T> {
  // A timeout for the polls: a request the backend never answers (it was
  // starved of memory, or restarted) would otherwise hold one of the
  // browser's few connections to it for good, and enough of them freeze
  // every later request -- and with them the canvas.
  const { timeoutMs, ...rest } = init ?? {}
  const res = await fetch(`${host.apiBase}/api${path}`, {
    ...rest,
    ...(timeoutMs ? { signal: AbortSignal.timeout(timeoutMs) } : {}),
    headers: { 'Content-Type': 'application/json', ...host.authHeaders(), ...rest.headers },
  })
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }))
    throw new Error(body.detail ?? `HTTP ${res.status}`)
  }
  return res.json() as Promise<T>
}

export const api = {
  registry: () => request<RegistryEntry[]>('/registry'),
  registryTags: () => request<BlockTag[]>('/registry/tags'),
  datasets: () => request<DatasetEntry[]>('/datasets'),
  capabilities: () => request<{ capabilities: string[]; features?: string[] }>('/capabilities'),
  sources: () => request<SourceEntry[]>('/sources'),
  graph: () => request<GraphOut>('/graph', { timeoutMs: 20_000 }),
  graphStamp: () => request<{ stamp: string }>('/graph/stamp', { timeoutMs: 10_000 }),

  createBlock: (body: {
    category?: string
    // Place a library block (it embeds a copy of its definition).
    library?: { file: string; id: string }
    name?: string
    lane?: string | null
    x?: number
    y?: number
    params?: Record<string, unknown>
  }) => request<BlockOut>('/blocks', { method: 'POST', body: JSON.stringify(body) }),

  updateBlock: (
    id: string,
    body: Partial<{
      name: string
      lane: string | null
      position: { x: number; y: number }
      params: Record<string, unknown>
      group_by: string | null
      max_workers: number | null
    }>,
  ) => request<BlockOut>(`/blocks/${id}`, { method: 'PATCH', body: JSON.stringify(body) }),

  deleteBlock: (id: string) => request<void>(`/blocks/${id}`, { method: 'DELETE' }),

  upsertLane: (id: string, name: string, order: number, height?: number) =>
    request<Record<string, { name: string; order: number; height: number }>>('/lanes', {
      method: 'PUT',
      body: JSON.stringify({ id, name, order, height }),
    }),
  deleteLane: (id: string) =>
    request<Record<string, { name: string; order: number; height: number }>>(`/lanes/${id}`, { method: 'DELETE' }),

  inputSchema: (id: string) => request<InputSchemaOut>(`/blocks/${id}/input_schema`),

  setColumnRole: (id: string, column: string, role: string) =>
    request<BlockOut>(`/blocks/${id}/column_role`, { method: 'POST', body: JSON.stringify({ column, role }) }),

  preview: (id: string, opts: { port?: string; rows?: number; summary?: boolean } = {}) => {
    const q = new URLSearchParams()
    if (opts.port) q.set('port', opts.port)
    if (opts.rows) q.set('rows', String(opts.rows))
    if (opts.summary) q.set('summary', 'true')
    const qs = q.toString()
    return request<PreviewOut>(`/blocks/${id}/preview${qs ? `?${qs}` : ''}`)
  },

  createWire: (body: { from_block: string; from_port: string; to_block: string; to_port: string }) =>
    request<{ id: string; valid: boolean }>('/wires', { method: 'POST', body: JSON.stringify(body) }),
  deleteWire: (id: string) => request<void>(`/wires/${id}`, { method: 'DELETE' }),
  renamePort: (blockId: string, port: string, name: string | null) =>
    request<BlockOut>(`/blocks/${blockId}/port_name`, { method: 'PATCH', body: JSON.stringify({ port, name }) }),

  run: (id: string) => request<BlockOut>(`/blocks/${id}/run`, { method: 'POST' }),
  runToHere: (id: string) => request<BlockOut>(`/blocks/${id}/run_to_here`, { method: 'POST' }),
  refresh: (id: string) => request<BlockOut>(`/blocks/${id}/refresh`, { method: 'POST' }),
  checkChanges: (id: string) => request<{ changed: boolean }>(`/blocks/${id}/check_changes`, { method: 'POST' }),

  // Before a run: the input blocks it would load whole that won't fit in
  // memory (estimated from file metadata and a sample -- nothing runs).
  runPreflight: (mode: RunMode, block_id?: string) =>
    request<PreflightOut>('/run_preflight', { method: 'POST', body: JSON.stringify({ mode, block_id }), timeoutMs: 30_000 }),
  runAll: () => request<Record<string, string>>('/run_all', { method: 'POST' }),
  forceRunAll: () => request<Record<string, string>>('/force_run_all', { method: 'POST' }),
  // Opt-in streaming run (see Runner.run_all_streaming): fuses whatever
  // contiguous stretch of compatible blocks it safely can into one polars
  // query per group, so a source larger than memory doesn't fully
  // materialize at every block boundary. Fused interior blocks report as
  // "fused" rather than turning green individually -- see the tooltip on
  // the toolbar button that calls this.
  runAllStreaming: () => request<Record<string, string>>('/run_all_streaming', { method: 'POST' }),
  refreshAll: () => request<Record<string, string>>('/refresh_all', { method: 'POST' }),
  checkAllSources: () => request<Record<string, boolean>>('/check_all_sources', { method: 'POST' }),
  cancelRun: () => request<{ cancelled: boolean }>('/run/cancel', { method: 'POST' }),

  compile: (output_blocks?: string[], stream?: boolean) =>
    request<{ source: string }>('/compile', { method: 'POST', body: JSON.stringify({ output_blocks, stream }) }),

  undo: () => request<GraphOut>('/undo', { method: 'POST' }),
  redo: () => request<GraphOut>('/redo', { method: 'POST' }),

  setSampleMode: (rows: number | null) =>
    request<GraphOut>('/sample_mode', { method: 'PUT', body: JSON.stringify({ rows }) }),

  recoveryInfo: () => request<{ recovery: RecoveryInfo | null }>('/project/recovery'),
  recover: () => request<GraphOut>('/project/recover', { method: 'POST' }),

  save: (path?: string) => {
    // Tells VS Code the project-file change that follows is ours, not an
    // outside edit to offer reloading for; a no-op in the browser.
    host.post('saving')
    return request<{ path: string }>('/project/save', { method: 'POST', body: JSON.stringify({ path }) }).finally(() =>
      host.post('saved'),
    )
  },
  load: (path: string) => request<GraphOut>('/project/load', { method: 'POST', body: JSON.stringify({ path }) }),
  new: () => request<GraphOut>('/project/new', { method: 'POST' }),
  projectDefaultDir: () => request<{ path: string }>('/project/default_dir'),

  // Git status/commit/push for the currently-open project's folder -- see
  // gitops.py. Every write endpoint 404s (well, 400s) until a project has
  // been saved at least once, since there's no folder to operate on yet.
  gitStatus: () => request<GitStatusOut>('/project/git/status'),
  gitInit: () => request<GitStatusOut>('/project/git/init', { method: 'POST' }),
  gitSetRemote: (url: string) =>
    request<GitStatusOut>('/project/git/remote', { method: 'POST', body: JSON.stringify({ url }) }),
  gitCommit: (message: string) =>
    request<GitStatusOut>('/project/git/commit', { method: 'POST', body: JSON.stringify({ message }) }),
  gitPush: () => request<GitStatusOut>('/project/git/push', { method: 'POST' }),
  gitPull: () => request<GitStatusOut>('/project/git/pull', { method: 'POST' }),

  imageUrl: (id: string, port: string, cacheBust?: string | null) =>
    host.withToken(`${host.apiBase}/api/blocks/${id}/image?port=${encodeURIComponent(port)}${cacheBust ? `&t=${encodeURIComponent(cacheBust)}` : ''}`),

  value: (id: string, port: string) => request<unknown>(`/blocks/${id}/value?port=${encodeURIComponent(port)}`),

  browse: (path?: string, ext?: string) => {
    const q = new URLSearchParams()
    if (path) q.set('path', path)
    if (ext) q.set('ext', ext)
    const qs = q.toString()
    return request<BrowseOut>(`/browse${qs ? `?${qs}` : ''}`)
  },

  envVar: (name: string) => request<EnvVarStatus>(`/env_vars/${encodeURIComponent(name)}`),
  setEnvVar: (name: string, value: string) =>
    request<EnvVarStatus>(`/env_vars/${encodeURIComponent(name)}`, { method: 'PUT', body: JSON.stringify({ value }) }),
  clearEnvVar: (name: string) => request<EnvVarStatus>(`/env_vars/${encodeURIComponent(name)}`, { method: 'DELETE' }),

  memorySettings: () => request<MemorySettingsOut>('/memory/settings'),
  updateMemorySettings: (body: {
    free_pct?: number
    total_pct?: number
    limit_mb?: number
    fixed?: boolean
    cache_pct?: number
    warm_workers?: number
  }) =>
    request<MemorySettingsOut>('/memory/settings', { method: 'PUT', body: JSON.stringify(body) }),

  llmSettings: () => request<LLMSettingsOut>('/llm/settings'),
  updateLlmSettings: (body: {
    active_provider?: string
    include_reference?: boolean | null
    settings?: Record<string, { model?: string | null; base_url?: string | null; api_key?: string | null }>
    agent_plan?: { provider?: string | null; model?: string | null }
    agent_build?: { provider?: string | null; model?: string | null }
    agent_small_context?: boolean
    timeout_seconds?: number
    agent_decision_hints?: boolean
  }) => request<LLMSettingsOut>('/llm/settings', { method: 'PUT', body: JSON.stringify(body) }),

  // AI model builder -- see agent-builder-proposal.md. One build at a time;
  // everything after start() acts on "the current build".
  agentStart: (body: {
    goal: string
    anchors: string[]
    plan_llm?: { provider?: string | null; model?: string | null }
    build_llm?: { provider?: string | null; model?: string | null }
    final_full_run?: boolean
    sample_rows?: number | null
    auto_build?: boolean
    allow_new_blocks?: boolean
    use_library_blocks?: boolean
    small_context?: boolean | null
    decision_hints?: boolean | null
  }) => request<BuildOut>('/agent/builds', { method: 'POST', body: JSON.stringify(body) }),
  agentBuildLog: (buildId: string) => request<Record<string, unknown>>(`/agent/builds/${buildId}/log`),
  agentCurrent: (cursor = 0) => request<BuildStateOut>(`/agent/builds/current?cursor=${cursor}`),
  agentAction: (action: 'recheck' | 'run_upstream' | 'proceed' | 'approve' | 'stop' | 'discard') =>
    request<BuildOut>(`/agent/builds/current/${action}`, { method: 'POST' }),
  agentFeedback: (text: string) =>
    request<BuildOut>('/agent/builds/current/feedback', { method: 'POST', body: JSON.stringify({ text }) }),
  // Ended builds can be picked up again with a message -- the current one,
  // or one from an earlier server run, brought back from its saved log.
  agentContinuable: () => request<ContinuableBuild[]>('/agent/builds/continuable'),
  agentContinue: (buildId: string, text: string) =>
    request<BuildOut>(`/agent/builds/${buildId}/continue`, { method: 'POST', body: JSON.stringify({ text }) }),
  llmModels: (provider: string, baseUrl?: string) => {
    const q = new URLSearchParams({ provider })
    if (baseUrl) q.set('base_url', baseUrl)
    return request<{ models: string[] }>(`/llm/models?${q.toString()}`)
  },
  draftBlock: (id: string, instruction: string, provider?: string) =>
    request<DraftOut>(`/blocks/${id}/draft`, { method: 'POST', body: JSON.stringify({ instruction, provider }) }),
  suggestFix: (id: string, instruction?: string, provider?: string) =>
    request<DraftOut>(`/blocks/${id}/suggest_fix`, {
      method: 'POST',
      body: JSON.stringify({ instruction: instruction ?? '', provider }),
    }),
  analyzeData: (id: string, port?: string, assignRoles = false, provider?: string) =>
    request<AnalyzeDataOut>(`/blocks/${id}/analyze_data`, {
      method: 'POST',
      body: JSON.stringify({ port, provider, assign_roles: assignRoles }),
    }),
  suggestNames: (id: string, provider?: string) =>
    request<SuggestNamesOut>(`/blocks/${id}/suggest_names`, { method: 'POST', body: JSON.stringify({ provider }) }),

  // Block library -- see library_api.py.
  library: (refresh = false) => request<LibraryOut>(`/library${refresh ? '?refresh=true' : ''}`),
  libraryTemplate: () => request<{ source: string }>('/library/template'),
  libraryReload: () => request<{ generation: number }>('/library/reload', { method: 'POST' }),
  libraryFile: (name: string) => request<LibraryFile>(`/library/files/${name}`),
  libraryCheck: (source: string, name: string) =>
    request<LibraryCheck>('/library/check', { method: 'POST', body: JSON.stringify({ source, name }) }),
  librarySave: (name: string, source: string, opts: { expected_sha?: string | null; create?: boolean } = {}) =>
    request<LibraryFile>(`/library/files/${name}`, {
      method: 'PUT',
      body: JSON.stringify({ source, expected_sha: opts.expected_sha ?? null, create: opts.create ?? false }),
    }),
  libraryDeleteFile: (name: string) => request<{ deleted: string }>(`/library/files/${name}`, { method: 'DELETE' }),
  libraryDeleteBlock: (name: string, id: string) => request<LibraryFile>(`/library/files/${name}/blocks/${id}`, { method: 'DELETE' }),
  libraryTry: (
    name: string,
    body: { blocks?: string[]; block?: string; input_block?: string; input_port?: string; params?: Record<string, unknown>; source?: string },
  ) => request<TryOut>(`/library/files/${name}/try`, { method: 'POST', body: JSON.stringify(body) }),
  libraryExportUrl: (q: { file?: string; blocks?: string[]; files?: string[] }) => {
    const p = new URLSearchParams()
    if (q.file) p.set('file', q.file)
    if (q.blocks?.length) p.set('blocks', q.blocks.join(','))
    if (q.files?.length) p.set('files', q.files.join(','))
    const qs = p.toString()
    return `${host.apiBase}/api/library/export${qs ? `?${qs}` : ''}`
  },
  libraryImportPreview: (filename: string, content_base64: string) =>
    request<ImportPreview>('/library/import/preview', { method: 'POST', body: JSON.stringify({ filename, content_base64 }) }),
  libraryImport: (filename: string, content_base64: string, actions: Record<string, string>) =>
    request<{ imported: string[] }>('/library/import', { method: 'POST', body: JSON.stringify({ filename, content_base64, actions }) }),
  libraryKeepDraft: (file: string, block: string, to: string) =>
    request<LibraryFile>('/library/drafts/keep', { method: 'POST', body: JSON.stringify({ file, block, to }) }),
  libraryDuplicate: (body: { id: string; file?: string | null; new_id: string; to: string }) =>
    request<LibraryFile>('/library/duplicate', { method: 'POST', body: JSON.stringify(body) }),
  libraryDiscardDraft: (file: string) =>
    request<{ deleted: string }>('/library/drafts/discard', { method: 'POST', body: JSON.stringify({ file }) }),
  libraryAIDraft: (body: {
    instruction: string
    provider?: string
    file?: string
    block?: string
    context_block?: string
    context_port?: string
    fix_block?: string
    previous_code?: string
    previous_block?: Record<string, unknown>
  }) => request<AIDraftOut>('/library/ai/draft', { method: 'POST', body: JSON.stringify(body) }),
  updatePreview: (blockId: string) => request<UpdatePreview>(`/blocks/${blockId}/update_preview`),
  applyUpdate: (blockId: string) => request<{ applied: UpdatePreview; block: BlockOut }>(`/blocks/${blockId}/update`, { method: 'POST' }),

  listArtifacts: () => request<ArtifactSummary[]>('/artifacts'),
  getArtifact: (id: string) => request<Artifact>(`/artifacts/${id}`),
  renameArtifact: (id: string, title: string) =>
    request<Artifact>(`/artifacts/${id}`, { method: 'PATCH', body: JSON.stringify({ title }) }),
  deleteArtifact: (id: string) => request<void>(`/artifacts/${id}`, { method: 'DELETE' }),
}

// An AI build's report is saved under an id derived from the build's id
// (see session.upsert_artifact, called with key=build.id), so a block's
// provenance build_id is enough to find its report without a lookup.
export const buildReportId = (buildId: string) => `art_build_report_${buildId}`

// Settings > Memory: how big one block's output may get (see
// modelmaker/memory_settings.py, run_worker.collect_limit).
export type MemorySettingsOut = {
  free_pct: number
  total_pct: number
  limit_mb: number | null
  commit_pct: number
  free_bytes: number | null
  total_bytes: number | null
  commit_free_bytes: number | null
  limit_bytes: number | null
  limit_basis: string | null
  env_override: string | null
  cache_pct: number
  cache_bytes: number | null
  cache_env: string | null
  warm_workers: number
  warm_workers_now: number
  warm_workers_env: string | null
}
