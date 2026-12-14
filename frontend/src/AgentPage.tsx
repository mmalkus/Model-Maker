import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from './api'
import { BuildPanel } from './BuildPanel'
import { has } from './features'
import { host } from './host'
import type { BuildOut, GraphOut, LLMSettingsOut } from './types'

// The AI builder in VS Code's sidebar (the Agent view), on the same backend
// as its project's canvas. The canvas is another page, so what the two
// share goes through the extension (vscode/src/agent.ts): the canvas sends
// its selection here, and this page tells the canvas when the build moved
// on, so it shows the plan and locks while the AI edits.

const GRAPH_POLL_MS = 2000
const OVER = new Set(['done', 'done_with_errors', 'stopped', 'failed', 'discarded'])
const YOUR_TURN = new Set(['preflight', 'awaiting_approval', 'awaiting_input', 'awaiting_stage_review'])

export function AgentPage() {
  const [graph, setGraph] = useState<GraphOut | null>(null)
  const [selectedIds, setSelectedIds] = useState<string[]>([])
  const [llmSettings, setLlmSettings] = useState<LLMSettingsOut | null>(null)
  // The project whose canvas is in front, when a build keeps this page on
  // another one.
  const [otherProject, setOtherProject] = useState<string | null>(null)

  const loadGraph = useCallback(() => {
    api.graph().then(setGraph).catch(() => {})
  }, [])

  useEffect(() => {
    const load = () => {
      loadGraph()
      api.llmSettings().then(setLlmSettings).catch(() => {})
    }
    load()
    // The canvas edits the same graph and settings.
    const id = setInterval(() => {
      if (!document.hidden) load()
    }, GRAPH_POLL_MS)
    return () => clearInterval(id)
  }, [loadGraph])

  useEffect(() => {
    const off = host.onEvent(({ name, data }) => {
      if (name === 'selection') setSelectedIds((data as { ids: string[] }).ids)
      else if (name === 'otherProject') setOtherProject((data as { name: string | null }).name)
    })
    host.post('agentReady')
    return off
  }, [])

  const reported = useRef<string | null>(null)
  const onBuild = useCallback((build: BuildOut | null) => {
    const now = build ? `${build.id}:${build.phase}:${build.stage_index}` : ''
    if (now === reported.current) return
    reported.current = now
    host.post('buildState', { live: !!build && !OVER.has(build.phase), yourTurn: !!build && YOUR_TURN.has(build.phase) })
  }, [])

  const note: React.CSSProperties = { padding: 12, fontSize: 12, color: 'var(--mm-muted)' }
  if (!has('ai_builder')) return <div style={note}>The AI builder is switched off in this workspace.</div>
  // The project loads after its backend starts.
  if (!graph?.project_path) return <div style={note}>Loading the project…</div>
  const project = graph.project_path.split(/[\\/]/).filter(Boolean).pop()
  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100vh' }}>
      {/* Here and not only in the view's title, which VS Code drops in the
          secondary side bar. */}
      <div style={{ padding: '6px 12px', fontSize: 12, background: otherProject ? 'var(--mm-ai-bg)' : undefined, color: otherProject ? undefined : 'var(--mm-muted)', display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
        <span style={{ flex: 1, minWidth: 140 }}>
          Project: <strong>{project}</strong>
          {otherProject && ', not the one on the canvas'}
        </span>
        {otherProject && <button onClick={() => host.post('switchProject')}>Show {otherProject}</button>}
      </div>
      <div style={{ flex: 1, minHeight: 0 }}>
        <BuildPanel
          graph={graph}
          selectedIds={selectedIds}
          llmSettings={llmSettings}
          onChanged={loadGraph}
          onBuild={onBuild}
          onOpenReport={(buildId) => host.post('openReport', { buildId })}
          draftKey={`agentGoal:${graph.project_path}`}
        />
      </div>
    </div>
  )
}
