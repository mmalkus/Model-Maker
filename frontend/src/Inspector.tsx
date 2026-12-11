import { useEffect, useRef, useState } from 'react'
import { api } from './api'
import { MemoryAdvice } from './MemoryDialog'
import { guardedRun } from './memoryGuard'
import { CodeEditor } from './CodeEditor'
import { DataModal } from './DataModal'
import { FileBrowser } from './FileBrowser'
import { ParamsForm } from './ParamsForm'
import { MetricView } from './MetricView'
import type { BlockOut, DraftOut, PreviewOut, SchemaColumn } from './types'
import { host } from './host'
import { has } from './features'
import { askAssistant, draftParamsPrompt, fixParamsPrompt } from './assistantHandoff'

export function Inspector({
  block,
  onChanged,
  provider,
  handOff = null,
  onOpenUpdate,
  onFixWithAI,
  onOpenInLibrary,
  onClose,
}: {
  block: BlockOut | null
  onChanged: () => void
  // Hide the panel (deselect the block); no button when absent.
  onClose?: () => void
  // Which LLM provider to draft with -- picked in the Settings menu (see
  // Toolbar), not here; the inspector just uses whatever App hands it.
  provider: string | null
  // Set (to why the canvas has no LLM to call) when Draft and Suggest fix
  // hand their request to the editor's chat assistant (assistantHandoff.ts).
  handOff?: string | null
  // Update a library block to its newer version / accept a changed built-in.
  onOpenUpdate: (block: BlockOut) => void
  // Fix a red library block's code with AI (in the block library).
  onFixWithAI: (block: BlockOut) => void
  onOpenInLibrary: (file: string | null, id: string) => void
}) {
  const [paramsText, setParamsText] = useState('')
  // The saved params (stableJson) the text box was last loaded from: tells
  // the user's own edits apart from params changed elsewhere (undo, the
  // assistant, an AI build) while this block stays selected.
  const [syncedParams, setSyncedParams] = useState('')
  const [paramsError, setParamsError] = useState<string | null>(null)
  const [preview, setPreview] = useState<PreviewOut | null>(null)
  const [showData, setShowData] = useState(false)
  const [busy, setBusy] = useState(false)
  const [instruction, setInstruction] = useState('')
  const [draftExplanation, setDraftExplanation] = useState<string | null>(null)
  const [nameText, setNameText] = useState('')
  const [editingName, setEditingName] = useState(false)
  // The `path` field a Browse... was opened for, and its extension filter.
  const [showBrowser, setShowBrowser] = useState<{ key: string; ext: string } | null>(null)
  const [inputColumns, setInputColumns] = useState<SchemaColumn[]>([])
  const [drafting, setDrafting] = useState(false)
  const [draftElapsed, setDraftElapsed] = useState(0)
  const [metricValues, setMetricValues] = useState<Record<string, unknown>>({})
  const [dynamicDataframePorts, setDynamicDataframePorts] = useState<Set<string>>(new Set())
  const [dynamicImagePorts, setDynamicImagePorts] = useState<Set<string>>(new Set())
  const [groupBy, setGroupBy] = useState<string>('')
  const [maxWorkers, setMaxWorkers] = useState<string>('')
  const [namingBusy, setNamingBusy] = useState(false)
  const [namesExplanation, setNamesExplanation] = useState<string | null>(null)
  const instructionRef = useRef<HTMLTextAreaElement | null>(null)

  useEffect(() => {
    if (!drafting) return
    setDraftElapsed(0)
    const id = setInterval(() => setDraftElapsed((s) => s + 1), 1000)
    return () => clearInterval(id)
  }, [drafting])

  useEffect(() => {
    if (!block) {
      setInputColumns([])
      return
    }
    api
      .inputSchema(block.id)
      .then((schema) => {
        const cols = new Map<string, SchemaColumn>()
        Object.values(schema).forEach((list) => list.forEach((c) => cols.set(c.name, c)))
        setInputColumns([...cols.values()])
      })
      .catch(() => setInputColumns([]))
    // Refetch on every graph reload (App hands down a fresh `block` object
    // each time), not just when this block's own id/status changes -- an
    // upstream block turning green is what usually makes columns available,
    // and that only shows up as this block's *reference* changing.
  }, [block])

  useEffect(() => {
    if (!block || !(block.status === 'green' || block.status === 'orange')) {
      setMetricValues({})
      setDynamicDataframePorts(new Set())
      setDynamicImagePorts(new Set())
      return
    }
    // scalar_metric/model ports have a known non-viewable type; "any" ports
    // (the generic View value block) could turn out to hold any of the
    // four kinds, so probe them the same way and sort by what /value says.
    const candidates = block.outputs.filter((p) => p.type === 'scalar_metric' || p.type === 'model' || p.type === 'any')
    if (candidates.length === 0) {
      setMetricValues({})
      setDynamicDataframePorts(new Set())
      setDynamicImagePorts(new Set())
      return
    }
    let cancelled = false
    Promise.all(
      candidates.map(async (p) => {
        try {
          return { name: p.name, kind: 'value' as const, value: await api.value(block.id, p.name) }
        } catch (e) {
          const msg = (e as Error).message || ''
          if (msg.includes('is a dataframe')) return { name: p.name, kind: 'dataframe' as const }
          if (msg.includes('binary')) return { name: p.name, kind: 'image' as const }
          return { name: p.name, kind: 'error' as const }
        }
      }),
    ).then((results) => {
      if (cancelled) return
      setMetricValues(
        Object.fromEntries(results.filter((r): r is { name: string; kind: 'value'; value: unknown } => r.kind === 'value').map((r) => [r.name, r.value])),
      )
      setDynamicDataframePorts(new Set(results.filter((r) => r.kind === 'dataframe').map((r) => r.name)))
      setDynamicImagePorts(new Set(results.filter((r) => r.kind === 'image').map((r) => r.name)))
    })
    return () => {
      cancelled = true
    }
  }, [block])

  useEffect(() => {
    setParamsText(block ? JSON.stringify(block.params, null, 2) : '')
    setSyncedParams(block ? stableJson(block.params) : '')
    setParamsError(null)
    setPreview(null)
    setShowData(false)
    setDraftExplanation(null)
    setInstruction('')
    setNameText(block?.name ?? '')
    setEditingName(false)
    setShowBrowser(null)
    setDrafting(false)
    setGroupBy(block?.group_by ?? '')
    setMaxWorkers(block?.max_workers != null ? String(block.max_workers) : '')
  }, [block?.id])

  // Params changed on the server while this block stayed selected: reload
  // the text box, unless the user has edited it since it was last loaded
  // (then the notice above Run offers to discard those edits instead).
  const savedParams = block ? stableJson(block.params) : ''
  useEffect(() => {
    if (!block || savedParams === syncedParams) return
    let text: string | null = null
    try {
      text = stableJson(JSON.parse(paramsText || '{}'))
    } catch {
      // invalid JSON: an edit in progress, keep it
    }
    if (text === syncedParams) setParamsText(JSON.stringify(block.params, null, 2))
    if (text === syncedParams || text === savedParams) setSyncedParams(savedParams)
    // Only a change of the saved params should trigger this.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [savedParams])

  // Once the box matches the saved params again (edited back by hand, say),
  // later edits are based on them: no conflict until they change again.
  let textParams: string | null = null
  try {
    textParams = stableJson(JSON.parse(paramsText || '{}'))
  } catch {
    // invalid JSON: an edit in progress
  }
  useEffect(() => {
    if (block && textParams === savedParams && savedParams !== syncedParams) setSyncedParams(savedParams)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [textParams, savedParams, syncedParams])

  if (!block) {
    return (
      <div style={{ width: 340, borderLeft: '1px solid var(--mm-border)', padding: 12, color: 'var(--mm-faint)', fontSize: 12 }}>
        Select a block to inspect it.
      </div>
    )
  }

  const run = async (fn: () => Promise<unknown>) => {
    setBusy(true)
    try {
      await fn()
      onChanged()
    } catch (e) {
      host.notify((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const saveName = () => {
    setEditingName(false)
    if (nameText.trim() && nameText !== block.name) run(() => api.updateBlock(block.id, { name: nameText.trim() }))
  }

  const saveParams = () => {
    try {
      const parsed = JSON.parse(paramsText || '{}')
      setParamsError(null)
      run(() => api.updateBlock(block.id, { params: parsed }))
    } catch {
      setParamsError('invalid JSON')
    }
  }

  // Params edited here but not saved yet. A run always uses the saved
  // params, so Run saves them first (and says so) rather than silently
  // running the old ones.
  let paramsDirty: boolean
  try {
    paramsDirty = stableJson(JSON.parse(paramsText || '{}')) !== savedParams
  } catch {
    paramsDirty = true
  }
  // The user's edits are based on params that have since changed elsewhere.
  const paramsConflict = paramsDirty && savedParams !== syncedParams
  const discardParamEdits = () => {
    setParamsText(JSON.stringify(block.params, null, 2))
    setSyncedParams(savedParams)
    setParamsError(null)
  }

  const runBlock = (mode: 'run_block' | 'run_to_here') => {
    let parsed: Record<string, unknown> | null = null
    if (paramsDirty) {
      try {
        parsed = JSON.parse(paramsText || '{}')
        setParamsError(null)
      } catch {
        setParamsError('invalid JSON')
        return
      }
    }
    run(async () => {
      if (parsed) await api.updateBlock(block.id, { params: parsed })
      await guardedRun(mode, block.id, () => (mode === 'run_block' ? api.run(block.id) : api.runToHere(block.id)))
    })
  }

  const dataframePort = block.outputs.find((p) => p.type === 'dataframe' || dynamicDataframePorts.has(p.name))?.name

  // The block's form comes with it; the JSON box stays for whatever no
  // field covers.
  const formFields = block.form ? block.form.fields : []
  const showParamsJson = !block.form || block.form.fields.length === 0 || block.form.other_params.length > 0

  const viewData = () =>
    run(async () => {
      setPreview(await api.preview(block.id, { port: dataframePort, rows: 200, summary: true }))
      setShowData(true)
    })

  const applyDraft = (draft: DraftOut) => {
    if (draft.params && Object.keys(draft.params).length > 0) {
      let merged: Record<string, unknown> = draft.params
      try {
        merged = { ...JSON.parse(paramsText || '{}'), ...draft.params }
      } catch {
        // current params text isn't valid JSON -- fall back to the draft's params alone
      }
      setParamsText(JSON.stringify(merged, null, 2))
      setParamsError(null)
    }
    setDraftExplanation(draft.explanation)
  }

  const pickPath = (path: string, key = showBrowser?.key ?? 'path') => {
    setShowBrowser(null)
    let parsed: Record<string, unknown>
    let fromSaved = false
    try {
      parsed = JSON.parse(paramsText || '{}')
    } catch {
      parsed = { ...block.params }
      fromSaved = true
    }
    const merged = { ...parsed, [key]: path }
    setParamsText(JSON.stringify(merged, null, 2))
    setParamsError(null)
    // Built on the current saved params: nothing stale to write back.
    if (fromSaved) setSyncedParams(savedParams)
    // Saving the user's own edits here would write them over params that
    // changed elsewhere: leave the pick in the box, for Save or Discard.
    else if (paramsConflict) return
    run(() => api.updateBlock(block.id, { params: merged }))
  }

  const draftWithAI = () =>
    handOff
      ? askAssistant(draftParamsPrompt(block, instruction))
      : run(async () => {
          setDrafting(true)
          try {
            applyDraft(await api.draftBlock(block.id, instruction, provider ?? undefined))
          } finally {
            setDrafting(false)
          }
        })

  const suggestFix = () =>
    handOff
      ? askAssistant(fixParamsPrompt(block))
      : run(async () => {
          setDrafting(true)
          try {
            applyDraft(await api.suggestFix(block.id, undefined, provider ?? undefined))
          } finally {
            setDrafting(false)
          }
        })

  // Unlike draftWithAI/suggestFix, this applies immediately server-side
  // (see api.py's suggest_names -- names are purely descriptive, and every
  // port name is already collision-checked there) rather than filling an
  // editable draft for review, so there's nothing to apply here beyond
  // reloading and showing why it chose what it chose.
  const suggestNames = () =>
    run(async () => {
      setNamingBusy(true)
      try {
        const result = await api.suggestNames(block.id, provider ?? undefined)
        setNamesExplanation(result.explanation)
      } finally {
        setNamingBusy(false)
      }
    })

  const saveGroupBy = () => {
    const parsedWorkers = maxWorkers.trim() ? Number(maxWorkers) : null
    run(() =>
      api.updateBlock(block.id, {
        group_by: groupBy.trim() ? groupBy.trim() : null,
        max_workers: parsedWorkers != null && Number.isFinite(parsedWorkers) && parsedWorkers > 0 ? Math.floor(parsedWorkers) : null,
      }),
    )
  }

  return (
    <div style={{ width: 340, borderLeft: '1px solid var(--mm-border)', padding: 12, overflowY: 'auto', fontSize: 12 }}>
      <div style={{ display: 'flex', alignItems: 'flex-start', gap: 8 }}>
        <div style={{ flex: 1, minWidth: 0 }}>
      {editingName ? (
        <input
          autoFocus
          value={nameText}
          onChange={(e) => setNameText(e.target.value)}
          onBlur={saveName}
          onKeyDown={(e) => {
            if (e.key === 'Enter') saveName()
            if (e.key === 'Escape') {
              setNameText(block.name)
              setEditingName(false)
            }
          }}
          style={{ fontSize: 14, fontWeight: 600, width: '100%', boxSizing: 'border-box', marginBottom: 4 }}
        />
      ) : (
        <h3
          style={{ fontSize: 14, margin: '0 0 4px', cursor: 'text' }}
          title="Click to rename"
          onClick={() => setEditingName(true)}
        >
          {block.name}
        </h3>
      )}
        </div>
        {onClose && (
          <button onClick={onClose} title="Hide this panel" aria-label="Close panel">
            Close
          </button>
        )}
      </div>
      <div style={{ color: 'var(--mm-muted)', marginBottom: 8 }}>
        {block.category} &middot; {block.block_type} &middot; status:{' '}
        <strong style={block.status === 'running' ? { color: 'var(--mm-link)' } : undefined}>
          {block.status}
          {block.status === 'running' && '…'}
        </strong>
      </div>

      {block.provenance && (
        <div style={{ background: 'var(--mm-ai-bg)', color: 'var(--mm-ai-4)', padding: 8, borderRadius: 6, marginBottom: 8 }}>
          {block.provenance.source === 'agent' ? (
            <>
              <strong>Built by AI</strong> in build {block.provenance.build_id}
              {block.provenance.at && ` on ${new Date(block.provenance.at).toLocaleString()}`}
              {block.provenance.plan_step && ` (plan step ${block.provenance.plan_step})`}.
              {block.provenance.goal && <div style={{ marginTop: 2 }}>Goal: {block.provenance.goal}</div>}
              <div style={{ marginTop: 2, color: 'var(--mm-ai-2)' }}>
                Plan LLM {block.provenance.plan_llm} · build LLM {block.provenance.build_llm}
              </div>
              {block.provenance.modified_by_user && <div style={{ marginTop: 2 }}>Changed by a person since.</div>}
            </>
          ) : (
            <strong>Changed by AI builds:</strong>
          )}
          {(block.provenance.changes ?? []).map((c, i) => (
            <div key={i} style={{ marginTop: 2 }}>
              {new Date(c.at).toLocaleString()}: {c.change} <span style={{ color: 'var(--mm-ai-2)' }}>({c.build_id})</span>
            </div>
          ))}
        </div>
      )}

      <DefinitionBanner
        block={block}
        onOpenUpdate={() => onOpenUpdate(block)}
        onFixWithAI={() => onFixWithAI(block)}
        onOpenInLibrary={onOpenInLibrary}
      />

      {block.status === 'orange' && block.stale_reason && (
        <div style={{ background: 'var(--mm-warn-bg)', color: 'var(--mm-warn)', padding: 8, borderRadius: 6, marginBottom: 8 }}>
          <strong>Stale:</strong> {block.stale_reason}. The output below is from the last run, not the current
          settings.
        </div>
      )}

      {block.last_error && (
        <div style={{ background: 'var(--mm-error-bg)', color: 'var(--mm-error)', padding: 8, borderRadius: 6, marginBottom: 8 }}>
          {block.last_error}
        </div>
      )}
      <MemoryAdvice block={block} run={run} />

      {paramsDirty && (
        <div style={{ background: 'var(--mm-warn-bg)', color: 'var(--mm-warn)', padding: '4px 8px', borderRadius: 6, marginBottom: 6 }}>
          {paramsConflict
            ? 'The params were changed elsewhere (undo, the assistant, an AI build) after you started editing. Saving or running would overwrite that change with your edits.'
            : 'Params have unsaved edits. A run uses the saved params, so Run saves them first.'}
          {paramsConflict && (
            <button onClick={discardParamEdits} style={{ marginLeft: 6, fontSize: 11 }}>
              Discard my edits
            </button>
          )}
        </div>
      )}
      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 12 }}>
        <button
          disabled={busy || block.status === 'running'}
          onClick={() => runBlock('run_block')}
          title={paramsDirty ? 'Save the edited params, then run this block' : 'Run this block with its saved params'}
        >
          {paramsDirty ? 'Save & run' : 'Run'}
        </button>
        <button
          disabled={busy || block.status === 'running'}
          onClick={() => runBlock('run_to_here')}
          title={paramsDirty ? 'Save the edited params, then run everything up to and including this block' : 'Run everything up to and including this block'}
        >
          {paramsDirty ? 'Save & run to here' : 'Run to here'}
        </button>
        {paramsDirty && (
          <button disabled={busy} onClick={saveParams} title="Save the edited params without running">
            Save
          </button>
        )}
        {block.status === 'running' && (
          <button
            onClick={() => run(() => api.cancelRun())}
            style={{ color: 'var(--mm-error)', borderColor: 'var(--mm-error-border)' }}
          >
            Stop
          </button>
        )}
        {block.block_type === 'input' && (
          <>
            <button disabled={busy || block.status === 'running'} onClick={() => run(() => api.refresh(block.id))}>
              Refresh
            </button>
            <button
              disabled={busy}
              onClick={() =>
                run(async () => {
                  const { changed } = await api.checkChanges(block.id)
                  host.notify(changed ? 'Source has changed since last read.' : 'No change detected.', 'info')
                })
              }
            >
              Check for changes
            </button>
          </>
        )}
        {(block.status === 'green' || block.status === 'orange') && dataframePort && (
          <button disabled={busy} onClick={viewData}>
            View data
          </button>
        )}
        <button
          disabled={busy}
          onClick={async () => {
            if (await host.confirm(`Delete block "${block.name}"? Its wires go with it. This can't be undone.`)) {
              run(() => api.deleteBlock(block.id))
            }
          }}
          style={{ marginLeft: 'auto', color: 'var(--mm-error)', borderColor: 'var(--mm-error-border)' }}
        >
          Delete block
        </button>
      </div>

      {(block.status === 'green' || block.status === 'orange') &&
        block.outputs
          .filter((p) => p.type === 'image' || dynamicImagePorts.has(p.name))
          .map((p) => (
            <div key={p.name} style={{ marginBottom: 12 }}>
              <img
                src={api.imageUrl(block.id, p.name, block.last_attempt_at)}
                alt={`${block.name} (${p.name})`}
                style={{ maxWidth: '100%', border: '1px solid var(--mm-border)', borderRadius: 6 }}
              />
            </div>
          ))}

      {Object.entries(metricValues).map(([name, value]) => (
        <MetricView key={name} name={name} value={value} view={block.output_views?.[name]} />
      ))}

      {block.category !== 'display_table' && (
        <div style={{ marginBottom: 12 }}>
          <div style={{ fontWeight: 600, marginBottom: 4 }}>Params</div>
          {formFields.length > 0 && (
            <ParamsForm
              spec={formFields}
              paramsText={paramsText}
              setParamsText={setParamsText}
              columns={inputColumns}
              disabled={busy}
              onBrowse={(key, ext) => {
                // A native picker where the host has one (VS Code), else the in-app browser.
                if (host.pickPath) host.pickPath({ ext: ext || undefined }).then((path) => path && pickPath(path, key))
                else setShowBrowser({ key, ext })
              }}
            />
          )}
          {showParamsJson && (
            <>
              {formFields.length > 0 && (
                <div style={{ color: 'var(--mm-faint)', margin: '8px 0 2px' }}>
                  {block.form ? `Other params (JSON): ${block.form.other_params.join(', ')}` : 'Other params (JSON)'}
                </div>
              )}
              <textarea
                value={paramsText}
                onChange={(e) => setParamsText(e.target.value)}
                rows={8}
                style={{ width: '100%', fontFamily: 'monospace', fontSize: 11, boxSizing: 'border-box' }}
              />
            </>
          )}
          {paramsError && <div style={{ color: 'var(--mm-error)' }}>{paramsError}</div>}
          <div style={{ display: 'flex', gap: 6, marginTop: 4 }}>
            <button disabled={busy} onClick={saveParams}>
              Save params
            </button>
            <button disabled={busy || block.status === 'running'} onClick={() => runBlock('run_block')} title="Save params, then run this block">
              Save &amp; run
            </button>
          </div>
        </div>
      )}

      {block.inputs.some((p) => p.type === 'dataframe') && (
        <div style={{ marginBottom: 12 }}>
          <div style={{ fontWeight: 600, marginBottom: 4 }}>Group by</div>
          <div style={{ color: 'var(--mm-faint)', marginBottom: 4 }}>
            Run this block once per distinct value of a column instead of once overall (e.g. Gini per region) --
            each group runs in its own isolated process, up to "Max parallel" at a time.
          </div>
          <div style={{ display: 'flex', gap: 6 }}>
            <select
              value={groupBy}
              onChange={(e) => setGroupBy(e.target.value)}
              disabled={busy}
              style={{ flex: 1, fontSize: 11 }}
            >
              <option value="">(none -- run once)</option>
              {inputColumns.map((c) => (
                <option key={c.name} value={c.name}>
                  {c.name}
                </option>
              ))}
              {groupBy && !inputColumns.some((c) => c.name === groupBy) && <option value={groupBy}>{groupBy}</option>}
            </select>
            {groupBy && (
              <input
                type="number"
                min={1}
                value={maxWorkers}
                onChange={(e) => setMaxWorkers(e.target.value)}
                placeholder="max parallel"
                title="Max concurrent group workers (default: a small fixed number)"
                style={{ width: 90, fontSize: 11 }}
              />
            )}
          </div>
          <button disabled={busy} onClick={saveGroupBy} style={{ marginTop: 4 }}>
            Save group by
          </button>
        </div>
      )}

      {has('ai_drafting') && (
      <div style={{ marginBottom: 12, background: 'var(--brand-light)', border: '1px solid var(--brand-border)', borderRadius: 6, padding: 8 }}>
        <div style={{ fontWeight: 600, marginBottom: 4 }}>
          Draft with AI
          {handOff ? (
            <span style={{ fontWeight: 400, color: 'var(--mm-faint)' }}> (via your chat assistant)</span>
          ) : (
            provider && <span style={{ fontWeight: 400, color: 'var(--mm-faint)' }}> (via {provider})</span>
          )}
        </div>
        <textarea
          ref={instructionRef}
          value={instruction}
          onChange={(e) => setInstruction(e.target.value)}
          rows={3}
          placeholder={"Describe what to set, e.g. \"only keep rows where credit_score > 700\"..."}
          style={{ width: '100%', fontSize: 11, boxSizing: 'border-box' }}
        />
        <div style={{ display: 'flex', gap: 6, marginTop: 4 }}>
          <button disabled={busy || !instruction.trim()} onClick={draftWithAI}>
            Draft
          </button>
          {block.status === 'red' && (
            <button disabled={busy} onClick={suggestFix}>
              Suggest fix
            </button>
          )}
          {!handOff && (
            <button
              disabled={busy || namingBusy}
              onClick={suggestNames}
              title="Propose a better display name for this block and a name for each of its output ports, from its category and (once it's been run) its actual output columns. Applied immediately -- purely descriptive, and collision-checked against every other port name already in this graph."
            >
              {namingBusy ? 'Naming…' : 'Suggest names'}
            </button>
          )}
        </div>
        {handOff && (
          <div style={{ color: 'var(--mm-faint)', marginTop: 4 }}>
            No AI provider is set up for the canvas ({handOff}): Draft and Suggest fix go to your editor&apos;s chat assistant, which sets the
            params with the Model-Maker tools. Or set up a provider in Settings.
          </div>
        )}
        {namesExplanation && <div style={{ marginTop: 6, color: 'var(--brand-dark)' }}>{namesExplanation}</div>}
        {drafting && (
          <div style={{ marginTop: 6, color: 'var(--brand-dark)' }}>
            {draftElapsed < 5
              ? `Asking ${provider ?? 'the LLM provider'}...`
              : provider === 'claude_cli'
                ? `Still waiting on the local claude CLI (${draftElapsed}s)... it can take a while, or hang if the configured model isn't available on your plan.`
                : `Still waiting (${draftElapsed}s)...`}
          </div>
        )}
        <div style={{ color: 'var(--mm-faint)', marginTop: 4 }}>
          AI chooses values for this block's params here. To change its code, use the block library
          {block.definition_info?.source === 'library' ? ' (Fix / Edit with AI)' : ' (Duplicate to library)'}.
        </div>
        {draftExplanation && (
          <div style={{ marginTop: 6, color: 'var(--brand-dark)' }}>
            {draftExplanation}
            <div style={{ color: 'var(--mm-faint)', marginTop: 2 }}>Draft filled into Params above -- review, then Save params to apply.</div>
          </div>
        )}
      </div>
      )}

      {block.source && (
        <div style={{ marginBottom: 12 }}>
          <div style={{ fontWeight: 600, marginBottom: 4 }}>Code</div>
          <CodeEditor value={block.source} readOnly />
          <div style={{ color: 'var(--mm-faint)', marginTop: 2 }}>
            {block.definition_info?.source === 'library'
              ? "This block's own copy of its library code. Edit it in the library, then Update the block."
              : 'Built-in code -- configure this block via its params above, or duplicate it to your library to change it.'}
          </div>
        </div>
      )}

      {showData && preview && (
        <DataModal
          blockName={block.name}
          blockId={block.id}
          preview={preview}
          onClose={() => setShowData(false)}
          onChanged={onChanged}
        />
      )}

      {showBrowser && <FileBrowser ext={showBrowser.ext || undefined} onPick={(path) => pickPath(path)} onClose={() => setShowBrowser(null)} />}
    </div>
  )
}

// Where a placed block's code comes from, and the actions that follow from
// it: a library block shows its file and version and offers Update when
// the library has moved on (and Fix with AI when it's red); a built-in an
// upgrade changed since the model was saved offers Accept.
function DefinitionBanner({
  block,
  onOpenUpdate,
  onFixWithAI,
  onOpenInLibrary,
}: {
  block: BlockOut
  onOpenUpdate: () => void
  onFixWithAI: () => void
  onOpenInLibrary: (file: string | null, id: string) => void
}) {
  const info = block.definition_info
  if (!info) return null
  if (info.source === 'builtin') {
    if (!info.changed_since_saved) return null
    return (
      <div style={{ background: 'var(--mm-warn-bg)', color: 'var(--mm-warn)', padding: 8, borderRadius: 6, marginBottom: 8 }}>
        <strong>Built-in changed since this model was saved.</strong> It runs the installed version.{' '}
        <button style={{ fontSize: 11 }} onClick={onOpenUpdate}>
          Review &amp; accept
        </button>
      </div>
    )
  }
  return (
    <div style={{ background: 'var(--brand-light)', border: '1px solid var(--brand-border)', padding: 8, borderRadius: 6, marginBottom: 8 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
        <span style={{ fontSize: 10, fontWeight: 600, color: 'var(--brand)' }}>LIB</span>
        <span>
          From library:{' '}
          {info.in_library && info.file && has('custom_blocks') ? (
            <button
              style={{ fontSize: 11, padding: '0 4px', fontFamily: 'monospace' }}
              onClick={() => onOpenInLibrary(info.file, block.category)}
            >
              {info.file}
            </button>
          ) : (
            <em>not in your library</em>
          )}{' '}
          v{info.version}
        </span>
        {info.update_available && has('custom_blocks') && (
          <button className="brand-primary" style={{ fontSize: 11, padding: '2px 10px' }} onClick={onOpenUpdate}>
            Update to v{info.latest_version}
          </button>
        )}
        {block.status === 'red' && has('custom_blocks') && has('ai_drafting') && (
          <button style={{ fontSize: 11 }} onClick={onFixWithAI}>
            ✦ Fix with AI
          </button>
        )}
      </div>
      {!info.in_library && (
        <div style={{ color: 'var(--mm-muted)', marginTop: 2 }}>
          It runs its own embedded copy, so the model still works; its library file was moved or deleted.
        </div>
      )}
    </div>
  )
}

// JSON with object keys sorted, so params compare equal whatever order the
// form or the JSON box wrote their keys in.
function stableJson(v: unknown): string {
  return JSON.stringify(v, (_k, x) =>
    x && typeof x === 'object' && !Array.isArray(x) ? Object.fromEntries(Object.entries(x as Record<string, unknown>).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))) : x,
  )
}
