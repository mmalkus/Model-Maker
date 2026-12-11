import { useEffect, useState } from 'react'
import { api, type MemorySettingsOut } from './api'

// Settings > Memory: how big one block's output may get before the run
// stops it (modelmaker/memory_settings.py, run_worker.collect_limit).
// Kept per user on this machine, not per project.

function gb(n: number | null): string {
  if (n == null) return '?'
  return n >= 1024 ** 3 ? `${(n / 1024 ** 3).toFixed(1)} GB` : `${Math.round(n / 1024 ** 2)} MB`
}

const fieldStyle = { width: 56, fontSize: 12 }

export function MemorySettings() {
  const [s, setS] = useState<MemorySettingsOut | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [freePct, setFreePct] = useState('')
  const [totalPct, setTotalPct] = useState('')
  const [limitMb, setLimitMb] = useState('')
  const [cachePct, setCachePct] = useState('')
  const [warm, setWarm] = useState('')

  const show = (out: MemorySettingsOut) => {
    setS(out)
    setFreePct(String(out.free_pct))
    setTotalPct(String(out.total_pct))
    setLimitMb(out.limit_mb == null ? '' : String(out.limit_mb))
    setCachePct(String(out.cache_pct))
    setWarm(String(out.warm_workers))
  }

  useEffect(() => {
    api.memorySettings().then(show, (e) => setError((e as Error).message))
  }, [])

  const save = async (body: Parameters<typeof api.updateMemorySettings>[0]) => {
    setError(null)
    try {
      show(await api.updateMemorySettings(body))
    } catch (e) {
      setError((e as Error).message)
    }
  }

  const saveWarm = () => {
    const n = Number(warm)
    if (warm.trim() === '' || !Number.isInteger(n) || n < 0 || n > 16) {
      setError('Spare workers: a whole number from 0 to 16.')
      return
    }
    if (s && n !== s.warm_workers) save({ warm_workers: n })
  }

  const savePct = (key: 'free_pct' | 'total_pct' | 'cache_pct', text: string) => {
    const n = Number(text)
    if (text.trim() === '' || !Number.isFinite(n) || n < 0 || n > 100) {
      setError('A percentage from 0 to 100.')
      return
    }
    if (s && n !== s[key]) save({ [key]: n })
  }

  const fixed = s?.limit_mb != null

  return (
    <div style={{ borderTop: '1px solid var(--mm-border)', marginTop: 10, paddingTop: 8, fontSize: 12 }}>
      <div style={{ fontWeight: 600, marginBottom: 4 }}>Memory</div>
      <div style={{ color: 'var(--mm-muted)', marginBottom: 6 }}>
        How much memory Model-Maker may use. Saved for you on this computer, for every project.
      </div>
      <div style={{ color: 'var(--mm-muted)', marginBottom: 6 }}>
        <strong>One block's output</strong> may get this big before the run stops it, so it can't run the computer
        out of memory.
      </div>
      {!s ? (
        <div style={{ color: 'var(--mm-faint)' }}>{error ?? 'Loading...'}</div>
      ) : (
        <>
          <label style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 4 }}>
            <input
              type="checkbox"
              checked={!fixed}
              onChange={(e) => save(e.target.checked ? { fixed: false } : { limit_mb: Math.round((s.limit_bytes ?? 0) / 1024 ** 2) })}
            />
            Work it out from this computer's memory
          </label>
          {!fixed ? (
            <div style={{ paddingLeft: 20 }}>
              <label style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 4 }}>
                <span style={{ whiteSpace: 'nowrap' }}>Up to</span>
                <input
                  type="number"
                  min={0}
                  max={100}
                  value={totalPct}
                  onChange={(e) => setTotalPct(e.target.value)}
                  onBlur={() => savePct('total_pct', totalPct)}
                  onKeyDown={(e) => e.key === 'Enter' && savePct('total_pct', totalPct)}
                  style={fieldStyle}
                />
                % of installed memory ({gb(s.total_bytes)})
              </label>
              <div style={{ color: 'var(--mm-faint)', marginBottom: 6 }}>
                Windows/Linux move idle programs to swap to make room. Never more than {s.commit_pct}% of what the
                computer can still hand out, swap included ({gb(s.commit_free_bytes)} now). 0 = only count free memory.
              </div>
              <label style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 4 }}>
                <span style={{ whiteSpace: 'nowrap' }}>At least</span>
                <input
                  type="number"
                  min={0}
                  max={100}
                  value={freePct}
                  onChange={(e) => setFreePct(e.target.value)}
                  onBlur={() => savePct('free_pct', freePct)}
                  onKeyDown={(e) => e.key === 'Enter' && savePct('free_pct', freePct)}
                  style={fieldStyle}
                />
                % of free memory ({gb(s.free_bytes)} now)
              </label>
            </div>
          ) : (
            <label style={{ display: 'flex', alignItems: 'center', gap: 6, paddingLeft: 20, marginBottom: 4 }}>
              Fixed limit
              <input
                type="number"
                min={0}
                value={limitMb}
                onChange={(e) => setLimitMb(e.target.value)}
                onBlur={() => {
                  const n = Number(limitMb)
                  if (limitMb.trim() === '' || !Number.isInteger(n) || n < 0) setError('Whole MB, 0 or more.')
                  else if (n !== s.limit_mb) save({ limit_mb: n })
                }}
                style={{ ...fieldStyle, width: 80 }}
              />
              MB (0 = no limit)
            </label>
          )}
          <div style={{ marginTop: 6, color: 'var(--mm-muted)' }}>
            {s.env_override ? (
              <>
                Overridden by <code>{s.env_override}</code>, set where Model-Maker started.
              </>
            ) : s.limit_bytes == null ? (
              'No limit now.'
            ) : (
              <>
                A block starting now may use <strong>{gb(s.limit_bytes)}</strong> ({s.limit_basis}).
              </>
            )}
          </div>
          <div style={{ borderTop: '1px dashed var(--mm-border)', marginTop: 8, paddingTop: 6 }}>
            <label style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 2 }}>
              <span style={{ whiteSpace: 'nowrap' }}>Keep results in memory up to</span>
              <input
                type="number"
                min={0}
                max={100}
                value={cachePct}
                disabled={Boolean(s.cache_env)}
                onChange={(e) => setCachePct(e.target.value)}
                onBlur={() => savePct('cache_pct', cachePct)}
                onKeyDown={(e) => e.key === 'Enter' && savePct('cache_pct', cachePct)}
                style={fieldStyle}
              />
              %
            </label>
            <div style={{ color: 'var(--mm-faint)', marginBottom: 6 }}>
              {s.cache_env
                ? `Set by ${s.cache_env} where Model-Maker started.`
                : `of installed memory (${s.cache_bytes == null ? 'no limit' : gb(s.cache_bytes) + ' now'}). Finished blocks' results past this move to disk, so they don't have to be re-run. 0 = no limit.`}
            </div>
            <label style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 2 }}>
              Spare workers
              <input
                type="number"
                min={0}
                max={16}
                value={warm}
                disabled={Boolean(s.warm_workers_env)}
                onChange={(e) => setWarm(e.target.value)}
                onBlur={saveWarm}
                onKeyDown={(e) => e.key === 'Enter' && saveWarm()}
                style={fieldStyle}
              />
            </label>
            <div style={{ color: 'var(--mm-faint)' }}>
              {s.warm_workers_env
                ? `Set by ${s.warm_workers_env} where Model-Maker started.`
                : `Python processes kept started so a block runs at once; each takes some memory. 0 = start one per run.${s.warm_workers !== s.warm_workers_now ? ` Takes effect when Model-Maker next starts (${s.warm_workers_now} now).` : ''}`}
            </div>
          </div>
          {error && <div style={{ color: 'var(--mm-danger, #c0392b)', marginTop: 4 }}>{error}</div>}
        </>
      )}
    </div>
  )
}
