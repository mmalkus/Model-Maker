import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react'
import type { OutputView, ViewChart, ViewFormat } from './types'

// Structured view of a JSON-shaped block output (scalar_metric, model, or
// whatever a "View value" block's "any" port held).
//
// A block can declare a `view` on the output port (see docs/block-authoring.md):
// headline numbers, number formats per key, status columns shown as
// pills, charts of a list of records, keys to hide. Whatever the view
// doesn't cover -- and every output of a block without one -- is laid out
// by its shape:
//
//   scalars                 -> key/value rows
//   {name: number, ...}     -> key/value rows with a signed bar (coefficients)
//   [{...}, {...}]          -> a table, one column per key (buckets, rows)
//   {name: {...}, ...}      -> a table, one row per name (statistics)
//   [[n, ...], ...]         -> a shaded grid, labelled by a sibling list of
//                              the same length (correlation + features)
//   [a, b, c]               -> an inline list
//   anything else           -> a collapsible section, recursively
//
// "Raw JSON" keeps the exact value one click away; "Expand" opens it wide.

type Json = null | boolean | number | string | Json[] | { [k: string]: Json }
type Obj = { [k: string]: Json }
type Scalar = null | boolean | number | string

const MAX_ROWS = 25
const MAX_LIST = 30
const SERIES = ['var(--mm-series-1)', 'var(--mm-series-2)', 'var(--mm-series-3)', 'var(--mm-series-4)']

const isObj = (v: unknown): v is Obj => typeof v === 'object' && v !== null && !Array.isArray(v)
const isScalar = (v: unknown): v is Scalar => v === null || ['boolean', 'number', 'string'].includes(typeof v)
const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)
const isFlatRecord = (v: unknown): v is Obj => isObj(v) && Object.values(v).every(isScalar)
const isRecordList = (v: unknown): v is Obj[] => Array.isArray(v) && v.length > 0 && v.every(isFlatRecord)
const isScalarList = (v: unknown): v is Scalar[] => Array.isArray(v) && v.every(isScalar)
const isMatrix = (v: unknown): v is (number | null)[][] =>
  Array.isArray(v) &&
  v.length > 0 &&
  v.every((r) => Array.isArray(r) && r.length > 0 && r.every((x) => x === null || isNum(x))) &&
  v.some((r) => (r as unknown[]).some(isNum))
// {a: {x, y}, b: {x, y}}: a table keyed by name. Needs 2+ entries sharing a
// key, so a lone nested dict (a "portfolio" summary) stays its own section.
const isRecordMap = (v: unknown): v is Record<string, Obj> => {
  if (!isObj(v)) return false
  const vals = Object.values(v)
  if (vals.length < 2 || !vals.every((x) => isFlatRecord(x) && Object.keys(x).length > 0)) return false
  const first = new Set(Object.keys(vals[0] as Obj))
  return vals.every((x) => Object.keys(x as Obj).some((k) => first.has(k)))
}
const isNumberMap = (v: unknown): v is Record<string, number> => isObj(v) && Object.keys(v).length > 1 && Object.values(v).every(isNum)

// Loops, not Math.max(...xs): spreading a big array (a 400-feature
// correlation matrix, a ROC curve with 200k points) passes the engine's
// argument limit and throws a RangeError.
const maxOf = (xs: Iterable<number>, init = -Infinity) => {
  let m = init
  for (const x of xs) if (x > m) m = x
  return m
}
const minOf = (xs: Iterable<number>, init = Infinity) => {
  let m = init
  for (const x of xs) if (x < m) m = x
  return m
}

const humanize = (k: string) => k.replace(/_/g, ' ')
const group = (s: string) => s.replace(/\B(?=(\d{3})+(?!\d))/g, ' ')

function formatNumber(n: number, format?: ViewFormat): string {
  const a = Math.abs(n)
  switch (format) {
    case 'percent': {
      const p = n * 100
      if (p === 0) return '0%'
      return (Math.abs(p) < 0.1 ? Number(p.toPrecision(2)).toString() : p.toFixed(Math.abs(p) < 10 ? 2 : 1)) + '%'
    }
    case 'p_value':
      return a !== 0 && a < 1e-4 ? n.toExponential(1) : n.toFixed(4)
    case 'integer':
      return group(Math.round(n).toString())
    case 'compact':
      return new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 1 }).format(n)
  }
  if (Number.isInteger(n)) return a >= 1e15 ? n.toExponential(3) : (n < 0 ? '-' : '') + group(String(a))
  // Tiny p-values and huge sums used to collapse to "0.0000" / a wall of digits.
  if (a !== 0 && (a < 1e-4 || a >= 1e9)) return n.toExponential(3)
  if (a >= 1000) return group(n.toFixed(2))
  return String(Number(n.toPrecision(4)))
}

function formatScalar(v: unknown, format?: ViewFormat): string {
  if (isNum(v)) return formatNumber(v, format)
  if (typeof v === 'number') return String(v) // NaN / Infinity
  if (v === null || v === undefined) return '—'
  if (typeof v === 'boolean') return v ? 'yes' : 'no'
  if (typeof v === 'object') return JSON.stringify(v)
  return String(v)
}

// ---- status pills ----------------------------------------------------------

type Tone = 'ok' | 'warn' | 'bad' | 'neutral'
const TONES: Record<string, Tone> = {
  green: 'ok', pass: 'ok', passed: 'ok', ok: 'ok', good: 'ok', yes: 'ok', true: 'ok',
  amber: 'warn', yellow: 'warn', orange: 'warn', warn: 'warn', warning: 'warn', medium: 'warn', weak: 'warn',
  red: 'bad', fail: 'bad', failed: 'bad', bad: 'bad', no: 'bad', false: 'bad', suspicious: 'bad', useless: 'bad',
  strong: 'ok',
}
const TONE_STYLE: Record<Tone, { fg: string; bg: string; border: string; icon: string }> = {
  ok: { fg: 'var(--mm-ok)', bg: 'var(--mm-ok-bg)', border: 'var(--mm-ok-border)', icon: '✓' },
  warn: { fg: 'var(--mm-warn)', bg: 'var(--mm-warn-bg)', border: 'var(--mm-warn-border)', icon: '!' },
  bad: { fg: 'var(--mm-error)', bg: 'var(--mm-error-bg)', border: 'var(--mm-error-border)', icon: '✕' },
  neutral: { fg: 'var(--mm-fg-3)', bg: 'var(--mm-bg-subtle)', border: 'var(--mm-border)', icon: '' },
}
const toneOf = (v: unknown): Tone => TONES[String(v).toLowerCase()] ?? 'neutral'

function StatusPill({ v }: { v: unknown }) {
  const t = TONE_STYLE[toneOf(v)]
  return (
    <span
      style={{
        display: 'inline-flex',
        alignItems: 'center',
        gap: 3,
        fontSize: 10,
        fontWeight: 600,
        padding: '0 6px',
        borderRadius: 8,
        color: t.fg,
        background: t.bg,
        border: `1px solid ${t.border}`,
        whiteSpace: 'nowrap',
      }}
    >
      {t.icon && <span aria-hidden>{t.icon}</span>}
      {formatScalar(v)}
    </span>
  )
}

// The view, resolved once: how to show the value under a given key.
interface Ctx {
  formats: Record<string, ViewFormat>
  status: Set<string>
}
const NO_VIEW: Ctx = { formats: {}, status: new Set() }

function Value({ k, v, ctx }: { k?: string; v: unknown; ctx: Ctx }) {
  if (k && ctx.status.has(k) && v !== null && v !== undefined) return <StatusPill v={v} />
  return <>{formatScalar(v, k ? ctx.formats[k] : undefined)}</>
}

// ---- tables ----------------------------------------------------------------

const tableStyle: CSSProperties = { fontSize: 11, borderCollapse: 'collapse', width: '100%' }
const thStyle: CSSProperties = {
  textAlign: 'left',
  padding: '3px 6px',
  borderBottom: '1px solid var(--mm-border)',
  color: 'var(--mm-muted)',
  fontWeight: 600,
  whiteSpace: 'nowrap',
  position: 'sticky',
  top: 0,
  background: 'var(--mm-bg)',
}
const tdStyle: CSSProperties = { padding: '2px 6px', borderBottom: '1px solid var(--mm-border-2)', verticalAlign: 'top' }
const numTd: CSSProperties = { ...tdStyle, textAlign: 'right', fontVariantNumeric: 'tabular-nums', whiteSpace: 'nowrap' }
const keyTd: CSSProperties = { ...tdStyle, color: 'var(--mm-muted)', whiteSpace: 'nowrap', paddingLeft: 0 }
const scrollBox = (wide: boolean): CSSProperties => ({
  overflowX: 'auto',
  maxHeight: wide ? 'none' : 320,
  overflowY: 'auto',
  border: '1px solid var(--mm-border)',
  borderRadius: 6,
})

function Cell({ k, v, ctx }: { k: string; v: unknown; ctx: Ctx }) {
  return (
    <td style={isNum(v) && !ctx.status.has(k) ? numTd : tdStyle} title={isNum(v) ? String(v) : undefined}>
      <Value k={k} v={v} ctx={ctx} />
    </td>
  )
}

function KeyValueRows({ entries, ctx }: { entries: [string, Json][]; ctx: Ctx }) {
  return (
    <table style={{ ...tableStyle, width: 'auto', minWidth: '60%' }}>
      <tbody>
        {entries.map(([k, v]) => (
          <tr key={k}>
            <td style={keyTd}>{humanize(k)}</td>
            <td style={{ ...tdStyle, fontVariantNumeric: 'tabular-nums', fontWeight: isNum(v) ? 600 : undefined }} title={isNum(v) ? String(v) : undefined}>
              <Value k={k} v={v} ctx={ctx} />
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

// Signed horizontal bars scaled to the largest magnitude: the size and sign
// of coefficients at a glance.
function NumberBars({ map, ctx }: { map: Record<string, number>; ctx: Ctx }) {
  const entries = Object.entries(map)
  const max = maxOf(entries.map(([, v]) => Math.abs(v)), 0) || 1
  const anyNeg = entries.some(([, v]) => v < 0)
  return (
    <table style={tableStyle}>
      <tbody>
        {entries.map(([k, v]) => {
          const w = (Math.abs(v) / max) * (anyNeg ? 50 : 100)
          const left = anyNeg ? (v < 0 ? 50 - w : 50) : 0
          return (
            <tr key={k}>
              <td style={{ ...keyTd, maxWidth: 160, overflow: 'hidden', textOverflow: 'ellipsis' }} title={k}>
                {k}
              </td>
              <td style={{ ...tdStyle, width: '45%', padding: '2px 4px' }}>
                <div style={{ position: 'relative', height: 10 }}>
                  {anyNeg && <div style={{ position: 'absolute', left: '50%', top: -1, bottom: -1, width: 1, background: 'var(--mm-border-strong)' }} />}
                  <div
                    style={{
                      position: 'absolute',
                      left: `${left}%`,
                      width: `${w}%`,
                      top: 1,
                      bottom: 1,
                      borderRadius: 2,
                      background: v < 0 ? 'var(--mm-series-2)' : 'var(--mm-series-1)',
                    }}
                  />
                </div>
              </td>
              <Cell k={k} v={v} ctx={ctx} />
            </tr>
          )
        })}
      </tbody>
    </table>
  )
}

function RecordTable({ rows, index, ctx, wide }: { rows: Obj[]; index?: string[]; ctx: Ctx; wide: boolean }) {
  const [all, setAll] = useState(false)
  const cols: string[] = []
  rows.forEach((r) => Object.keys(r).forEach((k) => cols.includes(k) || cols.push(k)))
  // Status columns right after the first (the row's name): in a narrow
  // panel they'd otherwise be the ones scrolled out of sight.
  const status = cols.filter((c, i) => i > 0 && ctx.status.has(c))
  if (status.length) cols.splice(0, cols.length, cols[0], ...status, ...cols.slice(1).filter((c) => !status.includes(c)))
  const shown = all || wide ? rows : rows.slice(0, MAX_ROWS)
  return (
    <>
      <div style={scrollBox(wide)}>
        <table style={tableStyle}>
          <thead>
            <tr>
              {index && <th style={thStyle} />}
              {cols.map((c) => (
                <th key={c} style={{ ...thStyle, textAlign: !ctx.status.has(c) && rows.some((r) => isNum(r[c])) ? 'right' : 'left' }}>
                  {humanize(c)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {shown.map((r, i) => (
              <tr key={i}>
                {index && <td style={{ ...tdStyle, color: 'var(--mm-muted)', whiteSpace: 'nowrap' }}>{index[i]}</td>}
                {cols.map((c) => (
                  <Cell key={c} k={c} v={r[c]} ctx={ctx} />
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {shown.length < rows.length && (
        <button onClick={() => setAll(true)} style={{ fontSize: 11, marginTop: 4 }}>
          Show all {rows.length} rows
        </button>
      )}
    </>
  )
}

// Numeric grid shaded by value (blue positive, orange negative), scaled to
// the largest magnitude: correlations, transition matrices.
function MatrixGrid({ m, labels }: { m: (number | null)[][]; labels?: string[] }) {
  let max = 0
  for (const row of m) for (const x of row) if (isNum(x) && Math.abs(x) > max) max = Math.abs(x)
  max ||= 1
  const cols = maxOf(m.map((r) => r.length), 0)
  return (
    <div style={scrollBox(false)}>
      <table style={{ ...tableStyle, width: 'auto' }}>
        {labels && (
          <thead>
            <tr>
              <th style={thStyle} />
              {Array.from({ length: cols }, (_, j) => (
                <th key={j} style={{ ...thStyle, textAlign: 'right', maxWidth: 70, overflow: 'hidden', textOverflow: 'ellipsis' }} title={labels[j]}>
                  {labels[j]}
                </th>
              ))}
            </tr>
          </thead>
        )}
        <tbody>
          {m.map((row, i) => (
            <tr key={i}>
              {labels && (
                <td style={{ ...tdStyle, color: 'var(--mm-muted)', whiteSpace: 'nowrap' }} title={labels[i]}>
                  {labels[i]}
                </td>
              )}
              {row.map((x, j) => {
                const pct = isNum(x) ? Math.round((Math.abs(x) / max) * 45) : 0
                const hue = isNum(x) && x < 0 ? 'var(--mm-series-2)' : 'var(--mm-series-1)'
                return (
                  <td key={j} style={{ ...numTd, background: pct ? `color-mix(in srgb, ${hue} ${pct}%, transparent)` : undefined }} title={String(x)}>
                    {formatScalar(x)}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function InlineList({ items }: { items: Scalar[] }) {
  const [all, setAll] = useState(false)
  if (items.length === 0) return <span style={{ color: 'var(--mm-faint)' }}>(empty)</span>
  const shown = all ? items : items.slice(0, MAX_LIST)
  return (
    <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
      {shown.map((x, i) => (
        <span key={i} style={{ fontSize: 11, padding: '1px 6px', borderRadius: 4, background: 'var(--mm-bg-subtle)', border: '1px solid var(--mm-border)' }}>
          {formatScalar(x)}
        </span>
      ))}
      {shown.length < items.length && (
        <button onClick={() => setAll(true)} style={{ fontSize: 11 }}>
          +{items.length - shown.length} more
        </button>
      )}
    </div>
  )
}

function Section({ title, count, children }: { title: string; count?: number; children: ReactNode }) {
  return (
    <details open style={{ marginTop: 8 }}>
      <summary style={{ cursor: 'pointer', fontWeight: 600, fontSize: 11, color: 'var(--mm-fg-3)', marginBottom: 4 }}>
        {humanize(title)}
        {count != null && <span style={{ color: 'var(--mm-faint)', fontWeight: 400 }}> ({count})</span>}
      </summary>
      {children}
    </details>
  )
}

// A list of strings beside a matrix, of the same length, labels its axes:
// {"features": [...], "correlation": [[...]]}.
function matrixLabelKey(parent: Obj | undefined, m: unknown[][]): string | undefined {
  if (!parent) return undefined
  return ['labels', 'features', 'columns', 'names', 'classes', 'grades', 'states'].find((k) => {
    const v = parent[k]
    return Array.isArray(v) && v.length === m.length && v.every((x) => typeof x === 'string')
  })
}

function Body({ value, parent, depth, ctx, wide }: { value: Json; parent?: Obj; depth: number; ctx: Ctx; wide: boolean }): ReactNode {
  if (isScalar(value)) return <span>{formatScalar(value)}</span>
  if (isMatrix(value)) {
    const k = matrixLabelKey(parent, value)
    return <MatrixGrid m={value} labels={k ? (parent![k] as string[]) : undefined} />
  }
  if (isRecordList(value)) return <RecordTable rows={value} ctx={ctx} wide={wide} />
  if (isScalarList(value)) return <InlineList items={value} />
  if (isRecordMap(value)) return <RecordTable rows={Object.values(value)} index={Object.keys(value)} ctx={ctx} wide={wide} />
  if (isNumberMap(value)) return <NumberBars map={value} ctx={ctx} />
  if (Array.isArray(value)) {
    return (
      <>
        {value.slice(0, MAX_ROWS).map((x, i) => (
          <Section key={i} title={`#${i + 1}`}>
            <Body value={x} depth={depth + 1} ctx={ctx} wide={wide} />
          </Section>
        ))}
        {value.length > MAX_ROWS && <div style={{ color: 'var(--mm-faint)', fontSize: 11 }}>{value.length - MAX_ROWS} more: see Raw JSON</div>}
      </>
    )
  }
  return <ObjectBody obj={value} depth={depth} ctx={ctx} wide={wide} />
}

function ObjectBody({ obj, depth, ctx, wide, hide }: { obj: Obj; depth: number; ctx: Ctx; wide: boolean; hide?: Set<string> }) {
  const entries = Object.entries(obj).filter(([k]) => !hide?.has(k))
  if (entries.length === 0) return null
  const scalars = entries.filter(([, v]) => isScalar(v))
  // A label list a matrix beside it already uses for its axes needn't repeat.
  const labelKeys = new Set(entries.flatMap(([, v]) => (isMatrix(v) ? [matrixLabelKey(obj, v)] : [])).filter(Boolean) as string[])
  const rest = entries.filter(([k, v]) => !isScalar(v) && !labelKeys.has(k))
  return (
    <>
      {scalars.length > 0 && <KeyValueRows entries={scalars} ctx={ctx} />}
      {rest.map(([k, v]) => (
        <Section key={k} title={k} count={Array.isArray(v) ? v.length : undefined}>
          <Body value={v} parent={obj} depth={depth + 1} ctx={ctx} wide={wide} />
        </Section>
      ))}
    </>
  )
}

// ---- headline tiles --------------------------------------------------------

function Headline({ keys, obj, ctx }: { keys: string[]; obj: Obj; ctx: Ctx }) {
  return (
    <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 8 }}>
      {keys.map((k) => (
        <div
          key={k}
          style={{ flex: '1 1 80px', minWidth: 0, padding: '6px 8px', border: '1px solid var(--mm-border)', borderRadius: 6, background: 'var(--mm-bg-subtle)' }}
          title={isNum(obj[k]) ? String(obj[k]) : undefined}
        >
          <div style={{ fontSize: 10, color: 'var(--mm-muted)', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>{humanize(k)}</div>
          <div style={{ fontSize: 16, fontWeight: 600, fontVariantNumeric: 'tabular-nums', marginTop: 2 }}>
            {ctx.status.has(k) ? <StatusPill v={obj[k]} /> : formatScalar(obj[k], ctx.formats[k])}
          </div>
        </div>
      ))}
    </div>
  )
}

// ---- charts ----------------------------------------------------------------

function useWidth<T extends HTMLElement>(): [React.RefObject<T | null>, number] {
  const ref = useRef<T | null>(null)
  const [w, setW] = useState(0)
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    setW(el.clientWidth)
    const ro = new ResizeObserver(() => setW(el.clientWidth))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  return [ref, w]
}

function niceTicks(lo: number, hi: number, n = 4): number[] {
  if (hi === lo) hi = lo + 1
  const raw = (hi - lo) / n
  const mag = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 2.5, 5, 10].map((s) => s * mag).find((s) => s >= raw) ?? raw
  const ticks = []
  for (let t = Math.floor(lo / step) * step; t <= hi + step * 1e-9; t += step) ticks.push(Number(t.toPrecision(12)))
  return ticks
}

// Lay out one declared chart of a list of records: grouped bars or lines,
// one series per `y` key, one shared y axis, hover for exact values.
function Chart({ spec, rows, wide }: { spec: ViewChart; rows: Obj[]; wide: boolean }) {
  const [ref, width] = useWidth<HTMLDivElement>()
  const [hover, setHover] = useState<number | null>(null)
  const ys = (Array.isArray(spec.y) ? spec.y : [spec.y]).filter((k) => rows.some((r) => isNum(r[k]))).slice(0, SERIES.length)
  // x: as declared, else the first key that isn't plotted and isn't numeric, else the row number.
  const xKey =
    spec.x && rows.some((r) => spec.x! in r)
      ? spec.x
      : Object.keys(rows[0]).find((k) => !ys.includes(k) && rows.every((r) => !isNum(r[k])))
  const xs = rows.map((r, i) => (xKey ? r[xKey] : i + 1))
  const numericX = spec.type === 'line' && xs.every(isNum)
  if (ys.length === 0) return null

  const fmt = (v: unknown) => formatScalar(v, spec.format)
  const values = rows.flatMap((r) => ys.map((k) => r[k])).filter(isNum)
  let lo = minOf(values, 0)
  let hi = maxOf(values, 0)
  if (spec.diagonal) {
    lo = Math.min(lo, 0)
    hi = Math.max(hi, 1)
  }
  const ticks = niceTicks(lo, hi)
  lo = ticks[0]
  hi = ticks[ticks.length - 1]

  const H = wide ? 260 : 170
  const pad = { top: 8, right: 8, bottom: 22, left: 8 + maxOf(ticks.map((t) => fmt(t).length), 0) * 6 }
  const W = Math.max(width, 160)
  const iw = W - pad.left - pad.right
  const ih = H - pad.top - pad.bottom
  const y = (v: number) => pad.top + ih - ((v - lo) / (hi - lo)) * ih
  const n = rows.length
  const xNums = xs as number[]
  const xLo = numericX ? minOf(xNums, spec.diagonal ? 0 : Infinity) : 0
  const xHi = numericX ? maxOf(xNums, spec.diagonal ? 1 : -Infinity) : 1
  const band = iw / n
  const xScale = (v: number) => pad.left + ((v - xLo) / (xHi - xLo || 1)) * iw
  const xAt = (i: number) => (numericX ? xScale(xNums[i]) : pad.left + band * (i + 0.5))
  const labelEvery = Math.max(1, Math.ceil((n * 7 * maxOf(xs.map((x) => String(x).length), 1)) / iw / 1.2))

  const onMove = (e: React.MouseEvent<SVGRectElement>) => {
    const box = e.currentTarget.getBoundingClientRect()
    const px = e.clientX - box.left + pad.left
    let best = 0
    for (let i = 1; i < n; i++) if (Math.abs(xAt(i) - px) < Math.abs(xAt(best) - px)) best = i
    setHover(best)
  }

  const barW = Math.max(1, Math.min(18, (band - 4) / ys.length - 2))
  const zero = y(Math.max(lo, Math.min(0, hi)))

  return (
    <figure style={{ margin: '0 0 10px' }}>
      <figcaption style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'baseline', gap: 8, fontSize: 11, marginBottom: 4 }}>
        {spec.title && <span style={{ fontWeight: 600, color: 'var(--mm-fg-3)' }}>{spec.title}</span>}
        {ys.length > 1 &&
          ys.map((k, i) => (
            <span key={k} style={{ display: 'inline-flex', alignItems: 'center', gap: 4, color: 'var(--mm-muted)' }}>
              <span style={{ width: 10, height: spec.type === 'line' ? 2 : 8, borderRadius: 2, background: SERIES[i] }} />
              {humanize(k)}
            </span>
          ))}
      </figcaption>
      <div ref={ref} style={{ position: 'relative', width: '100%' }}>
        {width > 0 && (
          <svg width={W} height={H} style={{ display: 'block', fontSize: 10 }} role="img" aria-label={spec.title ?? ys.map(humanize).join(', ')}>
            {ticks.map((t) => (
              <g key={t}>
                <line x1={pad.left} x2={W - pad.right} y1={y(t)} y2={y(t)} stroke="var(--mm-border-2)" />
                <text x={pad.left - 4} y={y(t)} dy="0.32em" textAnchor="end" fill="var(--mm-muted)">
                  {fmt(t)}
                </text>
              </g>
            ))}
            {lo < 0 && <line x1={pad.left} x2={W - pad.right} y1={zero} y2={zero} stroke="var(--mm-border-strong)" />}
            {spec.diagonal && numericX && (
              <line x1={xScale(0)} x2={xScale(1)} y1={y(0)} y2={y(1)} stroke="var(--mm-faint)" strokeDasharray="3 3" />
            )}
            {hover !== null && (
              <rect
                x={numericX ? xAt(hover) - 0.5 : pad.left + band * hover}
                width={numericX ? 1 : band}
                y={pad.top}
                height={ih}
                fill={numericX ? 'var(--mm-faint)' : 'var(--mm-bg-hover)'}
              />
            )}
            {spec.type === 'bar'
              ? rows.map((r, i) =>
                  ys.map((k, s) => {
                    const v = r[k]
                    if (!isNum(v)) return null
                    const x0 = pad.left + band * i + (band - ys.length * (barW + 2) + 2) / 2 + s * (barW + 2)
                    const top = Math.min(y(v), zero)
                    const h = Math.max(1, Math.abs(y(v) - zero))
                    const rr = Math.min(2, barW / 2, h)
                    // Rounded at the data end only, square on the baseline.
                    const d =
                      v >= 0
                        ? `M${x0},${top + h}V${top + rr}Q${x0},${top} ${x0 + rr},${top}H${x0 + barW - rr}Q${x0 + barW},${top} ${x0 + barW},${top + rr}V${top + h}Z`
                        : `M${x0},${top}V${top + h - rr}Q${x0},${top + h} ${x0 + rr},${top + h}H${x0 + barW - rr}Q${x0 + barW},${top + h} ${x0 + barW},${top + h - rr}V${top}Z`
                    return <path key={`${i}-${k}`} d={d} fill={SERIES[s]} />
                  }),
                )
              : ys.map((k, s) => {
                  const pts = rows.map((r, i) => (isNum(r[k]) ? `${xAt(i)},${y(r[k] as number)}` : null)).filter(Boolean)
                  return (
                    <g key={k}>
                      <polyline points={pts.join(' ')} fill="none" stroke={SERIES[s]} strokeWidth={2} strokeLinejoin="round" />
                      {hover !== null && isNum(rows[hover][k]) && (
                        <circle cx={xAt(hover)} cy={y(rows[hover][k] as number)} r={4} fill={SERIES[s]} stroke="var(--mm-bg)" strokeWidth={2} />
                      )}
                    </g>
                  )
                })}
            {(numericX ? niceTicks(xLo, xHi, 4).filter((t) => t >= xLo && t <= xHi) : xs.map((_, i) => i).filter((i) => i % labelEvery === 0)).map((t) => {
              const cx = numericX ? xScale(t) : xAt(t)
              return (
                <text key={t} x={cx} y={H - 6} textAnchor="middle" fill="var(--mm-muted)">
                  {numericX ? formatScalar(t) : String(xs[t])}
                </text>
              )
            })}
            <rect x={pad.left} y={pad.top} width={iw} height={ih} fill="transparent" onMouseMove={onMove} onMouseLeave={() => setHover(null)} />
          </svg>
        )}
        {hover !== null && (
          <div
            style={{
              position: 'absolute',
              top: 4,
              left: Math.min(Math.max(xAt(hover) + 8, 0), Math.max(0, W - 150)),
              pointerEvents: 'none',
              background: 'var(--mm-bg)',
              border: '1px solid var(--mm-border-strong)',
              borderRadius: 4,
              padding: '4px 6px',
              fontSize: 11,
              boxShadow: '0 2px 6px rgba(0,0,0,0.12)',
              whiteSpace: 'nowrap',
            }}
          >
            <div style={{ fontWeight: 600, marginBottom: 2 }}>
              {xKey ? `${humanize(xKey)} ` : '#'}
              {formatScalar(xs[hover])}
            </div>
            {ys.map((k, s) => (
              <div key={k} style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                <span style={{ width: 8, height: 8, borderRadius: 2, background: SERIES[s] }} />
                <span style={{ color: 'var(--mm-muted)' }}>{humanize(k)}</span>
                <span style={{ marginLeft: 'auto', paddingLeft: 8, fontVariantNumeric: 'tabular-nums' }}>{fmt(rows[hover][k])}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </figure>
  )
}

// ---- the view --------------------------------------------------------------

function Formatted({ value, view, wide }: { value: unknown; view?: OutputView; wide: boolean }) {
  if (!isObj(value)) return <Body value={(value ?? null) as Json} depth={0} ctx={NO_VIEW} wide={wide} />
  const ctx: Ctx = { formats: view?.formats ?? {}, status: new Set(view?.status ?? []) }
  // Only what the result actually has: a view names keys that exist once the block runs.
  const headline = (view?.headline ?? []).filter((k) => k in value && isScalar(value[k]))
  const charts = (view?.charts ?? []).filter((c) => isRecordList(value[c.data]))
  const hide = new Set(['kind', ...headline, ...(view?.hide ?? [])])
  return (
    <>
      {headline.length > 0 && <Headline keys={headline} obj={value} ctx={ctx} />}
      {charts.map((c, i) => (
        <Chart key={i} spec={c} rows={value[c.data] as Obj[]} wide={wide} />
      ))}
      <ObjectBody obj={value} depth={0} ctx={ctx} wide={wide} hide={hide} />
    </>
  )
}

function Expanded({ name, value, view, onClose }: { name?: string; value: unknown; view?: OutputView; onClose: () => void }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])
  return (
    <div
      onClick={onClose}
      style={{ position: 'fixed', inset: 0, background: 'var(--mm-overlay)', zIndex: 1000, display: 'flex', alignItems: 'center', justifyContent: 'center', padding: 24 }}
    >
      <div
        onClick={(e) => e.stopPropagation()}
        style={{
          background: 'var(--mm-bg)',
          border: '1px solid var(--mm-border-strong)',
          borderRadius: 8,
          boxShadow: '0 8px 30px rgba(0,0,0,0.2)',
          width: 'min(1000px, 100%)',
          maxHeight: '100%',
          overflow: 'auto',
          padding: 16,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', marginBottom: 8 }}>
          <span style={{ fontWeight: 600 }}>{name}</span>
          <button onClick={onClose} style={{ marginLeft: 'auto' }}>
            Close
          </button>
        </div>
        <Formatted value={value} view={view} wide />
      </div>
    </div>
  )
}

export function MetricView({ name, value, view }: { name?: string; value: unknown; view?: OutputView }) {
  const [raw, setRaw] = useState(false)
  const [expanded, setExpanded] = useState(false)
  const kind = isObj(value) && typeof value.kind === 'string' ? value.kind : null
  const small: CSSProperties = { fontSize: 10, padding: '0 6px' }
  return (
    <div style={{ marginBottom: 12 }}>
      <div style={{ display: 'flex', alignItems: 'baseline', gap: 6, marginBottom: 6 }}>
        {name && <span style={{ fontWeight: 600 }}>{name}</span>}
        {kind && <span style={{ fontSize: 10, color: 'var(--mm-faint)' }}>{humanize(kind)}</span>}
        <span style={{ marginLeft: 'auto', display: 'flex', gap: 4 }}>
          {!raw && isObj(value) && (
            <button onClick={() => setExpanded(true)} style={small} title="Open wide, with every row">
              Expand
            </button>
          )}
          <button onClick={() => setRaw((r) => !r)} style={small} title="Show the value exactly as the block returned it">
            {raw ? 'Formatted' : 'Raw JSON'}
          </button>
        </span>
      </div>
      {raw ? (
        <pre
          style={{
            background: 'var(--mm-bg-subtle)',
            border: '1px solid var(--mm-border)',
            borderRadius: 6,
            padding: 8,
            fontSize: 11,
            margin: 0,
            whiteSpace: 'pre-wrap',
            wordBreak: 'break-word',
            maxHeight: 400,
            overflow: 'auto',
          }}
        >
          {JSON.stringify(value, null, 2)}
        </pre>
      ) : (
        <Formatted value={value} view={view} wide={false} />
      )}
      {expanded && <Expanded name={name} value={value} view={view} onClose={() => setExpanded(false)} />}
    </div>
  )
}
