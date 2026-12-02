import { useEffect, useState, type KeyboardEvent, type ReactNode } from 'react'
import { Link } from 'react-router'
import { ApiError, type Check, type CheckTier, type JobStatus, type VersionStatus } from '../api'
import { checkHelpKey, checkPassed, checkSentence, isNote, metricPlain, oneSentence, type CheckContext, type FixAction } from '../help'
import { CheckLine, TierHeading } from './CheckLine'
import { Info } from './Info'
import { TrafficDot, type TrafficState } from './TrafficDot'

export type Tone = 'neutral' | 'ok' | 'bad' | 'warn' | 'accent' | 'muted'

export function Chip({ tone = 'neutral', title, children }: { tone?: Tone; title?: string; children: ReactNode }) {
  return (
    <span className={`chip chip-${tone}`} title={title}>
      {children}
    </span>
  )
}

const STATUS_WORDS: Record<string, string> = {
  done: 'finished',
  error: 'failed',
  running: 'working',
  queued: 'waiting',
  rejected: 'rejected',
  cancelled: 'stopped',
}

export function StatusBadge({ status, stopped, setAside }: { status: VersionStatus | JobStatus; stopped?: boolean; setAside?: boolean }) {
  if (setAside) {
    return (
      <Chip tone="muted" title="You stopped this before it finished and chose to leave it stopped. It is not complete.">
        stopped, set aside
      </Chip>
    )
  }
  if (stopped) {
    return (
      <Chip tone="warn" title="You stopped this before it finished. Resume runs it again with the same settings.">
        stopped
      </Chip>
    )
  }
  const tone: Tone =
    status === 'done' ? 'ok' : status === 'error' ? 'bad' : status === 'running' ? 'accent' : status === 'queued' ? 'warn' : 'muted'
  return (
    <Chip tone={tone} title={status}>
      {STATUS_WORDS[status] ?? status}
    </Chip>
  )
}

// Stop and Resume look and read the same wherever a step can be stopped or picked up again: a red square
// for Stop, a green triangle for Resume, always with the word next to the shape.
type StepButtonProps = { onClick: () => void; disabled?: boolean; small?: boolean; label?: string; title?: string }

export function StopButton({ onClick, disabled, small, label = 'Stop', title, stopping }: StepButtonProps & { stopping?: boolean }) {
  return (
    <button
      type="button"
      className={'stop-btn' + (small ? ' small-btn' : '')}
      disabled={disabled || stopping}
      onClick={onClick}
      title={title ?? 'Stops this step now. Everything you kept stays, and Resume picks it up again.'}
    >
      <span className="stop-icon" aria-hidden="true" />
      {stopping ? 'Stopping...' : label}
    </button>
  )
}

export function ResumeButton({ onClick, disabled, small, label = 'Resume', title, est }: StepButtonProps & { est?: string }) {
  return (
    <button
      type="button"
      className={'resume-btn' + (small ? ' small-btn' : '')}
      disabled={disabled}
      onClick={onClick}
      title={title ?? 'Runs the stopped step again from its start, with the same settings.'}
    >
      <span className="resume-icon" aria-hidden="true" />
      {label}
      {est ? <span className="btn-est">{est}</span> : null}
    </button>
  )
}

export function fmtNum(n: number): string {
  if (Number.isInteger(n)) return n.toLocaleString('en-US')
  return n.toFixed(Math.abs(n) < 1 ? 2 : 1)
}

export function isCheckList(x: unknown): x is Check[] {
  return Array.isArray(x) && x.every((c) => c && typeof c === 'object' && ('name' in c || 'id' in c) && ('passed' in c || 'ok' in c))
}

// Renders scalar metrics as chips (plain names, technical key in the title).
// Nested objects are summarised ("outline match avg 0.9") or skipped.
export function MetricChips({ metrics, max = 12, compact = false }: { metrics: Record<string, unknown>; max?: number; compact?: boolean }) {
  const out: ReactNode[] = []
  for (const [key, value] of Object.entries(metrics)) {
    if (out.length >= max) break
    if (key === 'checks' && isCheckList(value)) {
      // a note (isNote) is in neither number: it says what was not done, it is not a check that failed
      const counted = value.filter((c) => !isNote(c))
      const passed = counted.filter((c) => checkPassed(c)).length
      out.push(
        <Chip key={key} tone={passed === counted.length ? 'ok' : 'bad'} title={counted.map((c) => `${checkPassed(c) ? 'pass' : 'FAIL'} ${c.id ?? c.name}`).join('\n')}>
          checks {passed}/{counted.length}
        </Chip>,
      )
      continue
    }
    if (typeof value === 'number') {
      out.push(
        <Chip key={key} title={key}>
          <span className="chip-key">{metricPlain(key)}</span> {fmtNum(value)}
        </Chip>,
      )
    } else if (typeof value === 'boolean') {
      out.push(
        <Chip key={key} tone={value ? 'ok' : 'bad'} title={key}>
          {metricPlain(key)} {value ? 'yes' : 'no'}
        </Chip>,
      )
    } else if (typeof value === 'string' && value.length < 32) {
      out.push(
        <Chip key={key} title={key}>
          <span className="chip-key">{metricPlain(key)}</span> {value}
        </Chip>,
      )
    } else if (value && typeof value === 'object' && !Array.isArray(value)) {
      const entries = Object.values(value as Record<string, unknown>)
      const nums = entries.filter((v) => typeof v === 'number') as number[]
      if (nums.length === entries.length && nums.length > 0) {
        const avg = nums.reduce((a, b) => a + b, 0) / nums.length
        out.push(
          <Chip key={key} title={`${key}: ${Object.entries(value as Record<string, unknown>).map(([k, v]) => `${k} ${fmtNum(v as number)}`).join(', ')}`}>
            <span className="chip-key">{metricPlain(key)}</span> avg {fmtNum(avg)}
          </Chip>,
        )
      }
    }
  }
  if (!out.length) return null
  return <div className={'chips' + (compact ? ' chips-compact' : '')}>{out}</div>
}

// Raw technical list (used inside Details).
export function ChecksList({ checks }: { checks: Check[] }) {
  return (
    <ul className="checks">
      {checks.map((c) => {
        const ok = checkPassed(c)
        return (
          <li key={c.id ?? c.name} className={ok ? 'pass' : 'fail'}>
            <span className={ok ? 'pass-mark' : 'fail-mark'}>{ok ? 'PASS' : 'FAIL'}</span> {c.id ?? c.name}
            {c.message ? <span className="muted">: {c.message}</span> : null}
          </li>
        )
      })}
    </ul>
  )
}

export { TrafficDot }
export type { TrafficState }

// What a Fix button asks for: re-run a stage with params, or open a tool (`ui`, 2.5).
export type FixRequest = FixAction

// Plain-language checks. A failed check is one short line in its tier ("Likely to show in the game", "Worth a look",
// "Advice"; the tier comes from the backend), with its fix button and a "Why" that unfolds the full sentence. Passed
// checks are one sentence each with a green dot, folded when compact. skipIds: failed checks listed elsewhere on the page
// (the finished card), so none appears twice; `skippedNote` says where.
export function PlainChecks({
  checks,
  ctx,
  onFix,
  busy,
  compact,
  skipIds,
  skippedNote,
}: {
  checks: Check[]
  ctx?: CheckContext
  onFix?: (fix: FixRequest, check: Check) => void
  busy?: boolean
  compact?: boolean
  skipIds?: Set<string>
  skippedNote?: string
}) {
  const [showPassed, setShowPassed] = useState(!compact)
  const failedAll = checks.filter((c) => !checkPassed(c))
  const shown = skipIds ? failedAll.filter((c) => !skipIds.has(c.id ?? c.name)) : failedAll
  const skipped = failedAll.length - shown.length
  // a note (isNote) says what was not done; it is in no tier and no count, listed after them
  const failing = shown.filter((c) => !isNote(c))
  const notes = shown.filter((c) => isNote(c))
  const passing = checks.filter((c) => checkPassed(c))
  const tierOf = (c: Check): CheckTier => c.tier ?? 'look'
  const renderPassed = (c: Check) => {
    const key = checkHelpKey(c)
    return (
      <li key={c.id ?? c.name} className="plain-check ok">
        <TrafficDot state="ok" title="passed" />
        <span className="plain-check-text" title={`Technical name: ${c.id ?? c.name}`}>
          {checkSentence(c, ctx)}
          {key && <Info term={'term.' + key} />}
        </span>
      </li>
    )
  }
  return (
    <div className="plain-checks">
      {(['likely', 'look', 'advice'] as CheckTier[])
        .filter((t) => failing.some((c) => tierOf(c) === t))
        .map((t) => {
          const list = failing.filter((c) => tierOf(c) === t)
          return (
            <section key={t} className={'tier tier-' + t} aria-label={t}>
              <TierHeading tier={t} count={list.length} />
              <ul className="tier-list">
                {list.map((c) => (
                  <CheckLine key={c.id ?? c.name} check={c} ctx={ctx} onFix={onFix} busy={busy} />
                ))}
              </ul>
            </section>
          )
        })}
      {notes.length > 0 && (
        <section className="tier tier-note" aria-label="note">
          <div className="field-label">Note</div>
          <ul className="tier-list">
            {notes.map((c) => (
              <CheckLine key={c.id ?? c.name} check={c} ctx={ctx} onFix={onFix} busy={busy} />
            ))}
          </ul>
        </section>
      )}
      {skipped > 0 && skippedNote && <div className="muted small">{skippedNote}</div>}
      {showPassed && passing.length > 0 && <ul className="checks">{passing.map(renderPassed)}</ul>}
      {compact && passing.length > 0 && (
        <button type="button" className="link small" onClick={() => setShowPassed((v) => !v)}>
          {showPassed ? 'Hide' : 'Show'} {passing.length} passed check{passing.length > 1 ? 's' : ''}
        </button>
      )}
      {checks.length === 0 && <span className="muted small">No checks for this version.</span>}
    </div>
  )
}

// A collapsible area ("Details", "Advanced"). Closed by default.
export function Disclosure({
  label,
  children,
  defaultOpen = false,
  className = '',
  open: controlled,
  onToggle,
}: {
  label: ReactNode
  children: ReactNode
  defaultOpen?: boolean
  className?: string
  open?: boolean
  onToggle?: (open: boolean) => void
}) {
  const [inner, setInner] = useState(defaultOpen)
  const open = controlled ?? inner
  const toggle = () => {
    const next = !open
    if (controlled === undefined) setInner(next)
    onToggle?.(next)
  }
  return (
    <div className={'disclosure ' + (open ? 'open ' : '') + className}>
      <button type="button" className="disclosure-btn" aria-expanded={open} onClick={toggle}>
        <span className="disclosure-caret" aria-hidden="true" />
        {label}
      </button>
      {open && <div className="disclosure-body">{children}</div>}
    </div>
  )
}

// "Plain label (industry term)" shown as the plain label with the bracket muted and small (UX-25). The words stay the same.
export function TermText({ text }: { text: ReactNode }) {
  if (typeof text !== 'string') return <>{text}</>
  const m = /^(.*?)\s*(\([^()]+\))$/.exec(text)
  if (!m || !m[1]) return <>{text}</>
  return (
    <>
      {m[1]} <span className="tech-term bracket-term">{m[2]}</span>
    </>
  )
}

export function Field({ label, hint, children, inline = false, term }: { label: ReactNode; hint?: ReactNode; children: ReactNode; inline?: boolean; term?: string }) {
  return (
    <label className={'field' + (inline ? ' field-inline' : '')}>
      <span className="field-label">
        <TermText text={label} />
        {term && <Info term={term} />}
      </span>
      {children}
      {hint ? <span className="field-hint">{hint}</span> : null}
    </label>
  )
}

// One error block: a plain sentence, the next action, and the technical text behind a disclosure (UI-32).
export function ErrorText({ error }: { error: unknown }) {
  if (!error) return null
  const raw = error instanceof Error ? error.message : String(error)
  const status = error instanceof ApiError ? error.status : null
  let plain = ''
  let action: ReactNode = null
  if (status === 404) {
    plain = 'That could not be found. It may have been deleted or moved.'
    action = <Link to="/">Back to projects</Link>
  } else if (status === 0) {
    plain = "VGAC's engine is not answering. Check that it is running, then try again."
    action = (
      <Link to="/health" className="small">
        Open System
      </Link>
    )
  } else if (status !== null && status >= 500) {
    plain = 'Something went wrong inside VGAC. Trying again often fixes it.'
  }
  if (!plain) return <div className="error">{oneSentence(raw)}</div>
  return (
    <div className="error error-block" role="alert">
      <div>{plain} {action}</div>
      <Disclosure label="What happened?">
        <pre className="raw-error">{raw}</pre>
      </Disclosure>
    </div>
  )
}

// Text chips with an input: Enter adds, Backspace on empty removes the last.
export function ChipInput({ value, onChange, placeholder }: { value: string[]; onChange: (v: string[]) => void; placeholder?: string }) {
  const [text, setText] = useState('')
  const add = () => {
    const t = text.trim()
    if (!t) return
    if (!value.includes(t)) onChange([...value, t])
    setText('')
  }
  const onKey = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter' || e.key === ',') {
      e.preventDefault()
      add()
    } else if (e.key === 'Backspace' && !text && value.length) {
      onChange(value.slice(0, -1))
    }
  }
  return (
    <div className="chip-input">
      {value.map((v) => (
        <span key={v} className="chip chip-accent">
          {v}
          <button type="button" className="chip-x" aria-label={`remove ${v}`} onClick={() => onChange(value.filter((x) => x !== v))}>
            x
          </button>
        </span>
      ))}
      <input value={text} placeholder={placeholder} onChange={(e) => setText(e.target.value)} onKeyDown={onKey} onBlur={add} />
    </div>
  )
}

// Enter submits, Shift+Enter inserts a newline. With ctrlEnter, Enter adds a line and Ctrl+Enter submits.
export function SubmitTextarea(props: React.ComponentProps<'textarea'> & { onSubmit?: () => void; ctrlEnter?: boolean }) {
  const { onSubmit, onKeyDown, ctrlEnter, ...rest } = props
  return (
    <textarea
      {...rest}
      onKeyDown={(e) => {
        onKeyDown?.(e)
        if (e.key === 'Enter' && (ctrlEnter ? e.ctrlKey || e.metaKey : !e.shiftKey) && !e.defaultPrevented) {
          e.preventDefault()
          if (onSubmit) onSubmit()
          else e.currentTarget.form?.requestSubmit()
        }
      }}
    />
  )
}

export function Spinner({ label }: { label?: string }) {
  return (
    <span className="spinner-wrap">
      <span className="spinner" /> {label}
    </span>
  )
}

export function Checker({ children, className = '' }: { children: ReactNode; className?: string }) {
  return <div className={'checker ' + className}>{children}</div>
}

export function useAsync<T>(fn: () => Promise<T>, deps: unknown[]): { data: T | null; error: unknown; loading: boolean; reload: () => void } {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<unknown>(null)
  const [loading, setLoading] = useState(true)
  const [tick, setTick] = useState(0)
  useEffect(() => {
    // One flag per run: a slower earlier run that resolves after a newer one started is ignored.
    let alive = true
    setLoading(true)
    fn().then(
      (d) => {
        if (!alive) return
        setData(d)
        setError(null)
        setLoading(false)
      },
      (e) => {
        if (!alive) return
        setError(e)
        setLoading(false)
      },
    )
    return () => {
      alive = false
    }
  }, [...deps, tick]) // eslint-disable-line react-hooks/exhaustive-deps
  return { data, error, loading, reload: () => setTick((t) => t + 1) }
}

export function timeAgo(iso: string | null | undefined): string {
  if (!iso) return ''
  const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000)
  const ago = (n: number, unit: string) => `${n} ${unit}${n === 1 ? '' : 's'} ago`
  if (s < 60) return ago(Math.round(s), 'second')
  if (s < 3600) return ago(Math.round(s / 60), 'minute')
  if (s < 86400) return ago(Math.round(s / 3600), 'hour')
  return ago(Math.round(s / 86400), 'day')
}

// How long a job took, for example "13 min 20 s" or "1 h 5 min". With no finish time it counts up to now (a running
// job). '' when there is no start time or the finish is before the start, so no guess is shown.
export function duration(a: string | null | undefined, b: string | null | undefined): string {
  if (!a) return ''
  const start = new Date(a).getTime()
  const end = b ? new Date(b).getTime() : Date.now()
  if (isNaN(start) || isNaN(end) || end < start) return ''
  const s = Math.round((end - start) / 1000)
  if (s < 60) return `${s} s`
  const m = Math.floor(s / 60)
  if (m < 60) return `${m} min ${s % 60} s`
  return `${Math.floor(m / 60)} h ${m % 60} min`
}

// The exact local time a version was made, for example "28 Nov 2026, 08:58" (24-hour clock, the viewer's time zone).
export function madeAt(iso: string | null | undefined): string {
  if (!iso) return ''
  const d = new Date(iso)
  if (isNaN(d.getTime())) return ''
  return new Intl.DateTimeFormat('en-GB', { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false }).format(d)
}

// One close control for every inline panel: an x icon button (aria-label Close) and Esc closes it too (UI-27).
export function PanelClose({ onClose }: { onClose: () => void }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent | globalThis.KeyboardEvent) => {
      const t = e.target as HTMLElement | null
      if (e.key === 'Escape' && !(t && ['INPUT', 'TEXTAREA', 'SELECT'].includes(t.tagName)) && !document.querySelector('[role=dialog], [role=alertdialog]')) onClose()
    }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [onClose])
  return (
    <button type="button" className="icon-btn" onClick={onClose} aria-label="Close" title="Close (Esc)">
      <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true">
        <path d="M3.5 3.5l9 9M12.5 3.5l-9 9" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
      </svg>
    </button>
  )
}
