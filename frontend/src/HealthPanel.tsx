import { useEffect, useState } from 'react'
import { api, ApiError, type Health, type HealthInstance } from './api'
import { RESTART_TEXT } from './help'
import { Link } from 'react-router'
import GpuCards from './GpuCards'
import SetupCheck from './SetupCheck'
import { allCardless, hostState, NO_CARD_DETAIL, NO_CARD_STATUS } from './setupText'
import YourLibrary from './YourLibrary'
import { useEvents } from './events'
import { desktopBridge } from './desktop'
import { BugReportButton } from './BugReport'

const GB = 1024 ** 3

function gb(bytes: number | null | undefined): string {
  if (bytes == null) return '?'
  return (bytes / GB).toFixed(1)
}

// One word for a card: off, not running, working for the app, busy with another program, or ready. The computer's own row
// ("host") says whether Blender and Unity are set up.
function cardState(name: string, inst: HealthInstance): string {
  if (inst.no_card) return NO_CARD_STATUS
  if (inst.enabled === false) return 'Turned off'
  // A card with a job on it (or lent to one) is working even when its engine is slow to answer while a model loads.
  if (inst.working) return inst.activity || 'Working'
  if (name === 'host') return hostState(inst)
  if (!inst.reachable) return 'Not running'
  if (inst.busy_outside) return 'In use by another program'
  return 'Ready'
}

// The host lane (Blender and Unity) is not a graphics card: it has no card name, so name it as the computer.
function dot(name: string, inst: HealthInstance): string {
  const off = inst.enabled === false || !inst.reachable || inst.no_card || (name === 'host' && !inst.blender)
  return 'dot ' + (off ? 'off' : 'ok')
}

function instanceName(name: string, inst: HealthInstance): string {
  return inst.gpu || (name === 'host' ? 'This computer (Blender and Unity)' : `Image card ${name.toUpperCase()}`)
}

// What an instance is, under its name: the card, its job, its address. The host lane has no card or address.
function instanceMeta(inst: HealthInstance): string {
  return [inst.gpu, inst.role, inst.url].filter(Boolean).join(' / ') + (inst.comfyui_version ? ` / ComfyUI ${inst.comfyui_version}` : '')
}

// Free memory in GB, from the card itself when the app could read it; the engine's own figure is marked as such.
function cardFree(inst: HealthInstance): string | null {
  const m = inst.memory
  if (m && m.free_gb != null) return m.source === 'card' ? `${m.free_gb.toFixed(1)} GB free` : `${m.free_gb.toFixed(1)} GB free, as the engine reports it`
  const d = inst.devices?.[0]
  return d?.vram_free != null ? `${gb(d.vram_free)} GB free, as the engine reports it` : null
}

export function useHealth(intervalMs = 5000) {
  const [health, setHealth] = useState<Health | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [updated, setUpdated] = useState<Date | null>(null)

  useEffect(() => {
    let cancelled = false
    async function poll() {
      try {
        const data = await api.health()
        if (!cancelled) {
          setHealth(data)
          setError(null)
          setUpdated(new Date())
        }
      } catch (e) {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e))
      }
    }
    void poll()
    const id = window.setInterval(poll, intervalMs)
    return () => {
      cancelled = true
      window.clearInterval(id)
    }
  }, [intervalMs])

  return { health, error, updated }
}

// Compact indicator for the top bar: one dot per ComfyUI instance plus host RAM.
// A full-width banner when the engine does not answer (UI-32). The desktop launcher restarts it from its tray menu.
export function EngineBanner() {
  const { error } = useHealth(10000)
  const [starting, setStarting] = useState(false)
  if (!error) return null
  const desk = desktopBridge()
  const start = () => {
    setStarting(true)
    void desk?.startEngine().finally(() => window.setTimeout(() => setStarting(false), 15000))
  }
  return (
    <div className="engine-banner" role="alert">
      <span>
        <strong>VGAC's engine is not running.</strong> Your work is safe.
        {desk ? ' Start it again and this page carries on.' : ' If you opened VGAC with VGAC.exe, right-click its tray icon, choose Services, then Restart backend, and reload this page.'}
      </span>
      {desk && (
        <button type="button" className="primary" disabled={starting} onClick={start}>
          {starting ? 'Starting...' : 'Start the engine'}
        </button>
      )}
      <Link to="/health">What happened?</Link>
    </div>
  )
}

export function HealthBadge() {
  const { health, error } = useHealth(10000)
  // Cards turned off in the app: from the health poll, overridden at once by a "gpus" event until the next poll.
  const [offEvent, setOffEvent] = useState<{ count: number; health: Health | null } | null>(null)
  useEvents(
    (ev) => {
      if (ev.type === 'gpus') setOffEvent({ count: ev.gpus.filter((g) => !g.enabled).length, health })
    },
    [health],
  )
  const offNow = offEvent && offEvent.health === health ? offEvent.count : null
  // Assets whose Autopilot is waiting for the person (UI-19): the chip says Needs you and links to the first one.
  const [needs, setNeeds] = useState<Record<string, boolean>>({})
  useEvents((ev) => {
    if (ev.type === 'autopilot') setNeeds((n) => ({ ...n, [ev.asset_id]: (ev.autopilot.status === 'paused' && !ev.autopilot.stopped_by_user) || ev.autopilot.status === 'error' }))
  }, [])
  const needsId = Object.keys(needs).find((k) => needs[k])
  if (error) {
    return (
      <Link to="/health" className="chip chip-bad" title={'The engine did not answer: ' + error}>
        Engine not responding
      </Link>
    )
  }
  if (!health) return <span className="chip">Checking...</span>
  const off = offNow ?? Object.values(health.instances).filter((i) => i.enabled === false).length
  const lowRam = health.host.ram_free_gb < health.host.min_free_ram_gb
  const anyReady = Object.values(health.instances).some((i) => i.enabled !== false)
  // One chip (UI-19). An engine that is not running is normal (it starts when a step needs it), so it is never red.
  const working = Object.values(health.queue ?? {}).some((q) => q.current_job_id != null)
  const noCard = allCardless(health.instances)
  const label = needsId ? 'Needs you' : noCard ? NO_CARD_STATUS : !anyReady ? 'Every card is off' : lowRam ? 'Low memory' : working ? 'Working' : 'Ready'
  const tone = needsId || noCard || !anyReady || lowRam ? 'chip-warn' : working ? 'chip-accent' : 'chip-ok'
  return (
    <details className="status-chip health-badge">
      <summary className={'chip ' + tone} title="Click for details about your graphics cards and memory">
        {label}
      </summary>
      <div className="status-pop">
        {needsId && (
          <Link to={`/assets/${needsId}`} className="small">
            An asset is waiting for you. Open it.
          </Link>
        )}
        <div className="muted small">VGAC engine v{health.version}</div>
        {off > 0 && (
          <Link to="/health" className="small">
            {off} card{off === 1 ? '' : 's'} turned off. Open System to change.
          </Link>
        )}
        {Object.entries(health.instances).map(([name, inst]) => {
          const state = cardState(name, inst)
          const free = inst.reachable ? cardFree(inst) : null
          return (
            <div key={name} className="health-inst" title={`${instanceMeta(inst)}${inst.error ? ' / ' + inst.error : ''}`}>
              <span className={dot(name, inst)} />
              {instanceName(name, inst)}: {state.charAt(0).toLowerCase() + state.slice(1)}
              {free ? <span className="muted"> ({free})</span> : null}
            </div>
          )
        })}
        <div className={'health-inst' + (lowRam ? ' warn' : '')}>Computer memory: {health.host.ram_free_gb} GB free</div>
      </div>
    </details>
  )
}

// Asks VGAC.exe to restart the app's engine, then waits until the engine that answers is the one that request started.
function RestartApp({ health }: { health: Health | null }) {
  const [alsoCards, setAlsoCards] = useState(false)
  const [phase, setPhase] = useState<'idle' | 'working' | 'done' | 'failed'>('idle')
  const [refused, setRefused] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  async function go(force: boolean) {
    setRefused(null)
    setError(null)
    try {
      const { id } = await api.restartApp(alsoCards ? 'restart' : 'keep', force)
      setPhase('working')
      const until = Date.now() + 180_000
      while (Date.now() < until) {
        await new Promise((r) => window.setTimeout(r, 2000))
        try {
          const h = await api.health()
          if (h.backend?.restart_id === id) {
            setPhase('done')
            return
          }
        } catch {
          // the engine is down while it restarts
        }
      }
      setPhase('failed')
    } catch (e) {
      if (e instanceof ApiError && e.status === 409 && /working on/.test(e.message)) setRefused(e.message)
      else setError(e instanceof Error ? e.message : String(e))
    }
  }

  const unavailable = health?.backend != null && !health.backend.launcher_restart
  return (
    <div className="restart-app">
      <h2>{RESTART_TEXT.title}</h2>
      <div className="meta">{RESTART_TEXT.explain}</div>
      <label className="check-row">
        <input type="checkbox" checked={alsoCards} disabled={phase === 'working'} onChange={(e) => setAlsoCards(e.target.checked)} />
        {RESTART_TEXT.alsoCards}
      </label>
      <button type="button" className="small-btn" disabled={phase === 'working' || unavailable} onClick={() => void go(false)}>
        {RESTART_TEXT.button}
      </button>
      {refused && (
        <div className="warn">
          {refused}{' '}
          <button type="button" className="small-btn" onClick={() => void go(true)}>
            {RESTART_TEXT.anyway}
          </button>
        </div>
      )}
      {error && <div className="error">{error}</div>}
      {phase === 'working' && <div className="meta">{RESTART_TEXT.working}</div>}
      {phase === 'done' && <div className="meta">{RESTART_TEXT.done}</div>}
      {phase === 'failed' && <div className="error">{RESTART_TEXT.failed}</div>}
    </div>
  )
}

export default function HealthPanel() {
  const { health, error, updated } = useHealth()
  return (
    <div className="panel">
      <div className="system-columns">
      <div className="system-col">
      {!error && <SetupCheck />}
      {!error && <YourLibrary />}
      </div>
      <div className="system-col">
      {!error && <GpuCards />}
      <h2>Checks</h2>
      {error && <div className="error">The engine did not answer: {error}</div>}
      {health && <div className="instances-grid">{
        Object.entries(health.instances).map(([name, inst]) => (
          <div className="instance" key={name}>
            <div className="row">
              <span className="name">
                <span className={dot(name, inst)} />
                {instanceName(name, inst)}
              </span>
              <span className="meta">{cardState(name, inst)}</span>
            </div>
            <div className="meta">{instanceMeta(inst)}</div>
            {inst.reachable && inst.memory?.source === 'card' && inst.memory.used_gb != null && inst.memory.total_gb != null ? (
              <div className="device">
                {inst.memory.used_gb.toFixed(1)} of {inst.memory.total_gb.toFixed(1)} GB used on the card
                {inst.memory.others_gb != null && inst.memory.others_gb >= 1.5 ? `, ${inst.memory.others_gb.toFixed(1)} GB of it by other programs` : ''}
                {inst.memory.util != null ? ` / ${inst.memory.util}% busy` : ''}
              </div>
            ) : inst.no_card ? (
              <div className="device muted">{NO_CARD_DETAIL}</div>
            ) : inst.reachable ? (
              (inst.devices ?? []).map((d, i) => (
                <div className="device" key={i}>
                  {d.name ?? d.type ?? 'device'}: {d.vram_total != null && d.vram_free != null ? gb(d.vram_total - d.vram_free) : "?"} of {gb(d.vram_total)} GB used
                </div>
              ))
            ) : (
              <div className="device muted">{inst.enabled === false ? 'Turned off in the app.' : 'Not running. The app starts it again when a step needs it, or the next time the app starts.'}</div>
            )}
            {health.queue[name] && !inst.no_card && (
              <div className="device">
                Work queue: {health.queue[name].paused ? 'paused' : 'taking work'}
                {health.queue[name].current_job_id != null && ', busy with a job'}
              </div>
            )}
          </div>
        ))}</div>}
      {health && (
        <div className="host">
          <div className={health.host.ram_free_gb < health.host.min_free_ram_gb ? 'warn' : ''}>
            Computer memory free: {health.host.ram_free_gb} of {gb(health.host.ram_total_bytes)} GB (work waits if it drops below {health.host.min_free_ram_gb} GB)
          </div>
          <div>CPU: {health.host.cpu_percent}%</div>
          <div>
            VGAC engine v{health.version}
            {updated && `, updated ${updated.toLocaleTimeString()}`}
          </div>
          <div className="bugreport-start">
            <BugReportButton />
          </div>
        </div>
      )}
      {!health && !error && <div className="host">Loading...</div>}
      {!error && <RestartApp health={health} />}
      </div>
      </div>
    </div>
  )
}

export function HealthPage() {
  return (
    <div className="page-narrow page-system">
      <h1 className="page-title">System</h1>
      <HealthPanel />
    </div>
  )
}
