// Soft motion on step 5, laid out like step 4's brushes: the panel under the 3D view holds the switch, Save and Bake;
// while spots are being edited, their controls (placing, suggestions, each spot's size and softness) sit in the bar on
// top of the view (BrushBar.tsx), beside the model they change.
import { useEffect, useState } from 'react'
import { api, type SoftSpot, type Version } from '../../api'
import { BrushBar } from './BrushBar'
import { SIZE_MAX, SIZE_MIN, SIZE_STEP, stepSize } from './softSpotTool'
import { UndoRedoButtons } from '../../components/UndoRedo'
import type { EditHistory } from '../../editHistory'

// The solver's own default (softbody/solver.py parse_spots) for a spot saved without one.
const DEFAULT_SOFTNESS = 0.5
const sizeText = (size: number) => `${(size * 100).toFixed(1)}%`

function mirrorSpot(spot: SoftSpot): SoftSpot {
  const [x, y, z] = spot.at
  const name = spot.name.endsWith(' (L)')
    ? spot.name.slice(0, -4) + ' (R)'
    : spot.name.endsWith(' (R)')
      ? spot.name.slice(0, -4) + ' (L)'
      : `${spot.name} (mirror)`
  return { ...spot, name, at: [Number((-x).toFixed(4)), y, z] }
}

type SoftSpotsProps = {
  version: Version
  spots: SoftSpot[]
  onSpotsChange: (next: SoftSpot[]) => void
  // A change the person made: one undo step, named by label; changes with the same key in a row merge into one.
  onSpotsEdit: (label: string, next: SoftSpot[], key?: string) => void
  history: EditHistory
  placing: boolean
  onTogglePlacing: () => void
  showOverlay: boolean
  onToggleOverlay: () => void
  bar: HTMLElement | null
}

type BarProps = {
  spots: SoftSpot[]
  onSpotsEdit: (label: string, next: SoftSpot[], key?: string) => void
  history: EditHistory
  onDone: () => void
  onSuggest: () => void
  suggesting: boolean
  busy: boolean
  showOverlay: boolean
  onToggleOverlay: () => void
}

// The editing controls in the bar on the 3D view: a click on the model adds a spot while this is open.
function SoftBar({ spots, onSpotsEdit, history, onDone, onSuggest, suggesting, busy, showOverlay, onToggleOverlay }: BarProps) {
  const updateSpot = (idx: number, what: string, patch: Partial<SoftSpot>) =>
    onSpotsEdit(`change ${what} of ${spots[idx].name}`, spots.map((s, i) => (i === idx ? { ...s, ...patch } : s)), `${idx}:${what}`)
  return (
    <div className="brush-bar-inner" data-testid="soft-bar">
      <div className="brush-bar-row">
        <button type="button" className="btn" onClick={onDone}>
          Done editing
        </button>
        <UndoRedoButtons history={history} />
        <button type="button" className="btn" disabled={busy} onClick={onSuggest}>
          {suggesting ? 'Scanning...' : 'Suggest spots'}
        </button>
        <label className="brush-check">
          <input type="checkbox" checked={showOverlay} onChange={onToggleOverlay} /> Highlight on the model
        </label>
        <span className="small muted">Click the model to add a spot. Drag a spot's centre to move it.</span>
      </div>
      {spots.map((spot, idx) => {
        const softness = spot.softness ?? DEFAULT_SOFTNESS
        return (
          <div key={idx} className="brush-bar-row">
            <input type="checkbox" checked={spot.applied !== false} onChange={(e) => updateSpot(idx, 'whether it is used', { applied: e.target.checked, reason: undefined })} aria-label={`Apply ${spot.name}`} />
            <input type="text" value={spot.name} onChange={(e) => updateSpot(idx, 'the name', { name: e.target.value })} style={{ width: 120 }} aria-label="Spot name" />
            <select value={spot.kind} onChange={(e) => updateSpot(idx, 'the kind', { kind: e.target.value })} aria-label="Spot kind">
              <option value="flesh">flesh</option>
              <option value="hanging">hanging</option>
            </select>
            <span className="brush-size" role="group" aria-label={`Size of ${spot.name}`} title="How much of the model around the spot moves, as a share of the model's height.">
              Size
              <button type="button" className="btn brush-step" disabled={spot.size <= SIZE_MIN} onClick={() => updateSpot(idx, 'the size', { size: stepSize(spot.size, -1) })} aria-label="Smaller spot">
                -
              </button>
              <input type="range" min={SIZE_MIN} max={SIZE_MAX} step={SIZE_STEP} value={spot.size} onChange={(e) => updateSpot(idx, 'the size', { size: Number(e.target.value) })} aria-label={`Size of ${spot.name}`} />
              <button type="button" className="btn brush-step" disabled={spot.size >= SIZE_MAX} onClick={() => updateSpot(idx, 'the size', { size: stepSize(spot.size, 1) })} aria-label="Larger spot">
                +
              </button>
              <output className="brush-size-value">{sizeText(spot.size)}</output>
            </span>
            <label className="brush-range" title="How loose the spot is: low is firm and quick to settle, high swings slowly and freely.">
              Softness {Math.round(softness * 100)}%
              <input type="range" min={0.1} max={1} step={0.05} value={softness} onChange={(e) => updateSpot(idx, 'the softness', { softness: Number(e.target.value) })} aria-label={`Softness of ${spot.name}`} />
            </label>
            <button type="button" className="btn" title="Add a copy on the other side (left and right swapped)" onClick={() => onSpotsEdit(`mirror ${spot.name}`, [...spots, mirrorSpot(spot)])}>
              Mirror L/R
            </button>
            <button type="button" className="btn" onClick={() => onSpotsEdit(`remove ${spot.name}`, spots.filter((_, i) => i !== idx))}>
              Remove
            </button>
            {spot.applied === false && spot.reason && <span className="small muted">Left off: {spot.reason}</span>}
          </div>
        )
      })}
    </div>
  )
}

export function SoftSpotsPanel({ version, spots, onSpotsChange, onSpotsEdit, history, placing, onTogglePlacing, showOverlay, onToggleOverlay, bar }: SoftSpotsProps) {
  const [preset, setPreset] = useState<'subtle' | 'bouncy'>('subtle')
  const [solverAvailable, setSolverAvailable] = useState<boolean>(true)
  const [enabled, setEnabled] = useState<boolean>(true)
  const [busy, setBusy] = useState<string | null>(null)
  const [status, setStatus] = useState<string>('')
  const [error, setError] = useState<string>('')

  useEffect(() => {
    let alive = true
    api
      .getSoftSpots(version.id)
      .then((res) => {
        if (!alive) return
        onSpotsChange(res.spots ?? [])
        setSolverAvailable(res.solver_available)
        setEnabled(res.enabled)
        setPreset(res.preset)
      })
      .catch(() => undefined)
    return () => {
      alive = false
    }
  }, [version.id, onSpotsChange])

  const suggest = async () => {
    setBusy('suggest')
    setError('')
    setStatus('')
    try {
      const res = await api.suggestSoftSpots(version.id)
      onSpotsEdit('suggest spots', res.spots ?? [])
      setSolverAvailable(res.solver_available)
      setStatus(res.count > 0 ? `Suggested ${res.count} soft spot${res.count === 1 ? '' : 's'}. Adjust them in the bar on the model, then save.` : 'No likely soft spots were found. Click the model to add your own.')
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(null)
    }
  }

  const save = async () => {
    setBusy('save')
    setError('')
    setStatus('')
    try {
      const res = await api.saveSoftSpots(version.id, { spots, preset })
      setStatus(`Saved ${res.count} soft spot${res.count === 1 ? '' : 's'} (kept when you rig again). Export again to ship the change.`)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(null)
    }
  }

  const bake = async () => {
    setBusy('bake')
    setError('')
    setStatus('')
    try {
      const res = await api.addSoftMotion(version.id, { preset, spots, auto_suggest: spots.length === 0 })
      if (spots.length === 0) onSpotsChange((await api.getSoftSpots(version.id)).spots ?? [])
      setStatus(res.applied ? `Baked soft motion (${res.spots} spots, ${res.preset}) -> ${res.glb}` : `Skipped: ${res.reason ?? 'no spots'}`)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(null)
    }
  }

  const toggleEnabled = async (next: boolean) => {
    setEnabled(next)
    setError('')
    setStatus('')
    try {
      const res = await api.saveSoftSpots(version.id, { enabled: next })
      if (spots.length === 0) onSpotsChange(res.spots ?? []) // switching on may have suggested some
      if (res.reason) setError(`Soft motion is on, but nothing was baked: ${res.reason}`)
      else setStatus(next ? 'Soft motion is on for this asset. Export again to ship it.' : 'Soft motion is off for this asset. Export again to ship the change.')
    } catch (e) {
      setEnabled(!next)
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  const active = spots.filter((s) => s.applied !== false).length
  return (
    <div className="touch-up" data-testid="soft-motion">
      <div className="field-label">Soft motion ({enabled ? `${active} spot${active === 1 ? '' : 's'}` : 'off'})</div>
      <div className="small muted">
        Soft parts lag and settle after the body moves. It is added when rigging finishes, on the spots the materials allow, and goes into the export. Untick a spot to leave it off.
      </div>
      <div className="touch-up-row">
        <label className="small tile-toggle">
          <input type="checkbox" checked={enabled} onChange={(e) => void toggleEnabled(e.target.checked)} /> Soft motion for this asset
        </label>
        {!placing && (
          <button type="button" className="btn primary" disabled={!!busy} onClick={onTogglePlacing}>
            Edit soft spots
          </button>
        )}
        {placing && <span className="small muted">The soft-spot controls are in the bar above the model. Click the model to add a spot. Press Escape to stop.</span>}
      </div>
      {placing && (
        <BrushBar el={bar}>
          <SoftBar
            spots={spots}
            onSpotsEdit={onSpotsEdit}
            history={history}
            onDone={onTogglePlacing}
            onSuggest={() => void suggest()}
            suggesting={busy === 'suggest'}
            busy={!!busy}
            showOverlay={showOverlay}
            onToggleOverlay={onToggleOverlay}
          />
        </BrushBar>
      )}
      <div className="touch-up-row">
        <select value={preset} onChange={(e) => setPreset(e.target.value as 'subtle' | 'bouncy')} disabled={!!busy} aria-label="Overall strength">
          <option value="subtle">Overall: Subtle</option>
          <option value="bouncy">Overall: Bouncy</option>
        </select>
        <button type="button" className="btn" disabled={!!busy} onClick={() => void save()}>
          {busy === 'save' ? 'Saving...' : 'Save spots'}
        </button>
        <button type="button" className="btn primary" disabled={!!busy || !enabled} onClick={() => void bake()}>
          {busy === 'bake' ? 'Baking...' : 'Bake soft motion'}
        </button>
      </div>
      {!solverAvailable && (
        <div className="muted small">
          Placing, saving and suggesting spots work now. Baking needs the SciPy package, which the app installs with its other packages: restart the engine with Start the engine to get it.
        </div>
      )}
      {status && (
        <div className="small muted mono" role="status">
          {status}
        </div>
      )}
      {error && (
        <div className="feedback-error small" role="alert">
          {error}
        </div>
      )}
    </div>
  )
}
