// Soft motion on step 5, laid out like step 4's brushes: the panel under the 3D view holds the switch, Save and bake and
// the preview; while spots are being edited, their controls (placing, suggestions, each spot's size and softness) sit in
// the bar on top of the view (BrushBar.tsx), beside the model they change.
import { useEffect, useState } from 'react'
import { api, type SoftSpot, type Version } from '../../api'
import { BrushBar } from './BrushBar'
import { mirrorSpot, nameProblem, SIZE_MAX, SIZE_MIN, SIZE_STEP, stepSize } from './softSpotTool'
import { UndoRedoButtons } from '../../components/UndoRedo'
import type { EditHistory } from '../../editHistory'

// The solver's own default (softbody/solver.py parse_spots) for a spot saved without one.
const DEFAULT_SOFTNESS = 0.5
const sizeText = (size: number) => `${(size * 100).toFixed(1)}%`
const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`
const snapshot = (spots: SoftSpot[], preset: string) => JSON.stringify({ spots, preset })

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
  // The model's height and left-right middle, in the space spot centres are given in (for mirroring).
  height: number
  centreX: number
  // Showing the baked soft-motion copy in the 3D view, and telling the view a new one was baked.
  preview: boolean
  onPreview: (next: boolean) => void
  onBaked: () => void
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
  onMirror: (idx: number) => void
}

// The editing controls in the bar on the 3D view: a click on the model adds a spot while this is open.
function SoftBar({ spots, onSpotsEdit, history, onDone, onSuggest, suggesting, busy, showOverlay, onToggleOverlay, onMirror }: BarProps) {
  const updateSpot = (idx: number, what: string, patch: Partial<SoftSpot>) =>
    onSpotsEdit(`change ${what} of ${spots[idx].name}`, spots.map((s, i) => (i === idx ? { ...s, ...patch } : s)), `${idx}:${what}`)
  return (
    <div className="brush-bar-inner" data-testid="soft-bar">
      <div className="brush-bar-row">
        <button type="button" className="btn" onClick={onDone}>
          Done editing
        </button>
        <UndoRedoButtons history={history} />
        <button type="button" className="btn" disabled={busy} onClick={onSuggest} title="Replace the list with suggested spots (Ctrl+Z brings yours back)">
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
            <span className="brush-size" role="group" aria-label={`Size of ${spot.name}`} title="How far out from its centre the spot moves (its radius), as a share of the model's height. The edge fades out.">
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
            <label className="brush-range" title="How fast it wobbles: low is firm and quick (about 6 wobbles a second), high is loose and slow (about 2). How far it moves comes from Size and Bounce.">
              Softness {Math.round(softness * 100)}%
              <input type="range" min={0.1} max={1} step={0.05} value={softness} onChange={(e) => updateSpot(idx, 'the softness', { softness: Number(e.target.value) })} aria-label={`Softness of ${spot.name}`} />
            </label>
            <button type="button" className="btn" title="Add a copy on the other side (left and right swapped)" onClick={() => onMirror(idx)}>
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

export function SoftSpotsPanel({ version, spots, onSpotsChange, onSpotsEdit, history, placing, onTogglePlacing, showOverlay, onToggleOverlay, bar, height, centreX, preview, onPreview, onBaked }: SoftSpotsProps) {
  const [preset, setPreset] = useState<'subtle' | 'bouncy'>('subtle')
  const [solverAvailable, setSolverAvailable] = useState<boolean>(true)
  const [enabled, setEnabled] = useState<boolean>(true)
  const [baked, setBaked] = useState<boolean>(false)
  // The spots and bounce as last loaded or saved: anything else on screen is not saved or baked yet.
  const [savedAs, setSavedAs] = useState<string>('')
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
        setBaked(res.baked)
        setSavedAs(snapshot(res.spots ?? [], res.preset))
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
      setStatus(res.count > 0 ? `Suggested ${plural(res.count, 'soft spot')}. Adjust them in the bar on the model, then save and bake.` : 'No likely soft spots were found. Click the model to add your own.')
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(null)
    }
  }

  const mirror = (idx: number) => {
    const copy = mirrorSpot(spots, spots[idx], centreX, height)
    if (copy) onSpotsEdit(`mirror ${spots[idx].name}`, [...spots, copy])
    else setStatus(`${spots[idx].name} sits on the middle of the model, so it has no other side to copy to.`)
  }

  // Saving bakes too while soft motion is on: the server keeps the list and makes the soft copy in one go.
  const save = async () => {
    setBusy('save')
    setError('')
    setStatus('')
    try {
      const res = await api.saveSoftSpots(version.id, { spots, preset })
      const kept = res.spots ?? spots
      onSpotsChange(kept)
      setSavedAs(snapshot(kept, preset))
      setBaked(res.baked)
      const leftOff = kept.filter((s) => res.left_off?.includes(s.name))
      if (leftOff.length) setError(`Left off, the rest were baked: ${leftOff.map((s) => `${s.name} (${s.reason ?? 'could not be used'})`).join('; ')}.`)
      if (res.reason) setError(`Saved, but nothing was baked: ${res.reason}`)
      if (res.baked) {
        onBaked()
        const used = kept.filter((s) => s.applied !== false).length
        setStatus(`Saved and baked ${plural(used, 'spot')}. Tick Preview soft motion to watch it; export again to ship it.`)
      } else if (!enabled) setStatus(`Saved ${plural(kept.length, 'spot')}. Soft motion is off for this asset, so nothing was baked.`)
      else if (!res.reason) setStatus(`Saved ${plural(kept.length, 'spot')}. None is ticked, so there is no soft motion to bake.`)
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
      if (spots.length === 0) {
        onSpotsChange(res.spots ?? []) // switching on may have suggested some
        setSavedAs(snapshot(res.spots ?? [], preset))
      }
      setBaked(res.baked)
      if (res.baked) onBaked()
      if (!res.baked) onPreview(false)
      if (res.reason) setError(`Soft motion is on, but nothing was baked: ${res.reason}`)
      else setStatus(next ? 'Soft motion is on for this asset. Export again to ship it.' : 'Soft motion is off for this asset. Export again to ship the change.')
    } catch (e) {
      setEnabled(!next)
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  const active = spots.filter((s) => s.applied !== false).length
  const unsaved = savedAs !== '' && snapshot(spots, preset) !== savedAs
  const problem = nameProblem(spots)
  return (
    <div className="touch-up" data-testid="soft-motion">
      <div className="field-label">Soft motion ({enabled ? plural(active, 'spot') : 'off'})</div>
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
            onMirror={mirror}
          />
        </BrushBar>
      )}
      <div className="touch-up-row">
        <select value={preset} onChange={(e) => setPreset(e.target.value as 'subtle' | 'bouncy')} disabled={!!busy} aria-label="Bounce" title="How far every spot moves. Takes effect when you save and bake.">
          <option value="subtle">Bounce: Subtle</option>
          <option value="bouncy">Bounce: Bouncy</option>
        </select>
        <button type="button" className="btn primary" disabled={!!busy || !!problem} onClick={() => void save()}>
          {busy === 'save' ? (enabled ? 'Baking...' : 'Saving...') : enabled ? 'Save and bake' : 'Save spots'}
        </button>
        <label className="small tile-toggle" title={placing ? 'Finish editing to preview' : baked ? 'Play the moves with the baked soft motion' : 'Save and bake first'}>
          <input type="checkbox" checked={preview && baked && !placing} disabled={!baked || placing} onChange={(e) => onPreview(e.target.checked)} /> Preview soft motion
        </label>
        {unsaved && <span className="small warn-text">Unsaved changes{baked ? ': the preview and export show the last bake' : ''}</span>}
      </div>
      {problem && <div className="small warn-text">{problem}</div>}
      {!solverAvailable && (
        <div className="muted small">
          Placing, saving and suggesting spots work now. Baking needs the SciPy package, which the app installs with its other packages: restart the engine with Start the engine to get it.
        </div>
      )}
      {busy === 'save' && enabled && <div className="small muted">Baking works through every move, so a character with many moves can take a minute.</div>}
      {status && (
        <div className="small muted" role="status">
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
