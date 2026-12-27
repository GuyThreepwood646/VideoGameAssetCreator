import { useEffect, useState } from 'react'
import { api, type SoftSpot, type Version } from '../../api'
import { Disclosure } from '../../components/ui'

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
  placing: boolean
  onTogglePlacing: () => void
  showOverlay: boolean
  onToggleOverlay: () => void
}

export function SoftSpotsPanel({ version, spots, onSpotsChange, placing, onTogglePlacing, showOverlay, onToggleOverlay }: SoftSpotsProps) {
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
      onSpotsChange(res.spots ?? [])
      setSolverAvailable(res.solver_available)
      setStatus(res.count > 0 ? `Suggested ${res.count} soft spot${res.count === 1 ? '' : 's'}. Review, adjust radius, or save.` : 'No likely soft spots detected automatically — click "Place on 3D model" to mark spots.')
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
      if (spots.length === 0) onSpotsChange(res.spots ?? [])      // switching on may have suggested some
      if (res.reason) setError(`Soft motion is on, but nothing was baked: ${res.reason}`)
      else setStatus(next ? 'Soft motion is on for this asset. Export again to ship it.' : 'Soft motion is off for this asset. Export again to ship the change.')
    } catch (e) {
      setEnabled(!next)
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  const updateSpot = (idx: number, patch: Partial<SoftSpot>) => {
    onSpotsChange(spots.map((s, i) => (i === idx ? { ...s, ...patch } : s)))
  }

  return (
    <Disclosure label={`Soft motion (${enabled ? spots.filter((s) => s.applied !== false).length : 'off'})`}>
      <div className="stack-sm">
        <p className="muted small">
          Soft parts lag and settle after the body moves. It is added when rigging finishes, on the spots the materials allow, and goes into the export. Untick a spot to leave it off.
        </p>
        <label className="small tile-toggle">
          <input type="checkbox" checked={enabled} onChange={(e) => void toggleEnabled(e.target.checked)} /> Soft motion for this asset
        </label>
        <div className="row-gap" style={{ flexWrap: 'wrap', alignItems: 'center' }}>
          <button
            type="button"
            className={placing ? 'primary small-btn' : 'small-btn'}
            disabled={!!busy}
            onClick={onTogglePlacing}
          >
            {placing ? 'Done placing (click model)' : 'Place on 3D model'}
          </button>
          <button type="button" className="small-btn" disabled={!!busy} onClick={() => void suggest()}>
            {busy === 'suggest' ? 'Scanning...' : 'Suggest spots'}
          </button>
          <label className="small tile-toggle">
            <input type="checkbox" checked={showOverlay} onChange={onToggleOverlay} /> Highlight on 3D model
          </label>
          <select value={preset} onChange={(e) => setPreset(e.target.value as 'subtle' | 'bouncy')} disabled={!!busy}>
            <option value="subtle">Softness: Subtle</option>
            <option value="bouncy">Softness: Bouncy</option>
          </select>
          <button type="button" className="small-btn" disabled={!!busy} onClick={() => void save()}>
            {busy === 'save' ? 'Saving...' : 'Save spots'}
          </button>
          <button type="button" className="primary small-btn" disabled={!!busy || !enabled} onClick={() => void bake()}>
            {busy === 'bake' ? 'Baking...' : 'Bake soft motion'}
          </button>
        </div>

        {!solverAvailable && (
          <div className="muted small">
            Placing, saving and suggesting spots work now. Baking needs the SciPy package, which the app installs with its other packages: restart the engine with Start the engine to get it.
          </div>
        )}

        {spots.length > 0 && (
          <div className="stack-sm">
            {spots.map((spot, idx) => (
              <div key={idx} className="row-gap" style={{ flexWrap: 'wrap', alignItems: 'center' }}>
                <input
                  type="checkbox"
                  checked={spot.applied !== false}
                  onChange={(e) => updateSpot(idx, { applied: e.target.checked, reason: undefined })}
                  aria-label={`Apply ${spot.name}`}
                />
                <input
                  type="text"
                  value={spot.name}
                  onChange={(e) => updateSpot(idx, { name: e.target.value })}
                  style={{ width: 120 }}
                  aria-label="Spot name"
                />
                <select
                  value={spot.kind}
                  onChange={(e) => updateSpot(idx, { kind: e.target.value })}
                  aria-label="Spot kind"
                >
                  <option value="flesh">flesh</option>
                  <option value="hanging">hanging</option>
                </select>
                <label className="small" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  radius
                  <input
                    type="range"
                    min={0.05}
                    max={0.25}
                    step={0.01}
                    value={spot.size}
                    onChange={(e) => updateSpot(idx, { size: Number(e.target.value) })}
                    style={{ width: 90 }}
                  />
                  <span className="mono">{spot.size.toFixed(2)}</span>
                </label>
                <span className="muted small mono">
                  [{spot.at.map((v) => v.toFixed(2)).join(', ')}]
                </span>
                <button
                  type="button"
                  className="small-btn"
                  title="Duplicate mirrored across left/right (X = 0)"
                  onClick={() => onSpotsChange([...spots, mirrorSpot(spot)])}
                >
                  Mirror L/R
                </button>
                <button
                  type="button"
                  className="small-btn"
                  onClick={() => onSpotsChange(spots.filter((_, i) => i !== idx))}
                >
                  Remove
                </button>
                {spot.applied === false && spot.reason && <span className="muted small">Left off: {spot.reason}</span>}
              </div>
            ))}
          </div>
        )}

        {status && <div className="small muted mono" role="status">{status}</div>}
        {error && <div className="feedback-error small" role="alert">{error}</div>}
      </div>
    </Disclosure>
  )
}
