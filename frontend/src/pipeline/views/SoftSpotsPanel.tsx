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

export function SoftSpotsPanel({ version }: { version: Version }) {
  const [spots, setSpots] = useState<SoftSpot[]>([])
  const [preset, setPreset] = useState<'off' | 'subtle' | 'bouncy'>('subtle')
  const [solverAvailable, setSolverAvailable] = useState<boolean>(true)
  const [busy, setBusy] = useState<string | null>(null)
  const [status, setStatus] = useState<string>('')
  const [error, setError] = useState<string>('')

  useEffect(() => {
    let alive = true
    api
      .getSoftSpots(version.id)
      .then((res) => {
        if (!alive) return
        setSpots(res.spots ?? [])
        setSolverAvailable(res.solver_available)
      })
      .catch(() => undefined)
    return () => {
      alive = false
    }
  }, [version.id])

  const suggest = async () => {
    setBusy('suggest')
    setError('')
    setStatus('')
    try {
      const res = await api.suggestSoftSpots(version.id)
      setSpots(res.spots ?? [])
      setSolverAvailable(res.solver_available)
      setStatus(res.count > 0 ? `Suggested ${res.count} soft spot${res.count === 1 ? '' : 's'}. Review, adjust radius, or save.` : 'No likely soft spots detected automatically — you can add spots manually.')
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
      const res = await api.saveSoftSpots(version.id, spots)
      setStatus(`Saved ${res.count} soft spot${res.count === 1 ? '' : 's'} to .soft.json sidecar.`)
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
      setStatus(res.applied ? `Baked soft motion (${res.spots} spots, ${res.preset}) -> ${res.glb}` : `Skipped: ${res.reason ?? 'no spots'}`)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(null)
    }
  }

  const updateSpot = (idx: number, patch: Partial<SoftSpot>) => {
    setSpots((prev) => prev.map((s, i) => (i === idx ? { ...s, ...patch } : s)))
  }

  return (
    <Disclosure label={`Soft tissue spots (${spots.length})`}>
      <div className="stack-sm">
        <p className="muted small">
          Volumetric flesh &amp; soft-part follow-through (baked morph targets). Suggest spots automatically or tune radius and softness below.
        </p>
        <div className="row-gap" style={{ flexWrap: 'wrap', alignItems: 'center' }}>
          <button type="button" className="small-btn" disabled={!!busy} onClick={() => void suggest()}>
            {busy === 'suggest' ? 'Scanning...' : 'Suggest spots'}
          </button>
          <button
            type="button"
            className="small-btn"
            disabled={!!busy}
            onClick={() => setSpots((prev) => [...prev, { name: `spot ${prev.length + 1}`, kind: 'flesh', at: [0, 1.0, 0.12], size: 0.12, softness: 0.6 }])}
          >
            + Add spot
          </button>
          <select value={preset} onChange={(e) => setPreset(e.target.value as 'off' | 'subtle' | 'bouncy')} disabled={!!busy}>
            <option value="off">Softness: Off</option>
            <option value="subtle">Softness: Subtle</option>
            <option value="bouncy">Softness: Bouncy</option>
          </select>
          <button type="button" className="small-btn" disabled={!!busy} onClick={() => void save()}>
            {busy === 'save' ? 'Saving...' : 'Save spots'}
          </button>
          <button type="button" className="primary small-btn" disabled={!!busy || preset === 'off'} onClick={() => void bake()}>
            {busy === 'bake' ? 'Baking...' : 'Bake soft motion'}
          </button>
        </div>

        {!solverAvailable && (
          <div className="muted small">
            Note: Soft-spot sidecar editing &amp; auto-suggest work natively; baking requires the FEM solver (`VGAC_SOFT_MOTION_SCRIPT` / `VGAC_SOFT_MOTION_PYTHON`).
          </div>
        )}

        {spots.length > 0 && (
          <div className="stack-sm">
            {spots.map((spot, idx) => (
              <div key={idx} className="row-gap" style={{ flexWrap: 'wrap', alignItems: 'center' }}>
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
                  onClick={() => setSpots((prev) => [...prev, mirrorSpot(spot)])}
                >
                  Mirror L/R
                </button>
                <button
                  type="button"
                  className="small-btn"
                  onClick={() => setSpots((prev) => prev.filter((_, i) => i !== idx))}
                >
                  Remove
                </button>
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
