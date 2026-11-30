// The "How does it move?" question: the setup form asks it for a vehicle, and the asset page shows and edits it.
import { useState } from 'react'
import { api, type Asset } from '../api'
import { Info } from '../components/Info'
import { MOVEMENT_CATEGORY, MOVEMENTS, movementLabels, movementNotes, toggleMovement } from './movement'

export function MovementChoices({ value, onChange, disabled }: { value: string[]; onChange: (next: string[]) => void; disabled?: boolean }) {
  return (
    <div className="category-group-tiles" role="group" aria-label="How does it move?">
      {MOVEMENTS.map((m) => (
        <button key={m.id} type="button" className="category-tile" aria-pressed={value.includes(m.id)} disabled={disabled} onClick={() => onChange(toggleMovement(value, m.id))}>
          {m.label}
        </button>
      ))}
    </div>
  )
}

// The asset page's line: the answer in force, and the choices when it is being changed.
export function MovementSetting({ asset, onSaved, onError }: { asset: Asset; onSaved: () => Promise<unknown> | void; onError: (e: unknown) => void }) {
  const [draft, setDraft] = useState<string[] | null>(null)
  const [busy, setBusy] = useState(false)
  if (asset.category !== MOVEMENT_CATEGORY) return null
  const current = asset.movement ?? []
  const save = async () => {
    setBusy(true)
    try {
      await api.updateAsset(asset.id, { movement: draft! })
      await onSaved()
      setDraft(null)
    } catch (e) {
      onError(e)
    } finally {
      setBusy(false)
    }
  }
  if (!draft) {
    return (
      <div className="muted small rail-edit">
        <span>
          How it moves: {current.length ? movementLabels(current) : 'not said'}
          {current.length > 0 && !asset.movement_set ? ' (read from your description)' : ''}
          <Info term="term.movement" />
        </span>
        <button type="button" className="link small rail-edit-btn" aria-label="Change how it moves" onClick={() => setDraft(asset.movement_set ? current : [])}>
          Change
        </button>
      </div>
    )
  }
  return (
    <div className="col-tight small" role="group" aria-label="Change how it moves">
      <div>How does it move? Tick all that fit, or none to go by your description.</div>
      <MovementChoices value={draft} onChange={setDraft} disabled={busy} />
      {movementNotes(draft).map((n) => (
        <div className="muted" key={n}>
          {n}
        </div>
      ))}
      <div className="muted">Saving changes the moving parts and the hover. Pictures already made stay as they are: draw a new step 1 picture to see the change.</div>
      <div className="row-gap">
        <button type="button" className="primary small-btn" disabled={busy} onClick={() => void save()}>
          Save
        </button>
        <button type="button" className="small-btn" disabled={busy} onClick={() => setDraft(null)}>
          Cancel
        </button>
      </div>
    </div>
  )
}
