// Hover on the rig step: off until the person presses "Make it hover", which shows the controls; an object that already
// hovers shows them from the start. The values are saved with this version's parts (api.saveVersionParts); the clip is
// made when Make it move runs again.
import { useEffect, useState } from 'react'
import { api, type PlacedPart, type Version } from '../api'
import { ErrorText } from '../components/ui'
import { HOVER_OFF, HOVER_START, type HoverValues, hoverCategory, hoverOn, sameHover } from './hover'
import { HoverControls } from './HoverControls'

export function HoverCard({ open, value, dirty, busy, saved, onOpen, onChange, onSave, onTurnOff }: {
  open: boolean
  value: HoverValues
  dirty: boolean
  busy: boolean
  saved: boolean
  onOpen: () => void
  onChange: (next: HoverValues) => void
  onSave: () => void
  onTurnOff: () => void
}) {
  if (!open) {
    return (
      <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginBottom: 8, flexWrap: 'wrap' }}>
        <button type="button" className="btn" style={{ minHeight: 44 }} onClick={onOpen}>
          Make it hover
        </button>
        {saved && <span className="muted small">Hover is off. Run Make it move again to remove the motion.</span>}
      </div>
    )
  }
  return (
    <section className="card" aria-label="How it hovers">
      <h3>How it hovers</h3>
      <p className="muted small">
        A loop for something that floats. X is side to side, Y is forward and back, Z is up and down. Speed sets how fast it all plays. Run Make it move again after you save to see the change.
      </p>
      <HoverControls value={value} onChange={onChange} />
      <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginTop: 8, flexWrap: 'wrap' }}>
        <button type="button" className="btn" style={{ minHeight: 44 }} disabled={!dirty || busy} onClick={onSave}>
          Save how it hovers
        </button>
        <button type="button" className="btn" style={{ minHeight: 44 }} disabled={busy} onClick={onTurnOff}>
          Turn hover off
        </button>
        {saved && !dirty && (
          <span className="muted small">{hoverOn(value) ? 'Saved. Run Make it move again to apply it.' : 'Saved. No hover: the motion is removed when Make it move runs again.'}</span>
        )}
      </div>
    </section>
  )
}

export function HoverSetting({ version }: { version: Version }) {
  const [loaded, setLoaded] = useState<{ category: string; placed: PlacedPart[]; hover: HoverValues } | null>(null)
  const [value, setValue] = useState<HoverValues>(HOVER_OFF)
  const [open, setOpen] = useState(false)
  const [saved, setSaved] = useState(false)
  const [error, setError] = useState<unknown>(null)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    let live = true
    api
      .versionParts(version.id)
      .then((d) => {
        if (!live) return
        const hover = { ...HOVER_OFF, ...(d.hover ?? {}) }
        setLoaded({ category: d.category, placed: d.placed, hover })
        setValue(hover)
        setOpen(hoverOn(hover))
      })
      .catch((e) => live && setError(e))
    return () => {
      live = false
    }
  }, [version.id])

  if (!loaded || !hoverCategory(loaded.category)) return null

  const save = async (next: HoverValues): Promise<boolean> => {
    setBusy(true)
    setError(null)
    try {
      const d = await api.saveVersionParts(version.id, loaded.placed, next)
      setLoaded({ category: d.category, placed: d.placed, hover: { ...HOVER_OFF, ...(d.hover ?? {}) } })
      setSaved(true)
      return true
    } catch (e) {
      setError(e)
      return false
    } finally {
      setBusy(false)
    }
  }

  // Off collapses the controls. A hover that was saved is saved as off first, so it stays off.
  const turnOff = async () => {
    if (hoverOn(loaded.hover)) {
      if (!(await save(HOVER_OFF))) return
    } else {
      setSaved(false)
    }
    setValue(HOVER_OFF)
    setOpen(false)
  }

  return (
    <>
      <HoverCard
        open={open}
        value={value}
        dirty={!sameHover(value, loaded.hover)}
        busy={busy}
        saved={saved}
        onOpen={() => {
          setValue(HOVER_START)
          setSaved(false)
          setOpen(true)
        }}
        onChange={(next) => {
          setValue(next)
          setSaved(false)
        }}
        onSave={() => void save(value)}
        onTurnOff={() => void turnOff()}
      />
      <ErrorText error={error} />
    </>
  )
}
