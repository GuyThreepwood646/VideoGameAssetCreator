// Hover on the rig step: four sliders, one per motion, mixed freely. The values are saved with this version's
// parts (api.saveVersionParts); the clip is made when Make it move runs again.
import { useEffect, useState } from 'react'
import { api, type PlacedPart, type Version } from '../api'
import { ErrorText } from '../components/ui'
import { HOVER_LABEL, HOVER_MOTIONS, HOVER_OFF, type HoverValues, hoverCategory, hoverOn, hoverWords } from './hover'

export function HoverSetting({ version }: { version: Version }) {
  const [loaded, setLoaded] = useState<{ category: string; placed: PlacedPart[]; hover: HoverValues } | null>(null)
  const [value, setValue] = useState<HoverValues>(HOVER_OFF)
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
      })
      .catch((e) => live && setError(e))
    return () => {
      live = false
    }
  }, [version.id])

  if (!loaded || !hoverCategory(loaded.category)) return null
  const dirty = HOVER_MOTIONS.some((m) => value[m] !== loaded.hover[m])

  const save = async () => {
    setBusy(true)
    setError(null)
    try {
      const d = await api.saveVersionParts(version.id, loaded.placed, value)
      setLoaded({ category: d.category, placed: d.placed, hover: { ...HOVER_OFF, ...(d.hover ?? {}) } })
      setSaved(true)
    } catch (e) {
      setError(e)
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="card" aria-label="How it hovers">
      <h3>How it hovers</h3>
      <p className="muted small">
        A loop for something that floats. Mix the four sliders as you like; all at none means no hover. Run Make it move again after you save to see the change.
      </p>
      {HOVER_MOTIONS.map((m) => (
        <label key={m} className="col" style={{ gap: 4, marginBottom: 8 }}>
          <span>
            <strong>{HOVER_LABEL[m].name}</strong> <span className="muted small">{HOVER_LABEL[m].does}</span>: {hoverWords(value[m])}
          </span>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={value[m]}
            onChange={(e) => {
              setValue({ ...value, [m]: Number(e.target.value) })
              setSaved(false)
            }}
            style={{ width: '100%', minHeight: 44, touchAction: 'pan-x' }}
            aria-label={`${HOVER_LABEL[m].name}, from none to a lot`}
          />
        </label>
      ))}
      <div className="row" style={{ gap: 8, alignItems: 'center', marginTop: 8, flexWrap: 'wrap' }}>
        <button type="button" className="btn" disabled={!dirty || busy} onClick={() => void save()}>
          Save how it hovers
        </button>
        {saved && !dirty && (
          <span className="muted small">{hoverOn(value) ? 'Saved. Run Make it move again to apply it.' : 'Saved. No hover: the clip is removed when Make it move runs again.'}</span>
        )}
      </div>
      <ErrorText error={error} />
    </section>
  )
}
