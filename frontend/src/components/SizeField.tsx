// "How big is it?": one field, showing the app's reading of the description and where it came from, editable.
// Left alone nothing is stored and step 4 reads the description as before (backend vgac/asset_size.py).
import { useEffect, useState } from 'react'
import { api, type Asset, type AssetSize, type SizeReading } from '../api'
import { axisWord, metres, SIZE_INFO, sizeAxisOf } from '../help'
import { GRID_OTHER_SIZE, sizeInWords, sizeAnswer, sizeShown } from '../sizeAnswer'
import { Info } from './Info'

const FOOTPRINTS = ['auto', '1x1', '2x1', '2x2', '4x1', '4x4']
const HEIGHTS = ['auto', '0.5', '1', '3', '4']

// The reading for a description, asked again a moment after the typing stops.
function useSizeReading(category: string, prompt: string): SizeReading | null {
  const [reading, setReading] = useState<SizeReading | null>(null)
  useEffect(() => {
    if (!category || category === 'material') return
    let alive = true
    const wait = window.setTimeout(() => {
      api.sizeReading(category, prompt).then(
        (r) => alive && setReading(r),
        () => alive && setReading(null),
      )
    }, 300)
    return () => {
      alive = false
      window.clearTimeout(wait)
    }
  }, [category, prompt])
  return category === 'material' ? null : reading
}

export function SizeField({ category, prompt, value, onChange, disabled }: { category: string; prompt: string; value: AssetSize | null; onChange: (v: AssetSize | null) => void; disabled?: boolean }) {
  const reading = useSizeReading(category, prompt)
  const info = SIZE_INFO[category]
  if (!info || info.axis === null) return null
  const grid = info.axis === 'grid'
  const said = reading ? sizeInWords(reading, metres) : ''
  return (
    <div className="field size-field">
      <span className="field-label">
        How big is it?
        <Info term="term.asset_size" />
      </span>
      {grid ? (
        <div className="row-gap">
          <label className="small">
            Size on the grid{' '}
            <select value={value?.grid_footprint ?? 'auto'} disabled={disabled} onChange={(e) => onChange(sizeAnswer(value, { grid_footprint: e.target.value }))}>
              {FOOTPRINTS.map((f) => (
                <option key={f} value={f}>
                  {f === 'auto' ? 'Automatic' : `${f.replace('x', ' by ')} squares`}
                </option>
              ))}
            </select>
          </label>
          <label className="small">
            How tall{' '}
            <select value={String(value?.grid_height ?? 'auto')} disabled={disabled} onChange={(e) => onChange(sizeAnswer(value, { grid_height: e.target.value }))}>
              {HEIGHTS.map((h) => (
                <option key={h} value={h}>
                  {h === 'auto' ? 'Automatic' : `${h} m`}
                </option>
              ))}
            </select>
          </label>
        </div>
      ) : (
        <label className="row-gap">
          <input
            type="number"
            inputMode="decimal"
            min={0.01}
            max={100}
            step="any"
            aria-label={`${info.label} In metres`}
            disabled={disabled}
            value={value?.size_m ?? ''}
            placeholder={reading ? String(metres(reading.size_m)) : ''}
            onChange={(e) => onChange(sizeAnswer(value, { size_m: e.target.value }))}
          />
          <span className="small">
            m {info.word ?? axisWord(sizeAxisOf(category), category)}
          </span>
        </label>
      )}
      {grid && <div className="muted small">{GRID_OTHER_SIZE}</div>}
      <div className="muted small described-size">{sizeShown(value, said)}</div>
    </div>
  )
}

// The same field on the asset's own page: the current size in one line, and an editor behind Edit.
export function SizeSetting({ asset, onSaved, onError }: { asset: Asset; onSaved: () => void; onError: (e: unknown) => void }) {
  const [open, setOpen] = useState(false)
  const [value, setValue] = useState<AssetSize | null>(asset.size ?? null)
  const [busy, setBusy] = useState(false)
  const reading = useSizeReading(asset.category, asset.prompt)
  if (!SIZE_INFO[asset.category] || SIZE_INFO[asset.category].axis === null) return null
  const save = async () => {
    setBusy(true)
    try {
      await api.updateAsset(asset.id, { size: value ?? {} })
      setOpen(false)
      onSaved()
    } catch (e) {
      onError(e)
    } finally {
      setBusy(false)
    }
  }
  const stored = asset.size
  const line = stored
    ? stored.size_m !== undefined
      ? `${metres(stored.size_m)} m (your answer)`
      : `${stored.grid_footprint ?? 'Automatic'} squares, ${stored.grid_height ? `${stored.grid_height} m tall` : 'automatic height'} (your answer)`
    : reading
      ? `${metres(reading.size_m)} m (the app's reading)`
      : ''
  return (
    <div className="muted small size-setting">
      Size: {line}{' '}
      <button
        type="button"
        className="link small tap"
        aria-expanded={open}
        onClick={() => {
          setValue(asset.size ?? null)
          setOpen(!open)
        }}
      >
        Edit
      </button>
      {open && (
        <div>
          <SizeField category={asset.category} prompt={asset.prompt} value={value} onChange={setValue} disabled={busy} />
          <div className="muted small">It is used from the next clean-up (step 4) on.</div>
          <div className="row-gap">
            <button type="button" className="small-btn" disabled={busy} onClick={save}>
              Save size
            </button>
            <button type="button" className="link small" onClick={() => setOpen(false)}>
              Cancel
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
