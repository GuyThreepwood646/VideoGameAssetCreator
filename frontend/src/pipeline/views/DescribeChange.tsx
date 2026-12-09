// Touch up "Describe a change": the person marks a part of the model with the brush (the same ring, shapes and Undo as
// paint), types the change, and the app makes a new clean-up version with that part redrawn (backend describe.py).
//
// The mark is painted by a paint session of its own, so it never mixes with the person's paint: its tint is laid on the
// model while marking, and the model's own pictures are put back when marking ends.
import { useEffect, useReducer, useRef, useState } from 'react'
import type * as THREE from 'three'
import { api } from '../../api'
import { BRUSH_MAX, BRUSH_MIN, DEFAULT_PAINT, modelSaveable, PaintSession, type PaintMode, type PaintSettings } from '../../paint/paintSession'
import { BrushBar, BrushSize } from './BrushBar'
import type { ViewerModel, ViewerTool } from '../../viewerTool'
import { markBytes, restoreMaterials, snapshotMaterials, viewInModel, watchCamera } from './describeMark'

// The pointer tool the viewer uses while marking, with what the page's Undo keys and Escape need.
export type MarkTool = { tool: ViewerTool; undo: () => void; redo: () => void; stop: () => void }

const MARK: PaintSettings = { ...DEFAULT_PAINT, rgb: [255, 0, 170], strength: 0.65, hardness: 1 }

const MARK_MODES: { id: PaintMode; label: string; hint: string }[] = [
  { id: 'paint', label: 'Brush', hint: 'Paint over the part you want to change.' },
  { id: 'circle', label: 'Circle', hint: 'Drag on the model to mark a circle.' },
  { id: 'rect', label: 'Rectangle', hint: 'Drag on the model to mark a rectangle.' },
  { id: 'erase', label: 'Eraser', hint: 'Takes the mark off under the brush.' },
]

// A PNG of one byte per texel (rows as the picture), as base64 text.
function maskPng(bytes: Uint8ClampedArray<ArrayBuffer>, width: number, height: number): string {
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext('2d')
  if (!ctx) throw new Error('This browser cannot make the picture of the mark.')
  ctx.putImageData(new ImageData(bytes, width, height), 0, 0)
  return canvas.toDataURL('image/png').split(',', 2)[1]
}

type Marking = { session: PaintSession; handle: MarkTool; end: () => void; camera: () => THREE.Camera | null }

export function DescribeChange({ model, versionId, words, blocked, onMarking, onSaved, bar }: { words?: { text: string; nonce: number } | null; model: ViewerModel | null; versionId: string; blocked: string | null; onMarking: (mark: MarkTool | null) => void; onSaved?: () => void; bar: HTMLElement | null }) {
  const [settings, setSettings] = useState<PaintSettings>(MARK)
  const settingsRef = useRef(settings)
  useEffect(() => {
    settingsRef.current = settings
  }, [settings])
  const [marking, setMarking] = useState<Marking | null>(null)
  const [, bump] = useReducer((n: number) => n + 1, 0)
  const [instruction, setInstruction] = useState('')
  const [relief, setRelief] = useState(false)
  const [busy, setBusy] = useState(false)
  const [note, setNote] = useState<string | null>(null)
  useEffect(() => {
    if (!words) return
    setInstruction(words.text)
    setNote('Your words are filled in. Press Mark an area, then paint the spot they are about.')
  }, [words?.nonce]) // eslint-disable-line react-hooks/exhaustive-deps
  const current = useRef<Marking | null>(null)
  const onMarkingRef = useRef(onMarking)
  useEffect(() => {
    onMarkingRef.current = onMarking
  }, [onMarking])

  const stop = () => {
    const m = current.current
    if (!m) return
    current.current = null
    m.end()
    setMarking(null)
    onMarkingRef.current(null)
  }
  // Another model in the viewer, or leaving the page: the mark goes and the model gets its pictures back.
  const stopRef = useRef(stop)
  useEffect(() => {
    stopRef.current = stop
  })
  useEffect(() => () => stopRef.current(), [model, versionId])

  const start = () => {
    if (!model || current.current) return
    const materials = snapshotMaterials(model)
    const session = new PaintSession(model)
    const watch = watchCamera(model)
    const tool = session.tool(() => settingsRef.current, {
      picked: () => {},
      changed: () => bump(),
      renderer: () => model.renderer,
      notice: (text) => setNote(text),
    })
    const handle: MarkTool = {
      tool,
      undo: () => {
        session.undo(model.renderer)
        bump()
      },
      redo: () => {
        session.redo(model.renderer)
        bump()
      },
      stop: () => stopRef.current(),
    }
    const next: Marking = {
      session,
      handle,
      camera: watch.camera,
      end: () => {
        tool.cancel?.()
        watch.stop()
        restoreMaterials(materials)
        for (const layer of session.layers) layer.texture.dispose()
      },
    }
    current.current = next
    setMarking(next)
    setNote(null)
    onMarkingRef.current(handle)
  }

  const send = async () => {
    const m = current.current
    if (!m || !model) return
    const layer = m.session.saveableMaps()?.colour
    const camera = m.camera()
    if (!layer || !camera) {
      setNote('The model is still drawing. Try again in a moment.')
      return
    }
    const bytes = markBytes(layer.changedMask())
    if (!bytes) {
      setNote('Nothing is marked yet. Paint over the part you want to change.')
      return
    }
    setBusy(true)
    setNote(null)
    try {
      const body = { instruction: instruction.trim(), mask_png: maskPng(bytes, layer.width, layer.height), view: viewInModel(model.meshes[0], camera), relief }
      await api.describe(versionId, body)
      stop()
      setNote('Started. The new version appears here when it is made. Keep it to carry the change on to the rig and the export.')
      onSaved?.()
    } catch (e) {
      setNote(e instanceof Error ? e.message : 'Could not start the change. Try again.')
    } finally {
      setBusy(false)
    }
  }

  const cannot = !model ? 'The model is still loading.' : !modelSaveable(model) ? 'Not available yet on models with separately textured parts.' : blocked
  return (
    <div className="touch-up" data-testid="describe-change">
      <div className="field-label">Describe a change</div>
      <div className="small muted">Mark a part of the model, type what you want there, and only that part is redrawn. It makes a new version; this one stays.</div>
      <div className="touch-up-row">
        {!marking && (
          <button type="button" className="btn primary" disabled={!!cannot} onClick={start}>
            Mark an area
          </button>
        )}
        {!marking && cannot && <span className="small muted">{cannot}</span>}
        {marking && <span className="small muted">Turn the model so the part faces you, then paint over it. The brush settings are in the bar above the model. Right-drag or two fingers turn it. Press Escape to stop.</span>}
      </div>
      {marking && (
        <BrushBar el={bar}>
          <div className="brush-bar-inner" data-testid="mark-bar">
            <div className="brush-bar-row">
              <button type="button" className="btn" onClick={stop}>
                Cancel
              </button>
              <button type="button" className="btn" disabled={!marking.session.canUndo} onClick={marking.handle.undo}>
                Undo{marking.session.undoCount ? ` (${marking.session.undoCount})` : ''}
              </button>
              <button type="button" className="btn" disabled={!marking.session.canRedo} onClick={marking.handle.redo}>
                Redo
              </button>
            </div>
            <div className="brush-bar-row">
              <span className="segmented" role="radiogroup" aria-label="How to mark">
                {MARK_MODES.map((x) => (
                  <button key={x.id} type="button" role="radio" aria-checked={settings.mode === x.id} className={'seg' + (settings.mode === x.id ? ' seg-on' : '')} onClick={() => setSettings((s) => ({ ...s, mode: x.id }))} title={x.hint}>
                    {x.label}
                  </button>
                ))}
              </span>
            </div>
            <div className="brush-bar-row">
              <BrushSize radius={settings.radius} min={BRUSH_MIN} max={BRUSH_MAX} label="Marking brush size" onChange={(radius) => setSettings((s) => ({ ...s, radius }))} />
            </div>
          </div>
        </BrushBar>
      )}
      {marking && (
        <>
          <div className="small muted">{MARK_MODES.find((x) => x.id === settings.mode)?.hint}</div>
          <label className="small">
            What should change there?
            <textarea rows={2} maxLength={500} value={instruction} onChange={(e) => setInstruction(e.target.value)} placeholder="For example: add gold filigree to the breastplate" />
          </label>
          <div className="touch-up-row small">
            <label>
              <input type="checkbox" checked={relief} onChange={(e) => setRelief(e.target.checked)} /> Raised detail (for engraving, rivets and the like)
            </label>
          </div>
          <div className="touch-up-row">
            <button type="button" className="btn primary" disabled={busy || !instruction.trim() || !marking.session.canUndo} onClick={send}>
              {busy ? 'Starting' : 'Make the change'}
            </button>
            {!marking.session.canUndo && <span className="small muted">Nothing is marked yet.</span>}
          </div>
        </>
      )}
      {note && <div className="small muted">{note}</div>}
    </div>
  )
}
