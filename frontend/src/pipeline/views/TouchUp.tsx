// Touch up (WP-22, saving WP-23): paint on the model's colour, shine, metal and glow pictures in step 4. Save makes a new clean-up version with
// the paint; until then the paint stays in this page.
import { useState } from 'react'
import { api } from '../../api'
import { BRUSH_MAX, BRUSH_MIN, isShapeMode, type PaintMode, type PaintSettings } from '../../paint/paintSession'
import type { PaintState } from '../../paint/usePaint'
import type { ShapeMode } from '../../shape/shapeSession'
import type { ShapeState } from '../../shape/useShape'

function hexOf(rgb: [number, number, number]): string {
  return '#' + rgb.map((c) => c.toString(16).padStart(2, '0')).join('')
}
function rgbOf(hex: string): [number, number, number] {
  const n = parseInt(hex.slice(1), 16)
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255]
}

const MODES: { id: PaintMode; label: string; hint: string }[] = [
  { id: 'paint', label: 'Brush', hint: 'Paints the colour you pick.' },
  { id: 'smudge', label: 'Smudge', hint: 'Drags the colour under the brush along your stroke, so it blends into what is there.' },
  { id: 'fill', label: 'Fill area', hint: 'One click fills the surface you click where the colour is close to the colour under the click (Match). One undo step.' },
  { id: 'circle', label: 'Circle', hint: 'Drag on the model to size a circle; Shift makes it round. Let go to paint it as one step.' },
  { id: 'rect', label: 'Rectangle', hint: 'Drag on the model to size a rectangle; Shift makes it square. Let go to paint it as one step.' },
  { id: 'erase', label: 'Eraser', hint: 'Puts back the model\'s own picture under the brush.' },
  { id: 'pick', label: 'Eyedropper', hint: 'Click the model to take its colour for the brush.' },
]

function edgeWord(hardness: number): string {
  if (hardness >= 0.95) return 'hard'
  if (hardness <= 0.05) return 'soft'
  return 'medium'
}

export function TouchUp({ paint, painting, onStart, onStop, onSave, saving, saveNote, shapeHeld }: { paint: PaintState; painting: boolean; onStart: () => void; onStop: () => void; onSave: () => void; saving: boolean; saveNote: string | null; shapeHeld: boolean }) {
  const s: PaintSettings = paint.settings
  const cm = Math.round(s.radius * 100)
  return (
    <div className="touch-up" data-testid="touch-up">
      <div className="field-label">Touch up</div>
      <div className="small muted">
        Paint on the colour picture of the model, and on its shine, metal and glow when it has them. Save as a new version to keep it: the new version carries the paint on to the rig and the export. Until you save, the paint stays in this page and is lost when you leave it.
      </div>
      {paint.warnings.map((w) => (
        <div key={w.text} className={w.blocks ? 'warn-text' : 'small'}>
          {w.text}
        </div>
      ))}
      {!paint.blocked && (
        <>
          <div className="touch-up-row">
            {!painting ? (
              <button
                type="button"
                className="btn primary"
                disabled={!paint.modelSaveable || shapeHeld}
                onClick={() => {
                  paint.start()
                  onStart()
                }}
              >
                Start painting
              </button>
            ) : (
              <button type="button" className="btn" onClick={onStop}>
                Stop painting
              </button>
            )}
            {!painting && shapeHeld && <span className="small muted">Your shape edits are showing. Save them as a new version and paint that one, or undo them.</span>}
            {!painting && !paint.modelSaveable && <span className="small muted">Painting is not available on models with separately textured parts yet, because the paint could not be saved.</span>}
            {painting && <span className="small muted">Click or drag on the model. Right-drag turns it. Press Escape to stop.</span>}
          </div>
          {(paint.maps.shine || paint.maps.metal || paint.maps.glow) && (
            <div className="touch-up-row">
              <span className="segmented" role="radiogroup" aria-label="What to paint">
                <button type="button" role="radio" aria-checked={s.target === 'colour'} className={'seg' + (s.target === 'colour' ? ' seg-on' : '')} onClick={() => paint.setSettings({ target: 'colour' })}>
                  Colour <span className="tech-term">base colour</span>
                </button>
                {paint.maps.shine && (
                  <button type="button" role="radio" aria-checked={s.target === 'shine'} className={'seg' + (s.target === 'shine' ? ' seg-on' : '')} onClick={() => paint.setSettings({ target: 'shine' })} title="Shine is the inverse of roughness: 100 percent shine is 0 roughness">
                    Shine <span className="tech-term">inverse of roughness</span>
                  </button>
                )}
                {paint.maps.metal && (
                  <button type="button" role="radio" aria-checked={s.target === 'metal'} className={'seg' + (s.target === 'metal' ? ' seg-on' : '')} onClick={() => paint.setSettings({ target: 'metal' })}>
                    Metal <span className="tech-term">metallic</span>
                  </button>
                )}
                {paint.maps.glow && (
                  <button type="button" role="radio" aria-checked={s.target === 'glow'} className={'seg' + (s.target === 'glow' ? ' seg-on' : '')} onClick={() => paint.setSettings({ target: 'glow', ...(s.mode === 'smudge' || s.mode === 'pick' ? { mode: 'paint' as const } : {}) })} title="Glow makes a surface light up on its own, in its own colour">
                    Glow <span className="tech-term">emission</span>
                  </button>
                )}
              </span>
              {s.target === 'shine' && (
                <label className="small">
                  Shine {Math.round(s.shine * 100)}%{' '}
                  <input type="range" min={0} max={100} value={Math.round(s.shine * 100)} onChange={(e) => paint.setSettings({ shine: Number(e.target.value) / 100 })} aria-label="Shine (inverse of roughness): matt to shiny" />
                </label>
              )}
              {s.target === 'shine' && <span className="small muted">0 is matt, 100 is shiny. This is the inverse of roughness: 100 shine is 0 roughness.</span>}
              {s.target === 'metal' && (
                <label className="small">
                  Metal {Math.round(s.metal * 100)}%{' '}
                  <input type="range" min={0} max={100} value={Math.round(s.metal * 100)} onChange={(e) => paint.setSettings({ metal: Number(e.target.value) / 100 })} aria-label="Metal: not metal to metal" />
                </label>
              )}
              {s.target === 'metal' && <span className="small muted">0 is not metal, 100 is metal.</span>}
              {s.target === 'glow' && (
                <label className="small">
                  Glow {Math.round(s.glow * 100)}%{' '}
                  <input type="range" min={0} max={100} value={Math.round(s.glow * 100)} onChange={(e) => paint.setSettings({ glow: Number(e.target.value) / 100 })} aria-label="Glow: off to full" />
                </label>
              )}
              {s.target === 'glow' && <span className="small muted">The brush makes the colour under it light up by this much. The Eraser turns glow off, also where the model had it. A colour you paint over glow keeps glowing, in the new colour.</span>}
            </div>
          )}
          <div className="touch-up-row">
            <span className="segmented" role="radiogroup" aria-label="What the brush does">
              {MODES.filter((m) => s.target !== 'glow' || (m.id !== 'smudge' && m.id !== 'pick')).map((m) => (
                <button key={m.id} type="button" role="radio" aria-checked={s.mode === m.id} className={'seg' + (s.mode === m.id ? ' seg-on' : '')} onClick={() => paint.setSettings({ mode: m.id })}>
                  {m.label}
                </button>
              ))}
            </span>
            {s.target === 'colour' && s.mode !== 'erase' && s.mode !== 'smudge' && (
              <label className="small">
                Colour{' '}
                <input type="color" value={hexOf(s.rgb)} onChange={(e) => paint.setSettings({ rgb: rgbOf(e.target.value) })} aria-label="Brush colour" />
              </label>
            )}
            {isShapeMode(s.mode) && (
              <span className="segmented" role="radiogroup" aria-label="Shape fill">
                <button type="button" role="radio" aria-checked={s.shapeFilled} className={'seg' + (s.shapeFilled ? ' seg-on' : '')} onClick={() => paint.setSettings({ shapeFilled: true })}>
                  Filled
                </button>
                <button type="button" role="radio" aria-checked={!s.shapeFilled} className={'seg' + (!s.shapeFilled ? ' seg-on' : '')} onClick={() => paint.setSettings({ shapeFilled: false })}>
                  Outline
                </button>
              </span>
            )}
          </div>
          <div className="small muted">{s.target === 'glow' ? (s.mode === 'erase' ? 'Turns glow off under the brush.' : s.mode === 'fill' ? 'One click lights the surface you click, where the colour is close to the colour under the click.' : 'Lights up what you paint over.') : MODES.find((m) => m.id === s.mode)?.hint}</div>
          <div className="touch-up-row">
            {s.mode !== 'fill' && (
              <>
                <label className="small">
                  Size {cm} cm on the model{' '}
                  <input type="range" min={Math.round(BRUSH_MIN * 100)} max={Math.round(BRUSH_MAX * 100)} value={cm} onChange={(e) => paint.setSettings({ radius: Number(e.target.value) / 100 })} aria-label="Brush size in centimetres" />
                </label>
                <label className="small">
                  Edge {edgeWord(s.hardness)}{' '}
                  <input type="range" min={0} max={100} value={Math.round(s.hardness * 100)} onChange={(e) => paint.setSettings({ hardness: Number(e.target.value) / 100 })} aria-label="Edge: soft to hard" />
                </label>
              </>
            )}
            {s.mode === 'fill' && (
              <label className="small">
                Match {Math.round(s.match * 100)}%{' '}
                <input type="range" min={0} max={100} value={Math.round(s.match * 100)} onChange={(e) => paint.setSettings({ match: Number(e.target.value) / 100 })} aria-label="Match: how close a colour must be to fill" />
              </label>
            )}
            <label className="small">
              {s.mode === 'smudge' ? 'How far the colour drags' : 'Strength'} {Math.round(s.strength * 100)}%{' '}
              <input type="range" min={10} max={100} value={Math.round(s.strength * 100)} onChange={(e) => paint.setSettings({ strength: Number(e.target.value) / 100 })} aria-label={s.mode === 'smudge' ? 'How far the colour drags' : 'Strength'} />
            </label>
          </div>
          <div className="touch-up-row small">
            <label>
              <input type="checkbox" checked={s.faceOnly} onChange={(e) => paint.setSettings({ faceOnly: e.target.checked })} /> Only the part I click (one triangle)
            </label>
            <label>
              <input type="checkbox" checked={s.mirror} onChange={(e) => paint.setSettings({ mirror: e.target.checked })} /> Mirror across the middle (left and right)
            </label>
          </div>
          <div className="touch-up-row">
            <button type="button" className="btn" disabled={!paint.canUndo} onClick={paint.undo} title={paint.undoLabel ? `Undo: ${paint.undoLabel} (Ctrl+Z)` : 'Nothing to undo'}>
              Undo{paint.undoCount ? ` (${paint.undoCount})` : ''}
            </button>
            <button type="button" className="btn" disabled={!paint.canRedo} onClick={paint.redo} title={paint.redoLabel ? `Redo: ${paint.redoLabel} (Ctrl+Y)` : 'Nothing to redo'}>
              Redo
            </button>
            {(paint.undoLabel || paint.redoLabel) && (
              <span className="small muted">
                {paint.undoLabel ? `Undo: ${paint.undoLabel}.` : ''} {paint.redoLabel ? `Redo: ${paint.redoLabel}.` : ''}
              </span>
            )}
            <button type="button" className="btn" onClick={paint.resetAll}>
              Back to the original picture
            </button>
          </div>
          <div className="touch-up-row">
            <button type="button" className="btn primary" disabled={!paint.saveable || !paint.canUndo || saving} onClick={onSave}>
              {saving ? 'Saving the paint' : 'Save as a new version'}
            </button>
            {!paint.modelSaveable && <span className="small muted">Save is not available yet for this model: some of its parts have pictures of their own.</span>}
            {paint.saveable && !paint.canUndo && !saving && <span className="small muted">Nothing is painted yet. Paint on the model, then save.</span>}
            {saveNote && <span className="small muted">{saveNote}</span>}
          </div>
          {paint.notice && <div className="small muted">{paint.notice}</div>}
        </>
      )}
    </div>
  )
}

const SHAPE_MODES: { id: ShapeMode; label: string; hint: string }[] = [
  { id: 'pull', label: 'Pull out', hint: 'Raises the surface under the brush, most in the middle, all in one direction. Each pass adds more.' },
  { id: 'push', label: 'Push in', hint: 'Sinks the surface under the brush, most in the middle. Each pass adds more; a thin part dents and stops before it goes through.' },
  { id: 'smooth', label: 'Smooth', hint: 'Evens out lumps under the brush.' },
  { id: 'flatten', label: 'Flatten', hint: 'Levels the area under the brush.' },
  { id: 'remove', label: 'Remove part', hint: 'One tap takes away a loose piece. The main body of the model stays.' },
]
const SHAPE_SIZE_MIN_CM = 1
const SHAPE_SIZE_MAX_CM = 40

// The shape brushes, beside the paint: they move the model's surface and take away loose pieces, and save as a new
// clean-up version. blocked is why they cannot start, or null.
export function ShapeBrushes({ shape, shaping, onStart, onStop, onSave, saving, saveNote, blocked }: { shape: ShapeState; shaping: boolean; onStart: () => void; onStop: () => void; onSave: () => void; saving: boolean; saveNote: string | null; blocked: string | null }) {
  const s = shape.settings
  const cm = Math.round(s.radius * 100)
  return (
    <div className="touch-up" data-testid="shape-brushes">
      <div className="field-label">Shape</div>
      <div className="small muted">Move the surface of the model by hand. Save as a new version to keep it: the new version carries the shape on to the rig and the export. Until you save, the edits stay in this page and are lost when you leave it.</div>
      <div className="touch-up-row">
        {!shaping ? (
          <button
            type="button"
            className="btn primary"
            disabled={!!blocked}
            onClick={() => {
              shape.start()
              onStart()
            }}
          >
            Start shaping
          </button>
        ) : (
          <button type="button" className="btn" onClick={onStop}>
            Stop shaping
          </button>
        )}
        {!shaping && blocked && <span className="small muted">{blocked}</span>}
        {shaping && <span className="small muted">Click or drag on the model. Right-drag or two fingers turn it. Press Escape to stop.</span>}
      </div>
      {(shaping || shape.canUndo || shape.canRedo) && (
        <>
          <div className="touch-up-row">
            <span className="segmented" role="radiogroup" aria-label="What the shape brush does">
              {SHAPE_MODES.map((m) => (
                <button key={m.id} type="button" role="radio" aria-checked={s.mode === m.id} className={'seg' + (s.mode === m.id ? ' seg-on' : '')} onClick={() => shape.setSettings({ mode: m.id })}>
                  {m.label}
                </button>
              ))}
            </span>
          </div>
          <div className="small muted">{SHAPE_MODES.find((m) => m.id === s.mode)?.hint}</div>
          {s.mode !== 'remove' && (
            <div className="touch-up-row">
              <label className="small">
                Size {cm} cm on the model{' '}
                <input type="range" min={SHAPE_SIZE_MIN_CM} max={SHAPE_SIZE_MAX_CM} value={cm} onChange={(e) => shape.setSettings({ radius: Number(e.target.value) / 100 })} aria-label="Shape brush size in centimetres" />
              </label>
              <label className="small">
                Strength {Math.round(s.strength * 100)}%{' '}
                <input type="range" min={10} max={100} value={Math.round(s.strength * 100)} onChange={(e) => shape.setSettings({ strength: Number(e.target.value) / 100 })} aria-label="Shape brush strength" />
              </label>
            </div>
          )}
          <div className="touch-up-row">
            <button type="button" className="btn" disabled={!shape.canUndo} onClick={shape.undo} title={shape.undoLabel ? `Undo: ${shape.undoLabel} (Ctrl+Z)` : 'Nothing to undo'}>
              Undo{shape.undoCount ? ` (${shape.undoCount})` : ''}
            </button>
            <button type="button" className="btn" disabled={!shape.canRedo} onClick={shape.redo} title={shape.redoLabel ? `Redo: ${shape.redoLabel} (Ctrl+Y)` : 'Nothing to redo'}>
              Redo
            </button>
            {(shape.undoLabel || shape.redoLabel) && (
              <span className="small muted">
                {shape.undoLabel ? `Undo: ${shape.undoLabel}.` : ''} {shape.redoLabel ? `Redo: ${shape.redoLabel}.` : ''}
              </span>
            )}
            <button type="button" className="btn" disabled={!shape.canUndo} onClick={shape.resetAll}>
              Back to the original shape
            </button>
          </div>
          <div className="touch-up-row">
            <button type="button" className="btn primary" disabled={!shape.dirty || !shape.canUndo || saving} onClick={onSave}>
              {saving ? 'Saving the shape' : 'Save the shape as a new version'}
            </button>
            {!shape.canUndo && !saving && <span className="small muted">Nothing is changed yet. Shape the model, then save.</span>}
            {saveNote && <span className="small muted">{saveNote}</span>}
          </div>
          {shape.notice && <div className="small warn-text">{shape.notice}</div>}
        </>
      )}
    </div>
  )
}

// Smooth the paint (WP-24): on a painted clean-up, a new version with the paint smoothed inside its own mask. The
// backend refuses it for any other version; Adjust, Refine and Try again stay refused on the painted version.
const SMOOTH_CHOICES: { id: 'light' | 'strong'; label: string; hint: string }[] = [
  { id: 'light', label: 'Light', hint: 'takes off the speckle and the hardest brush edges' },
  { id: 'strong', label: 'Strong', hint: 'softer again: three passes' },
]

export function SmoothPaint({ versionId, smoothed, onDone }: { versionId: string; smoothed: string | null; onDone?: () => void }) {
  const [strength, setStrength] = useState<'light' | 'strong'>('light')
  const [busy, setBusy] = useState(false)
  const [note, setNote] = useState<string | null>(null)
  const run = async () => {
    setBusy(true)
    setNote(null)
    try {
      await api.smooth(versionId, { strength })
      setNote('Saved. The smoothed version appears here when it is made. Keep it to carry the paint on to the rig and the export.')
      onDone?.()
    } catch (e) {
      setNote(e instanceof Error ? e.message : 'Could not smooth the paint. Try again.')
    } finally {
      setBusy(false)
    }
  }
  const chosen = SMOOTH_CHOICES.find((c) => c.id === strength)
  return (
    <div className="touch-up" data-testid="smooth-paint">
      <div className="field-label">Smooth the paint</div>
      <div className="small muted">
        Evens out the speckle and rough colour inside the painted area only. Colours outside it, and the edges between different painted colours, stay as they are. Saves as a new version.
        {smoothed ? ` This version is already smoothed (${smoothed}).` : ''}
      </div>
      <div className="small muted">Smooth evens out the painted colour. To blend the paint's edge into the picture, paint with a softer edge.</div>
      <div className="touch-up-row">
        <span className="segmented" role="radiogroup" aria-label="How much to smooth">
          {SMOOTH_CHOICES.map((c) => (
            <button key={c.id} type="button" role="radio" aria-checked={strength === c.id} className={'seg' + (strength === c.id ? ' seg-on' : '')} onClick={() => setStrength(c.id)}>
              {c.label}
            </button>
          ))}
        </span>
        <span className="small muted">{chosen?.hint}</span>
      </div>
      <div className="touch-up-row">
        <button type="button" className="btn primary" disabled={busy} onClick={run}>
          {busy ? 'Smoothing the paint' : 'Smooth the paint'}
        </button>
        {note && <span className="small muted">{note}</span>}
      </div>
    </div>
  )
}
