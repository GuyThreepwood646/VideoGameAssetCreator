// The shape brush state for one loaded model, in the shape of usePaint: the settings, the session (made when shaping
// starts) and the viewer tool.
import { useEffect, useReducer, useRef, useState } from 'react'
import type { ViewerModel, ViewerTool } from '../viewerTool'
import { DEFAULT_SHAPE, ShapeSession, type ReshapeBody, type ShapeSettings } from './shapeSession'

export type ShapeState = {
  settings: ShapeSettings
  setSettings: (next: Partial<ShapeSettings>) => void
  // Makes the session for the model (once). Call before shaping starts.
  start: () => void
  toolFor: (model: ViewerModel) => ViewerTool | null
  undo: () => void
  redo: () => void
  resetAll: () => void
  canUndo: boolean
  canRedo: boolean
  undoCount: number
  undoLabel: string | null
  redoLabel: string | null
  // True while the shape differs from the last saved one.
  dirty: boolean
  markSaved: () => void
  notice: string | null
  // Finds and marks the knots of the whole model; untangleKnots fixes all of them as one undo step.
  findKnots: () => void
  untangleKnots: () => void
  clearKnots: () => void
  knotCount: number
  saveBody: () => ReshapeBody | null
}

type Active = { model: ViewerModel; session: ShapeSession; tool: ViewerTool; baseline: number }

export function useShape(model: ViewerModel | null): ShapeState {
  const [settings, setSettingsState] = useState<ShapeSettings>(DEFAULT_SHAPE)
  const settingsRef = useRef(settings)
  useEffect(() => {
    settingsRef.current = settings
  }, [settings])
  const [, bump] = useReducer((n: number) => n + 1, 0)
  const [notice, setNotice] = useState<string | null>(null)
  const [held, setActive] = useState<Active | null>(null)
  const active = held && held.model === model ? held : null

  const start = () => {
    if (!model || active) return
    const session = new ShapeSession(model)
    const tool = session.tool(() => settingsRef.current, {
      changed: () => {
        setNotice(null)
        bump()
      },
      notice: setNotice,
    })
    setActive({ model, session, tool, baseline: session.editMark })
  }
  const act = (run: (s: ShapeSession) => void) => {
    if (!active) return
    run(active.session)
    setNotice(null)
    bump()
  }

  return {
    settings,
    setSettings: (next) => setSettingsState((s) => ({ ...s, ...next })),
    start,
    toolFor: (m) => (active && active.model === m ? active.tool : null),
    undo: () => act((s) => s.undo()),
    redo: () => act((s) => s.redo()),
    resetAll: () => act((s) => s.resetAll()),
    canUndo: active?.session.canUndo ?? false,
    canRedo: active?.session.canRedo ?? false,
    undoCount: active?.session.undoCount ?? 0,
    undoLabel: active?.session.undoLabel ?? null,
    redoLabel: active?.session.redoLabel ?? null,
    dirty: !!active && active.session.editMark !== active.baseline,
    markSaved: () => setActive((a) => (a ? { ...a, baseline: a.session.editMark } : a)),
    notice,
    findKnots: () => {
      if (!active) return
      const n = active.session.findKnots()
      setNotice(n ? null : 'No knots found. Knots are dense, crumpled clumps of tiny triangles; anything larger or made of normal triangles is left for you to judge.')
      bump()
    },
    untangleKnots: () => act((s) => s.untangleKnots()),
    clearKnots: () => act((s) => s.clearKnots()),
    knotCount: active?.session.knotCount ?? 0,
    saveBody: () => active?.session.saveBody() ?? null,
  }
}
