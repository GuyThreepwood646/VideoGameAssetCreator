// Mark an area: the rules behind the mask a person paints on a picture in Refine. The mask is a picture the
// size of the picture itself: white where the change may happen, black elsewhere. Its edge is softened before it is
// sent, so the backend's blend (imaging.apply_mask) changes the picture gradually at the border.
// Everything here is plain arithmetic or a state machine over pointer events, so it can be tested without a canvas.

export const MIN_ZOOM = 1
export const MAX_ZOOM = 8
// Undo keeps this many earlier masks; the oldest is dropped beyond it.
export const UNDO_LIMIT = 30
// Brush size as a share of the picture's width (the slider shows percent).
export const BRUSH_SHARE_MIN = 0.01
export const BRUSH_SHARE_MAX = 0.15
export const BRUSH_SHARE_DEFAULT = 0.04

export type View = { zoom: number; panX: number; panY: number }
export const FIT_VIEW: View = { zoom: 1, panX: 0, panY: 0 }

export function clampZoom(zoom: number): number {
  return Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, zoom))
}

// Keeps the picture covering the box: at zoom 1 there is no pan, and when zoomed the picture may not be pulled off
// the edge of the box. `w` and `h` are the box size in CSS pixels.
export function clampPan(v: View, w: number, h: number): View {
  const span = (size: number, pan: number) => Math.min(0, Math.max(size - size * v.zoom, pan))
  return { zoom: v.zoom, panX: span(w, v.panX), panY: span(h, v.panY) }
}

// Zoom by `factor`, keeping the box point (ax, ay) where it is under the pointer or the pinch midpoint.
export function zoomAbout(v: View, factor: number, ax: number, ay: number, w: number, h: number): View {
  const zoom = clampZoom(v.zoom * factor)
  const k = zoom / v.zoom
  return clampPan({ zoom, panX: ax - (ax - v.panX) * k, panY: ay - (ay - v.panY) * k }, w, h)
}

// Box point to picture point, given the view. The picture fills the box at zoom 1.
export function boxToPicture(v: View, x: number, y: number, boxW: number, boxH: number, picW: number, picH: number): { x: number; y: number } {
  return { x: ((x - v.panX) / v.zoom / boxW) * picW, y: ((y - v.panY) / v.zoom / boxH) * picH }
}

// Brush diameter in picture pixels for the chosen share of the picture width.
export function brushPixels(share: number, picW: number): number {
  const s = Math.min(BRUSH_SHARE_MAX, Math.max(BRUSH_SHARE_MIN, share))
  return Math.max(2, Math.round(s * picW))
}

// How far the mask edge is softened, in picture pixels: about 1.5 per cent of the width, at least 2.
export function softenPixels(picW: number): number {
  return Math.max(2, Math.round(picW * 0.015))
}

// Undo history of mask snapshots. `past` holds the masks before each change, newest last. A stroke that is abandoned
// (a second finger lands) restores the snapshot taken at its start without adding to the history.
export class MaskHistory<T> {
  private past: T[] = []
  private readonly limit: number
  constructor(limit: number = UNDO_LIMIT) {
    this.limit = limit
  }
  get changes(): number {
    return this.past.length
  }
  push(before: T): void {
    this.past.push(before)
    if (this.past.length > this.limit) this.past.shift()
  }
  // The mask to go back to, or undefined when there is nothing to undo.
  pop(): T | undefined {
    return this.past.pop()
  }
  clear(): void {
    this.past = []
  }
}

// Pointer gestures on the picture. One pointer paints (paint mode) or pans (move mode); two pointers zoom and pan
// together (pinch). A stroke that turns into a pinch is cancelled, so a second finger never leaves a mark.
export type Pointer = { id: number; x: number; y: number }
export type GestureAction =
  | { kind: 'stroke-start'; x: number; y: number }
  | { kind: 'stroke-move'; x: number; y: number }
  | { kind: 'stroke-end' }
  | { kind: 'stroke-cancel' }
  | { kind: 'pan'; dx: number; dy: number }
  | { kind: 'pinch'; factor: number; ax: number; ay: number; dx: number; dy: number }

export class MarkGestures {
  private pointers = new Map<number, Pointer>()
  private strokeId: number | null = null
  private pinchDist = 0
  private pinchMid = { x: 0, y: 0 }

  private mode: 'paint' | 'move'
  constructor(mode: 'paint' | 'move') {
    this.mode = mode
  }

  setMode(mode: 'paint' | 'move'): void {
    this.mode = mode
  }

  get activePointers(): number {
    return this.pointers.size
  }

  down(p: Pointer): GestureAction[] {
    const out: GestureAction[] = []
    this.pointers.set(p.id, { ...p })
    if (this.pointers.size === 1) {
      if (this.mode === 'paint') {
        this.strokeId = p.id
        out.push({ kind: 'stroke-start', x: p.x, y: p.y })
      }
      return out
    }
    if (this.pointers.size === 2) {
      if (this.strokeId !== null) {
        out.push({ kind: 'stroke-cancel' })
        this.strokeId = null
      }
      const [a, b] = [...this.pointers.values()]
      this.pinchDist = Math.hypot(a.x - b.x, a.y - b.y)
      this.pinchMid = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }
    }
    return out
  }

  move(p: Pointer): GestureAction[] {
    const prev = this.pointers.get(p.id)
    if (!prev) return []
    this.pointers.set(p.id, { ...p })
    if (this.pointers.size === 1) {
      if (this.mode === 'paint') {
        return this.strokeId === p.id ? [{ kind: 'stroke-move', x: p.x, y: p.y }] : []
      }
      return [{ kind: 'pan', dx: p.x - prev.x, dy: p.y - prev.y }]
    }
    if (this.pointers.size === 2) {
      const [a, b] = [...this.pointers.values()]
      const dist = Math.hypot(a.x - b.x, a.y - b.y)
      const mid = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }
      const factor = this.pinchDist > 0 && dist > 0 ? dist / this.pinchDist : 1
      const action: GestureAction = { kind: 'pinch', factor, ax: mid.x, ay: mid.y, dx: mid.x - this.pinchMid.x, dy: mid.y - this.pinchMid.y }
      this.pinchDist = dist
      this.pinchMid = mid
      return [action]
    }
    return []
  }

  up(id: number): GestureAction[] {
    const out: GestureAction[] = []
    if (this.strokeId === id) {
      out.push({ kind: 'stroke-end' })
      this.strokeId = null
    }
    this.pointers.delete(id)
    if (this.pointers.size === 1) {
      // A finger left after a pinch: its own position starts the next pan or stroke from here, never from the old one.
      const [rest] = [...this.pointers.values()]
      if (this.mode === 'paint') {
        this.strokeId = null
      }
      this.pinchMid = { x: rest.x, y: rest.y }
    }
    return out
  }

  // Pointer lost (cancelled by the system): ends a stroke without keeping a half-made one.
  cancel(id: number): GestureAction[] {
    const out: GestureAction[] = []
    if (this.strokeId === id) {
      out.push({ kind: 'stroke-cancel' })
      this.strokeId = null
    }
    this.pointers.delete(id)
    return out
  }
}
