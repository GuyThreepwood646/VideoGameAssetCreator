// The step 5 tool for soft spots: a press near a spot's centre grabs it and dragging moves it over the surface; a press
// anywhere else adds a spot there. Each add and each finished drag is one undo step (the owner's history).
import type * as THREE from 'three'
import type { SoftSpot } from '../../api'
import { restPoint, type Point } from '../../declaredPoints'
import type { ViewerModel, ViewerTool } from '../../viewerTool'

// A spot's centre can be grabbed this close: at least this share of the model's height, or half the spot's radius.
export const GRAB_SHARE = 0.025

// A spot's radius as a share of the model's height: the solver takes 0.02 to 0.5 (SIZE_RANGE); the slider runs from the
// smallest in half-percent steps, and the minus and plus buttons step one for fine sizes on a touch screen.
export const SIZE_MIN = 0.02
export const SIZE_MAX = 0.3
export const SIZE_STEP = 0.005

export function stepSize(size: number, steps: number): number {
  const next = Math.round((size + steps * SIZE_STEP) / SIZE_STEP) * SIZE_STEP
  return Number(Math.min(SIZE_MAX, Math.max(SIZE_MIN, next)).toFixed(3))
}

export const NEW_SPOT_SIZE = 0.12
export const NEW_SPOT_SOFTNESS = 0.6

// The model's height in the space spot centres are given in (the meshes' own geometry, as restPoint returns it).
export function modelHeight(model: ViewerModel | null): number {
  let lo = Infinity
  let hi = -Infinity
  for (const m of model?.meshes ?? []) {
    const pos = m.geometry?.getAttribute('position') as THREE.BufferAttribute | undefined
    if (!pos) continue
    for (let i = 0; i < pos.count; i++) {
      const y = pos.getY(i)
      if (y < lo) lo = y
      if (y > hi) hi = y
    }
  }
  return Number.isFinite(lo) && hi > lo ? hi - lo : 1.8
}

// The index of the spot whose centre is nearest p and within grabbing reach, or -1.
export function grabbedSpot(spots: SoftSpot[], p: Point, height: number): number {
  let best = -1
  let bestD = Infinity
  spots.forEach((s, i) => {
    const d = Math.hypot(p[0] - s.at[0], p[1] - s.at[1], p[2] - s.at[2])
    const reach = Math.max(GRAB_SHARE * height, 0.5 * s.size * height)
    if (d <= reach && d < bestD) {
      best = i
      bestD = d
    }
  })
  return best
}

export function withSpotAt(spots: SoftSpot[], idx: number, p: Point): SoftSpot[] {
  return spots.map((s, i) => (i === idx ? { ...s, at: [p[0], p[1], p[2]] } : s))
}

export function newSpot(spots: SoftSpot[], p: Point): SoftSpot {
  const names = new Set(spots.map((s) => s.name))
  let n = spots.length + 1
  while (names.has(`spot ${n}`)) n++
  return { name: `spot ${n}`, kind: 'flesh', at: [p[0], p[1], p[2]], size: NEW_SPOT_SIZE, softness: NEW_SPOT_SOFTNESS }
}

type ToolOpts = {
  height: number
  spots: { readonly current: SoftSpot[] }
  // Live change while dragging, not an undo step.
  show: (spots: SoftSpot[]) => void
  // A finished change: one undo step from `before` to `next`.
  commit: (label: string, before: SoftSpot[], next: SoftSpot[]) => void
}

export function softSpotTool({ height, spots: latest, show, commit }: ToolOpts): ViewerTool {
  const current = () => latest.current
  let drag: { idx: number; before: SoftSpot[]; moved: boolean } | null = null
  const setCursor = (ev: PointerEvent, cursor: string) => {
    const el = ev.target as HTMLElement | null
    if (el?.style) el.style.cursor = cursor
  }
  return {
    id: 'soft-spot',
    cursor: 'crosshair',
    still: true,
    down: (hit, ev) => {
      if (!hit) return
      const p = restPoint(hit)
      const spots = current()
      const idx = grabbedSpot(spots, p, height)
      if (idx >= 0) {
        drag = { idx, before: spots, moved: false }
        setCursor(ev, 'grabbing')
      } else {
        commit('add a soft spot', spots, [...spots, newSpot(spots, p)])
      }
    },
    drag: (hit) => {
      if (!drag || !hit) return
      drag.moved = true
      show(withSpotAt(current(), drag.idx, restPoint(hit)))
    },
    up: (_hit, ev) => {
      if (drag?.moved) commit(`move ${drag.before[drag.idx]?.name ?? 'the soft spot'}`, drag.before, current())
      drag = null
      setCursor(ev, 'crosshair')
    },
    hover: (hit, ev) => {
      setCursor(ev, hit && grabbedSpot(current(), restPoint(hit), height) >= 0 ? 'grab' : 'crosshair')
    },
    cancel: () => {
      if (drag?.moved) show(drag.before)
      drag = null
    },
  }
}
