// Pressing a mark: a press that stays within DRAG_PX of where it started (measured on screen, so the same at any zoom)
// selects the mark and leaves it where it is; once past that it is a drag.

export const DRAG_PX = 6
// How far from a mark a finger may land and still take it.
export const TOUCH_PX = 22

export type Point = { x: number; y: number }

export function isDrag(from: Point, now: Point): boolean {
  return Math.hypot(now.x - from.x, now.y - from.y) >= DRAG_PX
}

// The mark a finger at `at` means: the nearest one within reach. Positions are on screen.
export function nearestMark(marks: { joint: string; x: number; y: number }[], at: Point, reach = TOUCH_PX): string | null {
  let best: string | null = null
  let d = reach
  for (const m of marks) {
    const far = Math.hypot(m.x - at.x, m.y - at.y)
    if (far <= d) {
      best = m.joint
      d = far
    }
  }
  return best
}
