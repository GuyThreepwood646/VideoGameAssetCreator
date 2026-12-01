import type { BodyMarks, MarkMove, MarkView, RemovedMark } from '../../api'

// Undo and redo for the body marks. A step is the person's own layer as it was: the marks they placed or moved (and
// whether a redraw made one out of date), the marks they removed, and whether they said "These look right". It goes back
// in one call, so a step is never half undone. The app's own marks are not in it: they come back by themselves where the
// person's layer says nothing.

export type MarkState = { moves: (MarkMove & { stale: boolean })[]; removed: RemovedMark[]; accepted: boolean }

export function snapshotState(d: BodyMarks): MarkState {
  const moves: MarkState['moves'] = []
  for (const [view, joints] of Object.entries(d.marks)) {
    for (const [joint, m] of Object.entries(joints ?? {})) {
      if (m.source === 'you' && m.x !== null && m.y !== null) moves.push({ view: view as MarkView, joint, x: m.x, y: m.y, stale: m.stale })
    }
  }
  return { moves, removed: d.removed.map((r) => ({ ...r })), accepted: d.accepted }
}

// A change the app made on top of marks this page had not seen (another window): its undo would take that other change
// away too, so no step is made and the earlier steps no longer hold.
export function changedElsewhere(before: BodyMarks, after: BodyMarks): boolean {
  return after.rev_from !== before.rev
}
