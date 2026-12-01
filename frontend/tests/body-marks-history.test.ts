import test from 'node:test'
import assert from 'node:assert/strict'
import { changedElsewhere, snapshotState, type MarkState } from '../src/pipeline/views/marksHistory'
import { DRAG_PX, isDrag, nearestMark } from '../src/pipeline/views/marksPress'
import { ONLY_SEEN, pictureWords, removedWords, taken, unseen } from '../src/pipeline/views/BodyMarks'
import type { BodyMarks, MarkView } from '../src/api'

type Spot = { x: number; y: number } | null

// What the app keeps, and how it answers: the app's marks, the person's moves and removals over them, as the endpoints do.
class Doc {
  auto: Record<string, Spot>
  state: MarkState = { moves: [], removed: [], accepted: false }
  rev = 0
  id: string
  constructor(auto: Record<string, Spot>, id = 'v1') {
    this.auto = auto
    this.id = id
  }
  set(s: MarkState): this {
    this.state = structuredClone(s)
    this.rev++
    return this
  }
  move(view: MarkView, joint: string, x: number, y: number, stale = false): this {
    const s = this.without(view, joint)
    return this.set({ ...s, moves: [...s.moves, { view, joint, x, y, stale }] })
  }
  remove(view: MarkView, joint: string, by = this.id): this {
    const s = this.without(view, joint)
    return this.set({ ...s, removed: [...s.removed, { view, joint, by }] })
  }
  reset(view: MarkView, joint: string): this {
    return this.set({ ...this.without(view, joint), accepted: false })
  }
  without(view: MarkView, joint: string): MarkState {
    const keep = (m: { view: string; joint: string }) => m.view !== view || m.joint !== joint
    return { ...this.state, moves: this.state.moves.filter(keep), removed: this.state.removed.filter(keep) }
  }
  answer(from: string | null = null): BodyMarks {
    const marks: Record<string, Record<string, unknown>> = {}
    const automatic: Record<string, Record<string, unknown>> = {}
    const placeholders: Record<string, Record<string, unknown>> = {}
    for (const [k, spot] of Object.entries(this.auto)) {
      const [view, joint] = k.split('|')
      automatic[view] = { ...automatic[view], [joint]: spot ?? { x: null, y: null } }
      marks[view] = { ...marks[view], [joint]: { x: spot?.x ?? null, y: spot?.y ?? null, source: 'app', sure: true, guessed: false, stale: false, seen: !!spot, removed: false } }
      if (!spot) placeholders[view] = { ...placeholders[view], [joint]: { x: 1, y: 1 } }
    }
    for (const m of this.state.moves) marks[m.view][m.joint] = { x: m.x, y: m.y, source: 'you', sure: true, guessed: false, stale: m.stale, seen: true, removed: false }
    for (const r of this.state.removed) marks[r.view][r.joint] = { x: null, y: null, source: 'app', sure: false, guessed: false, stale: false, seen: false, removed: true }
    return { version_id: this.id, marks, automatic, placeholders, removed: structuredClone(this.state.removed), accepted: this.state.accepted, rev: String(this.rev), rev_from: from, names: {} } as unknown as BodyMarks
  }
}

const doc = () => new Doc({ 'front|chin': { x: 10, y: 20 }, 'front|knee_L': { x: 30, y: 40 }, 'left|elbow_R': null, 'left|knee_L': { x: 5, y: 6 } })

// Undo gives back exactly what was there; redo exactly what came after.
function thereAndBack(d: Doc, change: (d: Doc) => void) {
  const before = d.answer()
  const a = snapshotState(before)
  change(d)
  const after = d.answer()
  const b = snapshotState(after)
  d.set(a)
  assert.deepEqual(d.answer().marks, before.marks)
  assert.deepEqual(d.answer().removed, before.removed)
  assert.equal(d.answer().accepted, before.accepted)
  d.set(b)
  assert.deepEqual(d.answer().marks, after.marks)
  assert.deepEqual(d.answer().removed, after.removed)
  assert.equal(d.answer().accepted, after.accepted)
}

test('a step is the person\'s layer: their marks and removals, never the app\'s own marks', () => {
  const d = doc().move('front', 'chin', 12, 20).remove('front', 'knee_L')
  assert.deepEqual(snapshotState(d.answer()), { moves: [{ view: 'front', joint: 'chin', x: 12, y: 20, stale: false }], removed: [{ view: 'front', joint: 'knee_L', by: 'v1' }], accepted: false })
})

test('undo of a move gives the mark back to the app', () => {
  const d = doc()
  thereAndBack(d, (x) => x.move('front', 'chin', 15, 20))
  d.set(snapshotState(doc().answer()))
  assert.equal(d.answer().marks.front!.chin.source, 'app')
})

test('undo of placing a mark the app could not see takes it off again', () => thereAndBack(doc(), (d) => d.move('left', 'elbow_R', 7, 8)))

test('undo of removing one of the app\'s marks brings it back as the app\'s, not as the person\'s', () => {
  const d = doc()
  const before = snapshotState(d.answer())
  d.remove('front', 'knee_L')
  d.set(before)
  assert.deepEqual([d.answer().marks.front!.knee_L.source, d.answer().marks.front!.knee_L.x], ['app', 30])
  thereAndBack(doc(), (x) => x.remove('front', 'knee_L'))
})

test('undo of removing a moved mark brings the move back, out of date where it was', () => {
  thereAndBack(doc().move('front', 'knee_L', 33, 40), (d) => d.remove('front', 'knee_L'))
  thereAndBack(doc().move('front', 'knee_L', 33, 40, true), (d) => d.remove('front', 'knee_L'))
})

test('undo of removing every mark restores moved, placed, removed and untouched marks and the accept together', () => {
  const d = doc().move('front', 'chin', 12, 20).move('left', 'elbow_R', 7, 8).remove('front', 'knee_L', 'v0')
  d.set({ ...d.state, accepted: true })
  thereAndBack(d, (x) => {
    for (const k of Object.keys(x.auto)) x.remove(...(k.split('|') as [MarkView, string]))
  })
})

test('undo of putting back the app\'s marks brings back moves, removals and the accept', () => {
  const d = doc().move('front', 'chin', 12, 20).remove('front', 'knee_L', 'v0')
  d.set({ ...d.state, accepted: true })
  thereAndBack(d, (x) => x.set({ moves: [], removed: [], accepted: false }))
})

test('undo of putting back one removed mark removes it again, on the version it was removed on', () => {
  thereAndBack(doc().remove('front', 'knee_L', 'v0'), (d) => d.reset('front', 'knee_L'))
})

test('undo and redo of "These look right" change no marks', () => thereAndBack(doc().move('front', 'chin', 12, 20), (d) => d.set({ ...d.state, accepted: true })))

test('a step does not change when the answer it was made from does', () => {
  const a = doc().remove('front', 'chin').answer()
  const s = snapshotState(a)
  a.removed[0].by = 'other'
  assert.equal(s.removed[0].by, 'v1')
})

test('a change made on marks this page had not seen is told apart', () => {
  const d = doc()
  const seen = d.answer()
  assert.equal(changedElsewhere(seen, d.move('front', 'chin', 1, 2).answer('0')), false)
  assert.equal(changedElsewhere(seen, d.move('front', 'chin', 3, 4).answer('1')), true)
})

test('removed marks of the app are put back; only marks the app had no place for are placed', () => {
  const a = doc().remove('front', 'knee_L').remove('left', 'elbow_R').answer()
  assert.deepEqual(taken(a, 'front'), ['knee_L'])
  assert.deepEqual(taken(a, 'left'), [])
  assert.deepEqual(unseen(a, 'left'), ['elbow_R'])
  assert.deepEqual(unseen(a, 'front'), [])
  assert.deepEqual(unseen(doc().move('left', 'elbow_R', 7, 8).answer(), 'left'), [])
})

test('the panel says how many marks were removed, and when that was on an earlier version', () => {
  assert.equal(removedWords(doc().answer(), 'front'), null)
  assert.equal(removedWords(doc().remove('front', 'chin').answer(), 'front'), '1 mark was removed from this picture.')
  assert.equal(removedWords(doc().remove('front', 'chin', 'v0').answer(), 'front'), '1 mark was removed from this picture on an earlier version.')
  assert.equal(removedWords(doc().remove('front', 'chin', 'v0').remove('front', 'knee_L').answer(), 'front'), 'Every mark on this picture was removed (1 of them on an earlier version).')
  assert.equal(removedWords(doc().remove('front', 'chin', 'v0').remove('front', 'knee_L', 'v0').answer(), 'front'), 'Every mark on this picture was removed on an earlier version.')
})

test('each picture says to mark only what can be seen, also where no body was found', () => {
  for (const v of ['front', 'quarter', 'quarter2', 'left', 'right', 'back'] as MarkView[]) assert.equal(pictureWords(v, true), ONLY_SEEN)
  assert.match(ONLY_SEEN, /Only mark what you can see in this picture/)
  assert.match(pictureWords('front', false), /could not find the body.*remove the rest/)
  assert.match(pictureWords('back', false), /could not find the body.*only the marks you can see/)
  assert.ok(!/every mark/.test(pictureWords('front', false) + pictureWords('back', false)))
})

test('a press is a drag only once it has travelled on screen', () => {
  const from = { x: 100, y: 100 }
  assert.equal(isDrag(from, from), false)
  assert.equal(isDrag(from, { x: 100 + DRAG_PX - 1, y: 100 }), false)
  assert.equal(isDrag(from, { x: 100 + DRAG_PX, y: 100 }), true)
  assert.equal(isDrag(from, { x: 96, y: 95 }), true)
})

test('a finger takes the nearest mark within reach, and none further away', () => {
  const marks = [{ joint: 'chin', x: 10, y: 10 }, { joint: 'knee_L', x: 30, y: 10 }]
  assert.equal(nearestMark(marks, { x: 18, y: 10 }), 'chin')
  assert.equal(nearestMark(marks, { x: 22, y: 10 }), 'knee_L')
  assert.equal(nearestMark(marks, { x: 30, y: 33 }), null)
  assert.equal(nearestMark([], { x: 0, y: 0 }), null)
})
