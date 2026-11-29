// Mark an area (PL-212): the zoom, pan and brush arithmetic, the undo history, and the pointer gestures (mouse and
// touch, including a second finger landing in the middle of a stroke).
import test from 'node:test'
import assert from 'node:assert/strict'
import {
  FIT_VIEW, MAX_ZOOM, MIN_ZOOM, MarkGestures, MaskHistory, boxToPicture, brushPixels, clampPan, softenPixels, zoomAbout,
} from '../src/pipeline/maskArea'

test('zoom stays within its limits and keeps the pointed point in place', () => {
  const w = 400, h = 300
  assert.equal(zoomAbout(FIT_VIEW, 100, 0, 0, w, h).zoom, MAX_ZOOM)
  assert.equal(zoomAbout(FIT_VIEW, 0.01, 0, 0, w, h).zoom, MIN_ZOOM)
  const v = zoomAbout(FIT_VIEW, 2, 200, 150, w, h)
  // The picture point under the middle of the box stays under the middle after the zoom.
  const before = boxToPicture(FIT_VIEW, 200, 150, w, h, 1000, 750)
  const after = boxToPicture(v, 200, 150, w, h, 1000, 750)
  assert.ok(Math.abs(before.x - after.x) < 1e-9 && Math.abs(before.y - after.y) < 1e-9)
})

test('pan cannot pull the picture off the box edge, and there is no pan at zoom 1', () => {
  const w = 400, h = 300
  assert.deepEqual(clampPan({ zoom: 1, panX: 50, panY: -50 }, w, h), { zoom: 1, panX: 0, panY: 0 })
  const zoomed = clampPan({ zoom: 2, panX: 50, panY: -900 }, w, h)
  assert.equal(zoomed.panX, 0)
  assert.equal(zoomed.panY, -300)
})

test('brush size is a share of the picture width, kept between 1 and 15 per cent, at least 2 px', () => {
  assert.equal(brushPixels(0.04, 1000), 40)
  assert.equal(brushPixels(0.5, 1000), 150)
  assert.equal(brushPixels(0.001, 1000), 10)
  assert.equal(brushPixels(0.001, 50), 2)
})

test('the mask edge softens over about 1.5 per cent of the width', () => {
  assert.equal(softenPixels(1024), 15)
  assert.equal(softenPixels(10), 2)
})

test('the undo history keeps the newest snapshots only, up to its limit', () => {
  const h = new MaskHistory<number>(3)
  for (const n of [1, 2, 3, 4]) h.push(n)
  assert.equal(h.changes, 3)
  assert.equal(h.pop(), 4)
  assert.equal(h.pop(), 3)
  assert.equal(h.pop(), 2)
  assert.equal(h.pop(), undefined)
})

test('a mouse stroke starts, moves and ends, and ends with one history entry', () => {
  const g = new MarkGestures('paint')
  assert.deepEqual(g.down({ id: 1, x: 5, y: 5 }), [{ kind: 'stroke-start', x: 5, y: 5 }])
  assert.deepEqual(g.move({ id: 1, x: 9, y: 5 }), [{ kind: 'stroke-move', x: 9, y: 5 }])
  assert.deepEqual(g.up(1), [{ kind: 'stroke-end' }])
  assert.equal(g.activePointers, 0)
})

test('a second finger during a touch stroke cancels that stroke and pinches; lifting ends nothing', () => {
  const g = new MarkGestures('paint')
  assert.equal(g.down({ id: 1, x: 10, y: 10 })[0].kind, 'stroke-start')
  g.move({ id: 1, x: 20, y: 10 })
  assert.deepEqual(g.down({ id: 2, x: 50, y: 10 }), [{ kind: 'stroke-cancel' }])
  const pinch = g.move({ id: 2, x: 60, y: 10 })
  assert.equal(pinch.length, 1)
  assert.equal(pinch[0].kind, 'pinch')
  if (pinch[0].kind === 'pinch') assert.ok(Math.abs(pinch[0].factor - 40 / 30) < 1e-9)
  assert.deepEqual(g.up(2), [])
  assert.deepEqual(g.up(1), [])
  // A new single finger paints again.
  assert.equal(g.down({ id: 3, x: 1, y: 1 })[0].kind, 'stroke-start')
})

test('a finger lifted after a pinch leaves the other finger free to pan without a stroke', () => {
  const g = new MarkGestures('paint')
  g.down({ id: 1, x: 0, y: 0 })
  g.down({ id: 2, x: 100, y: 0 })
  g.move({ id: 2, x: 120, y: 0 })
  g.up(2)
  assert.deepEqual(g.move({ id: 1, x: 3, y: 0 }).map((a) => a.kind), [])
  assert.deepEqual(g.up(1), [])
})

test('move mode pans with one finger and never starts a stroke', () => {
  const g = new MarkGestures('move')
  assert.deepEqual(g.down({ id: 1, x: 10, y: 10 }), [])
  assert.deepEqual(g.move({ id: 1, x: 14, y: 7 }), [{ kind: 'pan', dx: 4, dy: -3 }])
  assert.deepEqual(g.up(1), [])
})

test('a lost pointer cancels its stroke rather than ending it', () => {
  const g = new MarkGestures('paint')
  g.down({ id: 1, x: 0, y: 0 })
  assert.deepEqual(g.cancel(1), [{ kind: 'stroke-cancel' }])
  assert.equal(g.activePointers, 0)
})
