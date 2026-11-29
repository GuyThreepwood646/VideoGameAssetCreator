import test from 'node:test'
import assert from 'node:assert/strict'
import { shapeBox, shapeCentres, type Box } from '../src/paint/shapes'

const inside = (b: Box, x: number, y: number, eps = 1e-6) => x >= b.x0 - eps && x <= b.x1 + eps && y >= b.y0 - eps && y <= b.y1 + eps

test('a drag gives the box from its start to the pointer, in either direction', () => {
  assert.deepEqual(shapeBox({ x: 10, y: 20 }, { x: 40, y: 50 }, false), { x0: 10, y0: 20, x1: 40, y1: 50 })
  assert.deepEqual(shapeBox({ x: 40, y: 50 }, { x: 10, y: 20 }, false), { x0: 10, y0: 20, x1: 40, y1: 50 })
})

test('Shift makes the box square on the longer side, keeping the drag direction', () => {
  const b = shapeBox({ x: 0, y: 0 }, { x: 10, y: 4 }, true)
  assert.equal(b.x1 - b.x0, 10)
  assert.equal(b.y1 - b.y0, 10)
  const back = shapeBox({ x: 0, y: 0 }, { x: -3, y: 9 }, true)
  assert.deepEqual(back, { x0: -9, y0: 0, x1: 0, y1: 9 })
})

test('a filled rectangle keeps its centres one radius inside the edge', () => {
  const box = { x0: 0, y0: 0, x1: 100, y1: 60 }
  const r = 8
  const pts = shapeCentres('rect', box, true, r)
  assert.ok(pts.length > 4)
  for (const p of pts) {
    assert.ok(p.x >= box.x0 + r - 1e-6 && p.x <= box.x1 - r + 1e-6, `x ${p.x}`)
    assert.ok(p.y >= box.y0 + r - 1e-6 && p.y <= box.y1 - r + 1e-6, `y ${p.y}`)
  }
})

test('a filled circle keeps its centres inside the ellipse inset by one radius', () => {
  const box = { x0: 0, y0: 0, x1: 120, y1: 80 }
  const r = 6
  const cx = 60
  const cy = 40
  const rx = 60 - r
  const ry = 40 - r
  const pts = shapeCentres('circle', box, true, r)
  assert.ok(pts.length > 10)
  for (const p of pts) {
    const u = (p.x - cx) / rx
    const v = (p.y - cy) / ry
    assert.ok(u * u + v * v <= 1 + 1e-9, `outside at ${p.x}, ${p.y}`)
  }
})

test('an outline rectangle walks its drawn line, on the edges and nowhere inside', () => {
  const box = { x0: 10, y0: 10, x1: 90, y1: 50 }
  const pts = shapeCentres('rect', box, false, 4)
  assert.ok(pts.length >= 4)
  for (const p of pts) {
    const onEdge = Math.abs(p.x - box.x0) < 1e-6 || Math.abs(p.x - box.x1) < 1e-6 || Math.abs(p.y - box.y0) < 1e-6 || Math.abs(p.y - box.y1) < 1e-6
    assert.ok(onEdge && inside(box, p.x, p.y), `not on the line at ${p.x}, ${p.y}`)
  }
})

test('an outline circle walks its ellipse, every centre on the drawn line', () => {
  const box = { x0: 0, y0: 0, x1: 100, y1: 60 }
  const pts = shapeCentres('circle', box, false, 3)
  assert.ok(pts.length >= 8)
  for (const p of pts) {
    const u = (p.x - 50) / 50
    const v = (p.y - 30) / 30
    assert.ok(Math.abs(u * u + v * v - 1) < 1e-9, `off the line at ${p.x}, ${p.y}`)
  }
})

test('a tiny filled shape paints one dab at its centre', () => {
  const pts = shapeCentres('rect', { x0: 0, y0: 0, x1: 6, y1: 6 }, true, 10)
  assert.deepEqual(pts, [{ x: 3, y: 3 }])
})

test('the step grows on a big shape, so the dab count stays bounded', () => {
  const big = shapeCentres('rect', { x0: 0, y0: 0, x1: 3000, y1: 3000 }, false, 1)
  assert.ok(big.length <= 4 * 61, `count ${big.length}`)
})
