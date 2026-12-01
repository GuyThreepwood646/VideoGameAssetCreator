import test from 'node:test'
import assert from 'node:assert/strict'
import { growHighlight, type HighlightPart, type MovingGroup, type CutRow } from '../src/movingHighlight'
import { growMovingPiece } from '../src/movingRegion'
import { growStiffRegion, regionTriangles } from '../src/stiffRegion'

// A closed box as one mesh: 8 corners, 12 triangles. Corners 0 to 3 at y0 (the bottom), 4 to 7 at z1; the top (y1)
// corners are 2, 3, 6 and 7.
function box(x0: number, x1: number, y0: number, y1: number, z0: number, z1: number) {
  const pos = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1]
  const index = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3]
  return { pos, index }
}

// The body is the larger mesh; the lid sits above it, apart, and is the smaller one. Node names as the rig step writes them.
const body = box(-0.2, 0.2, 0, 0.1, -0.1, 0.1)
const lid = box(-0.2, 0.2, 0.13, 0.15, -0.1, 0.1)
const parts = (): HighlightPart<string>[] => [
  { mesh: 'body', meshName: 'mesh', positions: Float32Array.from(body.pos), index: body.index },
  { mesh: 'lid', meshName: 'lid_1_Mesh', positions: Float32Array.from(lid.pos), index: lid.index },
]
const litOn = (out: { mesh: string; triangles: Uint32Array }[], mesh: string) => out.find((h) => h.mesh === mesh)?.triangles.length ?? 0
const LID_TOP: [number, number, number] = [0, 0.15, 0]
const BODY_TOP: [number, number, number] = [0, 0.1, 0]
const noCut: CutRow[] = []
const lidCut: CutRow[] = [{ name: 'lid', node: 'lid_1' }]

test('a lid point lights no body triangle when there is no cut record', () => {
  const out = growHighlight(parts(), [], [{ part: 'lid', points: [LID_TOP] }], noCut)
  assert.equal(litOn(out, 'body'), 0, 'body triangles lit by a lid point')
  assert.ok(litOn(out, 'lid') > 0, 'the lid lights nothing')
})

test('a cut lid is lit whole, on its own mesh', () => {
  const out = growHighlight(parts(), [], [{ part: 'lid', points: [LID_TOP] }], lidCut)
  assert.equal(litOn(out, 'lid'), 36, 'all 12 lid triangles, three indices each')
  assert.equal(litOn(out, 'body'), 0)
})

test('a group whose first point is on the body is grown on the body alone, so the lid stays dark', () => {
  const group: MovingGroup = { part: 'lid', points: [BODY_TOP, LID_TOP] }
  const out = growHighlight(parts(), [], [group], noCut)
  assert.equal(litOn(out, 'lid'), 0)
  assert.ok(litOn(out, 'body') > 0)
})

test('a stiff point is grown on the largest mesh and lights no other mesh', () => {
  const p = body.pos
  const reach = [0, 0.1, 0] as [number, number, number]
  const mask = growStiffRegion(Float32Array.from(p), body.index, reach)
  const expected = regionTriangles(body.index, mask)
  const out = growHighlight(parts(), [reach], [], noCut)
  assert.deepEqual(Array.from(out.find((h) => h.mesh === 'body')!.triangles), Array.from(expected))
  assert.equal(litOn(out, 'lid'), 0)
})

test('a single-mesh model with a moving group and a stiff point gives the same triangles as the combined mask', () => {
  const one: HighlightPart<string>[] = [{ mesh: 'body', meshName: 'mesh', positions: Float32Array.from(body.pos), index: body.index }]
  const stiff: [number, number, number][] = [[0, 0.1, 0]]
  const group: MovingGroup = { part: 'lid', points: [BODY_TOP] }
  const mask = new Uint8Array(8)
  for (const s of stiff) {
    const m = growStiffRegion(Float32Array.from(body.pos), body.index, s)
    for (let i = 0; i < 8; i++) if (m[i]) mask[i] = 1
  }
  const piece = growMovingPiece(Float32Array.from(body.pos), body.index, group.points)
  for (let i = 0; i < 8; i++) if (piece[i]) mask[i] = 1
  const expected = regionTriangles(body.index, mask)
  const out = growHighlight(one, stiff, [group], noCut)
  assert.equal(out.length, 1)
  assert.deepEqual(Array.from(out[0].triangles), Array.from(expected))
})
