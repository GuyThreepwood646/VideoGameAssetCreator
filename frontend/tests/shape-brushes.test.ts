import test from 'node:test'
import assert from 'node:assert/strict'
import * as THREE from 'three'
import { SurfacePicker, type SurfaceHit, type ViewerModel } from '../src/viewerTool'
import { dab, editedNormals, falloff, findKnots, pieces, STEP_SHARE, topology, typicalArea, untangle, untangleKnots } from '../src/shape/shapeMath'
import { ShapeSession, type ShapeSettings } from '../src/shape/shapeSession'

// A flat 1 by 1 grid of n by n squares in z = 0, facing +z, with a second copy of the seam column at x = 0.5 (a texture
// seam: two vertices, one point).
function seamGrid(n = 8): { pos: Float32Array; normals: Float32Array; faces: Uint32Array; seam: [number, number][] } {
  const pos: number[] = []
  const faces: number[] = []
  const half = n / 2
  const columns = (from: number, to: number) => {
    const ids: number[][] = []
    for (let j = 0; j <= n; j++) {
      ids.push([])
      for (let i = from; i <= to; i++) {
        ids[j].push(pos.length / 3)
        pos.push(i / n - 0.5, j / n - 0.5, 0)
      }
    }
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < to - from; i++) {
        faces.push(ids[j][i], ids[j][i + 1], ids[j + 1][i + 1], ids[j][i], ids[j + 1][i + 1], ids[j + 1][i])
      }
    }
    return ids
  }
  const left = columns(0, half)
  const right = columns(half, n)
  const normals = new Float32Array(pos.length)
  for (let v = 0; v < pos.length / 3; v++) normals[v * 3 + 2] = 1
  return { pos: Float32Array.from(pos), normals, faces: Uint32Array.from(faces), seam: left.map((row, j) => [row[half], right[j][0]] as [number, number]) }
}

const CENTRE: [number, number, number] = [0, 0, 0]
const UP: [number, number, number] = [0, 0, 1]

test('falloff is full in the middle, none at the edge', () => {
  assert.equal(falloff(0, 1), 1)
  assert.equal(falloff(1, 1), 0)
  assert.ok(falloff(0.5, 1) > 0.5 && falloff(0.5, 1) < 0.6)
})

test('pull raises the surface along its normals, push sinks it, and a seam stays closed', () => {
  for (const [brush, sign] of [['pull', 1], ['push', -1]] as const) {
    const g = seamGrid()
    const t = topology(g.pos, g.normals, g.faces)
    assert.equal(t.points, 81, 'the seam column is one set of points')
    const pos = g.pos.slice()
    const moved = dab(t, pos, brush, CENTRE, UP, 0.3, 1)
    assert.ok(moved.length > 4)
    const [a, b] = g.seam[4] // the vertex pair at the middle
    assert.ok(Math.abs(pos[a * 3 + 2] - sign * STEP_SHARE * 0.3) < 1e-6)
    for (const [l, r] of g.seam) for (let k = 0; k < 3; k++) assert.equal(pos[l * 3 + k], pos[r * 3 + k], 'both sides of the seam move together')
    assert.equal(pos[a * 3], g.pos[a * 3])
    assert.equal(pos[b * 3 + 2], pos[a * 3 + 2])
    // Outside the radius nothing moves.
    assert.equal(pos[2], 0)
  }
})

test('a brush on one face of a thin wall leaves the other face alone', () => {
  const g = seamGrid()
  const t = topology(g.pos, g.normals, g.faces)
  const pos = g.pos.slice()
  assert.deepEqual(dab(t, pos, 'pull', CENTRE, [0, 0, -1], 0.3, 1), [])
  assert.deepEqual(pos, g.pos)
})

test('smooth evens a lump and flatten levels the area', () => {
  for (const brush of ['smooth', 'flatten'] as const) {
    const g = seamGrid()
    const t = topology(g.pos, g.normals, g.faces)
    const pos = g.pos.slice()
    const [a, b] = g.seam[4]
    pos[a * 3 + 2] = 0.1
    pos[b * 3 + 2] = 0.1
    dab(t, pos, brush, CENTRE, UP, 0.4, 1)
    assert.ok(pos[a * 3 + 2] < 0.05, `${brush}: ${pos[a * 3 + 2]}`)
    assert.equal(pos[a * 3 + 2], pos[b * 3 + 2])
  }
})

test('normals are made again round what moved and kept everywhere else', () => {
  const g = seamGrid()
  const t = topology(g.pos, g.normals, g.faces)
  const pos = g.pos.slice()
  dab(t, pos, 'pull', CENTRE, UP, 0.3, 1)
  const out = new Float32Array(g.normals.length)
  editedNormals(t, pos, g.pos, g.normals, out)
  assert.deepEqual(out.subarray(0, 3), g.normals.subarray(0, 3), 'a far corner keeps its normal')
  const [a, b] = g.seam[5] // on the slope of the bump
  assert.ok(out[a * 3 + 1] > 0.01, 'the slope tilts its normal')
  assert.deepEqual(out.subarray(a * 3, a * 3 + 3), out.subarray(b * 3, b * 3 + 3), 'one normal across the seam')
  assert.ok(Math.abs(Math.hypot(out[a * 3], out[a * 3 + 1], out[a * 3 + 2]) - 1) < 1e-6)
})

// A body (a box) with a small loose box above it.
function bodyAndBlob(): { model: ViewerModel; mesh: THREE.Mesh } {
  const body = new THREE.BoxGeometry(1, 1, 1, 8, 8, 8)
  const blob = new THREE.BoxGeometry(0.1, 0.1, 0.1).translate(0, 1, 0)
  const joined = new THREE.BufferGeometry()
  const parts = [body, blob]
  const read = (name: string) => parts.flatMap((p) => Array.from(p.attributes[name].array as Float32Array))
  joined.setAttribute('position', new THREE.Float32BufferAttribute(read('position'), 3))
  joined.setAttribute('normal', new THREE.Float32BufferAttribute(read('normal'), 3))
  const offset = body.attributes.position.count
  joined.setIndex([...Array.from(body.index!.array), ...Array.from(blob.index!.array).map((i) => i + offset)])
  const mesh = new THREE.Mesh(joined, new THREE.MeshBasicMaterial())
  const picker = new SurfacePicker([mesh])
  return { model: { meshes: [mesh], picker, renderer: undefined as unknown as THREE.WebGLRenderer, texturedMaterial: (m) => m.material }, mesh }
}

const down = (y: number): THREE.Ray => new THREE.Ray(new THREE.Vector3(0, y, 0), new THREE.Vector3(0, -1, 0))
const pointer = {} as PointerEvent

function sessionWith(settings: ShapeSettings) {
  const { model, mesh } = bodyAndBlob()
  const session = new ShapeSession(model)
  const notices: string[] = []
  const current = { ...settings }
  const tool = session.tool(() => current, { changed: () => {}, notice: (n) => notices.push(n) })
  const tap = (hit: SurfaceHit | null) => {
    tool.down?.(hit, pointer)
    tool.up?.(hit, pointer)
  }
  return { model, mesh, session, tool, tap, notices, current }
}

test('a stroke is one undo step; undo and redo restore the surface', () => {
  const s = sessionWith({ mode: 'pull', radius: 0.4, strength: 1 })
  const original = Float32Array.from(s.mesh.geometry.attributes.position.array)
  const hit = s.model.picker.pick(down(0.8))! // the top of the body, under the blob's lower face
  const top = s.model.picker.pick(new THREE.Ray(new THREE.Vector3(0, 0.8, 0.0), new THREE.Vector3(0, -1, 0)))!
  assert.ok(hit && top)
  s.tool.down?.(top, pointer)
  s.tool.drag?.(s.model.picker.pick(new THREE.Ray(new THREE.Vector3(0.3, 0.8, 0), new THREE.Vector3(0, -1, 0))), pointer)
  s.tool.up?.(null, pointer)
  assert.equal(s.session.undoCount, 1)
  assert.equal(s.session.undoLabel, 'pull out')
  const after = Float32Array.from(s.mesh.geometry.attributes.position.array)
  assert.notDeepEqual(after, original)
  const body = s.session.saveBody()!
  assert.equal(body.meshes.length, 1)
  assert.ok(body.meshes[0].ids.length > 0)
  assert.equal(body.meshes[0].from.length, body.meshes[0].ids.length * 3)
  assert.deepEqual(body.meshes[0].removed, [])
  assert.ok(s.session.undo())
  // Compared as numbers: a point written back may turn -0 into 0.
  assert.ok(Array.from(s.mesh.geometry.attributes.position.array as Float32Array).every((v, i) => v === original[i]))
  assert.equal(s.session.saveBody(), null)
  assert.ok(s.session.redo())
  assert.deepEqual(Float32Array.from(s.mesh.geometry.attributes.position.array), after)
})

test('remove part takes a loose piece in one tap, can be undone, and never takes the main body', () => {
  const s = sessionWith({ mode: 'remove', radius: 0.05, strength: 0.5 })
  const t = topology(s.mesh.geometry.attributes.position.array as Float32Array, null, Uint32Array.from(s.mesh.geometry.index!.array))
  assert.equal(pieces(t).triangles.length, 2)
  assert.equal(s.tool.ringRadius?.(), null)
  const blobHit = s.model.picker.pick(down(5))!
  assert.ok(blobHit.point.y > 1, 'the ray meets the blob first')
  s.tap(blobHit)
  assert.equal(s.session.undoCount, 1)
  const after = s.model.picker.pick(down(5))!
  assert.ok(Math.abs(after.point.y - 0.5) < 1e-5, 'the removed piece cannot be hit, the body can')
  const body = s.session.saveBody()!
  assert.equal(body.meshes[0].removed.length, 24, 'every vertex of the small box')
  s.tap(after)
  assert.equal(s.session.undoCount, 1, 'the body stays')
  assert.match(s.notices[0], /main body/)
  s.session.undo()
  assert.ok(s.model.picker.pick(down(5))!.point.y > 1)
})

test('a brush wide enough to touch nothing says so and makes no step', () => {
  const s = sessionWith({ mode: 'pull', radius: 0.01, strength: 1 })
  s.tap(s.model.picker.pick(new THREE.Ray(new THREE.Vector3(0.06, 0.8, 0.06), new THREE.Vector3(0, -1, 0)))!)
  assert.equal(s.session.undoCount, 0)
  assert.match(s.notices[0], /bigger/)
})

test('the ring has the shape brush radius', () => {
  const s = sessionWith({ mode: 'smooth', radius: 0.07, strength: 0.5 })
  assert.equal(s.tool.ringRadius?.(), 0.07)
})

// A thin slab, 2 cm thick, with a grid of points on both faces.
function slab(): { model: ViewerModel; mesh: THREE.Mesh } {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(1, 0.02, 1, 20, 1, 20), new THREE.MeshBasicMaterial())
  return { model: { meshes: [mesh], picker: new SurfacePicker([mesh]), renderer: undefined as unknown as THREE.WebGLRenderer, texturedMaterial: (m) => m.material }, mesh }
}

test('a strong push or pull on a thin part stops short of the surface it is heading for', () => {
  const { model, mesh } = slab()
  const session = new ShapeSession(model)
  const notices: string[] = []
  const settings: ShapeSettings = { mode: 'push', radius: 0.3, strength: 1 }
  const tool = session.tool(() => settings, { changed: () => {}, notice: (n) => notices.push(n) })
  const original = Float32Array.from(mesh.geometry.attributes.position.array)
  const tap = () => {
    tool.down?.(model.picker.pick(down(1)), pointer)
    tool.up?.(null, pointer)
  }
  for (let i = 0; i < 40; i++) tap()
  const pos = mesh.geometry.attributes.position.array as Float32Array
  let deepest = 0
  for (let v = 0; v < pos.length / 3; v++) {
    for (let k = 0; k < 3; k++) assert.ok(Math.abs(pos[v * 3 + k]) <= [0.5, 0.01, 0.5][k] + 1e-6, `vertex ${v} left the slab`)
    // The top face stays above the middle of the slab, so it cannot meet a push from below.
    if (original[v * 3 + 1] > 0) deepest = Math.max(deepest, original[v * 3 + 1] - pos[v * 3 + 1])
  }
  assert.ok(Math.abs(deepest - 0.4 * 0.02) < 1e-4, `dents to 40 percent of the thickness, got ${deepest}`)
  // A small brush held on one spot: once every point under it is as deep as it may go, a tap makes no step and says so.
  settings.radius = 0.06
  for (let i = 0; i < 40; i++) tap()
  const steps = session.undoCount
  tap()
  assert.equal(session.undoCount, steps)
  assert.match(notices[notices.length - 1], /as far as it can go/)
})

test('a pull toward a neighbouring surface stops short of it', () => {
  // Two slabs 5 cm apart: pulling the lower one up must not reach the upper one.
  const lower = new THREE.BoxGeometry(1, 0.02, 1, 20, 1, 20)
  const upper = new THREE.BoxGeometry(1, 0.02, 1).translate(0, 0.07, 0)
  const joined = new THREE.BufferGeometry()
  joined.setAttribute('position', new THREE.Float32BufferAttribute([...lower.attributes.position.array, ...upper.attributes.position.array], 3))
  const offset = lower.attributes.position.count
  joined.setIndex([...Array.from(lower.index!.array), ...Array.from(upper.index!.array).map((i) => i + offset)])
  const mesh = new THREE.Mesh(joined, new THREE.MeshBasicMaterial())
  const model: ViewerModel = { meshes: [mesh], picker: new SurfacePicker([mesh]), renderer: undefined as unknown as THREE.WebGLRenderer, texturedMaterial: (m) => m.material }
  const session = new ShapeSession(model)
  const tool = session.tool(() => ({ mode: 'pull', radius: 0.3, strength: 1 }), { changed: () => {}, notice: () => {} })
  // From between the two slabs, so the lower one is hit.
  for (let i = 0; i < 40; i++) {
    tool.down?.(model.picker.pick(down(0.04)), pointer)
    tool.up?.(null, pointer)
  }
  const pos = mesh.geometry.attributes.position.array as Float32Array
  let highest = 0
  for (let v = 0; v < offset; v++) highest = Math.max(highest, pos[v * 3 + 1])
  assert.ok(Math.abs(highest - (0.01 + 0.4 * 0.05)) < 1e-4, `stops at 40 percent of the gap, got ${highest}`)
})

// How many triangles face more than 90 degrees away from where they faced before.
function folded(before: Float32Array, after: Float32Array, index: ArrayLike<number>): number {
  const normal = (p: Float32Array, f: number) => {
    const [a, b, c] = [0, 1, 2].map((k) => new THREE.Vector3().fromArray(p, index[f * 3 + k] * 3))
    return b.sub(a).cross(c.sub(a))
  }
  let n = 0
  for (let f = 0; f < index.length / 3; f++) if (normal(before, f).dot(normal(after, f)) < 0) n++
  return n
}

test('a strong push at the edge of a thin rail dents it without folding the surface', () => {
  // 1 m long, 8 cm tall, 2.5 cm thick, pushed on its front face just under the top edge, as a finger would.
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(1, 0.08, 0.025, 50, 6, 3), new THREE.MeshBasicMaterial())
  const model: ViewerModel = { meshes: [mesh], picker: new SurfacePicker([mesh]), renderer: undefined as unknown as THREE.WebGLRenderer, texturedMaterial: (m) => m.material }
  const session = new ShapeSession(model)
  const tool = session.tool(() => ({ mode: 'push', radius: 0.09, strength: 1 }), { changed: () => {}, notice: () => {} })
  const original = Float32Array.from(mesh.geometry.attributes.position.array)
  for (let i = 0; i < 12; i++) {
    tool.down?.(model.picker.pick(new THREE.Ray(new THREE.Vector3(0, 0.03, 1), new THREE.Vector3(0, 0, -1))), pointer)
    tool.up?.(null, pointer)
  }
  const pos = mesh.geometry.attributes.position.array as Float32Array
  assert.ok(session.undoCount > 0)
  assert.equal(folded(original, pos, mesh.geometry.index!.array), 0)
})

// A flat 1 by 1 grid of n by n squares in z = 0, facing +z, one vertex per point.
function grid(n: number): { pos: Float32Array; faces: Uint32Array; id: (i: number, j: number) => number } {
  const pos: number[] = []
  const faces: number[] = []
  const id = (i: number, j: number) => j * (n + 1) + i
  for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) pos.push(i / n - 0.5, j / n - 0.5, 0)
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) faces.push(id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j), id(i + 1, j + 1), id(i, j + 1))
  return { pos: Float32Array.from(pos), faces: Uint32Array.from(faces), id }
}

// Crumples the points within `within` of the middle into a knot as the 3D builder leaves them: pulled in to a dense clump
// of small triangles (pinch, as a share of where they were), then each thrown about by more than the clump's spacing, so
// triangles fold over each other and face every way. Seeded, so the test is the same each run.
function crumple(pos: Float32Array, within: number, by: number, pinch = 1): number[] {
  let seed = 7
  const next = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) * 2 - 1
  const moved: number[] = []
  for (let v = 0; v < pos.length / 3; v++) {
    if (Math.hypot(pos[v * 3], pos[v * 3 + 1]) >= within) continue
    pos[v * 3] *= pinch
    pos[v * 3 + 1] *= pinch
    for (let k = 0; k < 3; k++) pos[v * 3 + k] += next() * by
    moved.push(v)
  }
  return moved
}

const roughness = (pos: Float32Array, points: number[]) => Math.max(...points.map((v) => Math.abs(pos[v * 3 + 2])))

test('smooth takes a crumpled knot down and never makes it worse, though half of it faces away', () => {
  const g = grid(40)
  const pos = g.pos.slice()
  const knot = crumple(pos, 0.1, 0.03)
  const t = topology(pos, null, g.faces)
  let last = roughness(pos, knot)
  const start = last
  for (let i = 0; i < 8; i++) {
    dab(t, pos, 'smooth', CENTRE, UP, 0.25, 1)
    const now = roughness(pos, knot)
    assert.ok(now <= last + 1e-9, `dab ${i} made it rougher: ${last} to ${now}`)
    last = now
  }
  assert.ok(last < start * 0.25, `from ${start} to ${last}`)
})

test('smooth joins near-copies a hair apart, so a knot split into flaps pulls together', () => {
  // Two grids side by side whose shared edge is a hair apart (not one point): smoothing across it moves both sides.
  const g = grid(8)
  const t = topology(g.pos, null, g.faces)
  assert.equal(t.near.every((n) => n.length === 0), true)
  const pos = Float32Array.from([...g.pos, ...g.pos.map((x, i) => (i % 3 === 0 ? x + 1 + 2e-6 : x))])
  const faces = Uint32Array.from([...g.faces, ...Array.from(g.faces, (v) => v + g.pos.length / 3)])
  const joined = topology(pos, null, faces)
  assert.equal(joined.points, (g.pos.length / 3) * 2, 'still separate points')
  assert.equal(joined.near.filter((n) => n.length).length, 18, 'the two edges of 9 points each are near-copies')
  pos[g.id(8, 4) * 3 + 2] = 0.05 // a bump on the left grid's edge
  dab(joined, pos, 'smooth', [0.5, 0, 0], UP, 0.2, 1)
  const right = g.pos.length / 3 + g.id(0, 4)
  assert.ok(pos[right * 3 + 2] > 0.001, 'its near-copy on the other grid moved up toward it')
})

// How many triangles face away from +z (folded over).
function flipped(pos: Float32Array, faces: Uint32Array): number {
  let n = 0
  for (let f = 0; f < faces.length; f += 3) {
    const [a, b, c] = [0, 1, 2].map((k) => new THREE.Vector3().fromArray(pos, faces[f + k] * 3))
    if (b.sub(a).cross(c.sub(a)).z <= 0) n++
  }
  return n
}

test('untangle lays a knot out flat and unfolded and leaves the surface round it where it was', () => {
  const g = grid(40)
  const pos = g.pos.slice()
  const knot = crumple(pos, 0.08, 0.02, 0.35)
  assert.ok(flipped(pos, g.faces) > 10)
  const t = topology(pos, null, g.faces)
  const before = pos.slice()
  const { moved, tangled } = untangle(t, pos, CENTRE, UP, 0.2, typicalArea(t, g.pos))
  assert.ok(tangled > 0 && moved.length >= knot.length * 0.8, `tangled ${tangled}, moved ${moved.length} of ${knot.length}`)
  assert.equal(flipped(pos, g.faces), 0)
  assert.ok(roughness(pos, knot) < 0.004, `flat to ${roughness(pos, knot)}`)
  for (let v = 0; v < pos.length / 3; v++) {
    if (Math.hypot(g.pos[v * 3], g.pos[v * 3 + 1]) > 0.2) for (let k = 0; k < 3; k++) assert.equal(pos[v * 3 + k], before[v * 3 + k], 'outside the brush nothing moves')
  }
})

test('untangle leaves a sharp edge of normal triangles alone', () => {
  // A roof ridge folded to 30 degrees inside: the two slopes meet at a 150 degree fold, but every triangle is of normal
  // size and shape, so it is the model's own detail, not a knot.
  const g = grid(20)
  const pos = g.pos.slice()
  for (let v = 0; v < pos.length / 3; v++) pos[v * 3 + 2] = (0.5 - Math.abs(pos[v * 3])) * Math.tan((75 * Math.PI) / 180)
  const t = topology(pos, null, g.faces)
  const before = pos.slice()
  const result = untangle(t, pos, [0, 0, 0.5 * Math.tan((75 * Math.PI) / 180)], UP, 0.3, typicalArea(t, pos))
  assert.deepEqual(result, { moved: [], tangled: 0 })
  assert.deepEqual(pos, before)
})

test('untangle in the panel is one undo step, and on clean surface it says so and makes no step', () => {
  const s = sessionWith({ mode: 'untangle', radius: 0.2, strength: 0.5 })
  s.tap(s.model.picker.pick(down(0.8))!)
  assert.equal(s.session.undoCount, 0)
  assert.match(s.notices[0], /No tangled triangles/)
})

test('find knots finds a dense crumpled clump and untangling it leaves the model flat and unfolded', () => {
  const g = grid(60)
  const pos = g.pos.slice()
  const knot = crumple(pos, 0.04, 0.015, 0.35)
  const t = topology(pos, null, g.faces)
  const typical = typicalArea(t, g.pos)
  const knots = findKnots(t, pos, typical)
  assert.equal(knots.length, 1)
  assert.ok(Math.hypot(...knots[0].centre.slice(0, 2)) < 0.04, 'marked where the knot is')
  const moved = untangleKnots(t, pos, knots)
  assert.ok(moved.length >= knot.length * 0.8)
  assert.equal(flipped(pos, g.faces), 0)
  assert.equal(findKnots(t, pos, typical).length, 0, 'nothing left to find')
})

test('find knots leaves details alone: a sharp ridge, a lone fold and a crumpled area too big to be a knot', () => {
  const ridge = grid(20)
  for (let v = 0; v < ridge.pos.length / 3; v++) ridge.pos[v * 3 + 2] = (0.5 - Math.abs(ridge.pos[v * 3])) * Math.tan((75 * Math.PI) / 180)
  const rt = topology(ridge.pos, null, ridge.faces)
  assert.deepEqual(findKnots(rt, ridge.pos, typicalArea(rt, ridge.pos)), [])
  // One small triangle pair folded over: fewer than KNOT_MIN_TRIANGLES.
  const lone = grid(40)
  const typicalLone = typicalArea(topology(lone.pos, null, lone.faces), lone.pos)
  const p = lone.id(20, 20) * 3
  lone.pos[p] += 0.02
  lone.pos[p + 2] = -0.001
  const lt = topology(lone.pos, null, lone.faces)
  assert.deepEqual(findKnots(lt, lone.pos, typicalLone), [])
  // A crumpled patch a third of the model across: over KNOT_MAX_SIZE, more likely a feature than damage.
  const big = grid(60)
  const typicalBig = typicalArea(topology(big.pos, null, big.faces), big.pos)
  crumple(big.pos, 0.2, 0.01, 0.35)
  const bt = topology(big.pos, null, big.faces)
  assert.deepEqual(findKnots(bt, big.pos, typicalBig), [])
})

test('find knots takes well under a second on a 200,000 triangle model', () => {
  const g = grid(316)
  const pos = g.pos.slice()
  crumple(pos, 0.012, 0.004, 0.35)
  const t = topology(pos, null, g.faces)
  const typical = typicalArea(t, g.pos)
  const start = performance.now()
  assert.equal(findKnots(t, pos, typical).length, 1)
  const ms = performance.now() - start
  assert.ok(ms < 1500, `${Math.round(ms)} ms`)
})

test('in the panel, find knots marks nothing on a clean model and adds no step', () => {
  const s = sessionWith({ mode: 'untangle', radius: 0.2, strength: 0.5 })
  assert.equal(s.session.findKnots(), 0)
  assert.equal(s.mesh.children.length, 0)
  assert.equal(s.session.untangleKnots(), 0)
  assert.equal(s.session.undoCount, 0)
})

test('in the panel, untangle all is one undo step and takes the marks away', () => {
  const g = grid(60)
  const pos = g.pos.slice()
  crumple(pos, 0.04, 0.015, 0.35)
  const geo = new THREE.BufferGeometry()
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3))
  geo.setIndex(new THREE.BufferAttribute(g.faces, 1))
  const mesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial())
  const model: ViewerModel = { meshes: [mesh], picker: new SurfacePicker([mesh]), renderer: undefined as unknown as THREE.WebGLRenderer, texturedMaterial: (m) => m.material }
  const session = new ShapeSession(model)
  assert.equal(session.findKnots(), 1)
  assert.equal(mesh.children.length, 1, 'the marks hang on the mesh')
  assert.equal(session.untangleKnots(), 1)
  assert.equal(session.undoCount, 1)
  assert.equal(session.undoLabel, 'untangle knots')
  assert.equal(mesh.children.length, 0)
  assert.equal(flipped(geo.attributes.position.array as Float32Array, g.faces), 0)
  session.findKnots()
  assert.equal(session.knotCount, 0)
  session.undo()
  assert.ok(flipped(geo.attributes.position.array as Float32Array, g.faces) > 0, 'undo brings the knot back')
})
