// The shape brushes' maths on plain arrays, apart from three.js so it can be tested alone. A mesh is handled as its
// points: vertices at one position (seams of the texture layout, hard edges) are one point, so a brush never opens a
// crack. All lengths are in the mesh's own units.

export type ShapeBrush = 'pull' | 'push' | 'smooth' | 'flatten'

// Pull and push move a point by this share of the brush radius in one dab, at full strength under the brush's middle.
export const STEP_SHARE = 0.12
// Push and pull stop a point at this share of the way to the surface it is heading for, so a thin part dents and never
// pokes through, and a pulled part stops short of its neighbour. Under half, so two sides pushed together do not meet.
export const REACH_SHARE = 0.4
// Normals at one point that agree this much are one smooth group (the backend uses the same value, reshape.py).
const SMOOTH_DOT = 0.999

export type Topology = {
  points: number
  pointOf: Int32Array // vertex -> point
  copies: number[][] // point -> its vertices
  faces: Uint32Array // vertex ids, three per triangle
  neighbours: number[][] // point -> the points it shares a triangle with
  group: Int32Array // vertex -> smooth group
  groups: number
  // point -> the points a hair away from it (see NEAR_SHARE), joined for Smooth and Untangle only
  near: number[][]
}

// Points closer than this share of the model's largest side are near-copies the 3D builder left a hair apart (often in a
// crumpled knot): Smooth and Untangle treat them as neighbours so they pull together. They stay separate points, as
// reshape.py has them, and Remove part does not join them. The health check joins seam copies at the same share
// (blender/mesh_health.py).
export const NEAR_SHARE = 1e-5

function nearPoints(positions: ArrayLike<number>, copies: number[][]): number[][] {
  const points = copies.length
  const near: number[][] = Array.from({ length: points }, () => [])
  const lo = [Infinity, Infinity, Infinity]
  const hi = [-Infinity, -Infinity, -Infinity]
  for (let p = 0; p < points; p++) {
    for (let k = 0; k < 3; k++) {
      const x = positions[copies[p][0] * 3 + k]
      if (x < lo[k]) lo[k] = x
      if (x > hi[k]) hi[k] = x
    }
  }
  const span = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])
  if (!(span > 0)) return near
  const tol = span * NEAR_SHARE
  const size = Math.ceil(span / tol) + 3
  const cells = new Map<number, number[]>()
  for (let p = 0; p < points; p++) {
    const v = copies[p][0] * 3
    const c = [0, 1, 2].map((k) => Math.floor((positions[v + k] - lo[k]) / tol) + 1)
    for (let di = -1; di <= 1; di++) {
      for (let dj = -1; dj <= 1; dj++) {
        for (let dk = -1; dk <= 1; dk++) {
          const list = cells.get(c[0] + di + size * (c[1] + dj + size * (c[2] + dk)))
          if (!list) continue
          for (const q of list) {
            const w = copies[q][0] * 3
            if (Math.hypot(positions[v] - positions[w], positions[v + 1] - positions[w + 1], positions[v + 2] - positions[w + 2]) <= tol) {
              near[p].push(q)
              near[q].push(p)
            }
          }
        }
      }
    }
    const key = c[0] + size * (c[1] + size * c[2])
    const own = cells.get(key)
    if (own) own.push(p)
    else cells.set(key, [p])
  }
  return near
}

// The points a point is joined to for Smooth and Untangle: its neighbours over the triangles and its near-copies.
function linked(t: Topology, p: number): number[] {
  return t.near[p].length ? t.neighbours[p].concat(t.near[p]) : t.neighbours[p]
}

export function weld(positions: ArrayLike<number>): { pointOf: Int32Array; points: number } {
  const n = positions.length / 3
  const pointOf = new Int32Array(n)
  const seen = new Map<string, number>()
  for (let v = 0; v < n; v++) {
    const key = `${Math.round(positions[v * 3] * 1e6)},${Math.round(positions[v * 3 + 1] * 1e6)},${Math.round(positions[v * 3 + 2] * 1e6)}`
    let p = seen.get(key)
    if (p === undefined) {
      p = seen.size
      seen.set(key, p)
    }
    pointOf[v] = p
  }
  return { pointOf, points: seen.size }
}

export function topology(positions: ArrayLike<number>, normals: ArrayLike<number> | null, faces: Uint32Array): Topology {
  const { pointOf, points } = weld(positions)
  const copies: number[][] = Array.from({ length: points }, () => [])
  for (let v = 0; v < pointOf.length; v++) copies[pointOf[v]].push(v)
  const sets: Set<number>[] = Array.from({ length: points }, () => new Set<number>())
  for (let f = 0; f < faces.length; f += 3) {
    const a = pointOf[faces[f]]
    const b = pointOf[faces[f + 1]]
    const c = pointOf[faces[f + 2]]
    sets[a].add(b).add(c)
    sets[b].add(a).add(c)
    sets[c].add(a).add(b)
  }
  const group = new Int32Array(pointOf.length)
  let groups = 0
  for (let p = 0; p < points; p++) {
    const reps: { g: number; v: number }[] = []
    for (const v of copies[p]) {
      const rep = normals
        ? reps.find((r) => normals[r.v * 3] * normals[v * 3] + normals[r.v * 3 + 1] * normals[v * 3 + 1] + normals[r.v * 3 + 2] * normals[v * 3 + 2] >= SMOOTH_DOT)
        : reps[0]
      if (rep) group[v] = rep.g
      else {
        reps.push({ g: groups, v })
        group[v] = groups++
      }
    }
  }
  return { points, pointOf, copies, faces, neighbours: sets.map((s) => [...s]), group, groups, near: nearPoints(positions, copies) }
}

// 1 in the middle of the brush, 0 at its edge, smooth in between.
export function falloff(distance: number, radius: number): number {
  if (distance >= radius) return 0
  const t = 1 - (distance / radius) ** 2
  return t * t
}

// The outward direction at each point: the sum of its triangles' face normals (weighted by area), made unit length.
function pointNormal(t: Topology, pos: Float32Array, wanted: Set<number>): Map<number, [number, number, number]> {
  const sum = new Map<number, [number, number, number]>()
  for (const p of wanted) sum.set(p, [0, 0, 0])
  for (let f = 0; f < t.faces.length; f += 3) {
    const a = t.faces[f] * 3
    const b = t.faces[f + 1] * 3
    const c = t.faces[f + 2] * 3
    const ps = [t.pointOf[t.faces[f]], t.pointOf[t.faces[f + 1]], t.pointOf[t.faces[f + 2]]]
    if (!ps.some((p) => sum.has(p))) continue
    const ux = pos[b] - pos[a]
    const uy = pos[b + 1] - pos[a + 1]
    const uz = pos[b + 2] - pos[a + 2]
    const vx = pos[c] - pos[a]
    const vy = pos[c + 1] - pos[a + 1]
    const vz = pos[c + 2] - pos[a + 2]
    const n = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx]
    for (const p of ps) {
      const s = sum.get(p)
      if (s) {
        s[0] += n[0]
        s[1] += n[1]
        s[2] += n[2]
      }
    }
  }
  for (const s of sum.values()) {
    const len = Math.hypot(...s)
    if (len > 0) {
      s[0] /= len
      s[1] /= len
      s[2] /= len
    }
  }
  return sum
}

function setPoint(t: Topology, pos: Float32Array, p: number, x: number, y: number, z: number): void {
  for (const v of t.copies[p]) {
    pos[v * 3] = x
    pos[v * 3 + 1] = y
    pos[v * 3 + 2] = z
  }
}

// Called for each point push or pull moved, with the direction it went, so the caller can hold it back.
export type Hold = (p: number, direction: [number, number, number]) => void

// One dab: moves the points within the radius of the centre that face the same way as the surface there, so a brush on
// one side of a thin wall leaves the other side alone. Changes pos in place and returns the points it moved. removed
// marks the points of removed pieces, which no brush touches.
export function dab(t: Topology, pos: Float32Array, brush: ShapeBrush, centre: [number, number, number], facing: [number, number, number], radius: number, strength: number, removed?: Uint8Array, hold?: Hold): number[] {
  if (brush === 'smooth') return smooth(t, pos, centre, facing, radius, strength, removed)
  const near: { p: number; w: number }[] = []
  for (let p = 0; p < t.points; p++) {
    if (removed?.[p]) continue
    const v = t.copies[p][0] * 3
    const dx = pos[v] - centre[0]
    const dy = pos[v + 1] - centre[1]
    const dz = pos[v + 2] - centre[2]
    if (Math.abs(dx) >= radius || Math.abs(dy) >= radius || Math.abs(dz) >= radius) continue
    const w = falloff(Math.hypot(dx, dy, dz), radius)
    if (w > 0) near.push({ p, w })
  }
  if (!near.length) return []
  const normals = pointNormal(t, pos, new Set(near.map((n) => n.p)))
  const toward = (p: number) => {
    const n = normals.get(p)!
    return n[0] * facing[0] + n[1] * facing[1] + n[2] * facing[2]
  }
  // Push and pull also carry the faces at right angles to the brush (the side of a rail by its edge): left still, an
  // edge would slide past them and fold the surface. Faces turned away are never touched.
  const least = brush === 'flatten' ? 0 : -0.25
  const hit = near.filter(({ p }) => toward(p) > least)
  if (!hit.length) return []
  const at = (p: number): [number, number, number] => {
    const v = t.copies[p][0] * 3
    return [pos[v], pos[v + 1], pos[v + 2]]
  }
  const next: [number, number, number, number][] = []
  let heading: [number, number, number] | null = null
  if (brush === 'pull' || brush === 'push') {
    // Every point goes the same way, the average outward direction of the surface under the brush: points that move in
    // parallel keep their order, where each along its own normal they would cross at an edge and fold the surface.
    const sum = [0, 0, 0]
    for (const { p, w } of hit) {
      if (!(toward(p) > 0.5)) continue
      const n = normals.get(p)!
      for (let k = 0; k < 3; k++) sum[k] += n[k] * w
    }
    const len = Math.hypot(...sum)
    if (!(len > 0)) return []
    const sign = brush === 'pull' ? 1 : -1
    heading = [(sign * sum[0]) / len, (sign * sum[1]) / len, (sign * sum[2]) / len]
    for (const { p, w } of hit) {
      const step = STEP_SHARE * radius * strength * w
      const [x, y, z] = at(p)
      next.push([p, x + heading[0] * step, y + heading[1] * step, z + heading[2] * step])
    }
  } else {
    // Toward the plane through the weighted middle of the area, facing its weighted normal.
    let total = 0
    const middle = [0, 0, 0]
    const plane = [0, 0, 0]
    for (const { p, w } of hit) {
      const a = at(p)
      const n = normals.get(p)!
      total += w
      for (let k = 0; k < 3; k++) {
        middle[k] += a[k] * w
        plane[k] += n[k] * w
      }
    }
    const len = Math.hypot(...plane)
    if (!(len > 0) || !(total > 0)) return []
    for (let k = 0; k < 3; k++) {
      middle[k] /= total
      plane[k] /= len
    }
    for (const { p, w } of hit) {
      const [x, y, z] = at(p)
      const off = ((x - middle[0]) * plane[0] + (y - middle[1]) * plane[1] + (z - middle[2]) * plane[2]) * w * strength
      next.push([p, x - plane[0] * off, y - plane[1] * off, z - plane[2] * off])
    }
  }
  for (const [p, x, y, z] of next) setPoint(t, pos, p, x, y, z)
  if (heading && hold) for (const [p] of next) hold(p, heading)
  return next.map((n) => n[0])
}

// Holds a point's travel from where the model had it, along the unit direction, to at most limit. Changes pos in place.
export function holdPoint(t: Topology, pos: Float32Array, original: Float32Array, p: number, direction: [number, number, number], limit: number): void {
  const v = t.copies[p][0] * 3
  const travel = (pos[v] - original[v]) * direction[0] + (pos[v + 1] - original[v + 1]) * direction[1] + (pos[v + 2] - original[v + 2]) * direction[2]
  const over = travel - limit
  if (over > 0) setPoint(t, pos, p, pos[v] - direction[0] * over, pos[v + 1] - direction[1] * over, pos[v + 2] - direction[2] * over)
}

// The outward direction of every point.
export function outward(t: Topology, pos: Float32Array): Map<number, [number, number, number]> {
  return pointNormal(t, pos, new Set(Array.from({ length: t.points }, (_, p) => p)))
}

// The loose piece of each point (0..k-1): points joined by triangles. Also each piece's triangle count.
export function pieces(t: Topology): { pieceOf: Int32Array; triangles: number[] } {
  const pieceOf = new Int32Array(t.points).fill(-1)
  const triangles: number[] = []
  for (let start = 0; start < t.points; start++) {
    if (pieceOf[start] >= 0) continue
    const id = triangles.length
    triangles.push(0)
    pieceOf[start] = id
    const stack = [start]
    while (stack.length) {
      const p = stack.pop()!
      for (const q of t.neighbours[p]) {
        if (pieceOf[q] < 0) {
          pieceOf[q] = id
          stack.push(q)
        }
      }
    }
  }
  for (let f = 0; f < t.faces.length; f += 3) triangles[pieceOf[t.pointOf[t.faces[f]]]]++
  return { pieceOf, triangles }
}

// The normals after an edit: the smooth groups round a point that differs from the model's own are made again from their
// triangles, every other normal is the model's own. Writes into out.
export function editedNormals(t: Topology, pos: Float32Array, original: Float32Array, originalNormals: Float32Array, out: Float32Array): void {
  out.set(originalNormals)
  const moved = new Uint8Array(t.pointOf.length)
  let any = false
  for (let v = 0; v < moved.length; v++) {
    if (pos[v * 3] !== original[v * 3] || pos[v * 3 + 1] !== original[v * 3 + 1] || pos[v * 3 + 2] !== original[v * 3 + 2]) {
      moved[v] = 1
      any = true
    }
  }
  if (!any) return
  const sum = new Float64Array(t.groups * 3)
  const dirty = new Uint8Array(t.groups)
  for (let f = 0; f < t.faces.length; f += 3) {
    const ids = [t.faces[f], t.faces[f + 1], t.faces[f + 2]]
    const [a, b, c] = ids.map((v) => v * 3)
    const ux = pos[b] - pos[a]
    const uy = pos[b + 1] - pos[a + 1]
    const uz = pos[b + 2] - pos[a + 2]
    const vx = pos[c] - pos[a]
    const vy = pos[c + 1] - pos[a + 1]
    const vz = pos[c + 2] - pos[a + 2]
    const n = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx]
    const touched = ids.some((v) => moved[v])
    for (const v of ids) {
      const g = t.group[v]
      for (let k = 0; k < 3; k++) sum[g * 3 + k] += n[k]
      if (touched) dirty[g] = 1
    }
  }
  for (let v = 0; v < t.group.length; v++) {
    const g = t.group[v]
    if (!dirty[g]) continue
    const len = Math.hypot(sum[g * 3], sum[g * 3 + 1], sum[g * 3 + 2])
    if (len > 1e-20) for (let k = 0; k < 3; k++) out[v * 3 + k] = sum[g * 3 + k] / len
  }
}

// A small binary heap of [distance, point], nearest first.
class Nearest {
  private readonly d: number[] = []
  private readonly p: number[] = []
  get size(): number {
    return this.d.length
  }
  push(d: number, p: number): void {
    let i = this.d.length
    this.d.push(d)
    this.p.push(p)
    while (i > 0) {
      const up = (i - 1) >> 1
      if (this.d[up] <= d) break
      this.d[i] = this.d[up]
      this.p[i] = this.p[up]
      i = up
    }
    this.d[i] = d
    this.p[i] = p
  }
  pop(): [number, number] {
    const top: [number, number] = [this.d[0], this.p[0]]
    const d = this.d.pop()!
    const p = this.p.pop()!
    const n = this.d.length
    if (n) {
      let i = 0
      for (;;) {
        let c = 2 * i + 1
        if (c >= n) break
        if (c + 1 < n && this.d[c + 1] < this.d[c]) c++
        if (this.d[c] >= d) break
        this.d[i] = this.d[c]
        this.p[i] = this.p[c]
        i = c
      }
      this.d[i] = d
      this.p[i] = p
    }
    return top
  }
}

// The points Smooth and Untangle reach, with the distance walked over the surface to each. The points within half the
// radius that face the brush start it; from them it spreads from point to point, whichever way each faces (a crumpled
// knot faces every way), while the distance walked stays within the radius. The far side of a thin wall lies further
// than that round its edge, so a brush on one side leaves the other alone.
export function reach(t: Topology, pos: Float32Array, centre: [number, number, number], facing: [number, number, number], radius: number, removed?: Uint8Array): Map<number, number> {
  const straight = new Map<number, number>()
  for (let p = 0; p < t.points; p++) {
    if (removed?.[p]) continue
    const v = t.copies[p][0] * 3
    const dx = pos[v] - centre[0]
    const dy = pos[v + 1] - centre[1]
    const dz = pos[v + 2] - centre[2]
    if (Math.abs(dx) >= radius || Math.abs(dy) >= radius || Math.abs(dz) >= radius) continue
    const d = Math.hypot(dx, dy, dz)
    if (d < radius) straight.set(p, d)
  }
  const walked = new Map<number, number>()
  if (!straight.size) return walked
  const normals = pointNormal(t, pos, new Set(straight.keys()))
  const faces = (p: number) => {
    const n = normals.get(p)!
    return n[0] * facing[0] + n[1] * facing[1] + n[2] * facing[2] > 0
  }
  const queue = new Nearest()
  let closest = -1
  for (const [p, d] of straight) {
    if (!faces(p)) continue
    if (d < radius / 2) queue.push(d, p)
    if (closest < 0 || d < straight.get(closest)!) closest = p
  }
  if (!queue.size && closest >= 0) queue.push(straight.get(closest)!, closest)
  while (queue.size) {
    const [d, p] = queue.pop()
    if (walked.has(p)) continue
    walked.set(p, d)
    const v = t.copies[p][0] * 3
    for (const q of linked(t, p)) {
      if (walked.has(q) || !straight.has(q)) continue
      const w = t.copies[q][0] * 3
      const next = d + Math.hypot(pos[v] - pos[w], pos[v + 1] - pos[w + 1], pos[v + 2] - pos[w + 2])
      if (next < radius) queue.push(next, q)
    }
  }
  return walked
}

// Smooth moves each point at most this share of the way to the average of its neighbours in one pass, and makes this
// many passes per dab. All the way in one pass would swap a zigzag from one side to the other on every dab (a crumpled
// knot is mostly zigzag) instead of letting it die away; half way flattens it in one pass.
export const SMOOTH_STEP = 0.5
export const SMOOTH_PASSES = 3

function smooth(t: Topology, pos: Float32Array, centre: [number, number, number], facing: [number, number, number], radius: number, strength: number, removed?: Uint8Array): number[] {
  const area = reach(t, pos, centre, facing, radius, removed)
  const weight = new Map<number, number>()
  for (const [p, d] of area) {
    const w = falloff(d, radius)
    if (w > 0 && linked(t, p).some((q) => !removed?.[q])) weight.set(p, w)
  }
  if (!weight.size) return []
  const next: [number, number, number, number][] = []
  for (let pass = 0; pass < SMOOTH_PASSES; pass++) {
    next.length = 0
    // Toward the average of the point's neighbours, all read before any point moves.
    for (const [p, w] of weight) {
      const around = linked(t, p).filter((q) => !removed?.[q])
      let mx = 0
      let my = 0
      let mz = 0
      for (const q of around) {
        const a = t.copies[q][0] * 3
        mx += pos[a]
        my += pos[a + 1]
        mz += pos[a + 2]
      }
      const v = t.copies[p][0] * 3
      const share = SMOOTH_STEP * w * strength
      const x = pos[v]
      const y = pos[v + 1]
      const z = pos[v + 2]
      next.push([p, x + (mx / around.length - x) * share, y + (my / around.length - y) * share, z + (mz / around.length - z) * share])
    }
    for (const [p, x, y, z] of next) setPoint(t, pos, p, x, y, z)
  }
  return [...weight.keys()]
}

// The middle triangle area of a mesh: what a normal triangle of the model measures, so Untangle can tell the small
// triangles of a knot from the model's own.
export function typicalArea(t: Topology, pos: Float32Array): number {
  const areas: number[] = []
  for (let f = 0; f < t.faces.length; f += 3) areas.push(triangle(pos, t.faces[f], t.faces[f + 1], t.faces[f + 2]).area)
  if (!areas.length) return 0
  areas.sort((a, b) => a - b)
  return areas[areas.length >> 1]
}

function triangle(pos: Float32Array, i: number, j: number, k: number): { normal: [number, number, number]; area: number; quality: number } {
  const a = i * 3
  const b = j * 3
  const c = k * 3
  const ux = pos[b] - pos[a]
  const uy = pos[b + 1] - pos[a + 1]
  const uz = pos[b + 2] - pos[a + 2]
  const vx = pos[c] - pos[a]
  const vy = pos[c + 1] - pos[a + 1]
  const vz = pos[c + 2] - pos[a + 2]
  const n: [number, number, number] = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx]
  const len = Math.hypot(...n)
  const sides = ux * ux + uy * uy + uz * uz + vx * vx + vy * vy + vz * vz + (vx - ux) ** 2 + (vy - uy) ** 2 + (vz - uz) ** 2
  const area = len / 2
  return { normal: len > 0 ? [n[0] / len, n[1] / len, n[2] / len] : [0, 0, 0], area, quality: sides > 0 ? (4 * Math.sqrt(3) * area) / sides : 0 }
}

// What makes a triangle part of a knot. Each test asks for something small or badly shaped, because the model's own
// details (a blade's edge, a sharp crease) are built from triangles of normal size and shape:
// - a sliver: QUALITY of 1 for an equilateral triangle, near 0 for a needle (the health check's SLIVER_QUALITY);
// - folded back on a neighbour by more than 120 degrees (the health check's fold angle), where one of the two is small
//   (under SMALL_SHARE of the model's middle triangle area) or poorly shaped (under ROUGH_QUALITY), or by more than 90
//   degrees where both are;
// - folded back by more than 120 degrees on every one of its three neighbours, whatever its size: a triangle turned over
//   inside the surface. An edge of the model folds a triangle along one side, and the corner of a thin blade along two;
// - on an edge shared by three or more triangles.
export const SLIVER_QUALITY = 0.1
export const ROUGH_QUALITY = 0.3
export const SMALL_SHARE = 0.25
const FOLD_DOT = Math.cos((120 * Math.PI) / 180)
// The untangled patch is made even: each point the average of its neighbours, the ring round the knot held still.
// Over-relaxed, so a wide knot settles in a few hundred rounds; stops once no point moves more than SETTLED of the radius.
const RELAX = 1.5
const MAX_ROUNDS = 2000
const SETTLED = 1e-5

export type Untangled = { moved: number[]; tangled: number }

// The knot triangles among the given ones (triangle numbers), by the tests above.
export function tangledFaces(t: Topology, pos: Float32Array, typical: number, faces: Iterable<number>): Set<number> {
  type Face = { normal: [number, number, number]; area: number; quality: number; folds: number }
  const info = new Map<number, Face>()
  const edges = new Map<number, number[]>()
  const bad = new Set<number>()
  for (const f of faces) {
    const face = { ...triangle(pos, t.faces[f * 3], t.faces[f * 3 + 1], t.faces[f * 3 + 2]), folds: 0 }
    info.set(f, face)
    if (face.quality < SLIVER_QUALITY) bad.add(f)
    for (let k = 0; k < 3; k++) {
      const a = t.pointOf[t.faces[f * 3 + k]]
      const b = t.pointOf[t.faces[f * 3 + ((k + 1) % 3)]]
      if (a === b) continue
      const key = Math.min(a, b) * t.points + Math.max(a, b)
      const list = edges.get(key)
      if (list) list.push(f)
      else edges.set(key, [f])
    }
  }
  const fine = (face: Face) => face.area < SMALL_SHARE * typical || face.quality < ROUGH_QUALITY
  for (const list of edges.values()) {
    if (list.length > 2) {
      for (const f of list) bad.add(f)
      continue
    }
    if (list.length < 2) continue
    const f = info.get(list[0])!
    const g = info.get(list[1])!
    const dot = f.normal[0] * g.normal[0] + f.normal[1] * g.normal[1] + f.normal[2] * g.normal[2]
    if (dot < FOLD_DOT) {
      f.folds++
      g.folds++
    }
    if ((dot < FOLD_DOT && (fine(f) || fine(g))) || (dot < 0 && fine(f) && fine(g))) {
      bad.add(list[0])
      bad.add(list[1])
    }
  }
  for (const [f, face] of info) if (face.folds >= 3) bad.add(f)
  return bad
}

// Lays the points of the knot triangles, and the ring of points next to them that may move, out evenly between the
// points round them, which stay. A piece of the knot that touches no held point has nothing to lie between and is left
// as it is. Stops once no point moves more than settle. Returns the points that moved.
function relaxKnot(t: Topology, pos: Float32Array, bad: Set<number>, may: (p: number) => boolean, settle: number, removed?: Uint8Array): number[] {
  const free = new Set<number>()
  for (const f of bad) {
    for (let k = 0; k < 3; k++) {
      const p = t.pointOf[t.faces[f * 3 + k]]
      if (may(p)) free.add(p)
    }
  }
  for (const p of [...free]) for (const q of linked(t, p)) if (may(q) && !removed?.[q]) free.add(q)
  const anchored: number[] = []
  const seen = new Set<number>()
  for (const start of free) {
    if (seen.has(start)) continue
    const group = [start]
    seen.add(start)
    let held = false
    for (let i = 0; i < group.length; i++) {
      for (const q of linked(t, group[i])) {
        if (removed?.[q]) continue
        if (!free.has(q)) held = true
        else if (!seen.has(q)) {
          seen.add(q)
          group.push(q)
        }
      }
    }
    if (held) anchored.push(...group)
  }
  const before = anchored.map((p) => t.copies[p][0] * 3).map((v) => [pos[v], pos[v + 1], pos[v + 2]])
  const around = anchored.map((p) => linked(t, p).filter((q) => !removed?.[q]))
  for (let round = 0; round < MAX_ROUNDS; round++) {
    let most = 0
    anchored.forEach((p, i) => {
      const v = t.copies[p][0] * 3
      let mx = 0
      let my = 0
      let mz = 0
      for (const q of around[i]) {
        const w = t.copies[q][0] * 3
        mx += pos[w]
        my += pos[w + 1]
        mz += pos[w + 2]
      }
      const n = around[i].length
      const x = pos[v] + (mx / n - pos[v]) * RELAX
      const y = pos[v + 1] + (my / n - pos[v + 1]) * RELAX
      const z = pos[v + 2] + (mz / n - pos[v + 2]) * RELAX
      most = Math.max(most, Math.abs(x - pos[v]), Math.abs(y - pos[v + 1]), Math.abs(z - pos[v + 2]))
      setPoint(t, pos, p, x, y, z)
    })
    if (most < settle) break
  }
  return anchored.filter((p, i) => {
    const v = t.copies[p][0] * 3
    return pos[v] !== before[i][0] || pos[v + 1] !== before[i][1] || pos[v + 2] !== before[i][2]
  })
}

// Untangle: finds the knot triangles the brush reaches (see SLIVER_QUALITY) and lays their points out evenly between the
// good surface round them, which stays where it is. typical is typicalArea of the model as loaded. Changes pos in place.
export function untangle(t: Topology, pos: Float32Array, centre: [number, number, number], facing: [number, number, number], radius: number, typical: number, removed?: Uint8Array): Untangled {
  const area = reach(t, pos, centre, facing, radius, removed)
  if (!area.size) return { moved: [], tangled: 0 }
  const faces: number[] = []
  for (let f = 0; f < t.faces.length / 3; f++) {
    let inside = 0
    for (let k = 0; k < 3; k++) if (area.has(t.pointOf[t.faces[f * 3 + k]])) inside++
    if (inside >= 2) faces.push(f)
  }
  const bad = tangledFaces(t, pos, typical, faces)
  if (!bad.size) return { moved: [], tangled: 0 }
  return { moved: relaxKnot(t, pos, bad, (p) => area.has(p), SETTLED * radius, removed), tangled: bad.size }
}

// Finding knots over the whole model, with nobody aiming, must not take the model's own details. On top of the triangle
// tests above, a group of knot triangles counts as a knot only when:
// - it has at least KNOT_MIN_TRIANGLES triangles (a single folded pair is left alone);
// - at least KNOT_FINE_SHARE of them are small or badly shaped (see SMALL_SHARE, ROUGH_QUALITY): a knot is a dense clump
//   of tiny triangles and the stretched ones that join it to the surface, where a detail is built of normal triangles.
//   A fold marks both its triangles, the normal one with the fine one, so a real knot measures from about a third up;
// - the middles of its triangles span at most KNOT_MAX_SIZE of the model's largest side, and it holds at most
//   KNOT_MAX_SHARE of the model's triangles:
//   anything bigger is more likely a feature than damage.
// Groups whose points are neighbours are one knot.
export const KNOT_MIN_TRIANGLES = 6
export const KNOT_FINE_SHARE = 0.25
export const KNOT_MAX_SIZE = 0.1
export const KNOT_MAX_SHARE = 0.02

export type Knot = { faces: number[]; centre: [number, number, number]; size: number }

export function findKnots(t: Topology, pos: Float32Array, typical: number, removed?: Uint8Array): Knot[] {
  const triangles = t.faces.length / 3
  const live: number[] = []
  for (let f = 0; f < triangles; f++) if (!removed?.[t.pointOf[t.faces[f * 3]]]) live.push(f)
  const bad = tangledFaces(t, pos, typical, live)
  if (!bad.size) return []
  const root = new Map<number, number>()
  const find = (p: number): number => {
    let r = p
    while (root.get(r) !== r) r = root.get(r)!
    while (root.get(p) !== r) {
      const next = root.get(p)!
      root.set(p, r)
      p = next
    }
    return r
  }
  const join = (a: number, b: number) => {
    const ra = find(a)
    const rb = find(b)
    if (ra !== rb) root.set(ra, rb)
  }
  for (const f of bad) for (let k = 0; k < 3; k++) root.set(t.pointOf[t.faces[f * 3 + k]], t.pointOf[t.faces[f * 3 + k]])
  for (const f of bad) {
    const a = t.pointOf[t.faces[f * 3]]
    join(a, t.pointOf[t.faces[f * 3 + 1]])
    join(a, t.pointOf[t.faces[f * 3 + 2]])
  }
  for (const p of [...root.keys()]) for (const q of linked(t, p)) if (root.has(q)) join(p, q)
  const groups = new Map<number, number[]>()
  for (const f of bad) {
    const r = find(t.pointOf[t.faces[f * 3]])
    const g = groups.get(r)
    if (g) g.push(f)
    else groups.set(r, [f])
  }
  const lo = [Infinity, Infinity, Infinity]
  const hi = [-Infinity, -Infinity, -Infinity]
  for (let p = 0; p < t.points; p++) {
    const v = t.copies[p][0] * 3
    for (let k = 0; k < 3; k++) {
      lo[k] = Math.min(lo[k], pos[v + k])
      hi[k] = Math.max(hi[k], pos[v + k])
    }
  }
  const largest = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])
  const knots: Knot[] = []
  for (const faces of groups.values()) {
    if (faces.length < KNOT_MIN_TRIANGLES || faces.length > KNOT_MAX_SHARE * triangles) continue
    let fine = 0
    const a = [Infinity, Infinity, Infinity]
    const b = [-Infinity, -Infinity, -Infinity]
    for (const f of faces) {
      const tri = triangle(pos, t.faces[f * 3], t.faces[f * 3 + 1], t.faces[f * 3 + 2])
      if (tri.area < SMALL_SHARE * typical || tri.quality < ROUGH_QUALITY) fine++
      for (let j = 0; j < 3; j++) {
        let m = 0
        for (let k = 0; k < 3; k++) m += pos[t.faces[f * 3 + k] * 3 + j] / 3
        a[j] = Math.min(a[j], m)
        b[j] = Math.max(b[j], m)
      }
    }
    const size = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2])
    if (fine < KNOT_FINE_SHARE * faces.length || size > KNOT_MAX_SIZE * largest) continue
    knots.push({ faces, centre: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2], size })
  }
  return knots
}

// Untangles the knots findKnots found. Changes pos in place and returns the points that moved.
export function untangleKnots(t: Topology, pos: Float32Array, knots: Knot[], removed?: Uint8Array): number[] {
  const moved = new Set<number>()
  for (const knot of knots) for (const p of relaxKnot(t, pos, new Set(knot.faces), (q) => !removed?.[q], SETTLED * Math.max(knot.size, 1e-9), removed)) moved.add(p)
  return [...moved]
}
