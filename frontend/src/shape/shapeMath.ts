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

// Untangle: finds the knot triangles the brush reaches (see SLIVER_QUALITY) and lays their points out evenly between the
// good surface round them, which stays where it is. Only the knot and the points next to it move; a part of a knot with
// no good surface round it is left alone. typical is typicalArea of the model as loaded. Changes pos in place.
export function untangle(t: Topology, pos: Float32Array, centre: [number, number, number], facing: [number, number, number], radius: number, typical: number, removed?: Uint8Array): Untangled {
  const area = reach(t, pos, centre, facing, radius, removed)
  if (!area.size) return { moved: [], tangled: 0 }
  type Face = { f: number; normal: [number, number, number]; area: number; quality: number }
  const faces: Face[] = []
  for (let f = 0; f < t.faces.length; f += 3) {
    const ps = [t.pointOf[t.faces[f]], t.pointOf[t.faces[f + 1]], t.pointOf[t.faces[f + 2]]]
    if (ps.filter((p) => area.has(p)).length < 2) continue
    faces.push({ f, ...triangle(pos, t.faces[f], t.faces[f + 1], t.faces[f + 2]) })
  }
  const bad = new Set<number>()
  const edges = new Map<number, number[]>()
  faces.forEach((face, i) => {
    if (face.quality < SLIVER_QUALITY) bad.add(i)
    const ps = [t.pointOf[t.faces[face.f]], t.pointOf[t.faces[face.f + 1]], t.pointOf[t.faces[face.f + 2]]]
    for (let k = 0; k < 3; k++) {
      const a = ps[k]
      const b = ps[(k + 1) % 3]
      if (a === b) continue
      const key = Math.min(a, b) * t.points + Math.max(a, b)
      const list = edges.get(key)
      if (list) list.push(i)
      else edges.set(key, [i])
    }
  })
  const folds = new Map<number, number>()
  const fine = (face: Face) => face.area < SMALL_SHARE * typical || face.quality < ROUGH_QUALITY
  for (const list of edges.values()) {
    if (list.length > 2) {
      for (const i of list) bad.add(i)
      continue
    }
    if (list.length < 2) continue
    const [f, g] = [faces[list[0]], faces[list[1]]]
    const dot = f.normal[0] * g.normal[0] + f.normal[1] * g.normal[1] + f.normal[2] * g.normal[2]
    if (dot < FOLD_DOT) for (const i of list) folds.set(i, (folds.get(i) ?? 0) + 1)
    if ((dot < FOLD_DOT && (fine(f) || fine(g))) || (dot < 0 && fine(f) && fine(g))) {
      bad.add(list[0])
      bad.add(list[1])
    }
  }
  for (const [i, n] of folds) if (n >= 3) bad.add(i)
  if (!bad.size) return { moved: [], tangled: 0 }
  // The knot's points and the ring next to them move; every other point holds the patch in place.
  const free = new Set<number>()
  for (const i of bad) {
    const f = faces[i].f
    for (let k = 0; k < 3; k++) {
      const p = t.pointOf[t.faces[f + k]]
      if (area.has(p)) free.add(p)
    }
  }
  for (const p of [...free]) for (const q of linked(t, p)) if (area.has(q) && !removed?.[q]) free.add(q)
  // A piece of the knot that touches no held point has nothing to lie between: it is left as it is.
  const anchored = new Set<number>()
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
    if (held) for (const p of group) anchored.add(p)
  }
  const order = [...anchored]
  const before = order.map((p) => t.copies[p][0] * 3).map((v) => [pos[v], pos[v + 1], pos[v + 2]])
  const around = order.map((p) => linked(t, p).filter((q) => !removed?.[q]))
  for (let round = 0; round < MAX_ROUNDS; round++) {
    let most = 0
    order.forEach((p, i) => {
      const v = t.copies[p][0] * 3
      const m = [0, 0, 0]
      for (const q of around[i]) {
        const w = t.copies[q][0] * 3
        for (let k = 0; k < 3; k++) m[k] += pos[w + k] / around[i].length
      }
      const x = pos[v] + (m[0] - pos[v]) * RELAX
      const y = pos[v + 1] + (m[1] - pos[v + 1]) * RELAX
      const z = pos[v + 2] + (m[2] - pos[v + 2]) * RELAX
      most = Math.max(most, Math.abs(x - pos[v]), Math.abs(y - pos[v + 1]), Math.abs(z - pos[v + 2]))
      setPoint(t, pos, p, x, y, z)
    })
    if (most < SETTLED * radius) break
  }
  const moved = order.filter((p, i) => {
    const v = t.copies[p][0] * 3
    return pos[v] !== before[i][0] || pos[v + 1] !== before[i][1] || pos[v + 2] !== before[i][2]
  })
  return { moved, tangled: bad.size }
}
