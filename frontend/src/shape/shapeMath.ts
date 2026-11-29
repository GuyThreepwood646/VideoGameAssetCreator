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
  return { points, pointOf, copies, faces, neighbours: sets.map((s) => [...s]), group, groups }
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
  const least = brush === 'pull' || brush === 'push' ? -0.25 : 0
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
  } else if (brush === 'smooth') {
    // Toward the average of the point's neighbours, all read before any point moves.
    for (const { p, w } of hit) {
      const around = t.neighbours[p].filter((q) => !removed?.[q])
      if (!around.length) continue
      const mean = [0, 0, 0]
      for (const q of around) {
        const a = at(q)
        for (let k = 0; k < 3; k++) mean[k] += a[k] / around.length
      }
      const [x, y, z] = at(p)
      const share = w * strength
      next.push([p, x + (mean[0] - x) * share, y + (mean[1] - y) * share, z + (mean[2] - z) * share])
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
