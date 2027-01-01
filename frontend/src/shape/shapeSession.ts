// The shape brushes on a loaded model: the session that holds each mesh's edited positions, the undo steps, and the
// viewer tool that turns pointer spots into dabs (shapeMath.ts). The edits are for this page only until a save.
import * as THREE from 'three'
import { MeshBVH } from 'three-mesh-bvh'
import type { SurfaceHit, ViewerModel, ViewerTool } from '../viewerTool'
import { dab, editedNormals, findKnots, holdPoint, outward, pieces, REACH_SHARE, topology, typicalArea, untangle, untangleKnots, type Knot, type ShapeBrush, type Topology } from './shapeMath'

export type ShapeMode = ShapeBrush | 'untangle' | 'remove'
export type ShapeSettings = {
  mode: ShapeMode
  radius: number // metres on the model
  strength: number // 0 to 1
}
export const DEFAULT_SHAPE: ShapeSettings = { mode: 'pull', radius: 0.05, strength: 0.5 }

export const SHAPE_LABEL: Record<ShapeMode | 'knots', string> = {
  pull: 'pull out',
  push: 'push in',
  smooth: 'smooth the shape',
  flatten: 'flatten',
  untangle: 'untangle',
  knots: 'untangle knots',
  remove: 'remove part',
}

// What a save sends for one mesh part (reshape.py): vertex ids are the file's own order.
export type ReshapeMesh = { vertex_count: number; ids: number[]; from: number[]; to: number[]; removed: number[] }
export type ReshapeBody = { meshes: ReshapeMesh[] }

// Dabs along a drag are this share of the radius apart.
const SPACING = 0.25

type Part = {
  mesh: THREE.Mesh
  t: Topology
  original: Float32Array
  originalNormals: Float32Array | null
  pos: Float32Array
  index: Uint32Array | null // the index as the picker holds it, before any piece was removed
  removed: Uint8Array // per point
  pieceOf: Int32Array
  triangles: number[] // per piece
  reach?: Reach // made on the first push or pull
  typical?: number // typicalArea of the model as loaded, made on the first untangle
}

// What push and pull need of the model as loaded: its surface to cast rays at, each point's outward direction, and the
// outward direction of every triangle that touches each point.
type Reach = { bvh: MeshBVH; index: ArrayLike<number>; normals: Map<number, [number, number, number]>; around: THREE.Vector3[][] }

// A ray starts this far off the surface at its point, so one that runs along a face still meets what is ahead.
const SUNK = 1e-4

function reachOf(part: Part): Reach {
  if (!part.reach) {
    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.BufferAttribute(part.original, 3))
    geo.setIndex(new THREE.BufferAttribute(Uint32Array.from(part.t.faces), 1))
    const bvh = new MeshBVH(geo)
    const around: THREE.Vector3[][] = Array.from({ length: part.t.points }, () => [])
    const corner = (v: number) => new THREE.Vector3().fromArray(part.original, v * 3)
    for (let f = 0; f < part.t.faces.length; f += 3) {
      const ids = [part.t.faces[f], part.t.faces[f + 1], part.t.faces[f + 2]]
      const [a, b, c] = ids.map(corner)
      const n = b.sub(a).cross(c.sub(a))
      if (!(n.lengthSq() > 0)) continue
      n.normalize()
      for (const v of ids) around[part.t.pointOf[v]].push(n)
    }
    part.reach = { bvh, index: geo.index!.array, normals: outward(part.t, part.original), around }
  }
  return part.reach
}

// Holds point p, moved the given way, to a share of the distance to the first surface that way: a ray from the point as
// loaded, leaving out the triangles that touch it and pieces already removed. Nothing in the way: no limit. Where the
// direction would leave through a touching face (a push) or enter it (a pull), it is measured along that face instead,
// so a push is always measured through the part and a pull through the space in front.
function holdBack(part: Part, brush: ShapeMode, p: number, heading: [number, number, number]): void {
  const reach = reachOf(part)
  const v = part.t.copies[p][0] * 3
  const n = reach.normals.get(p)!
  const along = new THREE.Vector3(...heading)
  const side = brush === 'push' ? 1 : -1 // the side of the surface the point is heading to: inside, or out
  // Twice over, because taking the part along one face out can tip the direction back through another.
  for (let pass = 0; pass < 2; pass++) {
    for (const face of reach.around[p]) {
      const leaning = side * along.dot(face)
      if (leaning > 0) along.addScaledVector(face, -side * leaning)
    }
  }
  if (!(along.lengthSq() > 1e-8)) return
  along.normalize()
  const start = new THREE.Vector3(part.original[v], part.original[v + 1], part.original[v + 2]).addScaledVector(new THREE.Vector3(...n), -side * SUNK)
  let nearest = Infinity
  for (const hit of reach.bvh.raycast(new THREE.Ray(start, along), THREE.DoubleSide)) {
    if (hit.faceIndex == null || hit.distance >= nearest) continue
    const corners = [0, 1, 2].map((k) => part.t.pointOf[reach.index[hit.faceIndex! * 3 + k]])
    if (!corners.includes(p) && !part.removed[corners[0]]) nearest = hit.distance
  }
  holdPoint(part.t, part.pos, part.original, p, [along.x, along.y, along.z], nearest * REACH_SHARE)
}

type Step = {
  id: number
  label: string
  part: Part
  points: number[]
  before: Float32Array
  after: Float32Array
  removedPoints: number[]
}

type Hooks = { changed: () => void; notice: (text: string) => void }

function array3(attr: THREE.BufferAttribute | THREE.InterleavedBufferAttribute): Float32Array {
  const out = new Float32Array(attr.count * 3)
  for (let i = 0; i < attr.count; i++) out.set([attr.getX(i), attr.getY(i), attr.getZ(i)], i * 3)
  return out
}

function pointsAt(part: Part, points: number[]): Float32Array {
  const out = new Float32Array(points.length * 3)
  points.forEach((p, k) => out.set(part.pos.subarray(part.t.copies[p][0] * 3, part.t.copies[p][0] * 3 + 3), k * 3))
  return out
}

export class ShapeSession {
  private readonly parts: Part[] = []
  private readonly model: ViewerModel
  private done: Step[] = []
  private undone: Step[] = []
  private nextId = 1
  // The knots Find knots found, per part, and the marks drawn round them (line rings, so no pass that changes the
  // model's materials or picks its meshes takes them for part of the model).
  private found: { part: Part; knots: Knot[]; marks: THREE.Group }[] = []

  constructor(model: ViewerModel) {
    this.model = model
    for (const mesh of model.meshes) {
      const geo = mesh.geometry
      if (!geo?.attributes.position) continue
      // Built first: the picker may reorder the index, and removing pieces works on the order it leaves behind.
      model.picker.bvhFor(geo)
      const original = array3(geo.attributes.position)
      const originalNormals = geo.attributes.normal ? array3(geo.attributes.normal) : null
      const index = geo.index ? Uint32Array.from(geo.index.array) : null
      const faces = index ?? Uint32Array.from({ length: original.length / 3 }, (_, i) => i)
      const t = topology(original, originalNormals, faces)
      const { pieceOf, triangles } = pieces(t)
      this.parts.push({ mesh, t, original, originalNormals, pos: original.slice(), index, removed: new Uint8Array(t.points), pieceOf, triangles })
    }
  }

  get canUndo(): boolean {
    return this.done.length > 0
  }
  get canRedo(): boolean {
    return this.undone.length > 0
  }
  get undoCount(): number {
    return this.done.length
  }
  get undoLabel(): string | null {
    return this.done[this.done.length - 1]?.label ?? null
  }
  get redoLabel(): string | null {
    return this.undone[this.undone.length - 1]?.label ?? null
  }
  // Equal to the mark taken when the shape was saved means nothing is unsaved.
  get editMark(): number {
    return this.done[this.done.length - 1]?.id ?? 0
  }

  // Brings what the viewer draws and picks up to date with one part.
  private show(part: Part): void {
    const geo = part.mesh.geometry
    const position = geo.attributes.position as THREE.BufferAttribute
    for (let i = 0; i < position.count; i++) position.setXYZ(i, part.pos[i * 3], part.pos[i * 3 + 1], part.pos[i * 3 + 2])
    position.needsUpdate = true
    if (part.originalNormals) {
      const out = new Float32Array(part.originalNormals.length)
      editedNormals(part.t, part.pos, part.original, part.originalNormals, out)
      const normal = geo.attributes.normal as THREE.BufferAttribute
      for (let i = 0; i < normal.count; i++) normal.setXYZ(i, out[i * 3], out[i * 3 + 1], out[i * 3 + 2])
      normal.needsUpdate = true
    }
    if (part.index && geo.index) {
      const index = geo.index.array as Uint16Array | Uint32Array
      index.set(part.index)
      for (let f = 0; f < index.length; f += 3) {
        // A removed triangle shrinks to a point: it draws nothing and nothing can hit it.
        if (part.removed[part.t.pointOf[index[f]]]) index[f + 1] = index[f + 2] = index[f]
      }
      geo.index.needsUpdate = true
    }
    this.model.picker.bvhFor(geo).refit()
    geo.computeBoundingBox()
    geo.computeBoundingSphere()
  }

  private apply(step: Step, redo: boolean): void {
    const from = redo ? step.after : step.before
    step.points.forEach((p, k) => {
      for (const v of step.part.t.copies[p]) step.part.pos.set(from.subarray(k * 3, k * 3 + 3), v * 3)
    })
    for (const p of step.removedPoints) step.part.removed[p] = redo ? 1 : 0
    this.show(step.part)
  }

  undo(): boolean {
    this.clearKnots()
    const step = this.done.pop()
    if (!step) return false
    this.apply(step, false)
    this.undone.push(step)
    return true
  }

  redo(): boolean {
    this.clearKnots()
    const step = this.undone.pop()
    if (!step) return false
    this.apply(step, true)
    this.done.push(step)
    return true
  }

  // Sets the model back to its own shape, one undo step at a time kept for redo.
  resetAll(): void {
    while (this.undo()) {
      /* each step back */
    }
  }

  private record(step: Omit<Step, 'id'>): void {
    if (step.label !== SHAPE_LABEL.knots) this.clearKnots()
    this.done.push({ ...step, id: this.nextId++ })
    this.undone = []
  }

  // Removes the loose piece under a hit. The largest piece of the model is its body and stays. Returns why not, or null.
  removeAt(hit: SurfaceHit): string | null {
    const part = this.parts.find((p) => p.mesh === hit.mesh)
    if (!part) return 'That part cannot be removed.'
    if (!part.index) return 'Parts cannot be removed from this model.'
    const geo = part.mesh.geometry
    const vertex = geo.index ? geo.index.getX(hit.face * 3) : hit.face * 3
    const piece = part.pieceOf[part.t.pointOf[vertex]]
    const biggest = Math.max(...this.parts.flatMap((p) => p.triangles))
    if (part.triangles[piece] >= biggest) return 'That is the main body of the model, so it stays. Remove part takes away loose pieces only.'
    const gone: number[] = []
    for (let p = 0; p < part.t.points; p++) if (part.pieceOf[p] === piece && !part.removed[p]) gone.push(p)
    if (!gone.length) return null
    const step = { label: SHAPE_LABEL.remove, part, points: [], before: new Float32Array(0), after: new Float32Array(0), removedPoints: gone }
    for (const p of gone) part.removed[p] = 1
    this.show(part)
    this.record(step)
    return null
  }

  // Untangles the knot under a hit as one step. Returns why nothing moved, or null.
  untangleAt(hit: SurfaceHit, radius: number): string | null {
    const part = this.parts.find((p) => p.mesh === hit.mesh)
    if (!part) return 'That part cannot be shaped.'
    const inverse = part.mesh.matrixWorld.clone().invert()
    const scale = part.mesh.matrixWorld.getMaxScaleOnAxis() || 1
    const centre = hit.point.clone().applyMatrix4(inverse)
    const facing = hit.normal.clone().transformDirection(inverse)
    const held = part.pos.slice()
    const { moved, tangled } = untangle(part.t, part.pos, [centre.x, centre.y, centre.z], [facing.x, facing.y, facing.z], radius / scale, this.typicalOf(part), part.removed)
    if (!tangled) return 'No tangled triangles under the brush. Untangle only moves crumpled, folded triangles; use Smooth to even out a lump.'
    if (!moved.length) return 'The tangle under the brush reaches past its edge on every side, so there is nothing to hold it in place. Make the brush bigger than the knot.'
    const before = new Float32Array(moved.length * 3)
    moved.forEach((p, k) => before.set(held.subarray(part.t.copies[p][0] * 3, part.t.copies[p][0] * 3 + 3), k * 3))
    this.show(part)
    this.record({ label: SHAPE_LABEL.untangle, part, points: moved, before, after: pointsAt(part, moved), removedPoints: [] })
    return null
  }

  private typicalOf(part: Part): number {
    if (part.typical === undefined) part.typical = typicalArea(part.t, part.original)
    return part.typical
  }

  // Finds the knots of the whole model (shapeMath.ts findKnots) and marks each with a red ring. Returns how many.
  findKnots(): number {
    this.clearKnots()
    for (const part of this.parts) {
      const knots = findKnots(part.t, part.pos, this.typicalOf(part), part.removed)
      if (!knots.length) continue
      const marks = new THREE.Group()
      marks.name = 'knot-marks'
      const material = new THREE.LineBasicMaterial({ color: 0xff3b30, depthTest: false, transparent: true })
      for (const knot of knots) {
        const ring = new THREE.LineSegments(new THREE.WireframeGeometry(new THREE.SphereGeometry(Math.max(knot.size * 0.75, 1e-4), 10, 6)), material)
        ring.position.set(...knot.centre)
        ring.renderOrder = 999
        marks.add(ring)
      }
      part.mesh.add(marks)
      this.found.push({ part, knots, marks })
    }
    return this.found.reduce((n, f) => n + f.knots.length, 0)
  }

  get knotCount(): number {
    return this.found.reduce((n, f) => n + f.knots.length, 0)
  }

  clearKnots(): void {
    for (const { marks } of this.found) {
      marks.removeFromParent()
      marks.traverse((o) => {
        const line = o as THREE.LineSegments
        if (line.isLineSegments) {
          line.geometry.dispose()
          ;(line.material as THREE.Material).dispose()
        }
      })
    }
    this.found = []
  }

  // Untangles every knot Find knots found, one undo step per part, and takes the marks away. Returns the knots done.
  untangleKnots(): number {
    const done = this.knotCount
    for (const { part, knots } of this.found) {
      const held = part.pos.slice()
      const moved = untangleKnots(part.t, part.pos, knots, part.removed)
      if (!moved.length) continue
      const before = new Float32Array(moved.length * 3)
      moved.forEach((p, k) => before.set(held.subarray(part.t.copies[p][0] * 3, part.t.copies[p][0] * 3 + 3), k * 3))
      this.show(part)
      this.record({ label: SHAPE_LABEL.knots, part, points: moved, before, after: pointsAt(part, moved), removedPoints: [] })
    }
    this.clearKnots()
    return done
  }

  // What a save sends, or null when the shape is the model's own.
  saveBody(): ReshapeBody | null {
    const meshes: ReshapeMesh[] = []
    for (const part of this.parts) {
      const ids: number[] = []
      const from: number[] = []
      const to: number[] = []
      const removed: number[] = []
      for (let v = 0; v < part.t.pointOf.length; v++) {
        if (part.removed[part.t.pointOf[v]]) {
          removed.push(v)
          continue
        }
        const o = v * 3
        if (part.pos[o] === part.original[o] && part.pos[o + 1] === part.original[o + 1] && part.pos[o + 2] === part.original[o + 2]) continue
        ids.push(v)
        from.push(part.original[o], part.original[o + 1], part.original[o + 2])
        to.push(part.pos[o], part.pos[o + 1], part.pos[o + 2])
      }
      if (ids.length || removed.length) meshes.push({ vertex_count: part.t.pointOf.length, ids, from, to, removed })
    }
    return meshes.length ? { meshes } : null
  }

  // The viewer tool. Keep one tool object per session; read the settings through getSettings.
  tool(getSettings: () => ShapeSettings, hooks: Hooks): ViewerTool {
    type Stroke = { part: Part; settings: ShapeSettings; before: Map<number, Float32Array>; last: THREE.Vector3 }
    let stroke: Stroke | null = null
    const inverse = new THREE.Matrix4()

    const dabAt = (s: Stroke, point: THREE.Vector3, normal: THREE.Vector3): void => {
      const { part, settings } = s
      inverse.copy(part.mesh.matrixWorld).invert()
      const scale = part.mesh.matrixWorld.getMaxScaleOnAxis() || 1
      const centre = point.clone().applyMatrix4(inverse)
      const facing = normal.clone().transformDirection(inverse)
      const held = part.pos.slice()
      const hold = (p: number, heading: [number, number, number]) => holdBack(part, settings.mode, p, heading)
      const moved = dab(part.t, part.pos, settings.mode as ShapeBrush, [centre.x, centre.y, centre.z], [facing.x, facing.y, facing.z], settings.radius / scale, settings.strength, part.removed, hold)
      for (const p of moved) {
        const o = part.t.copies[p][0] * 3
        if (!s.before.has(p)) s.before.set(p, held.slice(o, o + 3))
      }
    }

    const finish = () => {
      const s = stroke
      stroke = null
      if (!s) return
      if (!s.before.size) {
        hooks.notice('Nothing moved: no points of the model are under the brush. Make the brush bigger.')
        return
      }
      const points = [...s.before.keys()]
      const before = new Float32Array(points.length * 3)
      points.forEach((p, k) => before.set(s.before.get(p)!, k * 3))
      const after = pointsAt(s.part, points)
      // A move that was all held back (a hair of rounding aside) is not a step.
      if (after.every((x, i) => Math.abs(x - before[i]) < 1e-6)) {
        for (let k = 0; k < points.length; k++) for (const v of s.part.t.copies[points[k]]) s.part.pos.set(before.subarray(k * 3, k * 3 + 3), v * 3)
        this.show(s.part)
        hooks.notice('This part is as far as it can go that way without passing through the surface behind it or beside it.')
        return
      }
      this.record({ label: SHAPE_LABEL[s.settings.mode], part: s.part, points, before, after, removedPoints: [] })
      hooks.changed()
    }

    return {
      id: 'shape',
      cursor: 'crosshair',
      ringRadius: () => (getSettings().mode === 'remove' ? null : getSettings().radius),
      down: (hit) => {
        const settings = getSettings()
        if (!hit) return
        if (settings.mode === 'remove' || settings.mode === 'untangle') {
          const why = settings.mode === 'remove' ? this.removeAt(hit) : this.untangleAt(hit, settings.radius)
          if (why) hooks.notice(why)
          else hooks.changed()
          return
        }
        const part = this.parts.find((p) => p.mesh === hit.mesh)
        if (!part) return
        stroke = { part, settings: { ...settings }, before: new Map(), last: hit.point.clone() }
        dabAt(stroke, hit.point, hit.normal)
        this.show(part)
      },
      drag: (hit) => {
        const s = stroke
        if (!s || !hit || hit.mesh !== s.part.mesh) return
        const step = Math.max(s.settings.radius * SPACING, 0.001)
        const distance = s.last.distanceTo(hit.point)
        const n = Math.floor(distance / step)
        if (!n) return
        const from = s.last.clone()
        for (let k = 1; k <= n; k++) {
          const at = from.clone().lerp(hit.point, (k * step) / distance)
          dabAt(s, at, hit.normal)
          s.last = at
        }
        this.show(s.part)
      },
      up: finish,
      cancel: finish,
    }
  }
}
