// The triangles the rig page lights over the model: the stiff regions of the placed stiff points, and the pieces of the
// hinged and sliding parts. Pure (no three.js), so the rules can run under node; the page passes each mesh with its own
// positions and triangles, and gets back the triangles to draw on that mesh.
import { growMovingPiece, type Vec3 } from './movingRegion'
import { growStiffRegion, regionTriangles } from './stiffRegion'

export type HighlightPart<T> = {
  mesh: T // the page's own mesh object, handed back with the triangles to draw on it
  meshName: string // the mesh's name in the model (its node name)
  positions: Float32Array // the mesh's own rest coordinates, the frame the points are stored in
  index: ArrayLike<number> // the mesh's triangles, as vertex indices
}

// A hinged or sliding part: its points in the order they were placed.
export type MovingGroup = { part: string; points: Vec3[] }

// One piece the rig step cut: metrics.moving_cut.parts, where the cut piece's mesh is named "<node>_Mesh".
export type CutRow = { name: string; node: string }

export type Highlight<T> = { mesh: T; triangles: Uint32Array }

// The mesh with the vertex nearest to p (the first of equal distance).
function meshNearest<T>(parts: HighlightPart<T>[], p: Vec3): number {
  let best = 0
  let bd = Infinity
  parts.forEach((part, k) => {
    const pos = part.positions
    for (let i = 0; i + 2 < pos.length; i += 3) {
      const d = (pos[i] - p[0]) ** 2 + (pos[i + 1] - p[1]) ** 2 + (pos[i + 2] - p[2]) ** 2
      if (d < bd) [bd, best] = [d, k]
    }
  })
  return best
}

// Each moving group is grown on one mesh: the mesh nearest its first placed point (its first saved location, or the
// first point clicked when none is saved). Every point of the group is grown on that mesh, because a point on the body
// side of a hinge would light body faces that the part does not move. A group whose first-point mesh is the cut piece
// of its own part is lit whole, since that is exactly what moves; otherwise the grown piece is lit. The stiff regions
// are grown on the largest mesh.
export function growHighlight<T>(parts: HighlightPart<T>[], stiffPoints: Vec3[], groups: MovingGroup[], cut: CutRow[]): Highlight<T>[] {
  if (!parts.length || (stiffPoints.length === 0 && groups.length === 0)) return []
  const masks = parts.map((p) => new Uint8Array(p.positions.length / 3))
  if (stiffPoints.length) {
    let largest = 0
    parts.forEach((p, k) => {
      if (p.positions.length > parts[largest].positions.length) largest = k
    })
    const mask = masks[largest]
    for (const p of stiffPoints) {
      const m = growStiffRegion(parts[largest].positions, parts[largest].index, p)
      for (let i = 0; i < mask.length; i++) if (m[i]) mask[i] = 1
    }
  }
  for (const g of groups) {
    if (g.points.length === 0) continue
    const k = meshNearest(parts, g.points[0])
    const part = parts[k]
    const cutPiece = cut.some((row) => row.name === g.part && `${row.node}_Mesh` === part.meshName)
    if (cutPiece) {
      masks[k].fill(1)
      continue
    }
    const piece = growMovingPiece(part.positions, part.index, g.points)
    const mask = masks[k]
    for (let i = 0; i < mask.length; i++) if (piece[i]) mask[i] = 1
  }
  const out: Highlight<T>[] = []
  parts.forEach((part, k) => {
    const triangles = regionTriangles(part.index, masks[k])
    if (triangles.length) out.push({ mesh: part.mesh, triangles })
  })
  return out
}
