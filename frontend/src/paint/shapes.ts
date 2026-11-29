// Circle and Rectangle shapes for Touch up. The shape is drawn on the screen: a drag gives a box, the circle is
// the ellipse inside it (Shift makes the box square, so the circle is round). On release the shape is painted the way a
// stroke lands: a row of dab centres in the shape, each dab picked onto the model under it. The centres are placed so the
// paint's edge meets the drawn edge: a filled shape keeps its centres one brush radius inside the edge, and an outline
// keeps its centres on the drawn line, so the band is one brush diameter wide. All sizes are screen pixels.

export type ShapeKind = 'circle' | 'rect'
export type Pt = { x: number; y: number }
export type Box = { x0: number; y0: number; x1: number; y1: number }

// The box the drag gives: from the drag start to the pointer. With square, the longer side sets both sides, keeping the
// drag's direction, so a Shift drag gives a square (and a round circle).
export function shapeBox(a: Pt, b: Pt, square: boolean): Box {
  let dx = b.x - a.x
  let dy = b.y - a.y
  if (square) {
    const m = Math.max(Math.abs(dx), Math.abs(dy))
    dx = (dx < 0 ? -1 : 1) * m
    dy = (dy < 0 ? -1 : 1) * m
  }
  return { x0: Math.min(a.x, a.x + dx), y0: Math.min(a.y, a.y + dy), x1: Math.max(a.x, a.x + dx), y1: Math.max(a.y, a.y + dy) }
}

// The dab centres (screen pixels) that paint the shape. radius is the brush radius in pixels; the step keeps neighbouring
// dabs overlapping, and grows on a big shape so there are at most about 60 steps across it.
export function shapeCentres(kind: ShapeKind, box: Box, filled: boolean, radius: number): Pt[] {
  const w = box.x1 - box.x0
  const h = box.y1 - box.y0
  const cx = (box.x0 + box.x1) / 2
  const cy = (box.y0 + box.y1) / 2
  const r = Math.max(0, radius)
  const step = Math.max(r * 0.5, 1, Math.max(w, h) / 60)
  if (filled) {
    // Centres inside the edge by one radius, so the paint reaches the edge and no further.
    const ix0 = box.x0 + r
    const ix1 = box.x1 - r
    const iy0 = box.y0 + r
    const iy1 = box.y1 - r
    if (ix1 < ix0 || iy1 < iy0) return [{ x: cx, y: cy }]
    const out: Pt[] = []
    if (kind === 'rect') {
      for (let y = iy0; y <= iy1 + 1e-9; y += step) for (let x = ix0; x <= ix1 + 1e-9; x += step) out.push({ x, y })
      return out
    }
    const rx = (ix1 - ix0) / 2
    const ry = (iy1 - iy0) / 2
    for (let y = cy - ry; y <= cy + ry + 1e-9; y += step) {
      for (let x = cx - rx; x <= cx + rx + 1e-9; x += step) {
        const u = rx > 0 ? (x - cx) / rx : 0
        const v = ry > 0 ? (y - cy) / ry : 0
        if (u * u + v * v <= 1) out.push({ x, y })
      }
    }
    return out.length ? out : [{ x: cx, y: cy }]
  }
  // Outline: centres walked round the drawn line.
  if (kind === 'rect') {
    const corners = [
      { x: box.x0, y: box.y0 },
      { x: box.x1, y: box.y0 },
      { x: box.x1, y: box.y1 },
      { x: box.x0, y: box.y1 },
    ]
    const out: Pt[] = []
    for (let i = 0; i < 4; i++) {
      const a = corners[i]
      const b = corners[(i + 1) % 4]
      const len = Math.hypot(b.x - a.x, b.y - a.y)
      const n = Math.max(1, Math.ceil(len / step))
      for (let k = 0; k < n; k++) out.push({ x: a.x + ((b.x - a.x) * k) / n, y: a.y + ((b.y - a.y) * k) / n })
    }
    return out.length ? out : [{ x: cx, y: cy }]
  }
  const rx = w / 2
  const ry = h / 2
  // Ramanujan's approximation of the ellipse's perimeter.
  const perimeter = Math.PI * (3 * (rx + ry) - Math.sqrt((3 * rx + ry) * (rx + 3 * ry)))
  const n = Math.max(8, Math.ceil(perimeter / step))
  const out: Pt[] = []
  for (let k = 0; k < n; k++) {
    const t = (2 * Math.PI * k) / n
    out.push({ x: cx + rx * Math.cos(t), y: cy + ry * Math.sin(t) })
  }
  return out
}
