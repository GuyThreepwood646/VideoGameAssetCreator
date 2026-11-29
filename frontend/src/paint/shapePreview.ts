// The outline or fill a Circle or Rectangle drag shows while the pointer is down. It is an SVG laid over the
// picture's box and removed on release, so it never reaches the saved picture.
import type { Box, ShapeKind } from './shapes'

const SVG_NS = 'http://www.w3.org/2000/svg'

// Draws the shape in the box (picture-local pixels). An outline is drawn one brush diameter wide, as the paint lands.
export function drawShapePreview(host: HTMLElement, svg: SVGSVGElement | null, box: Box, kind: ShapeKind, filled: boolean, width: number, colour: string): SVGSVGElement {
  const el = svg ?? document.createElementNS(SVG_NS, 'svg')
  if (!svg) {
    el.setAttribute('class', 'shape-preview')
    host.appendChild(el)
  }
  el.setAttribute('viewBox', `0 0 ${host.clientWidth || 1} ${host.clientHeight || 1}`)
  while (el.firstChild) el.removeChild(el.firstChild)
  const w = box.x1 - box.x0
  const h = box.y1 - box.y0
  const shape = document.createElementNS(SVG_NS, kind === 'rect' ? 'rect' : 'ellipse')
  if (kind === 'rect') {
    shape.setAttribute('x', String(box.x0))
    shape.setAttribute('y', String(box.y0))
    shape.setAttribute('width', String(w))
    shape.setAttribute('height', String(h))
  } else {
    shape.setAttribute('cx', String((box.x0 + box.x1) / 2))
    shape.setAttribute('cy', String((box.y0 + box.y1) / 2))
    shape.setAttribute('rx', String(w / 2))
    shape.setAttribute('ry', String(h / 2))
  }
  shape.setAttribute('stroke', colour)
  if (filled) {
    shape.setAttribute('fill', colour)
    shape.setAttribute('fill-opacity', '0.45')
    shape.setAttribute('stroke-width', '1')
  } else {
    shape.setAttribute('fill', 'none')
    shape.setAttribute('stroke-width', String(Math.max(1, width)))
  }
  el.appendChild(shape)
  return el
}

export function removeShapePreview(svg: SVGSVGElement | null): void {
  svg?.remove()
}
