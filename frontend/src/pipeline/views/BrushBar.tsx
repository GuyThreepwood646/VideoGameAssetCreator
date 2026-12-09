// The brush bar: the controls of the brush in use (paint, shape or marking), in a bar along the top of the 3D view,
// between the view's own toolbar and the model, so they sit beside what is painted and never over it. The viewer gives
// the bar's element (Viewer barRef); each brush puts its controls there through a portal while it is on.
import { useEffect, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { sizeStops, sizeText, stopIndex } from '../../paint/brushSize'

export function BrushBar({ el, children }: { el: HTMLElement | null; children: ReactNode }) {
  // A brush started from the panel under the view (on a phone the panel is below it): scroll so the bar shows, with as
  // much of the model under it as fits, the least scroll that does.
  useEffect(() => {
    if (el) requestAnimationFrame(() => showBar(el))
  }, [el])
  return el ? createPortal(children, el) : null
}

function showBar(el: HTMLElement) {
  // The page scrolls inside its main area (App.tsx), under the fixed top bar.
  const box = el.closest('main') ?? document.scrollingElement
  if (!box) return
  const area = box.getBoundingClientRect()
  const top = el.getBoundingClientRect().top - area.top - 8
  const bottom = (el.nextElementSibling ?? el).getBoundingClientRect().bottom - area.top - box.clientHeight
  if (top < 0) box.scrollBy({ top })
  else if (bottom > 0) box.scrollBy({ top: Math.min(bottom, top) })
}

// The size slider: stops 1 mm apart under 1 cm and coarser above (brushSize.ts), with the size written beside it. The
// minus and plus buttons step one stop, for fine sizes on a touch screen where the slider is short.
export function BrushSize({ radius, min, max, label, onChange }: { radius: number; min: number; max: number; label: string; onChange: (radius: number) => void }) {
  const stops = sizeStops(min, max)
  const at = stopIndex(stops, radius)
  return (
    <span className="brush-size" role="group" aria-label={label}>
      <span>Size</span>
      <button type="button" className="btn brush-step" disabled={at === 0} onClick={() => onChange(stops[at - 1])} aria-label="Smaller brush">
        -
      </button>
      <input type="range" min={0} max={stops.length - 1} step={1} value={at} onChange={(e) => onChange(stops[Number(e.target.value)])} aria-label={label} aria-valuetext={sizeText(stops[at])} />
      <button type="button" className="btn brush-step" disabled={at === stops.length - 1} onClick={() => onChange(stops[at + 1])} aria-label="Larger brush">
        +
      </button>
      <output className="brush-size-value">{sizeText(stops[at])}</output>
    </span>
  )
}
