// A picture at full size (steps 1 and 2). Opened by double-clicking a picture or by its corner button.
// Fit shows the whole picture in the window; Actual size shows every pixel and scrolls to pan. Several pictures
// (the views of Check all sides) step with the arrow keys or the arrow buttons. Esc, the close button or a click
// outside the picture closes it, and focus goes back to what opened it. An item can draw its own content over the
// stage instead of a plain picture (render: the step 2 body marks, still draggable at this size), with a line under it
// (footer); arrow keys that content uses itself (it calls preventDefault) do not step to the next picture.
import { useEffect, useRef, useState, type ReactNode } from 'react'

export type PictureItem = {
  src: string
  label: string
  // Drawn on the stage in place of the picture; actual is true in Actual size.
  render?: (actual: boolean) => ReactNode
  // The picture's pixel size, shown in the bar when the content is drawn by render.
  size?: [number, number]
  footer?: ReactNode
}

export function PictureViewer({ items, start = 0, checker = false, onClose }: { items: PictureItem[]; start?: number; checker?: boolean; onClose: () => void }) {
  const [index, setIndex] = useState(Math.min(Math.max(start, 0), Math.max(items.length - 1, 0)))
  const [actual, setActual] = useState(false)
  const [size, setSize] = useState<[number, number] | null>(null)
  const ref = useRef<HTMLDivElement>(null)
  const close = useRef(onClose)
  const many = items.length > 1
  const step = (d: number) => {
    if (!many) return
    setSize(null)
    setIndex((i) => (i + d + items.length) % items.length)
  }
  const stepRef = useRef(step)
  useEffect(() => {
    close.current = onClose
    stepRef.current = step
  })
  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null
    ref.current?.focus()
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') close.current()
      else if (e.defaultPrevented) return
      else if (e.key === 'ArrowRight') stepRef.current(1)
      else if (e.key === 'ArrowLeft') stepRef.current(-1)
    }
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('keydown', onKey)
      if (opener && document.contains(opener)) opener.focus()
    }
  }, [])
  const item = items[index]
  if (!item) return null
  return (
    <div className="overlay picture-overlay" onClick={onClose}>
      <div ref={ref} tabIndex={-1} className="picture-viewer" role="dialog" aria-modal="true" aria-label={`${item.label}, full size`} onClick={(e) => e.stopPropagation()}>
        <div className="picture-viewer-bar">
          <strong className="picture-viewer-title">
            {item.label}
            {many && <span className="muted"> ({index + 1} of {items.length})</span>}
          </strong>
          {(size ?? item.size) && <span className="muted small">{(size ?? item.size)![0]} x {(size ?? item.size)![1]} px</span>}
          <span className="grow" />
          <div className="segmented">
            <button type="button" aria-pressed={!actual} onClick={() => setActual(false)} title="The whole picture in the window">
              Fit
            </button>
            <button type="button" aria-pressed={actual} onClick={() => setActual(true)} title="Every pixel; scroll to move around">
              Actual size
            </button>
          </div>
          <a className="btn" href={item.src} target="_blank" rel="noreferrer">
            Open in a new tab
          </a>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Close" title="Close (Esc)">
            <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true">
              <path d="M3.5 3.5l9 9M12.5 3.5l-9 9" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
            </svg>
          </button>
        </div>
        <div className={'picture-viewer-stage' + (actual ? ' actual' : '') + (checker ? ' checker' : '')}>
          {item.render ? (
            item.render(actual)
          ) : (
            <img
              key={item.src}
              src={item.src}
              alt={item.label}
              onLoad={(e) => setSize([e.currentTarget.naturalWidth, e.currentTarget.naturalHeight])}
              onDoubleClick={() => setActual((a) => !a)}
              title={actual ? 'Double-click to fit the window' : 'Double-click for actual size'}
            />
          )}
        </div>
        {item.footer && <div className="picture-viewer-foot">{item.footer}</div>}
        {many && (
          <>
            <button type="button" className="picture-nav prev" onClick={() => step(-1)} aria-label="Previous picture" title="Previous (left arrow)">
              <Chevron flip />
            </button>
            <button type="button" className="picture-nav next" onClick={() => step(1)} aria-label="Next picture" title="Next (right arrow)">
              <Chevron />
            </button>
          </>
        )}
      </div>
    </div>
  )
}

function Chevron({ flip = false }: { flip?: boolean }) {
  return (
    <svg width="18" height="18" viewBox="0 0 16 16" aria-hidden="true" style={flip ? { transform: 'scaleX(-1)' } : undefined}>
      <path d="M6 3l5 5-5 5" stroke="currentColor" strokeWidth="1.8" fill="none" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

// A picture that opens full size: double-click it, or press its corner button (also reachable by keyboard).
export function Zoomable({ label, onOpen, children, className = '', style }: { label: string; onOpen: () => void; children: ReactNode; className?: string; style?: React.CSSProperties }) {
  return (
    <div className={'zoomable ' + className} style={style} onDoubleClick={onOpen} title="Double-click to see it full size">
      {children}
      <button type="button" className="zoom-btn" onClick={onOpen} aria-label={`See ${label} full size`} title="See it full size">
        <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true">
          <path d="M9.5 2.5h4v4M13.5 2.5l-4.5 4.5M6.5 13.5h-4v-4M2.5 13.5l4.5-4.5" stroke="currentColor" strokeWidth="1.6" fill="none" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </button>
    </div>
  )
}

// A small picture that is itself the button to see it full size: on a thumbnail a corner button would cover the face,
// so the whole picture is the tap target and only a small icon is pinned to its corner (data-no-zoom keeps the page's
// double-click opener off it).
export function PictureTap({ src, alt, label, onOpen, className = '' }: { src: string; alt: string; label: string; onOpen: () => void; className?: string }) {
  return (
    <button type="button" className={'picture-tap ' + className} onClick={onOpen} aria-label={`See ${label} full size`} title="See it full size" data-no-zoom>
      <img src={src} alt={alt} />
      <svg className="picture-tap-icon" width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
        <path d="M9.5 2.5h4v4M13.5 2.5l-4.5 4.5M6.5 13.5h-4v-4M2.5 13.5l4.5-4.5" stroke="currentColor" strokeWidth="1.6" fill="none" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    </button>
  )
}

// Every other picture in the app opens full size on a double-click too (owner, 2026-11-12: "pretty much all the images
// should pop open"). One listener for the whole page instead of a wrapper at each of the twenty-odd places a picture is
// shown. Left alone: pictures that already open themselves (inside a .zoomable), pictures inside a dialog or overlay
// (this viewer, the face crop tool), and anything marked data-no-zoom. Keyboard and touch users keep the corner buttons
// of the Zoomable pictures; this is the mouse shortcut for the rest.
export function PictureZoom() {
  const [open, setOpen] = useState<{ items: PictureItem[]; checker: boolean } | null>(null)
  useEffect(() => {
    const onDouble = (e: MouseEvent) => {
      if (e.defaultPrevented) return
      const img = e.target instanceof HTMLImageElement ? e.target : null
      if (!img || !(img.currentSrc || img.src)) return
      if (img.closest('.zoomable, .overlay, [data-no-zoom], [role="dialog"]')) return
      e.preventDefault()
      const src = img.currentSrc || img.src
      const label = (img.alt || 'Picture').replace(/\.$/, '')
      setOpen({ items: [{ src, label }], checker: /cutout|_alpha|transparent/i.test(src) || !!img.closest('.checker') })
    }
    document.addEventListener('dblclick', onDouble)
    return () => document.removeEventListener('dblclick', onDouble)
  }, [])
  if (!open) return null
  return <PictureViewer items={open.items} checker={open.checker} onClose={() => setOpen(null)} />
}
