// Mark an area: paint over the part of a picture the change may touch. Zoom and pan the picture, paint or erase
// with a round brush, undo, and the mask (white where the change may happen) goes up through onChange, edge softened.
// Mouse, pen and touch all work: one finger paints (or pans in Move), two fingers zoom and pan.
import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import {
  BRUSH_SHARE_DEFAULT, BRUSH_SHARE_MAX, BRUSH_SHARE_MIN, FIT_VIEW, MarkGestures, MaskHistory, UNDO_LIMIT, boxToPicture, brushPixels,
  clampPan, zoomAbout, softenPixels, type GestureAction, type View,
} from './maskArea'

// The marked area shows in this colour over the picture; the mask itself stays white and black.
const OVERLAY_RGB = [255, 70, 70] as const
const OVERLAY_ALPHA = 0.45

type Tool = 'paint' | 'erase' | 'move'

export function MarkArea({ src, alt, onChange }: { src: string; alt: string; onChange: (mask: string | null) => void }) {
  const boxRef = useRef<HTMLDivElement>(null)
  const maskRef = useRef<HTMLCanvasElement | null>(null)
  const overlayRef = useRef<HTMLCanvasElement>(null)
  const ringRef = useRef<HTMLDivElement>(null)
  const historyRef = useRef(new MaskHistory<ImageData>(UNDO_LIMIT))
  const gesturesRef = useRef(new MarkGestures('paint'))
  const pending = useRef<ImageData | null>(null)
  const lastPt = useRef<{ x: number; y: number } | null>(null)
  const eraseRef = useRef(false)
  const viewRef = useRef<View>(FIT_VIEW)
  const frame = useRef<number | null>(null)
  const [pic, setPic] = useState<{ w: number; h: number } | null>(null)
  const [view, setView] = useState<View>(FIT_VIEW)
  const [tool, setTool] = useState<Tool>('paint')
  const [share, setShare] = useState(BRUSH_SHARE_DEFAULT)
  const [changes, setChanges] = useState(0)
  const shareRef = useRef(share)
  const picRef = useRef(pic)
  useEffect(() => {
    shareRef.current = share
  }, [share])
  useEffect(() => {
    picRef.current = pic
  }, [pic])

  const setViewBoth = (v: View) => {
    viewRef.current = v
    setView(v)
  }

  const onLoad = (img: HTMLImageElement) => {
    const w = img.naturalWidth
    const h = img.naturalHeight
    const mask = document.createElement('canvas')
    mask.width = w
    mask.height = h
    const ctx = mask.getContext('2d')
    if (ctx) {
      ctx.fillStyle = '#000'
      ctx.fillRect(0, 0, w, h)
    }
    maskRef.current = mask
    // The overlay takes the picture's pixel size before it is drawn, so it matches the mask.
    if (overlayRef.current) {
      overlayRef.current.width = w
      overlayRef.current.height = h
    }
    setPic({ w, h })
    renderOverlayNow()
  }

  // Redraws the coloured overlay from the mask. A stroke asks for a frame at a time, so a long touch stays smooth.
  const renderOverlayNow = () => {
    const mask = maskRef.current
    const overlay = overlayRef.current
    if (!mask || !overlay) return
    const mctx = mask.getContext('2d')
    const octx = overlay.getContext('2d')
    if (!mctx || !octx) return
    const src = mctx.getImageData(0, 0, mask.width, mask.height)
    const out = octx.createImageData(mask.width, mask.height)
    for (let i = 0; i < src.data.length; i += 4) {
      out.data[i] = OVERLAY_RGB[0]
      out.data[i + 1] = OVERLAY_RGB[1]
      out.data[i + 2] = OVERLAY_RGB[2]
      out.data[i + 3] = src.data[i] * OVERLAY_ALPHA
    }
    octx.putImageData(out, 0, 0)
  }
  const scheduleOverlay = () => {
    if (frame.current !== null) return
    frame.current = requestAnimationFrame(() => {
      frame.current = null
      renderOverlayNow()
    })
  }

  // The mask as a PNG for the backend, or null when nothing is marked. The edge is blurred on an opaque black
  // background, so the backend (which reads the picture's grey level) sees soft steps, not a hard cut.
  const exportMask = (): string | null => {
    const mask = maskRef.current
    if (!mask) return null
    const mctx = mask.getContext('2d')
    if (!mctx) return null
    const data = mctx.getImageData(0, 0, mask.width, mask.height).data
    let any = false
    for (let i = 0; i < data.length; i += 4) {
      if (data[i] > 0) {
        any = true
        break
      }
    }
    if (!any) return null
    const out = document.createElement('canvas')
    out.width = mask.width
    out.height = mask.height
    const octx = out.getContext('2d')
    if (!octx) return null
    octx.fillStyle = '#000'
    octx.fillRect(0, 0, out.width, out.height)
    octx.filter = `blur(${softenPixels(mask.width)}px)`
    octx.drawImage(mask, 0, 0)
    octx.filter = 'none'
    return out.toDataURL('image/png')
  }

  const finishChange = () => {
    renderOverlayNow()
    setChanges(historyRef.current.changes)
    onChange(exportMask())
  }

  const undo = () => {
    const mask = maskRef.current
    const before = historyRef.current.pop()
    if (!mask || !before) return
    mask.getContext('2d')?.putImageData(before, 0, 0)
    finishChange()
  }

  const clearAll = () => {
    const mask = maskRef.current
    if (!mask) return
    const ctx = mask.getContext('2d')
    if (!ctx) return
    historyRef.current.push(ctx.getImageData(0, 0, mask.width, mask.height))
    ctx.fillStyle = '#000'
    ctx.fillRect(0, 0, mask.width, mask.height)
    finishChange()
  }

  // Paints one step of a stroke: a dot at the start, a line from the last point after that.
  const paintTo = (x: number, y: number, first: boolean) => {
    const mask = maskRef.current
    const p = picRef.current
    const box = boxRef.current
    if (!mask || !p || !box) return
    const ctx = mask.getContext('2d')
    if (!ctx) return
    const rect = box.getBoundingClientRect()
    const pt = boxToPicture(viewRef.current, x, y, rect.width, rect.height, p.w, p.h)
    const width = brushPixels(shareRef.current, p.w)
    ctx.fillStyle = eraseRef.current ? '#000' : '#fff'
    ctx.strokeStyle = ctx.fillStyle
    ctx.lineCap = 'round'
    ctx.lineJoin = 'round'
    ctx.lineWidth = width
    if (first || !lastPt.current) {
      ctx.beginPath()
      ctx.arc(pt.x, pt.y, width / 2, 0, Math.PI * 2)
      ctx.fill()
    } else {
      ctx.beginPath()
      ctx.moveTo(lastPt.current.x, lastPt.current.y)
      ctx.lineTo(pt.x, pt.y)
      ctx.stroke()
    }
    lastPt.current = pt
    scheduleOverlay()
  }

  const boxSize = () => {
    const r = boxRef.current?.getBoundingClientRect()
    return { w: r?.width ?? 1, h: r?.height ?? 1 }
  }

  // Runs the gesture actions the state machine returns for one pointer event.
  const apply = (actions: GestureAction[]) => {
    for (const a of actions) {
      if (a.kind === 'stroke-start') {
        const mask = maskRef.current
        const ctx = mask?.getContext('2d')
        if (mask && ctx) pending.current = ctx.getImageData(0, 0, mask.width, mask.height)
        lastPt.current = null
        paintTo(a.x, a.y, true)
      } else if (a.kind === 'stroke-move') {
        paintTo(a.x, a.y, false)
      } else if (a.kind === 'stroke-end') {
        if (pending.current) historyRef.current.push(pending.current)
        pending.current = null
        lastPt.current = null
        finishChange()
      } else if (a.kind === 'stroke-cancel') {
        // A second finger came down: the half stroke goes back to how it was before this stroke began.
        const mask = maskRef.current
        if (mask && pending.current) mask.getContext('2d')?.putImageData(pending.current, 0, 0)
        pending.current = null
        lastPt.current = null
        finishChange()
      } else if (a.kind === 'pan') {
        const { w, h } = boxSize()
        const v = viewRef.current
        setViewBoth(clampPan({ zoom: v.zoom, panX: v.panX + a.dx, panY: v.panY + a.dy }, w, h))
      } else if (a.kind === 'pinch') {
        const { w, h } = boxSize()
        // The midpoint is already relative to the box (boxPoint), so it is the zoom anchor as it is.
        const zoomed = zoomAbout(viewRef.current, a.factor, a.ax, a.ay, w, h)
        setViewBoth(clampPan({ zoom: zoomed.zoom, panX: zoomed.panX + a.dx, panY: zoomed.panY + a.dy }, w, h))
      }
    }
  }

  const boxPoint = (e: ReactPointerEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect()
    return { id: e.pointerId, x: e.clientX - r.left, y: e.clientY - r.top }
  }

  const onDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!picRef.current) return
    // The gesture is taken first, so a finger is never lost if the browser refuses the capture.
    apply(gesturesRef.current.down(boxPoint(e)))
    try {
      e.currentTarget.setPointerCapture(e.pointerId)
    } catch {
      // The pointer is no longer active (it lifted at once); its later events simply do not arrive.
    }
    updateRing(e)
  }
  const onMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    apply(gesturesRef.current.move(boxPoint(e)))
    updateRing(e)
  }
  const onUp = (e: ReactPointerEvent<HTMLDivElement>) => {
    apply(gesturesRef.current.up(e.pointerId))
    if (gesturesRef.current.activePointers === 0 && ringRef.current && e.pointerType !== 'mouse') ringRef.current.style.display = 'none'
  }
  const onCancel = (e: ReactPointerEvent<HTMLDivElement>) => {
    apply(gesturesRef.current.cancel(e.pointerId))
  }

  // The brush ring: a circle at the brush size under a mouse or pen, drawn in the box's own pixels.
  const updateRing = (e: ReactPointerEvent<HTMLDivElement>) => {
    const ring = ringRef.current
    const p = picRef.current
    if (!ring) return
    if (!p || tool === 'move' || e.pointerType === 'touch') {
      ring.style.display = 'none'
      return
    }
    const r = e.currentTarget.getBoundingClientRect()
    const size = (brushPixels(shareRef.current, p.w) / p.w) * r.width * viewRef.current.zoom
    ring.style.display = 'block'
    ring.style.width = `${size}px`
    ring.style.height = `${size}px`
    ring.style.transform = `translate(${e.clientX - r.left - size / 2}px, ${e.clientY - r.top - size / 2}px)`
  }

  // Keep the gesture machine in step with the chosen tool.
  useEffect(() => {
    gesturesRef.current.setMode(tool === 'move' ? 'move' : 'paint')
    eraseRef.current = tool === 'erase'
  }, [tool])

  // Wheel zooms the picture about the pointer, on a desktop.
  useEffect(() => {
    const el = boxRef.current
    if (!el) return
    const onWheel = (e: WheelEvent) => {
      if (!picRef.current) return
      e.preventDefault()
      const r = el.getBoundingClientRect()
      const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15
      const { w, h } = { w: r.width, h: r.height }
      setViewBoth(zoomAbout(viewRef.current, factor, e.clientX - r.left, e.clientY - r.top, w, h))
    }
    el.addEventListener('wheel', onWheel, { passive: false })
    return () => el.removeEventListener('wheel', onWheel)
  }, [pic])

  useEffect(() => () => {
    if (frame.current !== null) cancelAnimationFrame(frame.current)
  }, [])

  // The zoom buttons zoom about the middle of the picture.
  const zoomBy = (factor: number) => {
    const { w, h } = boxSize()
    setViewBoth(zoomAbout(viewRef.current, factor, w / 2, h / 2, w, h))
  }

  const stageStyle = {
    transform: `translate(${view.panX}px, ${view.panY}px) scale(${view.zoom})`,
    transformOrigin: '0 0',
  }
  const aspect = pic ? `${pic.w} / ${pic.h}` : '1 / 1'

  return (
    <div className="mark-area">
      <div className="mark-tools" role="toolbar" aria-label="Mark an area tools">
        <button type="button" className={tool === 'paint' ? 'on' : ''} aria-pressed={tool === 'paint'} onClick={() => setTool('paint')}>Paint</button>
        <button type="button" className={tool === 'erase' ? 'on' : ''} aria-pressed={tool === 'erase'} onClick={() => setTool('erase')}>Erase</button>
        <button type="button" className={tool === 'move' ? 'on' : ''} aria-pressed={tool === 'move'} onClick={() => setTool('move')}>Move</button>
        <button type="button" onClick={undo} disabled={changes === 0}>Undo</button>
        <button type="button" onClick={clearAll} disabled={changes === 0}>Clear</button>
        <button type="button" onClick={() => zoomBy(1.25)} aria-label="Zoom in">+</button>
        <button type="button" onClick={() => zoomBy(1 / 1.25)} aria-label="Zoom out">-</button>
        <button type="button" onClick={() => setViewBoth(FIT_VIEW)}>Fit</button>
        <label className="mark-size">
          <span>Brush size</span>
          <input type="range" min={BRUSH_SHARE_MIN * 100} max={BRUSH_SHARE_MAX * 100} step={0.5} value={share * 100}
            onChange={(e) => setShare(Number(e.target.value) / 100)} aria-label="Brush size" />
        </label>
      </div>
      <div
        ref={boxRef}
        className="mark-box"
        style={{ aspectRatio: aspect, width: pic ? `min(100%, calc(70vh * ${pic.w} / ${pic.h}))` : '100%', touchAction: 'none' }}
        onPointerDown={onDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerCancel={onCancel}
        onPointerLeave={() => { if (ringRef.current) ringRef.current.style.display = 'none' }}
      >
        <div className="mark-stage" style={stageStyle}>
          <img src={src} alt={alt} draggable={false} onLoad={(e) => onLoad(e.currentTarget)} />
          <canvas ref={overlayRef} className="mark-overlay" width={pic?.w ?? 1} height={pic?.h ?? 1} />
        </div>
        <div ref={ringRef} className="mark-ring" style={{ display: 'none' }} aria-hidden="true" />
      </div>
    </div>
  )
}
