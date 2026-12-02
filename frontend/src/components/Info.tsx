// <Info term="..."/>: an "i" in a circle (drawn with CSS, no emoji) with a tooltip
// that shows the plain meaning, why it matters and the technical name. Opens on
// mouse hover, a tap and keyboard focus; Escape or a press elsewhere closes it. Renders
// nothing for unknown terms, so it is safe to sprinkle next to every label.
import { useEffect, useId, useRef, useState, type CSSProperties, type ReactNode } from 'react'
import { helpFor, splitTechnical, type HelpEntry } from '../help'
import { tipPlace, TIP_WIDTH } from '../tipPlace'

type Props = { term?: string; entry?: HelpEntry | null; label?: string }

// The stretch of the window the tooltip can be seen in: a box that scrolls cuts off what runs past its sides.
function seenBetween(el: Element): [number, number] {
  let from = 0
  let to = document.documentElement.clientWidth
  for (let p = el.parentElement; p && p !== document.body; p = p.parentElement) {
    if (getComputedStyle(p).overflowX === 'visible') continue
    const r = p.getBoundingClientRect()
    from = Math.max(from, r.left)
    to = Math.min(to, r.right)
  }
  return [from, to]
}

export function Info({ term, entry, label }: Props) {
  const e = entry ?? (term ? helpFor(term) : null)
  const [open, setOpen] = useState(false)
  const [place, setPlace] = useState({ left: 0, width: TIP_WIDTH })
  const btn = useRef<HTMLButtonElement>(null)
  // Set while a press is on the button: whether the tooltip was open when it began.
  const wasOpen = useRef<boolean | null>(null)
  const id = useId()

  useEffect(() => {
    if (!open) return
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === 'Escape') {
        setOpen(false)
        btn.current?.blur()
      }
    }
    // Some touch browsers give a tapped button no focus, so no blur comes to close it.
    const onPress = (ev: PointerEvent) => {
      if (!btn.current?.parentElement?.contains(ev.target as Node)) setOpen(false)
    }
    document.addEventListener('keydown', onKey)
    document.addEventListener('pointerdown', onPress)
    return () => {
      document.removeEventListener('keydown', onKey)
      document.removeEventListener('pointerdown', onPress)
    }
  }, [open])

  if (!e) return null
  const tech = splitTechnical(e.technical)

  const show = () => {
    const b = btn.current
    if (b) setPlace(tipPlace(b.getBoundingClientRect().left, ...seenBetween(b)))
    setOpen(true)
  }
  const hide = () => setOpen(false)

  return (
    <span className="info-wrap" onPointerEnter={(ev) => ev.pointerType === 'mouse' && show()} onPointerLeave={(ev) => ev.pointerType === 'mouse' && hide()}>
      <button
        ref={btn}
        type="button"
        className="info-btn"
        aria-label={label ?? `What is ${e.plain}?`}
        aria-describedby={open ? id : undefined}
        aria-expanded={open}
        // A press gives focus before it ends. Opening then can put the sheet under the finger and swallow the tap, so
        // a press opens on its click and only the keyboard opens on focus.
        onFocus={() => wasOpen.current === null && show()}
        onBlur={() => {
          wasOpen.current = null
          hide()
        }}
        onPointerDown={() => (wasOpen.current = open)}
        onPointerCancel={() => (wasOpen.current = null)}
        onClick={(ev) => {
          ev.preventDefault()
          ev.stopPropagation()
          const close = wasOpen.current ?? open
          wasOpen.current = null
          if (close) hide()
          else show()
        }}
      >
        i
      </button>
      {open && (
        <span role="tooltip" id={id} className="info-tip" style={{ '--tip-left': place.left + 'px', '--tip-width': place.width + 'px' } as CSSProperties}>
          <span className="info-title">{e.plain}</span>
          <span className="info-meaning">{e.meaning}</span>
          <span className="info-why">Why it matters: {e.why}</span>
          {tech.industry && <span className="info-tech">Industry term: {tech.industry}</span>}
          {tech.file && <span className="info-tech">In the files: {tech.file}</span>}
        </span>
      )}
    </span>
  )
}

// A label followed by its Info icon.
export function Term({ term, children, entry }: { term?: string; entry?: HelpEntry | null; children?: ReactNode }) {
  const e = entry ?? (term ? helpFor(term) : null)
  return (
    <span className="term">
      {children ?? e?.plain ?? term}
      <Info entry={e} />
    </span>
  )
}
