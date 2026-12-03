// Opening a drawing's tools on the step 1 page from anywhere (the autopilot card shows on every step): Change the answers
// (with Only part of it pressed for "Draw the whole thing") or Edit this drawing, carried in the page's history state.
export type DrawnRequest = { action: 'answers' | 'part' | 'edit'; version: string; nonce: number }

export function drawnRequest(action: DrawnRequest['action'], version: string): { drawn: DrawnRequest } {
  return { drawn: { action, version, nonce: Date.now() } }
}

// The request carried in history state, or null for anything else.
export function readDrawnRequest(state: unknown): DrawnRequest | null {
  const d = (state as { drawn?: Partial<DrawnRequest> } | null)?.drawn
  if (!d || typeof d.version !== 'string' || typeof d.nonce !== 'number') return null
  return d.action === 'answers' || d.action === 'part' || d.action === 'edit' ? (d as DrawnRequest) : null
}

// The first control a form opened by a button elsewhere should take the focus: its pressed choice, else its first field
// or button (never an info button).
export const FIRST_CONTROL = ['[role="radio"][aria-checked="true"]:not([disabled])', 'input:not([disabled]):not([type="hidden"]), textarea:not([disabled]), select:not([disabled]), button:not([disabled]):not(.info-btn)']

type Revealable = { scrollIntoView: (arg: ScrollIntoViewOptions) => void; querySelector: (selector: string) => { focus: (o?: FocusOptions) => void } | null }

// Bring a form that just opened into view (top of the form at the top of the window) and focus its first control. With
// Reduce Motion the jump is immediate. Returns the control that took the focus.
export function revealForm(root: Revealable | null, reduceMotion: boolean): { focus: (o?: FocusOptions) => void } | null {
  if (!root) return null
  root.scrollIntoView({ block: 'start', behavior: reduceMotion ? 'auto' : 'smooth' })
  for (const sel of FIRST_CONTROL) {
    const el = root.querySelector(sel)
    if (el) {
      el.focus({ preventScroll: true })
      return el
    }
  }
  return null
}
