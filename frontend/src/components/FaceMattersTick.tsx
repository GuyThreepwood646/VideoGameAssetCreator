// "The face matters": the one tick box for it, used on the New asset form, beside the drawing question and in the
// step 1 panel, so the three places look and behave alike. A plain tick box with the words and a muted hint after them.
import { Info } from './Info'

const HINT = '(sharpen it and match it to the picture; turn off for a hood, mask, helmet or a very simple face)'

export function FaceMattersTick({ checked, onChange, disabled, hint = HINT, title, className }: { checked: boolean; onChange: (on: boolean) => void; disabled?: boolean; hint?: string; title?: string; className?: string }) {
  return (
    <label className={className ? `check-item ${className}` : 'check-item'} title={title ?? 'Off for a hidden or very simple face: the clean-up step then skips the face close-up'}>
      <input type="checkbox" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      <span>
        The face matters <span className="muted small">{hint}</span>
      </span>
      <Info term="term.face_matters" />
    </label>
  )
}
