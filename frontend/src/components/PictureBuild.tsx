// "What does your picture show?": the question asked wherever a step 1 picture is added from the person's own picture
// (the New asset form, "Add my own picture" on step 1, and Change the answers). The rules are in pictureBuild.ts and
// the words in help.ts; nothing is sent from here.
import type { ReactNode } from 'react'
import type { Category } from '../api'
import { DRAWN, PICTURE_BUILD } from '../help'
import { addChip, DETAILS_MAX, drawnAnew, foldSummary, nounOf, questionShape, WHAT_MAX, type BuildForm } from '../pictureBuild'
import { Disclosure } from './ui'
import { Info } from './Info'

type Props = {
  cat: Category | null | undefined
  look: string
  value: BuildForm
  onChange: (next: BuildForm) => void
  disabled?: boolean
  // Where the noun goes: 'inline' asks "What is the whole thing?" here (step 1 and Change the answers); 'outside' leaves
  // it to the page (the New asset form asks it in its description box and shows the noun line under it).
  what?: 'inline' | 'outside'
  // A hint under the tiles (the person finder's nudge), and anything the page puts beside the question (the face tick).
  nudge?: string | null
  beside?: ReactNode
  // The page's own "What is the whole thing?" box when what is 'outside': shown right under the tiles, before the fold,
  // so the required answer comes first and "Colours and changes go below" is true.
  whatField?: ReactNode
  // The form's number for the heading ("2. "), and whether the page also takes feature photos (the whole thing's hint
  // names them only there).
  number?: string
  photos?: boolean
}

export function PictureBuild({ cat, look, value, onChange, disabled = false, what = 'inline', nudge, beside, whatField, number = '', photos = false }: Props) {
  const shape = questionShape(cat, look)
  if (!shape || !cat) return null
  const set = (patch: Partial<BuildForm>) => onChange({ ...value, ...patch })
  const part = value.shows === 'part'
  const drawing = !!value.drawing && shape.drawing
  const anew = drawnAnew({ ...value, drawing })
  // The details are offered for a part or a drawing (it is drawn anyway) and for the whole thing where this look
  // changes pictures.
  const detailsShown = drawing || (part ? shape.part : shape.change)
  const chips = cat.complete?.chips ?? []
  return (
    <div className="field picture-build" role="group" aria-label={PICTURE_BUILD.heading}>
      {(shape.part || shape.drawing) && (
        <>
          <span className="field-label">
            {number}
            {PICTURE_BUILD.heading}
            <Info term="term.picture_shows" />
          </span>
          {shape.part && (
          <div className="picture-build-tiles" role="radiogroup" aria-label={PICTURE_BUILD.heading}>
            <button type="button" role="radio" className="category-tile picture-build-tile" aria-checked={!part} aria-pressed={!part} disabled={disabled} onClick={() => set({ shows: 'whole' })}>
              <strong>{PICTURE_BUILD.whole}</strong>
              <span className="muted small">{photos ? PICTURE_BUILD.wholeHintPhotos : PICTURE_BUILD.wholeHint}</span>
            </button>
            <button type="button" role="radio" className="category-tile picture-build-tile" aria-checked={part} aria-pressed={part} disabled={disabled} onClick={() => set({ shows: 'part' })}>
              <strong>{PICTURE_BUILD.part}</strong>
              <span className="muted small">{PICTURE_BUILD.partHint}</span>
            </button>
          </div>
          )}
          {shape.drawing && (
            <label className="check-item picture-build-drawing">
              <input type="checkbox" checked={drawing} disabled={disabled} onChange={(e) => set({ drawing: e.target.checked })} />
              <span>
                {PICTURE_BUILD.drawing}
                 <span className="muted small">{PICTURE_BUILD.drawingHint}</span>
              </span>
            </label>
          )}
        </>
      )}
      {nudge && (
        <span className="field-hint picture-build-nudge" role="status">
          {nudge}
        </span>
      )}
      {beside}
      {anew && what === 'inline' && cat.id !== 'humanoid' && (
        <label className="field">
          <span className="field-label">{PICTURE_BUILD.whatLabel}</span>
          <input value={value.what} maxLength={WHAT_MAX} disabled={disabled} required placeholder={PICTURE_BUILD.whatPlaceholder(cat.id)} aria-label={PICTURE_BUILD.whatLabel} onChange={(e) => set({ what: e.target.value })} />
          <span className="field-hint">{value.what.trim() ? PICTURE_BUILD.whatHint(cat.id) : PICTURE_BUILD.whatNeeded}</span>
        </label>
      )}
      {anew && what === 'outside' && whatField}
      {detailsShown && (
        <Disclosure
          className="picture-build-fold"
          label={
            <>
              {PICTURE_BUILD.fold} <span className="picture-build-summary">{foldSummary(value)}</span>
            </>
          }
        >
          {part && !drawing && cat.id === 'humanoid' && <span className="muted small">{PICTURE_BUILD.adult}</span>}
          <label className="field">
            <span className="field-label">
              {PICTURE_BUILD.details}
              <Info term="term.picture_details" />
            </span>
            <textarea rows={3} value={value.details} maxLength={DETAILS_MAX} disabled={disabled} placeholder={PICTURE_BUILD.detailsPlaceholder(cat.id)} aria-label={PICTURE_BUILD.details} onChange={(e) => set({ details: e.target.value })} />
          </label>
          {chips.length > 0 && (
            <div className="picture-build-chips">
              {chips.map((c) => (
                <button key={c.label} type="button" className="example-btn" disabled={disabled} title={c.text} onClick={() => set({ details: addChip(value.details, c.text) })}>
                  {c.label}
                </button>
              ))}
            </div>
          )}
        </Disclosure>
      )}
      {drawing ? <span className="muted small">{PICTURE_BUILD.drawingBelow}</span> : part ? <span className="muted small">{PICTURE_BUILD.partBelow}</span> : value.details.trim() ? <span className="muted small">{PICTURE_BUILD.changeBelow}</span> : null}
    </div>
  )
}

// The New asset form's noun line under its description box: the noun read from the description, with its article, which
// the person can change; it is what is sent as the whole thing.
export function NounLine({ category, description, value, edited, onChange, disabled = false }: { category: string; description: string; value: string; edited: boolean; onChange: (text: string) => void; disabled?: boolean }) {
  const shown = edited ? value : nounOf(description)
  return (
    <label className="field noun-line">
      <span className="field-label">{PICTURE_BUILD.nounLine}</span>
      <input value={shown} maxLength={WHAT_MAX} disabled={disabled} placeholder={PICTURE_BUILD.whatPlaceholder(category)} aria-label={PICTURE_BUILD.nounLine} onChange={(e) => onChange(e.target.value)} />
      <span className="field-hint">{shown.trim() ? PICTURE_BUILD.nounLineHint : PICTURE_BUILD.whatNeeded}</span>
    </label>
  )
}

// "Draw the whole thing" beside a failed "all of it in the picture" check of the person's own picture (drawWholeOffered):
// it opens the question with Only part of it pressed, on the same picture, so nothing is added twice.
export function DrawWholeOffer({ onOpen, disabled = false }: { onOpen: () => void; disabled?: boolean }) {
  return (
    <div className="draw-whole-offer small">
      <span className="muted">{DRAWN.offerLine}</span>{' '}
      <button type="button" className="small-btn" disabled={disabled} onClick={onOpen}>
        {PICTURE_BUILD.drawWhole}
      </button>
    </div>
  )
}
