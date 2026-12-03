// Step 1, "What it was drawn from": the person's picture behind a drawing, the answers it was drawn with in plain words,
// and the four ways on (Draw it again, Change the answers, Edit this drawing, Keep my picture unchanged). Change the answers
// opens the same question as the New asset form, filled with the newest answers. Also shown on a failed or stopped
// drawing, and on the person's own picture when "Draw the whole thing" opened it.
import { useEffect, useRef, useState } from 'react'
import { libraryUrl, type Asset, type Category, type CompleteBody, type Version } from '../api'
import { FaceMattersTick } from '../components/FaceMattersTick'
import { PictureBuild } from '../components/PictureBuild'
import { PictureTap, PictureViewer } from '../components/PictureViewer'
import { DRAWN, PICTURE_BUILD } from '../help'
import { answerLines, answersBody, buildReady, drawnAnew, isDrawn, lastAnswers, markOf, startingForm, yourPicture, type BuildForm } from '../pictureBuild'
import { revealForm } from './drawnRequest'
import { MOVEMENT_CATEGORY } from './movement'
import { MovementChoices } from './MovementQuestion'

type Props = {
  asset: Asset
  cat: Category | null | undefined
  version: Version
  busy: boolean
  // Open with Change the answers showing (and Only part of it pressed when part); the key changes on every request.
  answersOpen: boolean
  part: boolean
  onAnswersOpen: (open: boolean) => void
  onRedraw: (v: Version) => void
  onSend: (v: Version, answers: Omit<CompleteBody, 'from_version' | 'image'>) => Promise<boolean> | void
  onEdit: (v: Version) => void
  onAsItIs: (v: Version) => void
  // True while the guide card above shows this drawing's own buttons (a paused or failed build): no second row here.
  topCard: boolean
}

export function DrawnPanel({ asset, cat, version, busy, answersOpen, part, onAnswersOpen, onRedraw, onSend, onEdit, onAsItIs, topCard }: Props) {
  const [full, setFull] = useState(false)
  const yours = libraryUrl(yourPicture(asset, version))
  const drawn = isDrawn(version)
  const lines = answerLines(asset.category, markOf(version))
  return (
    <section className="drawn-panel" aria-label={DRAWN.panel}>
      <div className="field-label">{DRAWN.panel}</div>
      <div className="drawn-panel-body">
        {yours && (
          <figure className="drawn-panel-picture">
            <PictureTap className="brief-thumb checker" src={yours} alt={DRAWN.yours} label={DRAWN.yours.toLowerCase()} onOpen={() => setFull(true)} />
            <figcaption className="muted small">{DRAWN.yours}</figcaption>
            {full && <PictureViewer items={[{ src: yours, label: DRAWN.yours }]} checker onClose={() => setFull(false)} />}
          </figure>
        )}
        <div className="col-tight">
          {lines.map((l) => (
            <span key={l} className="small">
              {l}
            </span>
          ))}
          {drawn && <span className="muted small">{DRAWN.panelNote}</span>}
          {/* The same four ways sit on the guide card above while it owns this drawing (topCard); they are kept here
              for every other state, so none of them goes missing once the card is dismissed or a build is not running. */}
          {!topCard && (
            <div className="row-gap drawn-actions">
              {/* While the answers are open, their own button (Draw it again with these answers) is the redraw; a second
                  "Draw it again" beside it would not say which one uses the new answers. */}
              {drawn && !answersOpen && (
                <button type="button" disabled={busy} onClick={() => onRedraw(version)}>
                  {DRAWN.again}
                </button>
              )}
              <button type="button" aria-expanded={answersOpen} disabled={busy} onClick={() => onAnswersOpen(!answersOpen)}>
                {DRAWN.answers}
              </button>
              {drawn && version.status === 'done' && (
                <button type="button" disabled={busy} onClick={() => onEdit(version)}>
                  {DRAWN.edit}
                </button>
              )}
              {drawn && (
                <button type="button" disabled={busy} onClick={() => onAsItIs(version)}>
                  {DRAWN.asItIs}
                </button>
              )}
            </div>
          )}
        </div>
      </div>
      {answersOpen && <ChangeAnswers key={`${version.id}-${part}`} asset={asset} cat={cat} version={version} busy={busy} part={part} onSend={onSend} onClose={() => onAnswersOpen(false)} />}
    </section>
  )
}

function ChangeAnswers({ asset, cat, version, busy, part, onSend, onClose }: { asset: Asset; cat: Category | null | undefined; version: Version; busy: boolean; part: boolean; onSend: Props['onSend']; onClose: () => void }) {
  const last = lastAnswers(asset)
  const [form, setForm] = useState<BuildForm>(() => startingForm(asset, part))
  const [movement, setMovement] = useState<string[] | null>(last.movement ?? null)
  const [faceMatters, setFaceMatters] = useState<boolean | null>(last.face_matters ?? null)
  const body = answersBody(asset.category, form, movement, faceMatters, last.wears_armour ?? null)
  // Opened from the card or the panel, the form may start far below the screen on a phone: bring it up and put the
  // focus on its first control, so the press visibly does something.
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    revealForm(ref.current, !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches)
  }, [])
  const send = () => {
    void Promise.resolve(onSend(version, body)).then((sent) => {
      if (sent !== false) onClose()
    })
  }
  return (
    <div className="drawn-answers" ref={ref}>
      <PictureBuild cat={cat} look={asset.style_preset} value={form} onChange={setForm} disabled={busy} />
      {asset.category === MOVEMENT_CATEGORY && (
        <div className="field">
          <span className="field-label">{PICTURE_BUILD.movesOn}</span>
          <MovementChoices value={movement ?? []} onChange={setMovement} disabled={busy} />
          {drawnAnew(form) && <span className="field-hint">{PICTURE_BUILD.movesOnPartHint}</span>}
        </div>
      )}
      {asset.category === 'humanoid' && (
        <FaceMattersTick checked={faceMatters ?? true} disabled={busy} onChange={setFaceMatters} />
      )}
      <div className="row-gap drawn-actions">
        <button type="button" className="primary" disabled={busy || !buildReady(asset.category, form)} onClick={send}>
          {body.build ? DRAWN.answersSend : DRAWN.asItIs}
        </button>
        <button type="button" className="link small" onClick={onClose}>
          {DRAWN.cancel}
        </button>
      </div>
    </div>
  )
}
