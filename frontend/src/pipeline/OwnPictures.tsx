// Start from your own images on the asset page: "Add my own picture" on the first step, "I have my own side or back
// views" on the turnaround, and the experimental reference picture in "Change something".
import { useEffect, useState } from 'react'
import { api, ApiError, libraryUrl, type Asset, type CompleteBody, type FaceCloseup, type StageId, type Version, settingsOf } from '../api'
import { ImageDrop, type PickedImage } from '../components/ImageDrop'
import { FaceMattersTick } from '../components/FaceMattersTick'
import { PictureBuild } from '../components/PictureBuild'
import { PICTURE_BUILD, PICTURE_CHOICE, PICTURE_POSITION_GUIDE } from '../help'
import { asked, buildBody, buildReady, drawnAnew, formOf, nounOf, pictureHintEnd, questionShape, type BuildForm } from '../pictureBuild'
import { MOVEMENT_CATEGORY } from './movement'
import { MovementChoices } from './MovementQuestion'
import { SIZE_ADVICE, sizeNote } from '../pictureSize'
import { Info } from '../components/Info'
import { Disclosure, PanelClose } from '../components/ui'
import { useRefData } from '../refdata'
import { isOwnModel, ModelFacing, OwnModel } from './OwnModel'

type Act = (fn: () => Promise<unknown>) => Promise<void> | void

export const VIEW_NAMES: Record<string, string> = { front: 'Front', left: 'Left side', back: 'Back', right: 'Right side', quarter: 'Three-quarter', quarter2: 'Three-quarter (other side)', top: 'Top' }

// Which way the subject faces in each view, in words (the diagram shows the same from above).
const FACING_TEXT: Record<string, string> = {
  front: 'It faces you.',
  left: 'Its left side toward you; it faces your left.',
  back: 'It faces away from you.',
  right: 'Its right side toward you; it faces your right.',
  quarter: 'Turned part way: it faces toward you and to your right.',
  quarter2: 'Turned part way the other way: it faces toward you and to your left.',
  top: 'Seen from straight above.',
}
const FACING_DIR: Record<string, [number, number] | null> = { front: [0, 1], left: [-1, 0], back: [0, -1], right: [1, 0], quarter: [0.71, 0.71], quarter2: [-0.71, 0.71], top: null }

// Seen from above: the subject is the circle, its nose the triangle, you (the camera) at the bottom.
export function FacingDiagram({ view }: { view: string }) {
  const d = FACING_DIR[view]
  const cx = 24
  const cy = 20
  const r = 10
  let nose = ''
  if (d) {
    const [x, y] = d
    const tip = [cx + x * (r + 7), cy + y * (r + 7)]
    const px = -y
    const py = x
    const b1 = [cx + x * r + px * 5, cy + y * r + py * 5]
    const b2 = [cx + x * r - px * 5, cy + y * r - py * 5]
    nose = `${tip[0]},${tip[1]} ${b1[0]},${b1[1]} ${b2[0]},${b2[1]}`
  }
  return (
    <svg className="facing-diagram" viewBox="0 0 48 48" width="48" height="48" role="img" aria-label={FACING_TEXT[view] ?? view}>
      <circle cx={cx} cy={cy} r={r} fill="none" stroke="currentColor" strokeWidth="2" />
      {d ? <polygon points={nose} fill="currentColor" /> : <circle cx={cx} cy={cy} r="3" fill="currentColor" />}
      <rect x="18" y="40" width="12" height="6" rx="1" fill="none" stroke="currentColor" strokeWidth="1.5" />
      <title>{FACING_TEXT[view]}</title>
    </svg>
  )
}

export function isOwnPicture(v: Pick<Version, 'params'>): boolean {
  return v.params?.source === 'upload'
}

export function OwnPictures({
  asset,
  stage,
  active,
  canRun,
  busy,
  act,
  onCreated,
  onComplete,
}: {
  asset: Asset
  stage: StageId
  active: Version | undefined
  canRun: boolean
  busy: boolean
  act: Act
  onCreated: (versionId: string) => void
  // A new step 1 picture drawn from the picture added here (the page's one drawing function, which asks first).
  onComplete?: (body: CompleteBody) => Promise<boolean> | void
}) {
  if (stage === 'concept')
    return (
      <>
        <ConceptUpload asset={asset} hasPicture={active?.status === 'done'} busy={busy} act={act} onCreated={onCreated} onComplete={onComplete} />
        {asset.category === 'humanoid' && <BodyMaterial asset={asset} busy={busy} act={act} />}
      </>
    )
  if (stage === 'mesh' && asset.category !== 'material')
    return (
      <>
        <OwnModel asset={asset} busy={busy} act={act} onCreated={onCreated} />
        {active && isOwnModel(active) && active.status === 'done' && <ModelFacing version={active} busy={busy} act={act} onCreated={onCreated} />}
      </>
    )
  if (stage === 'turnaround' && asset.category !== 'material' && canRun) return <OwnViews asset={asset} active={active} busy={busy} act={act} onCreated={onCreated} />
  if (stage === 'prep' && asset.category === 'humanoid')
    return (
      <>
        <FaceMatters asset={asset} busy={busy} act={act} />
        {asset.face_matters !== false && <OwnFaceCloseup asset={asset} active={active} busy={busy} act={act} onCreated={onCreated} />}
        {asset.face_matters !== false && <DifferentFace active={active} busy={busy} act={act} onCreated={onCreated} />}
      </>
    )
  return null
}

// "What the character is made of" (step 1): two plain tick boxes the clean-up reads instead of guessing from colour. Neither
// ticked is a person in ordinary clothes. A described character starts ticked when its description already says so
// (asset.wears_armour is the answer in force); a tick or untick is stored as the person's own answer on the asset.
export function BodyMaterial({ asset, busy, act }: { asset: Asset; busy: boolean; act: Act }) {
  const set = (body: { wears_armour?: boolean; body_is_metal?: boolean }) => act(() => api.updateAsset(asset.id, body))
  const read = (given?: boolean) => (given ? '' : ' (read from your description; untick if that is wrong)')
  return (
    <div className="own-pictures body-material" role="group" aria-label="What the character is made of">
      <label className="check-item" title="Keeps the metal the 3D step puts on the body; the clean-up clears it only from the face, neck and hands">
        <input type="checkbox" checked={asset.wears_armour === true} disabled={busy} onChange={(e) => set({ wears_armour: e.target.checked })} />
        <span>
          This character wears metal armour
          {asset.wears_armour && <span className="muted small">{read(asset.wears_armour_set)}</span>}
        </span>
      </label>
      <label className="check-item" title="Keeps all the metal: a robot, an android, a statue">
        <input type="checkbox" checked={asset.body_is_metal === true} disabled={busy} onChange={(e) => set({ body_is_metal: e.target.checked })} />
        <span>
          This character&apos;s body is metal (a robot, a statue)
          {asset.body_is_metal && <span className="muted small">{read(asset.body_is_metal_set)}</span>}
        </span>
        <Info term="term.body_material" />
      </label>
      <div className="muted small">Neither ticked means a person in ordinary clothes. The clean-up in step 4 uses this instead of guessing from colour.</div>
    </div>
  )
}

// "The face matters": on by default. Off for a character whose face is hidden or too simple to gain from the face pass
// (a hood with glowing eyes, a mask, a robot): step 4 then skips it, which saves a few minutes per clean-up.
export function FaceMatters({ asset, busy, act }: { asset: Asset; busy: boolean; act: Act }) {
  const on = asset.face_matters !== false
  return (
    <FaceMattersTick
      checked={on}
      disabled={busy}
      title="Off skips the face close-up in this step: for a hidden or very simple face"
      hint={
        on
          ? '(every clean-up includes a face close-up pass that sharpens the face and matches it to the picture; it adds a few minutes to each run)'
          : '(off: the face is left as the 3D step made it; turn on for a character whose face should look like the picture)'
      }
      onChange={(checked) => act(() => api.updateAsset(asset.id, { face_matters: checked }))}
    />
  )
}

// "Try a different face" (owner, 2026-11-12): the clean-up again on the version shown, same settings, but new seeds for
// the face pass only (backend stages/prep.py FACE_FRESH). A plain rerun reuses the face seeds, so it draws nearly the
// same face; this is the way to see another attempt at the face without changing anything else.
function DifferentFace({ active, busy, act, onCreated }: { active: Version | undefined; busy: boolean; act: Act; onCreated: (id: string) => void }) {
  if (!active || active.stage !== 'prep' || active.status !== 'done' || settingsOf(active).face_detail === false) return null
  const go = () =>
    act(async () => {
      const r = await api.adjust(active.id, { face_fresh: true })
      onCreated(r.version.id)
    })
  return (
    <div className="row-gap">
      <button type="button" disabled={busy} onClick={go} title="Runs the clean-up again on the version shown with the same settings; only the face is drawn anew">
        Try a different face
      </button>
      <Info term="term.different_face" />
    </div>
  )
}

// "Use my own face close-up" on the clean-up step: the face pass paints the face from your close-up (lined up with the
// painting first) and draws one only when it cannot be lined up. A face photo from the New asset form (origin "form")
// guides a drawn close-up first. The picture belongs to the asset, so every later clean-up uses it, the autopilot's
// too; "Paint the face from it now" runs the clean-up again on the version shown.
function OwnFaceCloseup({ asset, active, busy, act, onCreated }: { asset: Asset; active: Version | undefined; busy: boolean; act: Act; onCreated: (id: string) => void }) {
  const [open, setOpen] = useState(false)
  const [state, setState] = useState<FaceCloseup | null | 'unavailable'>(null)
  const [picture, setPicture] = useState<PickedImage | null>(null)
  useEffect(() => {
    let alive = true
    api.getFaceCloseup(asset.id).then(
      (st) => alive && setState(st),
      (e) => alive && setState(e instanceof ApiError && e.status === 404 ? 'unavailable' : null),
    )
    return () => {
      alive = false
    }
  }, [asset.id])
  if (state === 'unavailable') return null
  const current = state?.image ? `${libraryUrl(state.image)}?v=${state.updated ?? 0}` : null
  const onVersion = active?.stage === 'prep' && active.status === 'done' ? active : null
  const usedOn = (onVersion?.metrics?.face_detail as { closeup?: { own?: boolean; guide?: string; used?: boolean } } | undefined)?.closeup
  const fromForm = state?.origin === 'form'
  const save = () =>
    act(async () => {
      if (!picture) return
      setState(await api.setFaceCloseup(asset.id, picture.dataUrl))
      setPicture(null)
    })
  const remove = () =>
    act(async () => {
      setState(await api.removeFaceCloseup(asset.id))
    })
  const paintNow = () =>
    act(async () => {
      if (!onVersion) return
      const r = await api.adjust(onVersion.id, { face_closeup_own: true })
      onCreated(r.version.id)
    })
  return (
    <div className="own-pictures">
      <div className="row-gap">
        <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} title="Paint the face from a close-up you have; the app draws one only if yours cannot be lined up">
          {current ? 'My own face close-up (added)' : 'Use my own face close-up'}
        </button>
        <Info term="term.own_face_closeup" />
      </div>
      {open && (
        <div className="own-pictures-panel">
          <div className="muted small">
            A close-up of this character's face, for example a crop of the photo the character was made from. A close-up you add here is lined up with the painted face and painted as it is; the colours stay the painting's so the face matches the body.
          </div>
          <div className="muted small">
            Best: the face from the front, in soft light, cropped from the top of the hair to the chin, with the painting's expression and angle. If it cannot be lined up, the app draws a close-up with your picture's features instead.
          </div>
          {current && (
            <div className="row-gap">
              <a href={current} target="_blank" rel="noreferrer" title="Open your close-up">
                <img src={current} alt="Your close-up of the face" className="own-face-closeup-thumb" />
              </a>
              <span className="muted small">
                {fromForm
                  ? 'In use: the face photo from the new asset form. Every clean-up of this asset draws the face close-up with its features.'
                  : 'In use: every clean-up of this asset paints the face from it when it can be lined up.'}
                {usedOn?.own
                  ? usedOn.used
                    ? ' The version shown was painted from it.'
                    : ' The version shown could not use it (see the quality checks).'
                  : usedOn?.guide === 'own' && usedOn.used
                    ? ' The version shown was painted from a close-up drawn with its features.'
                    : ''}
              </span>
              <button type="button" className="link small" disabled={busy} onClick={remove} title="Stop using your close-up; the app draws one again">
                Remove
              </button>
            </div>
          )}
          <ImageDrop
            value={picture}
            onChange={setPicture}
            label={current ? 'Replace it with another close-up' : 'Your close-up of the face'}
            disabled={busy}
            hint="Best: the head and shoulders facing straight at you, the whole face in the picture, the same character as the painting."
          />
          <div className="row-gap">
            <button type="button" className="primary" disabled={busy || !picture} onClick={save}>
              {current ? 'Use this one instead' : 'Use this close-up'}
            </button>
            {current && onVersion && (
              <button type="button" disabled={busy || !!picture} onClick={paintNow} title="Runs the clean-up again on the version shown, with the face painted from your close-up">
                Paint the face from it now
              </button>
            )}
            {current && !onVersion && <span className="muted small">The next clean-up uses it.</span>}
            <PanelClose onClose={() => setOpen(false)} />
          </div>
        </div>
      )}
    </div>
  )
}

function ConceptUpload({ asset, hasPicture, busy, act, onCreated, onComplete }: { asset: Asset; hasPicture: boolean; busy: boolean; act: Act; onCreated: (id: string) => void; onComplete?: (body: CompleteBody) => Promise<boolean> | void }) {
  const [open, setOpen] = useState(false)
  const [picture, setPicture] = useState<PickedImage | null>(null)
  const [note, setNote] = useState('')
  const material = asset.category === 'material'
  // "What does your picture show?", where this kind of asset and look offer it: Only part of it is drawn whole, and the
  // whole thing with something asked is changed. The whole thing with nothing asked is today's upload.
  const { ref } = useRefData()
  const cat = ref?.categories.find((c) => c.id === asset.category)
  const shape = questionShape(cat, asset.style_preset)
  const pictureGuide = material
    ? 'Best: taken straight on, in even light, the surface filling the whole photo.'
    : `${PICTURE_POSITION_GUIDE} It is cut out and checked like a painted one. ${SIZE_ADVICE}${pictureHintEnd(cat, asset.style_preset)}`
  const [form, setForm] = useState<BuildForm>(() => {
    const f = formOf(asset.build)
    return { ...f, what: f.what || nounOf(asset.prompt) }
  })
  const [movement, setMovement] = useState<string[] | null>(asset.movement_set && asset.movement ? asset.movement : null)
  const drawing = !!shape && !!onComplete && asked(form)
  const draw = () => {
    if (!picture || !onComplete) return
    const body: CompleteBody = { image: picture.dataUrl, build: buildBody(asset.category, form), ...(asset.category === MOVEMENT_CATEGORY && movement !== null ? { movement } : {}) }
    void Promise.resolve(onComplete(body)).then((sent) => {
      if (sent === false) return
      setPicture(null)
      setOpen(false)
    })
  }
  const send = () =>
    act(async () => {
      if (!picture) return
      const r = await api.uploadConcept(asset.id, { image: picture.dataUrl, ...(note.trim() ? { note: note.trim() } : {}) })
      setPicture(null)
      setNote('')
      setOpen(false)
      onCreated(r.version.id)
    })
  return (
    <div className="own-pictures">
      <div className="row-gap">
        <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} title={material ? 'Make this material from a photo you have' : PICTURE_CHOICE.addOwnHelp}>
          {material ? 'Use my own photo' : hasPicture ? PICTURE_CHOICE.addInstead : PICTURE_CHOICE.addOwn}
        </button>
        <Info term="term.own_picture" />
      </div>
      {open && (
        <div className="own-pictures-panel">
          {/* Once a picture is in, the long guide moves under the question: the question is the required control, and
              the guide would otherwise push it below a phone's fold. Before a picture, the guide sits under the box. */}
          <ImageDrop
            value={picture}
            onChange={setPicture}
            label={material ? 'Your photo' : 'Your picture'}
            disabled={busy}
            hint={picture ? undefined : pictureGuide}
          />
          {!material && sizeNote(picture) && <div className="tool-note small">{sizeNote(picture)}</div>}
          {shape && onComplete && <PictureBuild cat={cat} look={asset.style_preset} value={form} onChange={setForm} disabled={busy} />}
          {picture && <div className="field-hint">{pictureGuide}</div>}
          {drawing && asset.category === MOVEMENT_CATEGORY && (
            <div className="field">
              <span className="field-label">{PICTURE_BUILD.movesOn}</span>
              <MovementChoices value={movement ?? []} onChange={setMovement} disabled={busy} />
              {drawnAnew(form) && <span className="field-hint">{PICTURE_BUILD.movesOnPartHint}</span>}
            </div>
          )}
          {!asset.prompt.trim() && !drawing && (
            <label className="field">
              <span className="field-label">
                What is it? (optional, helps the later steps)
                <Info term="term.what_is_it_note" />
              </span>
              <input value={note} maxLength={1000} onChange={(e) => setNote(e.target.value)} placeholder="A few words about your picture" />
            </label>
          )}
          <div className="row-gap">
            {drawing ? (
              <button type="button" className="primary" disabled={busy || !picture || !buildReady(asset.category, form)} onClick={draw}>
                {form.drawing ? PICTURE_BUILD.drawFinished : form.shows === 'part' ? PICTURE_BUILD.drawWhole : PICTURE_BUILD.changePicture}
              </button>
            ) : (
              <button type="button" className="primary" disabled={busy || !picture} onClick={send}>
                {material ? 'Use this photo' : 'Use this picture'}
              </button>
            )}
            <button type="button" className="link small" onClick={() => setOpen(false)}>
              Cancel
            </button>
          </div>
        </div>
      )}
    </div>
  )
}

function OwnViews({ asset, active, busy, act, onCreated }: { asset: Asset; active: Version | undefined; busy: boolean; act: Act; onCreated: (id: string) => void }) {
  const { ref } = useRefData()
  const [open, setOpen] = useState(false)
  const [pictures, setPictures] = useState<Record<string, PickedImage | null>>({})
  const views = (ref?.categories.find((c) => c.id === asset.category)?.views ?? ['front', 'left', 'back', 'right', 'quarter']).filter((v) => v !== 'front')
  const chosen = Object.entries(pictures).filter((e): e is [string, PickedImage] => !!e[1])
  const onVersion = active?.stage === 'turnaround' && active.status === 'done' ? active : null
  const drawWithMine = () =>
    act(async () => {
      const provided = Object.fromEntries(chosen.map(([v, p]) => [v, p.dataUrl]))
      const r = await api.runStage(asset.id, 'turnaround', { params: { provided_views: provided } })
      const first = Array.isArray(r) ? r[0] : r
      setPictures({})
      setOpen(false)
      onCreated(first.version.id)
    })
  const replaceOneView = (view: string, p: PickedImage) =>
    act(async () => {
      if (!onVersion) return
      const r = await api.uploadView(onVersion.id, view, p.dataUrl)
      setPictures((x) => ({ ...x, [view]: null }))
      onCreated(r.version.id)
    })
  return (
    <div className="own-pictures">
      <div className="row-gap">
        <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} title="Use your own pictures of the other sides; the app draws only the ones you leave out">
          I have my own side or back views
        </button>
        <Info term="term.own_views" />
      </div>
      {open && (
        <div className="own-pictures-panel">
          <div className="muted small">
            Add a picture for any side you have. The front is your first picture. Each side is checked against the front; one that does not match gets a warning but is kept.
          </div>
          <div className="own-views-grid">
            {views.map((view) => (
              <div key={view} className="own-view-slot">
                <ImageDrop compact value={pictures[view] ?? null} onChange={(p) => setPictures((x) => ({ ...x, [view]: p }))} label={VIEW_NAMES[view] ?? view} term="term.supplied_view" disabled={busy}>
                  <FacingDiagram view={view} />
                  <span className="muted small">{FACING_TEXT[view]}</span>
                </ImageDrop>
                {onVersion && pictures[view] && (
                  <button type="button" className="small-btn" disabled={busy} onClick={() => replaceOneView(view, pictures[view]!)} title="Make a new version with this one view replaced by your picture">
                    Use for the {(VIEW_NAMES[view] ?? view).toLowerCase()} view
                  </button>
                )}
              </div>
            ))}
          </div>
          <div className="row-gap">
            <button type="button" className="primary" disabled={busy || chosen.length === 0} onClick={drawWithMine}>
              Draw the other sides, using mine
            </button>
            <span className="muted small">
              {chosen.length ? `${chosen.length} of yours; the app draws the rest.` : 'Add at least one picture.'}
            </span>
          </div>
        </div>
      )}
    </div>
  )
}

export function ReferencePicture({ value, onChange, disabled }: { value: string | null; onChange: (dataUrl: string | null) => void; disabled: boolean }) {
  const [picked, setPicked] = useState<PickedImage | null>(null)
  const set = (p: PickedImage | null) => {
    setPicked(p)
    onChange(p?.dataUrl ?? null)
  }
  const shown = value ? picked : null
  return (
    <Disclosure
      label={
        <>
          Reference picture <span className="chip chip-warn">Experimental</span>
        </>
      }
    >
      <ImageDrop
        compact
        value={shown}
        onChange={set}
        label="Reference picture (experimental)"
        term="term.reference_picture"
        disabled={disabled}
        hint="Optional. A picture the editor may look at for your change, such as a helmet to copy. Say in your words what to take from it. How closely it follows a reference has not been measured yet."
      />
    </Disclosure>
  )
}
