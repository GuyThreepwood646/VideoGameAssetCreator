// The mock's side of "a whole asset from part of a picture" (backend partial.py, compose.py draw, apply, supersede and
// pipeline.set_aside): the answers checked as the backend checks them, the mark on a version, the newest answers, and
// what happens to the asset and its later steps when a drawing succeeds. Plain functions on the store's objects, so the
// tests can run them without a browser; mock/index.ts wires them to its routes, jobs and autopilot.
import { STAGES, versionsOf, type Asset, type DrawnMark, type PictureBuild, type StageId, type Version } from '../api'
import { isDrawn, markOf, newestDrawn, nounOf, offered, originOf, stoppedRedraw } from '../pictureBuild'
import { categories, setSelected, store, styles } from './data'

export class HttpError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

// The backend's own sentences (guidance.py), as its answers carry them.
export const MSG = {
  unknown: 'That choice does not belong to this kind of asset.',
  material: 'A repeating surface is made from your photo as it is, so there is nothing to complete.',
  notPart: (look: string) => `This kind of asset cannot be drawn whole from part of a picture in the ${look} look yet. Choose The whole thing, or another look.`,
  notDrawing: (look: string) => `This kind of asset cannot be drawn from a sketch in the ${look} look yet. Choose The whole thing, or another look.`,
  notChange: (look: string) => `This kind of asset cannot be changed while it is made in the ${look} look yet. Leave out what should be different, and change step 1 before the 3D steps.`,
  noNoun: 'Say in a few words what the whole thing is, so the missing part can be drawn.',
  detailsLong: 'Use at most 400 letters for what should be added or different.',
  noPicture: 'Add the picture the rest should be drawn from.',
  withPhotos: 'Feature photos cannot be used when step 1 is drawn from one picture. Take them out, or choose The whole thing and leave out what should be different.',
  otherVersion: 'Draw it again needs a step 1 picture of this asset.',
  buildRunning: 'The automatic build is running. Stop it first, then draw the picture again.',
  drawingNow: 'Step 1 is being drawn already. Wait for it, or stop it first.',
  several: 'This picture was combined from several of yours, so there is no one picture to finish. Use Combine your pictures again.',
  gone: 'The pictures this one was combined from are no longer in the library, so it cannot be combined again.',
  otherKind: 'The answers this picture was drawn from were made for another kind of asset. Press Change the answers and answer again.',
  nothingAsked: 'Nothing is asked of this picture now. Press Change the answers.',
  noFineTune: 'Use Draw it again, Change the answers or Edit this drawing, under What it was drawn from.',
  stopPart: 'Step 1 drew the whole thing from your picture. Everything your picture does not show was made up, so compare the two before the 3D steps.',
  stopChange: 'Step 1 changed your picture as you asked. Compare the two before the 3D steps.',
  stopDrawing: 'Step 1 drew a finished, coloured picture from your drawing. Everything your drawing does not show was made up, so compare the two before the 3D steps.',
  redrawFailed: 'The new drawing did not finish, so your earlier one is still here.',
  asItIs: 'Step 1 is now your picture as it is. Look at it, then continue.',
  broken: 'The drawing made from your picture did not finish. Press Draw it again, or Keep my picture unchanged.',
}
// The job's progress line while it draws (backend compose._complete).
export const DRAWING_MESSAGE = { part: 'drawing the whole thing from your picture', whole: 'changing your picture as you asked', drawing: 'drawing a finished picture from your drawing' }
export const SET_ASIDE_ERROR = 'stopped and set aside'
const BUILD_KEYS = ['shows', 'drawing', 'what', 'details']

const squash = (t: unknown) => String(t ?? '').split(/\s+/).filter(Boolean).join(' ')
const lookLabel = (look: string) => styles.find((s) => s.id === look)?.label ?? look

// partial.clean: the build as stored, null for the whole thing with nothing asked, a 400 for one not offered or not filled in.
export function cleanBuild(meta: { category: string; style_preset: string; prompt: string }, raw: unknown): PictureBuild | null {
  if (raw === null || raw === undefined) return null
  if (typeof raw !== 'object' || Array.isArray(raw) || Object.keys(raw).some((k) => !BUILD_KEYS.includes(k))) throw new HttpError(400, MSG.unknown)
  if (meta.category === 'material') throw new HttpError(400, MSG.material)
  const r = raw as Record<string, unknown>
  const shows = r.shows ?? 'whole'
  if (shows !== 'part' && shows !== 'whole') throw new HttpError(400, MSG.unknown)
  const cat = categories.find((c) => c.id === meta.category)
  const label = lookLabel(meta.style_preset)
  const drawing = !!r.drawing
  if (drawing && !offered(cat, meta.style_preset, 'drawing')) throw new HttpError(400, MSG.notDrawing(label))
  const details = squash(r.details)
  if (details.length > 400) throw new HttpError(400, MSG.detailsLong)
  if (shows === 'whole' && !drawing) {
    if (!details) return null
    if (!offered(cat, meta.style_preset, 'change')) throw new HttpError(400, MSG.notChange(label))
    return { shows: 'whole', drawing: false, what: '', details }
  }
  if (shows === 'part' && !offered(cat, meta.style_preset, 'part')) throw new HttpError(400, MSG.notPart(label))
  let what = ''
  if (meta.category !== 'humanoid') {
    what = (squash(r.what) || nounOf(meta.prompt)).slice(0, 120).trim()
    if (!what) throw new HttpError(400, MSG.noNoun)
  }
  return { shows, drawing, what, details }
}

export type MarkAnswers = NonNullable<DrawnMark['answers']>
// compose.answers: the newest drawn version's build, the other answers from its mark until applied, then the asset's.
export function newestAnswers(asset: Asset): (MarkAnswers & { edit_addons: Record<string, string> }) | null {
  const v = newestDrawn(asset)
  const m = markOf(v)
  if (!v || !m || m.category !== asset.category) return null
  const given = m.answers ?? {}
  const rest = m.applied
    ? { movement: asset.movement ?? null, face_matters: asset.face_matters ?? null, wears_armour: asset.wears_armour ?? null }
    : { movement: given.movement ?? null, face_matters: given.face_matters ?? null, wears_armour: given.wears_armour ?? null }
  return { build: given.build ?? null, ...rest, edit_addons: { ...((v.params?.edit_addons as Record<string, string> | undefined) ?? {}) } }
}

// The refusals a drawing and Draw it again share (compose.refuse).
export function refuse(asset: Asset, autopilotStatus: string | undefined): void {
  if (autopilotStatus === 'running') throw new HttpError(409, MSG.buildRunning)
  if (versionsOf(asset, 'concept').some((v) => (v.status === 'queued' || v.status === 'running') && !!markOf(v))) throw new HttpError(409, MSG.drawingNow)
}

// The person's picture behind a step 1 version (compose.originals): its stored path, or a 409 in plain words.
export function originalPath(asset: Asset, v: Version | undefined): string {
  const o = originOf(asset, v)
  if (o && Array.isArray(o.params?.compose_roles) && (o.params.compose_roles as unknown[]).length > 1) throw new HttpError(409, MSG.several)
  const path = o?.files?.compose_1 ?? (o?.params?.source === 'upload' ? o.files?.image : undefined)
  if (!path) throw new HttpError(409, MSG.gone)
  return path
}

// The mark written on the version before its job is queued. A picture used as it is gets no `shows`: it is not drawn.
export function markFor(v: Version, category: string, replaces: string, answers: MarkAnswers, applied = false): DrawnMark {
  const b = answers.build
  return { for: v.id, replaces, applied, answers, ...(b ? { shows: b.shows, drawing: !!b.drawing, category, guide: category === 'humanoid' && b.shows === 'part' && !b.drawing } : {}) }
}

// pipeline.set_aside of every step after step 1: finished results are rejected, stopped ones set aside, waiting and
// running ones stopped; nothing is kept there any more. Everything stays in the history.
export function setAsideLater(asset: Asset, stages: StageId[] = STAGES.slice(1) as StageId[]): Version[] {
  const changed: Version[] = []
  for (const s of stages) {
    delete asset.selected[s]
    for (const v of asset.stages[s] ?? []) {
      if (v.status === 'queued' || v.status === 'running') {
        const job = store.jobs.find((j) => j.id === v.job_id)
        if (job && (job.status === 'queued' || job.status === 'running')) {
          job.status = 'cancelled'
          job.message = 'cancelled'
        }
        v.status = 'rejected'
        v.error = SET_ASIDE_ERROR
      } else if (v.status === 'done') v.status = 'rejected'
      else if (v.stopped) {
        v.stopped = false
        v.error = SET_ASIDE_ERROR
      } else if (!v.selected) continue
      v.selected = false
      changed.push(v)
    }
  }
  return changed
}

// compose.apply: the answers of a drawing (or of a picture used as it is) reach the asset once, when it is kept.
export function applyAnswers(asset: Asset, v: Version): boolean {
  const o = originOf(asset, v)
  const m = markOf(o)
  if (!o || !m || m.for !== o.id || m.applied) return false
  if (m.shows && m.category !== asset.category) return false
  const a = m.answers ?? {}
  asset.build = a.build ?? null
  if (!asset.prompt.trim() && a.build?.what) asset.prompt = a.build.what
  if (Array.isArray(a.movement)) {
    asset.movement = [...a.movement]
    asset.movement_set = a.movement.length > 0
  }
  if (typeof a.face_matters === 'boolean') asset.face_matters = a.face_matters
  if (typeof a.wears_armour === 'boolean') {
    asset.wears_armour = a.wears_armour
    asset.wears_armour_set = true
  }
  m.applied = true
  return true
}

// After a drawing finished well (compose.after_drawing): it is kept, the picture it replaces is rejected unless it is a
// drawing or a copy made without a job (Keep brings those back), every later step is set aside, and the answers go on
// the asset. Returns the id of the picture it replaced.
export function afterDrawing(asset: Asset, v: Version): string | null {
  const old = versionsOf(asset, 'concept').find((x) => x.selected && x.id !== v.id) ?? null
  setSelected(asset, v)
  if (old && !isDrawn(old) && old.job_id) old.status = 'rejected'
  if (old) setAsideLater(asset)
  applyAnswers(asset, v)
  return old?.id ?? null
}

// A Resume that names no step, or a build that carried on past step 1, leaves a stopped redraw set aside: it comes back
// only by a Resume of step 1 (or of a build stopped there).
export function asideStoppedRedraw(asset: Asset): Version[] {
  if (!stoppedRedraw(asset)) return []
  const out: Version[] = []
  const list = asset.stages.concept ?? []
  for (let i = list.length - 1; i >= 0 && list[i].stopped; i--) {
    list[i].stopped = false
    list[i].error = SET_ASIDE_ERROR
    out.push(list[i])
  }
  return out
}

// The sentence of the one stop after a drawing (partial.stop_reason).
export function stopReason(v: Version): string {
  const m = markOf(v)
  if (m?.drawing) return MSG.stopDrawing
  return m?.shows === 'part' ? MSG.stopPart : MSG.stopChange
}
