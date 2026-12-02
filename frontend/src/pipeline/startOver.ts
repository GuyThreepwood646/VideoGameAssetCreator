// "Start this step over": the plain rules behind its button and form. No React here, so the rules can be tested alone.
import { STAGES, type Asset, type AutopilotState, type StageId, type Version } from '../api'
import type { GuideState } from './GuidePanel'
import { isDrawn } from '../pictureBuild'

// The button's shape in each state. `reason` is shown next to a button that cannot be used, in plain words.
export type StartOverState = { kind: 'open' } | { kind: 'stop' } | { kind: 'disabled'; reason: string } | { kind: 'link'; reason: string }

// Only a running automatic build blocks the button. A paused (stopped by the person) or errored build waits for
// Resume and does not own the steps, so starting a step over is allowed; the caller ends the paused build first.
export function startOverBlocked(ap: AutopilotState | null | undefined): boolean {
  return ap?.status === 'running'
}

export function startOverState(o: { guide: GuideState; autopilotRunning: boolean; canRun: boolean; prevName: string | null }): StartOverState {
  // An automatic build owns the steps while it runs: it ignores a new request, so the button waits for it.
  if (o.autopilotRunning) return { kind: 'disabled', reason: 'An automatic build is running. Stop it first, then start this step over.' }
  // The step before has no kept result yet: go there instead of running this step on nothing.
  if (!o.canRun) return { kind: 'link', reason: `${o.prevName ? `First keep a result of "${o.prevName}".` : 'First keep a result of the step before.'}` }
  // A run is going: it has to stop first (the stopped version stays in the history, not kept).
  if (o.guide === 'running') return { kind: 'stop' }
  return { kind: 'open' }
}

// Step 1 pictures that came from the person, not from the description (autopilot.OWN_PICTURES).
const OWN_PICTURES = ['upload', 'upload_edit', 'compose', 'compose_edit']

// The kept finished version of a step, else the newest finished one.
function current(asset: Asset, stage: StageId): Version | undefined {
  const done = (asset.stages?.[stage] ?? []).filter((v) => v.status === 'done')
  return done.find((v) => v.selected) ?? done[done.length - 1]
}

// "Upscale it" marks a painted picture as an edited upload too, so what it was made bigger from decides.
function ownPicture(asset: Asset, picture: Version): boolean {
  const byId = new Map((asset.stages?.concept ?? []).map((v) => [v.id, v]))
  const seen = new Set<string>()
  let v = picture
  for (;;) {
    const origin = byId.get(v.params?.upscaled_from as string)
    if (!origin || seen.has(origin.id)) return OWN_PICTURES.includes(v.params?.source as string)
    seen.add(origin.id)
    v = origin
  }
}

// Where "this step and every step after it" really starts: the person's own picture is not painted over, and a 3D model
// they brought is not built again (autopilot.redo_from, which does the work).
export function redoStart(asset: Asset, from: StageId): { stage: StageId; kept: 'picture' | 'model' | null } {
  if (current(asset, 'mesh')?.params?.source === 'upload' && STAGES.indexOf(from) <= STAGES.indexOf('mesh')) return { stage: 'prep', kept: 'model' }
  const picture = current(asset, 'concept')
  if (from === 'concept' && picture && ownPicture(asset, picture)) return { stage: asset.category === 'material' ? 'mesh' : 'turnaround', kept: 'picture' }
  return { stage: from, kept: null }
}

// The sentences that say so: what is kept, which steps are made again, and how to get a new one instead. Null when
// nothing of theirs is in the way.
export function redoNote(asset: Asset, from: StageId, name: (s: StageId) => string): string | null {
  const { stage, kept } = redoStart(asset, from)
  if (!kept) return null
  const skipped = (s: StageId) => (s === 'rig' && asset.make_it_move === false) || (s === 'turnaround' && asset.category === 'material')
  const names = STAGES.slice(STAGES.indexOf(stage)).filter((s) => !skipped(s)).map(name)
  const again = names.length > 1 ? `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}` : names[0]
  const [what, notRun, instead] =
    kept === 'model'
      ? ['3D model', 'steps 1 to 3 are', 'To build a new model from a new picture instead, use "Just this step" at step 1, then step 2, then step 3, and keep each result.']
      : ['picture', 'step 1 is', 'To paint a new picture from the description instead, use "Just this step" at step 1 and keep the result.']
  return `Your own ${what} is kept: ${notRun} not run again. Made again: ${again}. ${instead}`
}

// What kind of step 1 picture this is, for Try again (backend compose.repeat): drawn by the app from the person's one
// picture (the mark says so, on the picture, the one it was made bigger from, or the drawing it is an edit of; a failed,
// stopped or copied drawing too), the person's own, one combined from their pictures, or null for a picture the app
// painted (also one made bigger, which "Upscale it" marks as an upload).
export function pictureKind(asset: Asset, picture: Version | null | undefined): 'own' | 'combined' | 'drawn' | null {
  if (!picture) return null
  const byId = new Map((asset.stages?.concept ?? []).map((v) => [v.id, v]))
  const climbed = new Set<string>()
  for (let d: Version | undefined = picture; d && !climbed.has(d.id); ) {
    climbed.add(d.id)
    if (isDrawn(d)) return 'drawn'
    d = byId.get(d.params?.upscaled_from as string) ?? (d.params?.source === 'compose_edit' && d.parent_version_id ? byId.get(d.parent_version_id) : undefined)
  }
  const seen = new Set<string>()
  let v = picture
  for (;;) {
    const origin = byId.get(v.params?.upscaled_from as string)
    if (!origin || seen.has(origin.id)) break
    seen.add(origin.id)
    v = origin
  }
  const source = v.params?.source
  if (source === 'compose' || source === 'compose_edit') return 'combined'
  return source === 'upload' || source === 'upload_edit' || source === 'from_model' ? 'own' : null
}

// Hand work on the kept clean-up that a rebuild from this step cannot carry over, named so the person can decide first.
export function lostByRebuild(asset: Asset, from: StageId): string | null {
  if (STAGES.indexOf(from) > STAGES.indexOf('prep')) return null
  const m = current(asset, 'prep')?.metrics ?? {}
  const lost = [
    m.painted === true ? 'your Touch up paint (glow paint included)' : null,
    m.described ? 'your described change to the model' : null,
    m.reshaped === true ? 'your shape brush edits' : null,
    m.shaped === true ? 'the arm you separated' : null,
  ].filter((x): x is string => x !== null)
  if (!lost.length) return null
  const list = lost.length > 1 ? `${lost.slice(0, -1).join(', ')} and ${lost[lost.length - 1]}` : lost[0]
  return `The clean-up made again will not have ${list}. The current one stays in the history, where you can keep it again.`
}
