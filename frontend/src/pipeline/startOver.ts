// "Start this step over": the plain rules behind its button and form. No React here, so the rules can be tested alone.
import { STAGES, type AdjustParam, type Asset, type AutopilotState, type StageId, type Version } from '../api'
import type { GuideState } from './GuidePanel'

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

// A setting that picks a random start (a seed, or a seed for one part such as a face) is never copied from a version:
// the run then draws a new one.
export function isSeedName(name: string): boolean {
  return /(^|_)seed$/.test(name)
}

// The settings "Try again" sends: the version's own values, only for settings in this step's schema, with every seed
// left out. Stored params also hold internal markers (refine_of, instruction, supplied_views) that are not settings.
// A choice the step does not offer is left out too: some steps record what drew or built the version under a setting's
// name (the picture editor as the painter, "material" as the engine), and the backend refuses it as a choice.
export function freshParams(params: Record<string, unknown> | null | undefined, schema: AdjustParam[]): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  if (!params) return out
  for (const p of schema) {
    if (isSeedName(p.name) || !Object.prototype.hasOwnProperty.call(params, p.name)) continue
    const value = params[p.name]
    if (p.type === 'select' && p.options?.length && value != null && !p.options.some((o) => String(o) === String(value))) continue
    out[p.name] = value
  }
  return out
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
