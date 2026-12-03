// "What does your picture show?": the rules of the question, testable without a browser (backend partial.py and
// compose.py hold the same ones). The words live in help.ts; the component is components/PictureBuild.tsx.
import { isStopped, STAGES, stoppedVersions, versionsOf, type Asset, type Category, type CompleteBody, type DrawnMark, type EditChoice, type PeopleShows, type PictureBuild, type StageId, type StopOn, type Version } from './api'
import { ANSWER_WORDS, NUDGE, PICTURE_BUILD, REDRAW_QUESTION } from './help'
import { movementLabels } from './pipeline/movement'

export type Answer = 'part' | 'change' | 'drawing'
// The question as the person answers it on a page; buildBody turns it into what is sent.
// drawing: the person's picture is their own rough or uncoloured drawing (only where the look offers drawings).
export type BuildForm = { shows: 'whole' | 'part'; what: string; details: string; drawing?: boolean }
export const EMPTY_FORM: BuildForm = { shows: 'whole', what: '', details: '' }
export const WHAT_MAX = 120
export const DETAILS_MAX = 400

// --- what is offered ----------------------------------------------------------------------------------------------------

// The look is in the category's list for this answer. A repeating surface is never offered anything.
export function offered(cat: Category | null | undefined, look: string | null | undefined, answer: Answer): boolean {
  if (!cat || !look || cat.id === 'material') return false
  return !!cat.complete?.[answer]?.includes(look)
}

// What the question offers in this category and look; null hides it (nothing offered here).
export type Shape = { part: boolean; change: boolean; drawing: boolean }
export function questionShape(cat: Category | null | undefined, look: string | null | undefined): Shape | null {
  const part = offered(cat, look, 'part')
  const change = offered(cat, look, 'change')
  const drawing = offered(cat, look, 'drawing')
  return part || change || drawing ? { part, change, drawing } : null
}

// The New asset form asks it only when the asset starts from a picture the person has (not from words or a 3D model).
export function formQuestion(startFrom: 'words' | 'picture' | 'model', cat: Category | null | undefined, look: string | null | undefined): Shape | null {
  return startFrom === 'picture' ? questionShape(cat, look) : null
}

// The one line under the picture when the category draws the rest in some look, but not in this one.
export function notInLookLine(cat: Category | null | undefined, look: string | null | undefined, lookLabel: string): string | null {
  if (!cat || cat.id === 'material' || offered(cat, look, 'part')) return null
  return (cat.complete?.part?.length ?? 0) > 0 ? PICTURE_BUILD.notInLook(lookLabel) : null
}

// The last sentence of the picture hint, where the category and look offer a part.
export function pictureHintEnd(cat: Category | null | undefined, look: string | null | undefined): string {
  return offered(cat, look, 'part') ? ` ${PICTURE_BUILD.pictureHint}` : ''
}

// --- the answers ----------------------------------------------------------------------------------------------------------

const squash = (t: string) => t.split(/\s+/).filter(Boolean).join(' ')

// A new picture is drawn from the person's (a part or a drawing), rather than their whole picture edited.
export function drawnAnew(form: BuildForm): boolean {
  return form.shows === 'part' || !!form.drawing
}

// A part or a drawing needs the noun line outside people: it cannot be drawn without knowing what the whole is.
export function needsNoun(category: string, form: BuildForm): boolean {
  return drawnAnew(form) && category !== 'humanoid'
}

// Something is asked of the picture: a part or a drawing is always drawn; the whole thing only with details.
export function asked(form: BuildForm): boolean {
  return drawnAnew(form) || squash(form.details).length > 0
}

// The form can be sent: a part outside people has its noun.
export function buildReady(category: string, form: BuildForm): boolean {
  return !needsNoun(category, form) || squash(form.what).length > 0
}

// What is sent as `build`: null for the whole thing with nothing asked (today's route). The noun line is sent as the
// person sees it, with its article; people and the whole thing send none.
export function buildBody(category: string, form: BuildForm): PictureBuild | null {
  const details = squash(form.details).slice(0, DETAILS_MAX)
  if (!drawnAnew(form)) return details ? { shows: 'whole', drawing: false, what: '', details } : null
  return { shows: form.shows, drawing: !!form.drawing, what: category === 'humanoid' ? '' : squash(form.what).slice(0, WHAT_MAX), details }
}

// The question filled in again from a stored build (Change the answers).
export function formOf(build: PictureBuild | null | undefined): BuildForm {
  if (!build) return { ...EMPTY_FORM }
  return { shows: build.shows === 'part' ? 'part' : 'whole', what: build.what ?? '', details: build.details ?? '', ...(build.drawing ? { drawing: true } : {}) }
}

// A chip adds its sentence once, as text the person can change. Nothing is added past the length limit.
export function addChip(details: string, text: string): string {
  const now = details.trim()
  if (now.includes(text)) return details
  const next = now ? `${now} ${text}` : text
  return next.length > DETAILS_MAX ? details : next
}

// The closed fold's one line: what was chosen, or what happens with nothing chosen.
export function foldSummary(form: BuildForm): string {
  const d = squash(form.details)
  if (!d) return drawnAnew(form) ? PICTURE_BUILD.foldPartNone : PICTURE_BUILD.foldWholeNone
  const sentences = d.split(/(?<=[.!?])\s+/).filter(Boolean)
  let head = sentences[0].replace(/[.!?]+$/, '')
  if (head.length > 60) head = head.slice(0, 60).replace(/\s+\S*$/, '') + '...'
  const more = sentences.length > 1 ? `, and ${sentences.length - 1} more` : ''
  return ANSWER_WORDS.details(`${head}${more}`)
}

// The hint while The whole thing is chosen and the person finder sees only part of a person. Never blocks.
export function nudgeLine(category: string, form: BuildForm, shows: PeopleShows | null | undefined): string | null {
  if (category !== 'humanoid' || form.shows !== 'whole' || !shows || shows === 'whole') return null
  return NUDGE[shows] ?? null
}

// What step 1 does with the form's answers: draws the whole thing, changes the picture, or neither (today's route).
export type Route = 'part' | 'drawing' | 'change' | null
export function routeOf(form: BuildForm | null): Route {
  if (!form || !asked(form)) return null
  return form.drawing ? 'drawing' : form.shows === 'part' ? 'part' : 'change'
}

// The lone face photo on the form is drawn whole, as a part is (backend main.create_asset), where people offer a part.
export function loneFaceDrawn(cat: Category | null | undefined, look: string, picture: boolean, features: { role: string }[]): boolean {
  return cat?.id === 'humanoid' && !picture && features.length === 1 && features[0].role === 'face' && offered(cat, look, 'part')
}

// The footer of the New asset form for a drawing: what step 1 does, and that the build waits when it will stop.
export function footerLine(route: Route, autopilot: boolean, stopOn: StopOn): string | null {
  if (!route) return null
  const line = route === 'drawing' ? PICTURE_BUILD.footerDrawing : route === 'part' ? PICTURE_BUILD.footerPart : PICTURE_BUILD.footerChange
  return autopilot && stopOn !== 'never' ? line.replace(/\.$/, PICTURE_BUILD.footerWaits) : line
}

// Feature photos while something is asked: kept in sight with a line and Remove when there are any, never sent.
export function photosWhileAsked(slots: { picture: unknown }[], isAsked: boolean): { shown: boolean; note: string | null } {
  if (!isAsked) return { shown: true, note: null }
  return slots.some((s) => s.picture) ? { shown: true, note: PICTURE_BUILD.photosNotUsed } : { shown: false, note: null }
}
export function photosToSend<T>(features: T[], isAsked: boolean): T[] {
  return isAsked ? [] : features
}

// The combining add-ons (edit_addons): those that start on for this kind of asset show as on, a switch the person turned
// stays as they left it, and whenever the list was shown every one of them is sent, 'off' and {} included, so a default
// the person turned off stays off.
export function addonChoices(defaults: Record<string, EditChoice>, chosen: Record<string, EditChoice>): Record<string, EditChoice> {
  return { ...defaults, ...chosen }
}
export function addonsToSend(known: string[], defaults: Record<string, EditChoice>, chosen: Record<string, EditChoice>, shown: boolean): Record<string, EditChoice> | undefined {
  if (!shown) return undefined
  return Object.fromEntries(Object.entries(addonChoices(defaults, chosen)).filter(([id]) => known.includes(id)))
}

// "Pose for 3D first" redraws a whole picture; a part is drawn standing ready already, so it is neither shown nor sent.
export function poseFirstSent(fromPicture: boolean, category: string, poseFirst: boolean, form: BuildForm | null): boolean {
  return fromPicture && category === 'humanoid' && poseFirst && !(form && drawnAnew(form))
}

// --- the noun line (backend partial.first and partial.noun, the same rule) ------------------------------------------------

const SHORT = new Set(['mr', 'mrs', 'ms', 'dr', 'st', 'no', 'vs', 'jr', 'sr'])
const BARE = '(?:\\d+|two|three|four|five|six|some|several|many|both|with|which|who)\\b'
const PART = '(?:close-?up|photo|picture|drawing|sketch|view|front|back|rear|left|right|top|bottom|upper|lower|side|corner|half|part|piece|section|head|face|bust|body|cab|end)'
const LEAD = new RegExp(`^(?:(?:a|an|the|one|just|only)\\s+)*(?:(?:${PART}[\\s-]+)*${PART}\\s+(?:of|from)\\s+|half\\s+(?=(?:an?|the|my|our|your|his|her|their|its|this|that)\\s))`, 'i')
const OWNER = /^(?:my|our|your|his|her|their|its|this|that)\s+/i
const TAIL = new RegExp(`['\u2019]s?\\s+(?:${PART}\\s+)*${PART}$`, 'i')
const STOP = /\s*[,;:(]|\s(?:with|that|which|who)\s/
const BARE_START = new RegExp(`^${BARE}`, 'i')

// The first sentence: it ends at . ! or ? and a space, except after a short title (Mr, Dr, No) or a single letter.
export function first(text: string | null | undefined): string {
  const t = squash(text ?? '')
  const ends = /[.!?]+\s+/g
  for (let m = ends.exec(t); m; m = ends.exec(t)) {
    const words = t.slice(0, m.index).match(/[A-Za-z0-9]+/g) ?? []
    const word = words[words.length - 1]
    if (word && (SHORT.has(word.toLowerCase()) || /^[A-Za-z]$/.test(word))) continue
    return t.slice(0, m.index)
  }
  return t.replace(/[ .!?]+$/, '')
}

const stripEnd = (s: string) => s.trim().replace(/[ .!?]+$/, '')

// (the noun with its article, the bare noun, the tail) of the first sentence. A part phrase, an owner word and a trailing
// 's head are dropped, repeated until nothing changes, so the noun read from its own noun is the same.
export function noun(text: string | null | undefined): [string, string, string] {
  const head = first(text)
  const cut = STOP.exec(head)
  const tail = cut ? head.slice(cut.index) : ''
  let s = head.slice(0, head.length - tail.length).trim()
  let was: string | null = null
  while (s !== was) {
    was = s
    s = stripEnd(s.replace(LEAD, '').replace(OWNER, '').replace(TAIL, ''))
  }
  const m = /^(a|an|the)\s+(.+)/i.exec(s)
  if (m) return [`${m[1].toLowerCase()} ${m[2]}`, m[2], tail]
  const parts = s.split(/\s+/).filter(Boolean)
  const last = (parts[parts.length - 1] ?? '').toLowerCase()
  if (!s || BARE_START.test(s) || (last.endsWith('s') && !['ss', 'us', 'is'].some((e) => last.endsWith(e)))) return [s, s, tail]
  return [(/^(?:[aeio]|u(?!ni|se|ti))/i.test(s) ? 'an ' : 'a ') + s, s, tail]
}

// The noun line the form shows back, with its article: "the front of a red sports car" reads "a red sports car".
export function nounOf(text: string | null | undefined): string {
  return noun(text)[0].slice(0, WHAT_MAX)
}

// The New asset form's whole thing as sent: the noun read from the description, with its article, until the person
// changes the line; then the line as they left it.
export function nounSent(description: string, edited: boolean, line: string): string {
  return edited ? line : nounOf(description)
}

// The noun line under "What is the whole thing?" says the same as the box until there is something to read: it shows
// once the box has words, or once the person changed the line.
export function nounLineShown(description: string, edited: boolean): boolean {
  return edited || description.trim().length > 0
}

// The New asset form's second question, numbered "2." like "2. Describe it" on the words route: the picture question
// where it is asked with its tiles, else the description box.
export function secondQuestion(startFrom: 'words' | 'picture' | 'model', shape: { part: boolean; drawing?: boolean } | null): 'question' | 'describe' {
  return startFrom === 'picture' && !!(shape?.part || shape?.drawing) ? 'question' : 'describe'
}

// --- the mark on a step 1 version (backend compose.mark, drawn, completed) -----------------------------------------------

export function markOf(v: Version | null | undefined): DrawnMark | null {
  const m = v?.metrics?.drawn
  return m && typeof m === 'object' ? (m as DrawnMark) : null
}
// Drawn from the person's picture (also a variant's copy of such a drawing).
export function isDrawn(v: Version | null | undefined): boolean {
  return !!markOf(v)?.shows
}
// Drawn, and this very version is the drawing.
export function isCompleted(v: Version | null | undefined): boolean {
  const m = markOf(v)
  return !!m?.shows && m.for === v?.id
}

const byIdOf = (asset: Pick<Asset, 'stages'>) => new Map(STAGES.flatMap((s) => versionsOf(asset, s)).map((v) => [v.id, v]))
const time = (v: Version) => Date.parse(v.created_at) || 0

// The newest step 1 version drawn from the person's picture, whatever its status.
export function newestDrawn(asset: Pick<Asset, 'stages'>): Version | undefined {
  const drawn = versionsOf(asset, 'concept').filter(isDrawn)
  return drawn.sort((a, b) => time(a) - time(b))[drawn.length - 1]
}

// The newest answers (backend compose.answers), as Change the answers starts from them: the build of the newest drawn
// version; the other answers from its mark while it is not applied, else from the asset, and from the asset only where
// the person gave them there (movement_set, wears_armour_set): otherwise the asset shows the app's own reading, which
// is left out of what is sent. A mark made for another kind of asset gives nothing.
export type Answers = { build: PictureBuild | null; movement?: string[]; face_matters?: boolean; wears_armour?: boolean }
export function lastAnswers(asset: Asset): Answers {
  const v = newestDrawn(asset)
  const m = markOf(v)
  const fromAsset = (): Answers => ({
    build: null,
    ...(asset.movement_set && asset.movement ? { movement: [...asset.movement] } : {}),
    ...(typeof asset.face_matters === 'boolean' ? { face_matters: asset.face_matters } : {}),
    ...(asset.wears_armour_set && typeof asset.wears_armour === 'boolean' ? { wears_armour: asset.wears_armour } : {}),
  })
  if (!m || (m.category && m.category !== asset.category)) return fromAsset()
  const given = m.answers ?? {}
  if (m.applied) return { ...fromAsset(), build: given.build ?? null }
  return {
    build: given.build ?? null,
    ...(Array.isArray(given.movement) ? { movement: [...given.movement] } : {}),
    ...(typeof given.face_matters === 'boolean' ? { face_matters: given.face_matters } : {}),
    ...(typeof given.wears_armour === 'boolean' ? { wears_armour: given.wears_armour } : {}),
  }
}

// The version whose folder holds the person's picture behind `v`: up through upscales, then parents (backend origin_of).
export function originOf(asset: Pick<Asset, 'stages'>, v: Version | null | undefined): Version | undefined {
  const byId = byIdOf(asset)
  const seen = new Set<string>()
  let cur: Version | undefined = v ?? undefined
  while (cur && !seen.has(cur.id)) {
    seen.add(cur.id)
    if (cur.files?.compose_1 || cur.params?.source === 'upload') return cur
    const next = (cur.params?.upscaled_from as string | undefined) ?? cur.parent_version_id ?? undefined
    cur = next ? byId.get(next) : undefined
  }
  return undefined
}

// The person's own picture a drawing was made from (its stored copy), for the pair and the step 1 panel.
export function yourPicture(asset: Pick<Asset, 'stages'>, v: Version | null | undefined): string | undefined {
  const o = originOf(asset, v)
  return o?.files?.compose_1 ?? (o?.params?.source === 'upload' ? o.files?.image : undefined)
}

// The answers of a drawing, in plain words.
export function answerLines(category: string, mark: DrawnMark | null): string[] {
  const a = mark?.answers
  if (!a) return []
  const b = a.build
  const out = [b?.shows === 'part' ? ANSWER_WORDS.part(category === 'humanoid' ? '' : b.what) : ANSWER_WORDS.whole]
  if (b?.drawing) out.push(ANSWER_WORDS.drawing)
  if (b?.details) out.push(ANSWER_WORDS.details(b.details))
  if (Array.isArray(a.movement) && a.movement.length) out.push(a.movement.includes('none') ? ANSWER_WORDS.noMovement : ANSWER_WORDS.movement(movementLabels(a.movement)))
  if (category === 'humanoid' && a.face_matters === false) out.push(ANSWER_WORDS.faceOff)
  return out
}

// What Change the answers sends: the build (null for the whole thing with nothing asked: the picture used as it is), and
// only the other answers the person gave or changed here, so the asset's own reading is never sent as an answer.
export function answersBody(category: string, form: BuildForm, movement: string[] | null, faceMatters: boolean | null, wearsArmour: boolean | null): Omit<CompleteBody, 'from_version' | 'image'> {
  return {
    build: buildBody(category, form),
    ...(category === 'vehicle' && movement !== null ? { movement } : {}),
    ...(category === 'humanoid' && faceMatters !== null ? { face_matters: faceMatters } : {}),
    ...(wearsArmour !== null ? { wears_armour: wearsArmour } : {}),
  }
}

// The question filled in from the newest answers; "Draw the whole thing" presses Only part of it, with the noun read
// from the description when there is none yet.
export function startingForm(asset: Asset, part: boolean): BuildForm {
  const form = formOf(lastAnswers(asset).build)
  if (!part) return form
  return { ...form, shows: 'part', what: form.what || nounOf(asset.prompt) }
}

// --- redraws ----------------------------------------------------------------------------------------------------------------

// A step 1 drawing on its way (queued or running), drawn from the person's picture or using it as it is.
export function redrawRunning(asset: Pick<Asset, 'stages'>): Version | undefined {
  return versionsOf(asset, 'concept').find((v) => (v.status === 'queued' || v.status === 'running') && !!markOf(v))
}

// A redraw the person stopped: the newest stopped step 1 version, when it was to replace the kept picture.
export function stoppedRedraw(asset: Pick<Asset, 'stages'>): Version | undefined {
  const stopped = stoppedVersions(asset as Asset, 'concept')
  const last = stopped[stopped.length - 1]
  return last && isStopped(last) && markOf(last)?.replaces ? last : undefined
}

// The newest redraw that was to replace `shown` and failed, when none after it was asked: its line goes on the card
// of the picture it left in place, never on another version's card.
export function redrawFailure(asset: Pick<Asset, 'stages'>, shown: Version | null | undefined): Version | undefined {
  if (!shown) return undefined
  const tries = versionsOf(asset, 'concept').filter((v) => markOf(v)?.replaces === shown.id).sort((a, b) => time(a) - time(b))
  const last = tries[tries.length - 1]
  return last && last.status === 'error' ? last : undefined
}

// The later steps that have a finished version: a new step 1 picture sets them aside.
export function laterFinished(asset: Pick<Asset, 'stages'>): StageId[] {
  return STAGES.slice(1).filter((s) => versionsOf(asset, s).some((v) => v.status === 'done'))
}

// The question before a new step 1 picture takes over while later steps are finished; null when nothing is set aside.
export function redrawQuestion(asset: Pick<Asset, 'stages'>, name: (s: StageId) => string, lost: string | null, confirmLabel: string = REDRAW_QUESTION.confirm): { title: string; body: string; confirmLabel: string } | null {
  const later = laterFinished(asset)
  if (!later.length) return null
  const names = later.map(name)
  const list = names.length > 1 ? `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}` : names[0]
  return { title: REDRAW_QUESTION.title, body: REDRAW_QUESTION.body(list, lost), confirmLabel }
}

// A Resume that would bring back a stopped redraw (Resume of step 1, or of a build stopped at step 1) asks the same.
export function resumeBringsRedraw(asset: Pick<Asset, 'stages'>, stage: StageId | null): boolean {
  return stage === 'concept' && !!stoppedRedraw(asset)
}

// "Draw the whole thing" beside a failed "all of it in the picture" check of the person's own picture, where a part is
// offered: it opens the question with Only part of it pressed, on the same picture.
export function drawWholeOffered(cat: Category | null | undefined, look: string, v: Version | null | undefined): boolean {
  if (!v || v.stage !== 'concept' || v.status !== 'done' || v.params?.source !== 'upload' || isDrawn(v)) return false
  const checks = Array.isArray(v.metrics?.checks) ? (v.metrics.checks as { name?: string; id?: string; passed?: boolean; ok?: boolean }[]) : []
  const inFrame = checks.some((c) => (c.name ?? c.id) === 'in_frame' && !(c.passed ?? c.ok ?? false))
  return inFrame && offered(cat, look, 'part')
}
