// "What does your picture show?" (pictureBuild.ts): the rules of the question on the New asset form, on step 1 and in
// Change the answers, the noun line, and what is sent. F1 to F6, F10, F14, F16 and F17 of the design's frontend list.
import test from 'node:test'
import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import type { Asset, Category, DrawnMark, Version } from '../src/api'
import { DRAW_IT_AGAIN, PICTURE_BUILD, tryAgainLabel } from '../src/help'
import {
  addChip,
  addonsToSend,
  answersBody,
  asked,
  buildBody,
  buildReady,
  drawWholeOffered,
  footerLine,
  foldSummary,
  formQuestion,
  lastAnswers,
  loneFaceDrawn,
  needsNoun,
  noun,
  nounOf,
  nounSent,
  nudgeLine,
  photosToSend,
  photosWhileAsked,
  poseFirstSent,
  questionShape,
  routeOf,
  startingForm,
  type BuildForm,
} from '../src/pictureBuild'
import { pictureKind } from '../src/pipeline/startOver'
import { PictureBuild } from '../src/components/PictureBuild'

const complete = (part: string[], change: string[], drawing: string[] = []) => ({ part, change, drawing, chips: [{ label: 'Spoiler', text: 'It has a large rear spoiler.' }] })
const cat = (id: string, c: Category['complete'] = complete(['painted'], ['painted'])): Category => ({ id, label: id, complete: c }) as unknown as Category
const vehicle = cat('vehicle')
const humanoid = cat('humanoid')
const form = (f: Partial<BuildForm> = {}): BuildForm => ({ shows: 'whole', what: '', details: '', ...f })

// F1
test('the question shows only for a picture the person has, in a category and look that offer it', () => {
  assert.deepEqual(formQuestion('picture', vehicle, 'painted'), { part: true, change: true, drawing: false })
  assert.equal(formQuestion('words', vehicle, 'painted'), null)
  assert.equal(formQuestion('model', vehicle, 'painted'), null)
  assert.equal(formQuestion('picture', vehicle, 'cel'), null, 'a look that is not listed')
  assert.equal(formQuestion('picture', cat('material', complete(['painted'], ['painted'])), 'painted'), null)
  assert.equal(formQuestion('picture', cat('prop_rigid', null), 'painted'), null)
  assert.equal(formQuestion('picture', cat('vehicle', complete([], [])), 'painted'), null, 'empty lists, as shipped')
  assert.deepEqual(questionShape(cat('vehicle', complete([], ['painted'])), 'painted'), { part: false, change: true, drawing: false })
  const html = (look: string) => renderToStaticMarkup(createElement(PictureBuild, { cat: vehicle, look, value: form(), onChange: () => undefined }))
  assert.ok(html('painted').includes(PICTURE_BUILD.heading))
  assert.equal(html('cel'), '')
})

// F2 and the G1 strings
const G1: [string, string][] = [
  ['a red sports car', 'a red sports car'], ['the front of a red sports car', 'a red sports car'], ['The front half of my car', 'a car'],
  ['half of my car. Make it blue', 'a car'], ["a dog's head", 'a dog'], ['Mr. Whippy ice cream van', 'a Mr. Whippy ice cream van'],
  ['My old Ford pickup', 'an old Ford pickup'], ['two crossed swords', 'two crossed swords'], ['sunglasses', 'sunglasses'],
  ['a pair of boots', 'a pair of boots'], ['the Eiffel Tower', 'the Eiffel Tower'], ['unicorn plush', 'a unicorn plush'], ['umbrella', 'an umbrella'],
  ['a 1967 Ford Mustang 2.0 coupe, deep blue', 'a 1967 Ford Mustang 2.0 coupe'], ['left side of a truck', 'a truck'],
  ['a close-up of the left half of a noodle cart', 'a noodle cart'], ['the cab of a truck', 'a truck'], ['head of a dragon', 'a dragon'], ['bus', 'a bus'],
  ['An orange delivery truck with a crane, three roof lights. It has rust.', 'an orange delivery truck'], ['one corner of a house', 'a house'],
  ['a top hat', 'a top hat'], ['a half-timbered house', 'a half-timbered house'], ['a picture of my dog', 'a dog'], ['a hover truck', 'a hover truck'],
  ['a forest ranger: a hooded cloak', 'a forest ranger'], ['', ''], ['A truck.', 'a truck'], ['half a car', 'a car'], ['half a red sports car', 'a red sports car'],
  ['a photo of half a car', 'a car'], ['half an orange', 'an orange'], ['front view of a car', 'a car'], ['the upper body of a robot', 'a robot'],
  ['A 4x4. Blue.', 'a 4x4'], ['A Model 5. Blue.', 'a Model 5'], ['a blue sports car', 'a blue sports car'], ['red car front', 'a red car front'],
  ['a car cut in half', 'a car cut in half'], ['The picture shows the front of a truck', 'the picture shows the front of a truck'], ["my son's bike", "a son's bike"],
]

test('the noun line reads the 41 strings as the backend does, and reads its own noun the same again', () => {
  assert.equal(G1.length, 41)
  for (const [typed, want] of G1) {
    assert.equal(nounOf(typed), want, typed)
    assert.equal(nounOf(nounOf(typed)), want, `again: ${typed}`)
  }
  assert.deepEqual(noun('the front of a red sports car, two doors'), ['a red sports car', 'red sports car', ', two doors'])
  assert.equal(nounOf('x'.repeat(200)).length, 120)
})

test('a part outside people needs the whole thing named; the read noun is sent with its article, an edited one as edited', () => {
  assert.equal(needsNoun('vehicle', form({ shows: 'part' })), true)
  assert.equal(needsNoun('humanoid', form({ shows: 'part' })), false)
  assert.equal(needsNoun('vehicle', form()), false)
  assert.equal(buildReady('vehicle', form({ shows: 'part', what: '  ' })), false)
  assert.equal(buildReady('vehicle', form({ shows: 'part', what: 'a car' })), true)
  assert.equal(buildReady('humanoid', form({ shows: 'part' })), true)
  const read = nounSent('the front of a red sports car', false, '')
  assert.equal(read, 'a red sports car')
  assert.equal(buildBody('vehicle', form({ shows: 'part', what: read }))?.what, 'a red sports car')
  assert.equal(nounSent('the front of a red sports car', true, 'a red car'), 'a red car')
  assert.equal(nounSent('the front of a red sports car', true, ''), '', 'an emptied line stays empty, and is then required')
  assert.deepEqual(buildBody('humanoid', form({ shows: 'part', what: 'a man' })), { shows: 'part', drawing: false, what: '', details: '' })
  assert.equal(buildBody('vehicle', form({ shows: 'whole', what: 'a car', details: 'It has a roof rack.' }))?.what, '', 'the whole thing sends no noun')
})

// F3
test('photos added before the answer stay in sight with their line and are not sent; none added hides the section', () => {
  const slots = [{ picture: { dataUrl: 'x' } }, { picture: null }]
  assert.deepEqual(photosWhileAsked(slots, true), { shown: true, note: PICTURE_BUILD.photosNotUsed })
  assert.deepEqual(photosToSend(['face'], true), [])
  assert.deepEqual(photosWhileAsked([{ picture: null }], true), { shown: false, note: null })
  assert.deepEqual(photosWhileAsked(slots, false), { shown: true, note: null })
  assert.deepEqual(photosToSend(['face'], false), ['face'])
})

test('Pose for 3D first is sent for the whole thing and never for a part', () => {
  assert.equal(poseFirstSent(true, 'humanoid', true, form()), true)
  assert.equal(poseFirstSent(true, 'humanoid', true, form({ shows: 'part' })), false)
  assert.equal(poseFirstSent(true, 'humanoid', true, null), true)
  assert.equal(poseFirstSent(false, 'humanoid', true, null), false)
})

test('an add-on that starts on is shown on, and turned off it is sent as off; nothing is sent while the list is not shown', () => {
  const known = ['ink', 'grain']
  assert.deepEqual(addonsToSend(known, { ink: 'normal' }, {}, true), { ink: 'normal' })
  assert.deepEqual(addonsToSend(known, { ink: 'normal' }, { ink: 'off' }, true), { ink: 'off' })
  assert.deepEqual(addonsToSend(known, {}, {}, true), {}, 'every switch off is still sent, as {}')
  assert.deepEqual(addonsToSend(known, { gone: 'normal' }, { grain: 'subtle' }, true), { grain: 'subtle' })
  assert.equal(addonsToSend(known, { ink: 'normal' }, {}, false), undefined)
})

// F4
test('a chip adds its sentence once, as text that can be changed, within 400 letters', () => {
  const once = addChip('', 'It has a roof rack.')
  assert.equal(once, 'It has a roof rack.')
  assert.equal(addChip(once, 'It has a roof rack.'), once)
  assert.equal(addChip(once, 'The paint is worn and scratched.'), 'It has a roof rack. The paint is worn and scratched.')
  const long = 'x'.repeat(395)
  assert.equal(addChip(long, 'It has a roof rack.'), long)
})

// F5
test('the closed fold says what was chosen, or what happens with nothing chosen', () => {
  assert.equal(foldSummary(form({ shows: 'part' })), PICTURE_BUILD.foldPartNone)
  assert.equal(foldSummary(form()), PICTURE_BUILD.foldWholeNone)
  assert.equal(foldSummary(form({ details: 'It has a large rear spoiler.' })), 'Added or different: It has a large rear spoiler.')
  assert.equal(foldSummary(form({ details: 'It has a roof rack. The paint is worn.' })), 'Added or different: It has a roof rack, and 1 more.')
  assert.notEqual(foldSummary(form({ details: 'Blue.' })), foldSummary(form({ details: 'Red.' })))
})

// F6
const mark = (id: string, extra: Partial<DrawnMark> = {}): DrawnMark => ({ for: id, replaces: '', applied: true, answers: { build: { shows: 'part', drawing: false, what: 'a car', details: '' } }, shows: 'part', category: 'vehicle', ...extra })
const ver = (id: string, extra: Partial<Version> & { metrics?: Record<string, unknown> } = {}): Version =>
  ({ id, asset_id: 'a', stage: 'concept', status: 'done', selected: false, parent_version_id: null, params: {}, files: {}, metrics: {}, job_id: 'j', error: null, created_at: `2026-12-02T10:00:0${id.length}Z`, ...extra }) as Version
const withVersions = (vs: Version[], extra: Partial<Asset> = {}): Asset => ({ id: 'a', category: 'vehicle', prompt: '', stages: { concept: vs }, selected: {}, ...extra }) as unknown as Asset

test('Try again knows a drawing from the person\'s picture by its mark, also failed, stopped, edited, upscaled and copied', () => {
  const drawing = ver('d', { params: { source: 'compose' }, metrics: { drawn: mark('d') } })
  const failed = ver('f', { status: 'error', params: { source: 'compose' }, metrics: { drawn: mark('f') } })
  const stopped = ver('s', { status: 'rejected', error: 'cancelled', stopped: true, params: { source: 'compose' }, metrics: { drawn: mark('s') } })
  const edited = ver('e', { parent_version_id: 'd', params: { source: 'compose_edit', instruction: 'blue' } })
  const bigger = ver('u', { params: { source: 'upload', upscaled_from: 'e' } })
  const copy = ver('c', { params: { source: 'compose', copied_from_version: 'x' }, metrics: { drawn: mark('x') } })
  const copyOfEdit = ver('ce', { params: { source: 'compose_edit', copied_from_version: 'e' }, metrics: { drawn: mark('d') } })
  const asset = withVersions([drawing, failed, stopped, edited, bigger, copy, copyOfEdit])
  for (const v of [drawing, failed, stopped, edited, bigger, copy, copyOfEdit]) assert.equal(pictureKind(asset, v), 'drawn', v.id)
  // a combine without a mark, and a picture used as it is (a mark with no `shows`), are not drawings
  const combined = ver('k', { params: { source: 'compose' } })
  const asItIs = ver('i', { params: { source: 'upload' }, metrics: { drawn: { for: 'i', replaces: 'd', applied: true, answers: { build: null } } } })
  const plain = withVersions([combined, asItIs])
  assert.equal(pictureKind(plain, combined), 'combined')
  assert.equal(pictureKind(plain, asItIs), 'own')
  assert.equal(tryAgainLabel('concept', { picture: 'drawn', count: 2 }), DRAW_IT_AGAIN)
  assert.equal(DRAW_IT_AGAIN, 'Draw it again')
})

// F10
test('Change the answers starts from the newest mark, and from the asset only what the person gave there', () => {
  const build = { shows: 'part' as const, drawing: false, what: 'a red car', details: 'It has a roof rack.' }
  const older = ver('o', { metrics: { drawn: mark('o', { answers: { build: { ...build, what: 'a bus' } } }) } })
  const newer = ver('nn', { status: 'error', metrics: { drawn: mark('nn', { applied: false, answers: { build, movement: ['hover'], face_matters: false, wears_armour: true } }) } })
  const asItIs = ver('nnn', { params: { source: 'upload' }, metrics: { drawn: { for: 'nnn', replaces: 'nn', applied: true, answers: { build: null } } } })
  const asset = withVersions([older, newer, asItIs], { build: { shows: 'whole', drawing: false, what: '', details: 'From the asset.' }, movement: ['wheels'], movement_set: true })
  assert.deepEqual(lastAnswers(asset), { build, movement: ['hover'], face_matters: false, wears_armour: true }, 'a failed drawing and Keep my picture unchanged after it')
  // applied: the other answers come from the asset, the movement only when the person set it there
  const applied = withVersions([ver('p', { metrics: { drawn: mark('p', { answers: { build, movement: ['hover'] } }) } })], { movement: ['wheels'], movement_set: false, wears_armour: true, wears_armour_set: false, face_matters: true })
  assert.deepEqual(lastAnswers(applied), { build, face_matters: true })
  const set = { ...applied, movement_set: true, wears_armour_set: true } as Asset
  assert.deepEqual(lastAnswers(set), { build, movement: ['wheels'], face_matters: true, wears_armour: true })
  // never asset.build, and nothing from a mark made for another kind of asset
  assert.equal(lastAnswers(withVersions([], { build })).build, null)
  assert.equal(lastAnswers(withVersions([ver('q', { metrics: { drawn: mark('q', { category: 'humanoid' }) } })])).build, null)
})

test('the whole thing with nothing asked is sent as null from Change the answers; untouched answers are left out', () => {
  assert.deepEqual(answersBody('vehicle', form(), null, null, null), { build: null })
  assert.deepEqual(answersBody('vehicle', form({ shows: 'part', what: 'a car' }), ['hover'], null, null), { build: { shows: 'part', drawing: false, what: 'a car', details: '' }, movement: ['hover'] })
  assert.deepEqual(answersBody('humanoid', form({ shows: 'part' }), ['hover'], false, true), { build: { shows: 'part', drawing: false, what: '', details: '' }, face_matters: false, wears_armour: true })
  // Draw the whole thing presses Only part of it, with the noun read from the description
  assert.deepEqual(startingForm(withVersions([], { prompt: 'the front of a red sports car' }), true), { shows: 'part', what: 'a red sports car', details: '' })
})

// F14
test('the whole thing: something is asked only by the details, and a ticked movement never starts a drawing', () => {
  assert.equal(asked(form()), false)
  assert.equal(asked(form({ details: '   ' })), false)
  assert.equal(buildBody('vehicle', form()), null)
  assert.deepEqual(buildBody('vehicle', form({ details: ' It has a roof rack. ' })), { shows: 'whole', drawing: false, what: '', details: 'It has a roof rack.' })
  assert.equal(routeOf(form({ details: 'x' })), 'change')
  assert.equal(routeOf(form({ shows: 'part' })), 'part')
  assert.equal(routeOf(form()), null)
  // the details box shows for the whole thing only where this look changes pictures
  const html = (c: Category) => renderToStaticMarkup(createElement(PictureBuild, { cat: c, look: 'painted', value: form(), onChange: () => undefined }))
  assert.ok(html(vehicle).includes(PICTURE_BUILD.fold))
  assert.ok(!html(cat('vehicle', complete(['painted'], []))).includes(PICTURE_BUILD.fold))
  assert.ok(html(cat('vehicle', complete([], ['painted']))).includes(PICTURE_BUILD.fold))
})

// F16
test('Draw the whole thing is offered beside a failed in_frame of the person\'s own picture, only where a part is offered', () => {
  const checks = (passed: boolean) => [{ name: 'in_frame', passed }]
  const upload = ver('up', { params: { source: 'upload' }, metrics: { checks: checks(false) } })
  assert.equal(drawWholeOffered(vehicle, 'painted', upload), true)
  assert.equal(drawWholeOffered(vehicle, 'cel', upload), false)
  assert.equal(drawWholeOffered(cat('vehicle', complete([], ['painted'])), 'painted', upload), false)
  assert.equal(drawWholeOffered(vehicle, 'painted', ver('ok', { params: { source: 'upload' }, metrics: { checks: checks(true) } })), false)
  assert.equal(drawWholeOffered(vehicle, 'painted', ver('pt', { metrics: { checks: checks(false) } })), false, 'a painted picture')
})

// F17
test('the footer says the build waits only when the run will stop', () => {
  assert.equal(footerLine('part', true, 'block'), 'Next: step 1 draws the whole thing, then waits for you to look at it.')
  assert.equal(footerLine('change', true, 'warn'), 'Next: step 1 changes your picture as you asked, then waits for you to look at it.')
  assert.equal(footerLine('part', true, 'never'), PICTURE_BUILD.footerPart)
  assert.equal(footerLine('part', false, 'block'), PICTURE_BUILD.footerPart)
  assert.equal(footerLine(null, true, 'block'), null)
  // the lone face photo of a person is drawn whole where people offer a part
  assert.equal(loneFaceDrawn(humanoid, 'painted', false, [{ role: 'face' }]), true)
  assert.equal(loneFaceDrawn(humanoid, 'cel', false, [{ role: 'face' }]), false)
  assert.equal(loneFaceDrawn(humanoid, 'painted', false, [{ role: 'face' }, { role: 'body' }]), false)
})

test('the nudge shows for people only while The whole thing is chosen', () => {
  assert.match(nudgeLine('humanoid', form(), 'chest') ?? '', /stops at the chest/)
  assert.equal(nudgeLine('humanoid', form({ shows: 'part' }), 'chest'), null)
  assert.equal(nudgeLine('humanoid', form(), 'whole'), null)
  assert.equal(nudgeLine('humanoid', form(), null), null)
  assert.equal(nudgeLine('vehicle', form(), 'face'), null)
})

// P2: a rough or uncoloured drawing
test('the drawing tick shows only where the look offers drawings, and a drawing is sent and asked like a part', () => {
  const sketchy = cat('vehicle', complete([], [], ['painted']))
  assert.deepEqual(questionShape(sketchy, 'painted'), { part: false, change: false, drawing: true })
  assert.equal(questionShape(sketchy, 'cel'), null)
  const html = (c: Category, f: BuildForm) => renderToStaticMarkup(createElement(PictureBuild, { cat: c, look: 'painted', value: f, onChange: () => undefined }))
  assert.ok(html(sketchy, form()).includes(PICTURE_BUILD.drawing))
  assert.ok(!html(sketchy, form()).includes(PICTURE_BUILD.part), 'no part tile where only drawings are offered')
  assert.ok(!html(vehicle, form()).includes(PICTURE_BUILD.drawing), 'no tick where drawings are not offered')
  assert.ok(html(sketchy, form({ drawing: true })).includes(PICTURE_BUILD.drawingBelow.split("'")[0]))
  const d = form({ drawing: true })
  assert.ok(asked(d) && needsNoun('vehicle', d) && !needsNoun('humanoid', d))
  assert.ok(!buildReady('vehicle', d) && buildReady('vehicle', { ...d, what: 'a red bus' }))
  assert.deepEqual(buildBody('vehicle', { ...d, what: ' a red  bus ' }), { shows: 'whole', drawing: true, what: 'a red bus', details: '' })
  assert.deepEqual(buildBody('humanoid', form({ shows: 'part', drawing: true, what: 'x' })), { shows: 'part', drawing: true, what: '', details: '' })
  assert.equal(buildBody('vehicle', form()), null, "the whole thing with nothing asked stays today's route")
  assert.equal(routeOf(d), 'drawing')
  assert.equal(footerLine('drawing', false, 'never'), PICTURE_BUILD.footerDrawing)
  assert.equal(poseFirstSent(true, 'humanoid', true, d), false, 'a drawing is drawn standing ready already')
})
