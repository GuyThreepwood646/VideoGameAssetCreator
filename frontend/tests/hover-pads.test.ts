// Hover pads in place of wheels (backend compose.hover_pass): the step 1 page shows the painter's drawing before the edit and
// the edit's own words, only for a version that got the edit; and the wheels note after step 3 shows under Note on the
// step page and as advice on the finished card, counted against nothing.
import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import type { Asset, Check, Version } from '../src/api'
import { checkSentence, checkSeverity, failingTier, firstFailing, HOVER_BEFORE_LABEL, HOVER_SENT_LABEL, hoverEdit, isNote, looksGood } from '../src/help'
import { attentionItems, verdictLine } from '../src/pipeline/finish'
import { ConceptView } from '../src/pipeline/views/ConceptView'

const read = (p: string) => readFileSync(new URL(p, import.meta.url), 'utf8')
const HOVER_WORDS = 'Change Picture 1: the car is now a hover car that was built without wheels.'

function concept(files: Record<string, string>, metrics: Record<string, unknown>): Version {
  return { id: 'v1', asset_id: 'a1', stage: 'concept', status: 'done', selected: true, parent_version_id: null, created_at: '2026-12-02T00:00:00Z',
    params: { model: 'z_image', seed: 7, prompt: 'A red sports car.' }, files: { image: 'p/a/v1/image.png', ...files },
    metrics: { prompt_final: 'A red sports car.', ...metrics } } as unknown as Version
}
const both = concept({ drawn_whole: 'p/a/v1/drawn_whole.png' }, { hover_edit: { prompt: HOVER_WORDS, prompt_id: 'x', elapsed_seconds: 40 } })
const onlyRecord = concept({}, { hover_edit: { prompt: HOVER_WORDS } })
const onlyPicture = concept({ drawn_whole: 'p/a/v1/drawn_whole.png' }, {})
const neither = concept({}, {})

test('the edit is shown only for a version that has both its record and the drawing before it', () => {
  assert.deepEqual(hoverEdit(both), { prompt: HOVER_WORDS, before: 'p/a/v1/drawn_whole.png' })
  for (const v of [onlyRecord, onlyPicture, neither]) assert.equal(hoverEdit(v), null)
  assert.equal(HOVER_BEFORE_LABEL, 'The drawing before the hover pads')
})

test('the step 1 viewer offers the drawing before the hover pads only then', () => {
  const html = (v: Version) => renderToStaticMarkup(createElement(ConceptView, { version: v }))
  assert.ok(html(both).includes(HOVER_BEFORE_LABEL))
  for (const v of [onlyRecord, onlyPicture, neither]) assert.ok(!html(v).includes(HOVER_BEFORE_LABEL))
  // the before picture is the viewer's second picture, opened by that button
  const src = read('../src/pipeline/views/ConceptView.tsx')
  assert.match(src, /\.\.\.\(before \? \[\{ src: before, label: HOVER_BEFORE_LABEL \}\] : \[\]\)/)
  assert.match(src, /onClick=\{\(\) => setFull\(1\)\}/)
})

test('the edit\'s words follow the words sent to the painter, from the same helper', () => {
  const src = read('../src/pipeline/Brief.tsx')
  assert.match(src, /const hover = hoverEdit\(version\)/)
  assert.match(src, /\{hover\?\.prompt && \(/)
  assert.match(src, /aria-label=\{HOVER_SENT_LABEL\}>\s*\{hover\.prompt\}/)
  assert.equal(HOVER_SENT_LABEL, 'Then the hover pads were put on with')
})

const wheels: Check = { id: 'wheels_left', name: 'wheels_left', passed: false, ok: false, value: 4, limit: 0, tier: 'advice' } as Check
const bad: Check = { id: 'texture_padding', name: 'texture_padding', passed: false, ok: false, value: 2, limit: 8, tier: 'look' } as Check
const good: Check = { id: 'triangle_budget', name: 'triangle_budget', passed: true, ok: true, value: 10, limit: 20 } as Check

test('the wheels row is a note: a plain sentence, a warning, counted against nothing on the step page', () => {
  assert.equal(isNote(wheels), true)
  assert.equal(checkSentence(wheels), 'The app found 4 wheels on this vehicle, which should float.')
  assert.equal(checkSentence({ ...wheels, passed: true, ok: true, value: 0 }), 'No wheels were found on this floating vehicle.')
  assert.equal(checkSeverity(wheels), 'warn')
  assert.equal(firstFailing({ checks: [good, wheels] }), null)
  assert.equal(failingTier({ checks: [good, wheels] }), null)
  assert.equal(looksGood({ checks: [good, wheels] }), true)
})

function asset(mesh: Check[]): Asset {
  const v = { id: 'm1', asset_id: 'a1', stage: 'mesh', status: 'done', selected: true, parent_version_id: null, params: {}, files: {}, metrics: { checks: mesh } }
  return { id: 'a1', name: 'Speedster', category: 'vehicle', platform_target: 'pc', project_id: 'p', stages: { mesh: [v] }, selected: { mesh: 'm1' } } as unknown as Asset
}

test('the finished card lists the wheels row as advice, and it moves no other count', () => {
  const items = attentionItems(asset([good, wheels]))
  assert.deepEqual(items.map((i) => [i.id, i.tier]), [['wheels_left', 'advice']])
  assert.equal(verdictLine(items), 'Ready to use. One note is advice only.')
  // a row that came without a tier is advice all the same
  assert.equal(attentionItems(asset([{ ...wheels, tier: undefined } as Check]))[0].tier, 'advice')
  // beside a real failure, the counts are the failure's alone
  const mixed = attentionItems(asset([bad, wheels]))
  assert.deepEqual(mixed.filter((i) => i.tier !== 'advice').map((i) => i.id), ['texture_padding'])
  // other notes stay off the finished card
  const other: Check = { id: 'paint_even', name: 'paint_even', passed: false, ok: false, value: 'card', limit: null } as Check
  assert.deepEqual(attentionItems(asset([other])), [])
})
