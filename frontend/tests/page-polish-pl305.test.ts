// PL-305, the page items left after the own-picture steps were reviewed: each drawn action is offered once on a
// screen (the guide card owns them while it shows the drawing), one "The face matters" tick box, the two picture
// choices named differently, and no seed word shown in the picture line.
import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import type { Asset, Category, DrawnMark, StageId, Version } from '../src/api'
import { FaceMattersTick } from '../src/components/FaceMattersTick'
import { DRAWN, PICTURE_CHOICE } from '../src/help'
import { DrawnPanel } from '../src/pipeline/DrawnPanel'

const read = (p: string) => readFileSync(new URL(p, import.meta.url), 'utf8')
const complete = { part: ['painted'], change: ['painted'], drawing: [], chips: [{ label: 'Spoiler', text: 'It has a large rear spoiler.' }] }
const cat = (id: string): Category => ({ id, label: id, complete }) as unknown as Category
const mark = (): DrawnMark => ({ for: 'v1', replaces: '', applied: true, answers: { build: { shows: 'part', drawing: false, what: 'a red pickup truck', details: '' } }, shows: 'part', category: 'vehicle' })
const drawing = (): Version =>
  ({ id: 'v1', asset_id: 'a1', stage: 'concept', parent_version_id: null, status: 'done', params: { source: 'compose' }, files: { compose_1: 'p/v1/compose_1.png', image: 'p/v1/image.png' }, metrics: { drawn: mark() }, job_id: 'j', error: null, created_at: '2026-12-02T10:00:00Z', selected: true }) as unknown as Version
const asset = (category: string, v: Version): Asset => {
  const stages = { concept: [v], turnaround: [], mesh: [], prep: [], rig: [], export: [] } as unknown as Asset['stages']
  return { id: 'a1', name: 'Truck', category, style_preset: 'painted', project_id: 'p', prompt: 'a red pickup truck', stages, selected: { concept: v.id } as Partial<Record<StageId, string>> } as unknown as Asset
}
const panel = (topCard: boolean, category = 'vehicle', answersOpen = false) => {
  const v = drawing()
  return renderToStaticMarkup(
    createElement(DrawnPanel, {
      asset: asset(category, v),
      cat: cat(category),
      version: v,
      busy: false,
      answersOpen,
      part: false,
      onAnswersOpen: () => undefined,
      onRedraw: () => undefined,
      onSend: () => undefined,
      onEdit: () => undefined,
      onAsItIs: () => undefined,
      topCard,
    }),
  )
}
const button = (label: string) => `>${label}</button>`

test('with the guide card showing the drawing, the panel offers none of its four ways again', () => {
  const html = panel(true)
  for (const label of [DRAWN.again, DRAWN.answers, DRAWN.edit, DRAWN.asItIs]) assert.ok(!html.includes(button(label)), `${label} is on the card, not repeated here`)
  assert.ok(html.includes(DRAWN.panel), 'the panel and its picture stay')
})

test('without the guide card (dismissed, or no build), the panel keeps all four ways, so none goes missing', () => {
  const html = panel(false)
  for (const label of [DRAWN.again, DRAWN.answers, DRAWN.edit, DRAWN.asItIs]) assert.ok(html.includes(button(label)), `${label} is offered`)
})

test('with the answers open, the one redraw is their own button, so no second Draw it again sits beside it', () => {
  const html = panel(false, 'vehicle', true)
  assert.ok(!html.includes(button(DRAWN.again)), 'no Draw it again in the row')
  assert.ok(html.includes(DRAWN.answersSend), 'the answers form sends the redraw')
  assert.ok(html.includes(button(DRAWN.edit)), 'Edit this drawing stays')
})

test('the guide card owns the drawing only while the build is active and paused or failed, and the stop card holds every way', () => {
  const step = read('../src/pipeline/StagePanel.tsx')
  assert.match(step, /topCard=\{isAutopilotActive\(autopilot\) && !!drawnCard\(asset, autopilot\)\}/)
  const card = read('../src/pipeline/AutopilotPanel.tsx')
  // The stop card's row and the error card's row hold the same four labels the panel drops.
  for (const label of ['DRAWN.again', 'DRAWN.answers', 'DRAWN.edit', 'DRAWN.asItIs']) assert.ok(card.includes(label), `${label} is on the card`)
})

test('the face tick is one component, and every place that asks "The face matters" uses it', () => {
  const html = renderToStaticMarkup(createElement(FaceMattersTick, { checked: true, onChange: () => undefined }))
  assert.match(html, /class="check-item"/)
  assert.match(html, /The face matters/)
  for (const f of ['../src/pipeline/DrawnPanel.tsx', '../src/pipeline/OwnPictures.tsx', '../src/pages/ProjectPage.tsx']) {
    const src = read(f)
    assert.doesNotMatch(src, />\s*The face matters/,`${f} does not write its own label`)
    assert.match(src, /import \{ FaceMattersTick \} from '[./]+components\/FaceMattersTick'/)
  }
})

test('the two picture choices read as different things, and the help text lives in help.ts', () => {
  assert.equal(PICTURE_CHOICE.addOwn, 'Add my own picture')
  assert.equal(PICTURE_CHOICE.keepAsIs, 'Keep my picture unchanged')
  assert.notEqual(PICTURE_CHOICE.addOwn, PICTURE_CHOICE.keepAsIs)
  assert.equal(DRAWN.asItIs, PICTURE_CHOICE.keepAsIs, 'the card and the panel use the same words')
  assert.ok(PICTURE_CHOICE.addOwnHelp.length > 0 && PICTURE_CHOICE.keepAsIsHelp.length > 0)
  assert.match(read('../src/pipeline/OwnPictures.tsx'), /PICTURE_CHOICE\.addOwn\b/)
  assert.ok(!read('../src/pipeline/OwnPictures.tsx').includes("'Use my own picture'"))
})

test('the picture line names the picture by its number and leaves the word seed to the help', () => {
  const view = read('../src/pipeline/views/ConceptView.tsx')
  assert.match(view, /, Picture \{String\(settingsOf\(version\)\.seed\)\}/)
  assert.ok(!view.includes('picture number'), 'no "picture number" wording')
  assert.ok(!view.includes('(seed)'), 'no "(seed)" text shown')
  assert.match(view, /<Info term="term\.seed" \/>/, 'the seed explanation stays one tap away')
})
