// The review of the new pages at 375 and 768 px (R1 to R12): the answers form brought into view, the required question
// before the fold, 44 px targets at every width that leave info buttons and tick boxes alone, words per kind of asset,
// the picture editor in plain words, whole-picture tap targets, the noun line, one voice, and the form's numbering.
import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import type { Asset, Category, DrawnMark, StageId, Version } from '../src/api'
import { ANSWER_WORDS, DRAWN, modelLabel, NUDGE, PICTURE_BUILD, REDRAW_QUESTION } from '../src/help'
import { nounLineShown, secondQuestion, type BuildForm } from '../src/pictureBuild'
import { PictureBuild } from '../src/components/PictureBuild'
import { DrawnPair } from '../src/pipeline/AutopilotPanel'
import { DrawnPanel } from '../src/pipeline/DrawnPanel'
import { FIRST_CONTROL, revealForm } from '../src/pipeline/drawnRequest'

const read = (p: string) => readFileSync(new URL(p, import.meta.url), 'utf8')
const css = () => read('../src/styles-tech.css').replace(/\/\*[\s\S]*?\*\//g, '')
const complete = { part: ['painted'], change: ['painted'], drawing: [], chips: [{ label: 'Spoiler', text: 'It has a large rear spoiler.' }] }
const cat = (id: string): Category => ({ id, label: id, complete }) as unknown as Category
const form = (f: Partial<BuildForm> = {}): BuildForm => ({ shows: 'whole', what: '', details: '', ...f })
const build = (props: Partial<Parameters<typeof PictureBuild>[0]> = {}) =>
  renderToStaticMarkup(createElement(PictureBuild, { cat: cat('vehicle'), look: 'painted', value: form(), onChange: () => undefined, ...props }))
const mark = (id: string): DrawnMark => ({ for: id, replaces: '', applied: true, answers: { build: { shows: 'part', drawing: false, what: 'a red pickup truck', details: '' } }, shows: 'part', category: 'vehicle' })
const drawing = (id: string): Version =>
  ({ id, asset_id: 'a1', stage: 'concept', parent_version_id: null, status: 'done', params: { source: 'compose' }, files: { compose_1: `p/${id}/compose_1.png`, image: `p/${id}/image.png` }, metrics: { drawn: mark(id) }, job_id: 'j', error: null, created_at: '2026-12-02T10:00:00Z', selected: true }) as unknown as Version
const asset = (v: Version): Asset => {
  const stages = { concept: [v], turnaround: [], mesh: [], prep: [], rig: [], export: [] } as unknown as Asset['stages']
  return { id: 'a1', name: 'Truck', category: 'vehicle', style_preset: 'painted', project_id: 'p', prompt: 'a red pickup truck', stages, selected: { concept: v.id } as Partial<Record<StageId, string>> } as unknown as Asset
}

// R1
test('Change the answers brings its form into view and focuses its first control; Edit this drawing does the same', () => {
  const calls: string[] = []
  const el = (name: string) => ({ focus: (o?: FocusOptions) => calls.push(`focus ${name} ${o?.preventScroll}`) })
  const root = (found: Record<string, string>) => ({
    scrollIntoView: (o: ScrollIntoViewOptions) => calls.push(`scroll ${o.block} ${o.behavior}`),
    querySelector: (sel: string) => (found[sel] ? el(found[sel]) : null),
  })
  assert.ok(revealForm(root({ [FIRST_CONTROL[0]]: 'pressed tile', [FIRST_CONTROL[1]]: 'box' }), false))
  assert.deepEqual(calls, ['scroll start smooth', 'focus pressed tile true'])
  calls.length = 0
  revealForm(root({ [FIRST_CONTROL[1]]: 'box' }), true)
  assert.deepEqual(calls, ['scroll start auto', 'focus box true'], 'no tiles: the first field; Reduce Motion jumps')
  assert.match(FIRST_CONTROL[1], /button:not\(\[disabled\]\):not\(\.info-btn\)/)
  assert.equal(revealForm(null, false), null)
  const panel = read('../src/pipeline/DrawnPanel.tsx')
  assert.match(panel, /useEffect\(\(\) => \{\s*revealForm\(ref\.current, [^\n]*\)\s*\}, \[\]\)/)
  assert.match(panel, /<div className="drawn-answers" ref=\{ref\}>/)
  // Edit this drawing opens Change something with a focus request; that panel scrolls itself up and focuses its box.
  const step = read('../src/pipeline/StagePanel.tsx')
  assert.match(step, /const editDrawing = \(v: Version\) => \{\s*setActiveId\(v\.id\)\s*setChangeOpen\(true\)\s*setToolFocus\(\{ params: \{\}, nonce: Date\.now\(\) \}\)/)
  assert.match(step, /panelRef\.current\?\.scrollIntoView\([^)]*\)\s*describeRef\.current\?\.focus\(/)
})

// R2
test('a vehicle part: the required "What is the whole thing?" comes right under the tiles, before the fold', () => {
  const html = build({ value: form({ shows: 'part' }), what: 'outside', whatField: createElement('span', null, 'THE-BOX') })
  assert.ok(html.indexOf('THE-BOX') > html.indexOf(PICTURE_BUILD.part), 'after the tiles')
  assert.ok(html.indexOf('THE-BOX') < html.indexOf(PICTURE_BUILD.fold), 'before the fold')
  assert.ok(!build({ what: 'outside', whatField: createElement('span', null, 'THE-BOX') }).includes('THE-BOX'), 'not for the whole thing')
  const page = read('../src/pages/ProjectPage.tsx')
  const call = /<PictureBuild\b[\s\S]*?\n {8}\/>/.exec(page)?.[0] ?? ''
  assert.match(call, /whatField=\{[\s\S]*PICTURE_BUILD\.whatLabel\} \(required\)/)
  assert.equal(page.split('PICTURE_BUILD.whatLabel} (required)').length - 1, 1, 'asked once, inside the question')
})

// R3
test('the 44 px rule leaves info buttons and tick boxes their own size; an info button gets a 44 px tap area', () => {
  const c = css()
  assert.match(c, /\.picture-build button:not\(\.info-btn\),/)
  assert.match(c, /\.drawn-panel button:not\(\.info-btn\),/)
  assert.match(c, /\.picture-build input:not\(\[type='checkbox'\]\):not\(\[type='radio'\]\),/)
  assert.doesNotMatch(c, /\.picture-build button,/)
  assert.doesNotMatch(c, /\.picture-build input,/)
  assert.match(c, /\.picture-build \.info-btn::after,\s*\.drawn-panel \.info-btn::after \{[^}]*width: 44px;[^}]*height: 44px;/)
})

// R4
test('the new targets are 44 px at every width, not only under 700 px or with a coarse pointer', () => {
  const c = css()
  const at = c.indexOf('.picture-build button:not(.info-btn)')
  assert.ok(at > 0)
  const before = c.slice(0, at)
  assert.equal((before.match(/\{/g) ?? []).length, (before.match(/\}/g) ?? []).length, 'the rule is at the top level, in no @media')
  const rule = c.slice(at, c.indexOf('}', at))
  for (const sel of ['.drawn-actions button', '.guide-action-col:has(.drawn-actions) > button', '.draw-whole-offer button', '.feature-photos-unused button']) assert.ok(rule.includes(sel), sel)
  assert.match(rule, /min-height: 44px;/)
})

// R5
test('the details example fits the kind of asset: people wear things, vehicles have them', () => {
  assert.match(PICTURE_BUILD.detailsPlaceholder('humanoid'), /They wear /)
  assert.match(PICTURE_BUILD.detailsPlaceholder('vehicle'), /spoiler/)
  assert.doesNotMatch(PICTURE_BUILD.detailsPlaceholder('prop'), /spoiler|They wear/)
  // the box is inside the closed fold, so the page's own code is read: the example follows the asset's kind
  assert.match(read('../src/components/PictureBuild.tsx'), /placeholder=\{PICTURE_BUILD\.detailsPlaceholder\(cat\.id\)\}/)
})

// R6
test('a drawing by the picture editor says so in plain words, with no model name', () => {
  assert.equal(modelLabel('qwen_edit'), 'the picture editor')
})

// R7
test('the pair and the panel thumbnail are each one tap target with a corner icon, not a button over the face', () => {
  const v = drawing('d1')
  const a = asset(v)
  for (const html of [
    renderToStaticMarkup(createElement(DrawnPair, { asset: a, version: v })),
    renderToStaticMarkup(createElement(DrawnPanel, { asset: a, cat: cat('vehicle'), version: v, busy: false, answersOpen: false, part: false, onAnswersOpen: () => undefined, onRedraw: () => undefined, onSend: () => undefined, onEdit: () => undefined, onAsItIs: () => undefined })),
  ]) {
    assert.ok(!html.includes('zoom-btn'), 'no corner button')
    assert.match(html, /<button type="button" class="picture-tap [^"]*"[^>]*aria-label="See your picture full size"[^>]*data-no-zoom="[^"]*"><img src="[^"]*compose_1\.png" alt="Your picture"\/><svg class="picture-tap-icon"/)
  }
})

// R8
test('the noun line shows once the box has words, and reads in plain words', () => {
  assert.equal(nounLineShown('', false), false)
  assert.equal(nounLineShown('   ', false), false)
  assert.equal(nounLineShown('the front of a red pickup truck', false), true)
  assert.equal(nounLineShown('', true), true, 'a line the person changed stays')
  assert.equal(PICTURE_BUILD.nounLine, 'Step 1 draws all of:')
  assert.match(read('../src/pages/ProjectPage.tsx'), /\{nounLineShown\(prompt, nounEdited\) && \(\s*<NounLine/)
})

// R9
test('the panel line names the whole thing after "part of"', () => {
  assert.equal(ANSWER_WORDS.part('a red pickup truck'), 'Your picture shows only part of a red pickup truck.')
  assert.equal(ANSWER_WORDS.part(''), 'Your picture shows only part of it.')
})

// R10
test('the new words speak of buttons as chosen, and in one voice: step 1 draws, never we draw', () => {
  assert.match(PICTURE_BUILD.movesOnPartHint, /^Choose Hover only when /)
  assert.doesNotMatch(PICTURE_BUILD.movesOnPartHint, /tick/i)
  const strings: string[] = []
  const take = (x: unknown) => {
    if (typeof x === 'string') strings.push(x)
    else if (typeof x === 'function') strings.push(String((x as (...a: string[]) => unknown)('a car', 'a car')))
  }
  for (const group of [PICTURE_BUILD, NUDGE, DRAWN, REDRAW_QUESTION, ANSWER_WORDS]) Object.values(group).forEach(take)
  for (const s of strings) assert.doesNotMatch(s, /\bwe\b/i, s)
  assert.match(PICTURE_BUILD.pictureHint, /step 1 draws the rest\.$/)
})

// R11
test('the whole thing names feature photos only on the New asset form, which has them', () => {
  assert.ok(build().includes(PICTURE_BUILD.wholeHint))
  assert.ok(!build().includes('feature photos'))
  assert.ok(build({ photos: true }).includes(PICTURE_BUILD.wholeHintPhotos))
  assert.doesNotMatch(read('../src/pipeline/DrawnPanel.tsx'), /<PictureBuild[^>]*\bphotos\b/)
  assert.match(/<PictureBuild\b[\s\S]*?\n {8}\/>/.exec(read('../src/pages/ProjectPage.tsx'))?.[0] ?? '', /\n {10}photos\n/)
})

// R12
test('the picture route numbers its new question 2, as the words route numbers its description', () => {
  assert.equal(secondQuestion('picture', { part: true }), 'question')
  assert.equal(secondQuestion('picture', { part: false }), 'describe')
  assert.equal(secondQuestion('picture', null), 'describe')
  assert.equal(secondQuestion('model', null), 'describe')
  assert.ok(build({ number: '2. ' }).includes(`2. ${PICTURE_BUILD.heading}`))
  const page = read('../src/pages/ProjectPage.tsx')
  assert.match(page, /number=\{second === 'question' \? '2\. ' : ''\}/)
  assert.match(page, /label=\{`\$\{second === 'describe' \? '2\. ' : ''\}\$\{fromModel \? 'Describe your model \(optional\)'/)
})
