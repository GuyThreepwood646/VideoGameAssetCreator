// A step 1 picture drawn from the person's picture, after it is made: the stop card and the error card of the automatic
// build, the one redraw function with its question, the delete guards, the failed line, the pair on a phone, the kept
// version while paused, and where each button leads. F7 to F9, F11 to F13 and F15 of the design's frontend list.
import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { MemoryRouter } from 'react-router'
import type { Asset, AutopilotState, DrawnMark, Job, StageId, Version } from '../src/api'
import { DRAWN, REDRAW_QUESTION } from '../src/help'
import { laterFinished, redrawFailure, redrawQuestion, redrawRunning, resumeBringsRedraw, stoppedRedraw } from '../src/pictureBuild'
import { AutopilotCard, drawnCard, type AutopilotActions } from '../src/pipeline/AutopilotPanel'
import { readDrawnRequest } from '../src/pipeline/drawnRequest'

const read = (p: string) => readFileSync(new URL(p, import.meta.url), 'utf8')
const BUILD = { shows: 'part' as const, drawing: false, what: 'a red car', details: '' }
const mark = (id: string, extra: Partial<DrawnMark> = {}): DrawnMark => ({ for: id, replaces: '', applied: true, answers: { build: BUILD }, shows: 'part', category: 'vehicle', ...extra })
let clock = 0
function version(id: string, stage: StageId, extra: Partial<Version> & { metrics?: Record<string, unknown> } = {}): Version {
  clock += 1
  return { id, asset_id: 'a1', stage, parent_version_id: null, status: 'done', params: {}, files: {}, metrics: {}, job_id: 'j' + id, error: null, created_at: new Date(Date.UTC(2026, 11, 2, 10, 0, clock)).toISOString(), selected: false, ...extra } as Version
}
const drawing = (id: string, extra: Partial<Version> & { metrics?: Record<string, unknown> } = {}) =>
  version(id, 'concept', { params: { source: 'compose' }, files: { compose_1: `p/${id}/compose_1.png`, image: `p/${id}/image.png` }, metrics: { drawn: mark(id) }, ...extra })
function asset(versions: Version[]): Asset {
  const stages = { concept: [], turnaround: [], mesh: [], prep: [], rig: [], export: [] } as unknown as Asset['stages']
  const selected: Partial<Record<StageId, string>> = {}
  for (const v of versions) {
    stages[v.stage].push(v)
    if (v.selected) selected[v.stage] = v.id
  }
  return { id: 'a1', name: 'Speedster', category: 'vehicle', style_preset: 'painted', platform_target: 'pc_mid', project_id: 'p', prompt: 'a red car', stages, selected } as unknown as Asset
}
const ap = (status: AutopilotState['status'], version_id: string, reason: string, extra: Partial<AutopilotState> = {}): AutopilotState =>
  ({ status, stage: 'concept', job_id: null, version_id, reason, stop_on: 'block', until_stage: 'export', stages_done: [], ...extra }) as AutopilotState
const noop = () => undefined
const actions: AutopilotActions = { start: noop, stop: noop, resume: noop, resumeFrom: noop, startAgain: noop, fixAndContinue: noop, continueAnyway: noop, dismiss: noop, complete: noop, redraw: noop, changeAnswers: noop, editDrawing: noop, useAsIs: noop }
const card = (a: Asset, st: AutopilotState, jobs: Job[] = []) =>
  renderToStaticMarkup(createElement(MemoryRouter, null, createElement(AutopilotCard, { asset: a, stage: 'concept', autopilot: st, jobs, stages: null, estimates: null, busy: false, actions })))
const STOP_PART = 'Step 1 drew the whole thing from your picture. Everything your picture does not show was made up, so compare the two before the 3D steps.'
const BROKEN = 'The drawing made from your picture did not finish. Press Draw it again, or Keep my picture unchanged.'

// F7
test('the stop card after a drawing has the pair and every button its sentence and the muted line name', () => {
  const d = drawing('d1', { selected: true, metrics: { drawn: mark('d1'), checks: [{ name: 'pose_for_3d', passed: false, fix: { op: 'refine', label: 'Redraw it ready for 3D', instruction: 'x' } }] } })
  const a = asset([d])
  const st = ap('paused', 'd1', STOP_PART)
  assert.equal(drawnCard(a, st), 'stop')
  const html = card(a, st)
  for (const label of [DRAWN.continue, DRAWN.again, DRAWN.answers, DRAWN.edit, DRAWN.asItIs, DRAWN.yours, DRAWN.drawn, DRAWN.muted]) assert.ok(html.includes(label), label)
  assert.ok(html.includes('p/d1/compose_1.png') && html.includes('p/d1/image.png'))
  assert.ok(!html.includes('and continue'), 'no fix of the drawing carries on by itself, and the pose question is not asked')
  assert.ok(!html.includes('Continue anyway'))
})

test('the error card of a failed drawing, or of a first one that was only stopped, names the guard\'s buttons and no Start again', () => {
  const failed = drawing('f1', { status: 'error', error: 'the painter went away' })
  const setAside = drawing('s1', { status: 'rejected', error: 'stopped and set aside' })
  for (const v of [failed, setAside]) {
    const a = asset([v])
    const st = ap('error', v.id, BROKEN)
    assert.equal(drawnCard(a, st), 'error', v.id)
    const html = card(a, st)
    for (const label of [DRAWN.again, DRAWN.asItIs, DRAWN.answers, DRAWN.dismiss]) assert.ok(html.includes(label), `${v.id}: ${label}`)
    assert.ok(!html.includes('Start again') && !html.includes('Delete and start again'), v.id)
  }
  // a plain upload that failed keeps today's card
  const upload = version('u1', 'concept', { status: 'error', params: { source: 'upload' } })
  assert.equal(drawnCard(asset([upload]), ap('error', 'u1', 'We could not prepare your picture.')), null)
  assert.ok(card(asset([upload]), ap('error', 'u1', 'x')).includes('Start again'))
})

test('every start of a running or paused build sends its stopping rule and end', () => {
  const page = read('../src/pages/AssetPage.tsx')
  for (const [name, pattern] of [
    ['start', /start: \(body\?: AutopilotBody\) => void apCall\(\(\) => api\.startAutopilot\(aid, body \?\? autopilotKeep\(autopilot\)\)\)/],
    ['resumeFrom', /resumeFrom: [\s\S]{0,80}api\.startAutopilot\(aid, \{ \.\.\.autopilotKeep\(autopilot\), from_stage: from \}\)/],
    ['startAgain', /startAgain: [\s\S]{0,200}api\.startAutopilot\(aid, \{ \.\.\.autopilotKeep\(autopilot\), from_stage: from \}\)/],
    ['fixAndContinue', /fixAndContinue: [\s\S]{0,60}api\.startAutopilot\(aid, \{ \.\.\.autopilotKeep\(autopilot\), fix:/],
    ['continueAnyway', /continueAnyway: [\s\S]{0,200}return api\.startAutopilot\(aid, autopilotKeep\(autopilot\)\)/],
  ] as const) assert.match(page, pattern, name)
  assert.doesNotMatch(page, /startAutopilot\(aid, \{\}\)/)
  assert.match(read('../src/pipeline/StagePanel.tsx'), /api\.startAutopilot\(asset\.id, \{ \.\.\.autopilotKeep\(autopilot\), from_stage: stage,/)
})

// F8
const later = (stage: StageId, status: Version['status'] = 'done') => version(`${stage}1`, stage, { status, parent_version_id: 'd1' })
const name = (s: StageId) => ({ turnaround: 'Check all sides', mesh: 'Build the 3D model', prep: 'Clean up', rig: 'Make it move', export: 'Hand off' } as Record<string, string>)[s] ?? s

test('Draw it again asks first when a later step is finished, and names what is set aside', () => {
  const d = drawing('d1', { selected: true })
  assert.equal(redrawQuestion(asset([d]), name, null), null)
  assert.equal(redrawQuestion(asset([d, later('turnaround', 'error')]), name, null), null, 'a failed later step is not finished')
  const q = redrawQuestion(asset([d, later('turnaround'), later('mesh')]), name, 'The clean-up made again will not have your shape brush edits.')
  assert.equal(q?.title, 'Draw step 1 again?')
  assert.equal(q?.confirmLabel, 'Draw it again')
  assert.match(q!.body, /the steps made from the old one \(Check all sides and Build the 3D model\) are set aside\. They stay in the history\./)
  assert.match(q!.body, /shape brush edits\.$/)
  assert.deepEqual(laterFinished(asset([d, later('mesh')])), ['mesh'])
  // the page's one function asks through this question, for every way of drawing step 1 again
  const page = read('../src/pages/AssetPage.tsx')
  assert.match(page, /const q = redrawQuestion\(asset, stageName, lostByRebuild\(asset, 'concept'\), confirmLabel\)\s*return q \? confirm\.ask\(q\) : true/)
  assert.match(page, /if \(!\(await askRedraw\(confirmLabel\)\)\) return false/)
  for (const fn of ['complete', 'redraw', 'useAsIs']) assert.match(page, new RegExp(`${fn}: \\([^)]*\\) => drawCall\\(`), fn)
  const panel = read('../src/pipeline/StagePanel.tsx')
  assert.match(panel, /if \(stage === 'concept' && pictureKind\(asset, v\) === 'drawn'\) return void redrawFrom\(v\)/, 'Try again of a drawing too')
})

test('a Resume that brings back a stopped redraw asks too, on step 1 and on the card of a build stopped there', () => {
  const kept = drawing('d1', { selected: true })
  const redraw = drawing('d2', { status: 'rejected', error: 'cancelled', stopped: true, metrics: { drawn: mark('d2', { replaces: 'd1', applied: false }) } })
  const a = asset([kept, redraw, later('mesh')])
  assert.equal(stoppedRedraw(a)?.id, 'd2')
  assert.equal(resumeBringsRedraw(a, 'concept'), true)
  assert.equal(resumeBringsRedraw(a, 'mesh'), false)
  assert.equal(resumeBringsRedraw(a, null), false)
  const first = drawing('d3', { status: 'rejected', error: 'cancelled', stopped: true })
  assert.equal(stoppedRedraw(asset([first])), undefined, 'a stopped first drawing replaces nothing')
  assert.equal(REDRAW_QUESTION.resume, 'Resume')
  const page = read('../src/pages/AssetPage.tsx')
  assert.match(page, /const askResume = async \(stage: StageId \| null\): Promise<boolean> => \(asset && resumeBringsRedraw\(asset, stage\) \? askRedraw\(REDRAW_QUESTION\.resume\) : true\)/)
  assert.match(page, /resume: \(\) =>\s*void askResume\(autopilot\?\.stopped_by_user \? autopilotStage\(autopilot\) : null\)\.then/)
  assert.match(page, /const resumeStep = \(s: StageId\) =>\s*void askResume\(s\)\.then/)
})

// F9
test('Delete and start again is never offered on a version holding the person\'s picture, in all three places', () => {
  assert.match(read('../src/pipeline/AutopilotPanel.tsx'), /!stoppedVersions\(asset, apStage\)\.some\(holdsYourPictures\) && \(/)
  const guide = read('../src/pipeline/GuidePanel.tsx')
  assert.match(guide, /!stoppedVersions\(asset, stage\)\.some\(holdsYourPictures\) && \(/)
  assert.match(guide, /!holdsYourPictures\(failed\) && \(/)
  const panel = read('../src/pipeline/StagePanel.tsx')
  assert.match(panel, /if \(gone\.some\(holdsYourPictures\)\) return/)
  assert.match(panel, /const failedRemovable = removable\.filter\(\(v\) => v\.status === 'error' && !holdsYourPictures\(v\)\)/)
})

// F11
test('the failed line belongs to the picture the redraw was to replace, and a redraw on its way shows its bar and Stop', () => {
  const kept = drawing('d1', { selected: true })
  const other = drawing('d0')
  const failed = drawing('d2', { status: 'error', error: 'the painter went away', metrics: { drawn: mark('d2', { replaces: 'd1', applied: false }) } })
  const a = asset([other, kept, failed])
  assert.equal(redrawFailure(a, kept)?.id, 'd2')
  assert.equal(redrawFailure(a, other), undefined, 'not on another version')
  assert.equal(redrawFailure(asset([kept, failed, drawing('d3', { metrics: { drawn: mark('d3', { replaces: 'd1' }) } })]), kept), undefined, 'a newer try since')
  const html = card(a, ap('paused', 'd1', STOP_PART))
  assert.ok(html.includes(DRAWN.redrawFailed))
  assert.ok(!card(asset([{ ...other, selected: true }, { ...kept, selected: false }, failed]), ap('paused', 'd0', STOP_PART)).includes(DRAWN.redrawFailed), 'not on the card of another version')
  // while a new drawing is made: its message and Stop, and the five buttons off
  const running = drawing('d4', { status: 'running', metrics: { drawn: mark('d4', { replaces: 'd1' }) } })
  const b = asset([kept, running])
  assert.equal(redrawRunning(b)?.id, 'd4')
  const job = { id: 'jd4', version_id: 'd4', asset_id: 'a1', status: 'running', progress: 0.4, message: 'drawing the whole thing from your picture' } as Job
  const live = card(b, ap('paused', 'd1', STOP_PART), [job])
  assert.ok(live.includes('drawing the whole thing from your picture'))
  assert.ok(live.includes('Stop'))
  for (const label of [DRAWN.again, DRAWN.answers, DRAWN.edit, DRAWN.asItIs, DRAWN.continue]) {
    assert.match(live, new RegExp(`<button[^>]*disabled=""[^>]*>${label}<`), label)
  }
})

// F12
test('the pair stands in one column under 480 px, and the buttons are 44 px', () => {
  const css = read('../src/styles-tech.css').replace(/\/\*[\s\S]*?\*\//g, '')
  const narrow = /@media \(max-width: 480px\) \{([\s\S]*?)\n\}/.exec(css)
  assert.ok(narrow, 'a rule for windows under 480 px')
  assert.match(narrow![1], /\.redraw-pair \{\s*flex-direction: column;/)
  // the 44 px rule holds at every width (drawn-review R4 checks that it sits in no @media)
  const at = css.indexOf('.picture-build button:not(.info-btn)')
  const rule = css.slice(at, css.indexOf('}', at))
  for (const sel of ['.picture-build button', '.drawn-actions button', '.drawn-panel button']) assert.ok(at > 0 && rule.includes(sel), sel)
  assert.match(rule, /min-height: 44px/)
  assert.doesNotMatch(css, /\.redraw-pair \{[^}]*grid-template-columns/)
})

// F13
test('paused while another drawing was kept: the pair shows the kept one, with its line and the button\'s title', () => {
  const paused = drawing('d1')
  const kept = drawing('d2', { selected: true })
  const a = asset([paused, kept])
  const html = card(a, ap('paused', 'd1', STOP_PART))
  assert.ok(html.includes('p/d2/image.png') && !html.includes('p/d1/image.png'))
  assert.ok(html.includes('Version 2 of this step is the kept one. Continue builds from it.'))
  assert.ok(html.includes('title="Runs the remaining steps from the kept version"'))
})

// F15
test('each button opens or sends what it says, on the card and in the panel', () => {
  const panel = read('../src/pipeline/AutopilotPanel.tsx')
  for (const [label, call] of [['again', 'redraw'], ['answers', 'changeAnswers'], ['edit', 'editDrawing'], ['asItIs', 'useAsIs']]) {
    assert.match(panel, new RegExp(`onClick=\\{\\(\\) => actions\\.${call}\\(pairVersion\\)\\}>\\s*\\{DRAWN\\.${label}\\}`), `card: ${label}`)
  }
  const page = read('../src/pages/AssetPage.tsx')
  assert.match(page, /changeAnswers: \(v: Version, part\?: boolean\) => openDrawn\(part \? 'part' : 'answers', v\)/)
  assert.match(page, /editDrawing: \(v: Version\) => openDrawn\('edit', v\)/)
  assert.match(page, /useAsIs: \(v: Version\) => drawCall\(\{ from_version: v\.id, build: null \}, DRAWN\.asItIs\)/)
  assert.match(page, /redraw: \(v: Version\) => drawCall\(\{ from_version: v\.id \}\)/)
  // on step 1 a request to edit opens Change something on that version; the others open Change the answers
  const step = read('../src/pipeline/StagePanel.tsx')
  assert.match(step, /if \(v && r\.action === 'edit'\) editDrawing\(v\)/)
  assert.match(step, /setAnswersFor\(\{ id: v\.id, part: r\.action === 'part', nonce: r\.nonce \}\)/)
  assert.match(step, /const editDrawing = \(v: Version\) => \{\s*setActiveId\(v\.id\)\s*setChangeOpen\(true\)\s*setToolFocus\(/)
  const drawnPanel = read('../src/pipeline/DrawnPanel.tsx')
  for (const [label, call] of [['again', 'onRedraw'], ['edit', 'onEdit'], ['asItIs', 'onAsItIs']]) {
    assert.match(drawnPanel, new RegExp(`onClick=\\{\\(\\) => ${call}\\(version\\)\\}>\\s*\\{DRAWN\\.${label}\\}`), `panel: ${label}`)
  }
  assert.equal(readDrawnRequest({ drawn: { action: 'edit', version: 'v', nonce: 1 } })?.action, 'edit')
  assert.equal(readDrawnRequest({ openTool: {} }), null)
})
