// The mock backend's side of a drawing from the person's picture (mock/drawn.ts), which the pages are checked against:
// the answers refused as the backend refuses them, the mark, the newest answers, what a finished drawing does to the
// asset and its later steps (F8), and a stopped redraw left alone by a Resume that names no step.
import test from 'node:test'
import assert from 'node:assert/strict'
import type { Asset, StageId, Version } from '../src/api'
import { afterDrawing, applyAnswers, asideStoppedRedraw, cleanBuild, HttpError, markFor, MSG, newestAnswers, refuse, SET_ASIDE_ERROR, stopReason } from '../src/mock/drawn'
import { categories } from '../src/mock/data'
import { isCompleted, isDrawn, markOf } from '../src/pictureBuild'

let clock = 0
const v = (id: string, stage: StageId, extra: Partial<Version> & { metrics?: Record<string, unknown> } = {}): Version => {
  clock += 1
  return { id, asset_id: 'a1', stage, parent_version_id: null, status: 'done', params: {}, files: {}, metrics: {}, job_id: 'j' + id, error: null, created_at: new Date(Date.UTC(2026, 11, 2, 9, 0, clock)).toISOString(), selected: false, ...extra } as Version
}
function asset(versions: Version[], extra: Partial<Asset> = {}): Asset {
  const stages = { concept: [], turnaround: [], mesh: [], prep: [], rig: [], export: [] } as unknown as Asset['stages']
  const selected: Partial<Record<StageId, string>> = {}
  for (const x of versions) {
    stages[x.stage].push(x)
    if (x.selected) selected[x.stage] = x.id
  }
  return { id: 'a1', category: 'vehicle', style_preset: 'painted', prompt: '', movement: [], stages, selected, ...extra } as unknown as Asset
}
const refused = (fn: () => unknown, status: number, message: string) =>
  assert.throws(fn, (e: unknown) => e instanceof HttpError && e.status === status && e.message === message)
const PART = { shows: 'part' as const, drawing: false, what: 'a red car', details: '' }

test('the mock fills the look lists of people and vehicles, so the pages can be seen', () => {
  for (const id of ['humanoid', 'vehicle']) {
    const c = categories.find((x) => x.id === id)!.complete!
    assert.deepEqual(c.part, ['painted', 'realistic_pbr'])
    assert.deepEqual(c.change, id === 'humanoid' ? ['painted', 'realistic_pbr'] : [])  // a whole vehicle keeps today's route
    assert.ok(c.chips.length > 0)
  }
})

test('the answers are checked as the backend checks them', () => {
  const meta = { category: 'vehicle', style_preset: 'painted', prompt: 'the front of a red sports car' }
  assert.equal(cleanBuild(meta, null), null)
  assert.equal(cleanBuild(meta, { shows: 'whole', details: '  ' }), null)
  assert.deepEqual(cleanBuild(meta, { shows: 'part', what: '', details: '' }), { shows: 'part', drawing: false, what: 'a red sports car', details: '' })
  refused(() => cleanBuild(meta, { shows: 'part', gear: 'replace' }), 400, MSG.unknown)
  refused(() => cleanBuild({ ...meta, style_preset: 'cel' }, { shows: 'part' }), 400, MSG.notPart('Clean cartoon'))
  refused(() => cleanBuild({ ...meta, prompt: '' }, { shows: 'part', what: ' ' }), 400, MSG.noNoun)
  refused(() => cleanBuild(meta, { shows: 'part', drawing: true }), 400, MSG.notDrawing('Painted fantasy'))
  refused(() => cleanBuild({ ...meta, category: 'material' }, { shows: 'part' }), 400, MSG.material)
  refused(() => cleanBuild(meta, { shows: 'whole', details: 'x'.repeat(401) }), 400, MSG.detailsLong)
})

test('the mark is written at the start; a picture used as it is has one without shows', () => {
  const d = v('d1', 'concept')
  const m = markFor(d, 'vehicle', 'k1', { build: PART, movement: ['hover'] })
  d.metrics = { drawn: m }
  assert.equal(isCompleted(d), true)
  assert.deepEqual({ for: m.for, replaces: m.replaces, applied: m.applied, shows: m.shows, category: m.category }, { for: 'd1', replaces: 'k1', applied: false, shows: 'part', category: 'vehicle' })
  const same = v('s1', 'concept', { metrics: { drawn: markFor(v('x', 'concept'), 'vehicle', '', { build: null }) } })
  assert.equal(isDrawn(same), false)
  assert.equal(stopReason(d), MSG.stopPart)
})

test('a drawing that finished well takes over step 1, sets every later step aside and puts its answers on the asset', () => {
  const kept = v('k1', 'concept', { selected: true, params: { source: 'upload' }, files: { image: 'k.png' } })
  const turn = v('t1', 'turnaround', { selected: true, parent_version_id: 'k1' })
  const mesh = v('m1', 'mesh', { status: 'rejected', error: 'cancelled', stopped: true, parent_version_id: 't1' })
  const d = v('d1', 'concept', { files: { compose_1: 'c.png' } })
  d.metrics = { drawn: markFor(d, 'vehicle', 'k1', { build: PART, movement: ['hover'], face_matters: null, wears_armour: null }) }
  const a = asset([kept, turn, mesh, d])
  assert.equal(afterDrawing(a, d), 'k1')
  assert.equal(a.selected.concept, 'd1')
  assert.equal(kept.status, 'rejected', 'an upload it replaced')
  assert.deepEqual([turn.status, turn.selected, a.selected.turnaround], ['rejected', false, undefined])
  assert.deepEqual([mesh.stopped, mesh.error], [false, SET_ASIDE_ERROR])
  assert.deepEqual(a.build, PART)
  assert.deepEqual(a.movement, ['hover'])
  assert.equal(a.prompt, 'a red car')
  assert.equal(markOf(d)?.applied, true)
  assert.equal(applyAnswers(a, d), false, 'twice changes nothing')
  // an older drawing it replaces stays done, so Keep brings it back
  const d2 = v('d2', 'concept', { files: { compose_1: 'c.png' } })
  d2.metrics = { drawn: markFor(d2, 'vehicle', 'd1', { build: { ...PART, details: 'It has a roof rack.' } }) }
  a.stages.concept!.push(d2)
  afterDrawing(a, d2)
  assert.equal(d.status, 'done')
  assert.equal(a.build?.details, 'It has a roof rack.')
})

test('the newest answers come from the newest drawn version, failed or not, and from the asset once applied', () => {
  const ok = v('d1', 'concept')
  ok.metrics = { drawn: markFor(ok, 'vehicle', '', { build: PART, movement: ['hover'] }, true) }
  const failed = v('d2', 'concept', { status: 'error', params: { edit_addons: { ink: 'off' } } })
  failed.metrics = { drawn: markFor(failed, 'vehicle', 'd1', { build: { ...PART, what: 'a bus' }, movement: ['wheels'] }) }
  const a = asset([ok, failed], { movement: ['tracks'] })
  assert.deepEqual(newestAnswers(a), { build: { ...PART, what: 'a bus' }, movement: ['wheels'], face_matters: null, wears_armour: null, edit_addons: { ink: 'off' } })
  const applied = asset([ok], { movement: ['tracks'], face_matters: true })
  assert.deepEqual(newestAnswers(applied)?.movement, ['tracks'])
  assert.equal(newestAnswers(asset([ok], { category: 'humanoid' })), null, 'made for another kind of asset')
})

test('the refusals: a running build, and a drawing on its way', () => {
  refused(() => refuse(asset([]), 'running'), 409, MSG.buildRunning)
  const d = v('d1', 'concept', { status: 'running' })
  d.metrics = { drawn: markFor(d, 'vehicle', '', { build: PART }) }
  refused(() => refuse(asset([d]), 'paused'), 409, MSG.drawingNow)
  refuse(asset([]), 'paused')
})

test('a stopped redraw is set aside by a Resume that names no step; a stopped first drawing is not', () => {
  const kept = v('d1', 'concept', { selected: true })
  const redraw = v('d2', 'concept', { status: 'rejected', error: 'cancelled', stopped: true })
  redraw.metrics = { drawn: markFor(redraw, 'vehicle', 'd1', { build: PART }) }
  const a = asset([kept, redraw])
  assert.deepEqual(asideStoppedRedraw(a).map((x) => x.id), ['d2'])
  assert.deepEqual([redraw.stopped, redraw.error], [false, SET_ASIDE_ERROR])
  const first = v('d3', 'concept', { status: 'rejected', error: 'cancelled', stopped: true })
  first.metrics = { drawn: markFor(first, 'vehicle', '', { build: PART }) }
  assert.deepEqual(asideStoppedRedraw(asset([first])), [])
  assert.equal(first.stopped, true)
})

test('a drawing is checked and marked as the backend does, once its look is listed', () => {
  const c = categories.find((x) => x.id === 'vehicle')!.complete!
  const saved = [...c.drawing]
  try {
    const meta = { category: 'vehicle', style_preset: 'painted', prompt: 'a sketch of a red bus' }
    c.drawing = ['painted']
    assert.deepEqual(cleanBuild(meta, { shows: 'whole', drawing: true }), { shows: 'whole', drawing: true, what: 'a red bus', details: '' })
    assert.deepEqual(cleanBuild(meta, { shows: 'part', drawing: true }), { shows: 'part', drawing: true, what: 'a red bus', details: '' })
    refused(() => cleanBuild({ ...meta, style_preset: 'cel' }, { shows: 'whole', drawing: true }), 400, MSG.notDrawing('Clean cartoon'))
    const d = v('d1', 'concept')
    d.metrics = { drawn: markFor(d, 'vehicle', '', { build: { shows: 'whole', drawing: true, what: 'a red bus', details: '' } }) }
    assert.equal((d.metrics.drawn as { drawing: boolean }).drawing, true)
    assert.equal(stopReason(d), MSG.stopDrawing)
  } finally {
    c.drawing = saved
  }
})
