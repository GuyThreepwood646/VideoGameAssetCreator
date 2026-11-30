import test from 'node:test'
import assert from 'node:assert/strict'
import type { AdjustParam, Asset, StageId } from '../src/api'
import { freshParams, isSeedName, redoNote, redoStart, startOverBlocked, startOverState } from '../src/pipeline/startOver'

const knob = (name: string): AdjustParam => ({ name, type: 'integer', default: 1 }) as AdjustParam
const SCHEMA: AdjustParam[] = [knob('width'), knob('seed'), knob('face_seed'), knob('target_faces'), knob('model')]

test('Try again sends only the step schema keys, from the version, with every seed left out', () => {
  const stored = { width: 512, seed: 99, face_seed: 7, target_faces: 60000, refine_of: 'v1', instruction: 'x', supplied_views: {}, model: 'pixel' }
  assert.deepEqual(freshParams(stored, SCHEMA), { width: 512, target_faces: 60000, model: 'pixel' })
})

test('a setting the version did not store is not invented', () => {
  assert.deepEqual(freshParams({ width: 256 }, SCHEMA), { width: 256 })
  assert.deepEqual(freshParams(null, SCHEMA), {})
})

test('a stored choice the step does not offer is left out, so the step works it out again', () => {
  const select = (name: string, options: unknown[]) => ({ name, type: 'select', options, default: null }) as AdjustParam
  const schema = [select('model', ['one', 'two']), select('engine', ['trellis', 'hy3d']), select('texture_size', [1024, 2048])]
  assert.deepEqual(freshParams({ model: 'editor', engine: 'material', texture_size: '2048' }, schema), { texture_size: '2048' })
  assert.deepEqual(freshParams({ model: 'two', engine: 'hy3d' }, schema), { model: 'two', engine: 'hy3d' })
})

test('seed names are recognised, other names are not', () => {
  assert.equal(isSeedName('seed'), true)
  assert.equal(isSeedName('face_closeup_seed_2'), false)
  assert.equal(isSeedName('face_seed'), true)
  assert.equal(isSeedName('seedling_count'), false)
})

test('the button opens in the usual state, stops a run, and says why when it cannot be used', () => {
  const base = { autopilotRunning: false, canRun: true, prevName: 'Concept' }
  assert.deepEqual(startOverState({ ...base, guide: 'selected' }), { kind: 'open' })
  assert.deepEqual(startOverState({ ...base, guide: 'stopped' }), { kind: 'open' })
  assert.deepEqual(startOverState({ ...base, guide: 'review' }), { kind: 'open' })
  assert.deepEqual(startOverState({ ...base, guide: 'error' }), { kind: 'open' })
  assert.deepEqual(startOverState({ ...base, guide: 'running' }), { kind: 'stop' })
})

test('only a running automatic build blocks the button, a paused or errored one does not', () => {
  assert.equal(startOverBlocked({ status: 'running' } as never), true)
  assert.equal(startOverBlocked({ status: 'paused' } as never), false)
  assert.equal(startOverBlocked({ status: 'error' } as never), false)
  assert.equal(startOverBlocked({ status: 'idle' } as never), false)
  assert.equal(startOverBlocked(null), false)
})

test('a running automatic build disables the button, whatever the step state', () => {
  const s = startOverState({ guide: 'running', autopilotRunning: true, canRun: true, prevName: null })
  assert.equal(s.kind, 'disabled')
  assert.match((s as { reason: string }).reason, /automatic build/)
})

test('a stopped (paused) automatic build leaves the button open on a stopped step', () => {
  const s = startOverState({ guide: 'stopped', autopilotRunning: startOverBlocked({ status: 'paused' } as never), canRun: true, prevName: null })
  assert.deepEqual(s, { kind: 'open' })
})

test('an earlier step with no kept result links there instead of running', () => {
  const s = startOverState({ guide: 'blocked', autopilotRunning: false, canRun: false, prevName: 'Concept' })
  assert.equal(s.kind, 'link')
  assert.match((s as { reason: string }).reason, /Concept/)
})

// An asset with one kept finished version per step, each with the given settings.
const made = (category: string, stages: Record<string, Record<string, unknown>>) =>
  ({ category, stages: Object.fromEntries(Object.entries(stages).map(([stage, params]) => [stage, [{ id: stage, status: 'done', selected: true, params }]])) }) as unknown as Asset

test('a redo from step 1 keeps the picture the person added, in any of the ways it is marked', () => {
  for (const source of ['upload', 'upload_edit', 'compose', 'compose_edit']) {
    assert.deepEqual(redoStart(made('humanoid', { concept: { source } }), 'concept'), { stage: 'turnaround', kept: 'picture' }, source)
  }
  assert.deepEqual(redoStart(made('material', { concept: { source: 'upload' } }), 'concept'), { stage: 'mesh', kept: 'picture' })
  assert.deepEqual(redoStart(made('humanoid', { concept: {} }), 'concept'), { stage: 'concept', kept: null })
  assert.deepEqual(redoStart(made('humanoid', { concept: { source: 'upload' } }), 'mesh'), { stage: 'mesh', kept: null })
})

test('a redo up to step 3 keeps a 3D model the person brought, and says where it starts', () => {
  const asset = made('prop_rigid', { concept: { source: 'from_model' }, turnaround: { source: 'from_model' }, mesh: { source: 'upload' } })
  for (const from of ['concept', 'turnaround', 'mesh'] as StageId[]) assert.deepEqual(redoStart(asset, from), { stage: 'prep', kept: 'model' }, from)
  assert.equal(redoStart(asset, 'prep').kept, null)
  const names: Record<string, string> = { prep: 'Clean up', rig: 'Make it move', export: 'Hand off' }
  const note = redoNote(asset, 'mesh', (s) => names[s])
  assert.equal(note, 'Your own 3D model is kept: steps 1 to 3 are not run again. Made again: Clean up, Make it move and Hand off. To build a new model from a new picture instead, use "Just this step" at step 1, then step 2, then step 3, and keep each result.')
  assert.match(redoNote({ ...asset, make_it_move: false }, 'concept', (s) => names[s]) ?? '', /Made again: Clean up and Hand off\./)
  assert.equal(redoNote(made('prop_rigid', { concept: {} }), 'concept', () => 'Views'), null)
})

test('a painted picture that was made bigger is painted again', () => {
  const asset = { category: 'humanoid', stages: { concept: [{ id: 'a', status: 'done', selected: false, params: {} }, { id: 'b', status: 'done', selected: true, params: { source: 'upload_edit', upscaled_from: 'a' } }] } } as unknown as Asset
  assert.equal(redoStart(asset, 'concept').kept, null)
})
