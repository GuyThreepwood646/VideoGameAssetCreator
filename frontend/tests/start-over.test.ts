import test from 'node:test'
import assert from 'node:assert/strict'
import type { AdjustParam } from '../src/api'
import { freshParams, isSeedName, startOverBlocked, startOverState } from '../src/pipeline/startOver'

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
