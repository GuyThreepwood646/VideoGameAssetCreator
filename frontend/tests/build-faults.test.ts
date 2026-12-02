import test from 'node:test'
import assert from 'node:assert/strict'
import type { Asset, AutopilotState, StageId, Version } from '../src/api'
import { holdsOnlyCopy, holdsYourPictures, isRemovable, removeVersionQuestion } from '../src/api'
import { autopilotKeep, continueKeepsPaused } from '../src/pipeline/AutopilotPanel'

function version(id: string, stage: StageId, extra: Partial<Version> = {}): Version {
  return { id, asset_id: 'a1', stage, parent_version_id: null, status: 'done', params: {}, files: {}, metrics: {}, job_id: null, error: null, created_at: '2026-12-01T10:00:00Z', selected: false, ...extra } as Version
}

function asset(versions: Version[], kept: Partial<Record<StageId, string>> = {}): Asset {
  const stages = { concept: [], turnaround: [], mesh: [], prep: [], rig: [], export: [] } as unknown as Asset['stages']
  for (const v of versions) stages[v.stage].push(v)
  return { id: 'a1', selected: kept, stages } as unknown as Asset
}

const combined = (id: string, extra: Partial<Version> = {}) => version(id, 'concept', { params: { source: 'compose' }, files: { compose_1: 'x/compose_1.png', image: 'x/image.png' }, ...extra })

// F9: the buttons that delete a version must not delete the app's only copy of the pictures the person gave.
test('a version that holds the person pictures says so, and a plain one does not', () => {
  assert.equal(holdsYourPictures(combined('c1')), true)
  assert.equal(holdsYourPictures(version('c2', 'concept', { files: { image: 'x' } })), false)
})

test('the version holding the only copy of the pictures cannot be deleted by hand', () => {
  const only = combined('c1', { status: 'error', error: 'boom' })
  const a = asset([only])
  assert.equal(holdsOnlyCopy(a, only), true)
  assert.equal(isRemovable(a, only), false)
})

test('another copy, or an upload, makes the version removable again, and the question says the pictures go with it', () => {
  const first = combined('c1', { status: 'error', error: 'boom' })
  const second = combined('c2')
  const a = asset([first, second], { concept: 'c2' })
  assert.equal(holdsOnlyCopy(a, first), false)
  assert.equal(isRemovable(a, first), true)
  const withUpload = asset([first, version('u1', 'concept', { params: { source: 'upload' }, selected: true })], { concept: 'u1' })
  assert.equal(isRemovable(withUpload, first), true)
  assert.match(removeVersionQuestion(1, true, true), /The picture you gave goes with it\./)
  assert.doesNotMatch(removeVersionQuestion(1, true), /picture you gave/)
})

test('a version without the pictures is removable as before', () => {
  const failed = version('f1', 'concept', { status: 'error', error: 'boom' })
  const a = asset([failed, version('d1', 'concept', { selected: true })], { concept: 'd1' })
  assert.equal(isRemovable(a, failed), true)
})

// F7: every start of the build sends the chosen stopping rule and end.
const paused = (extra: Partial<AutopilotState> = {}): AutopilotState => ({ status: 'paused', stage: 'mesh', version_id: 'm2', stop_on: 'warn', until_stage: 'prep', ...extra }) as AutopilotState

test('a running, paused or stopped build hands its stopping rule and end to the next start', () => {
  assert.deepEqual(autopilotKeep(paused()), { stop_on: 'warn', until_stage: 'prep' })
  assert.deepEqual(autopilotKeep(paused({ status: 'error' })), { stop_on: 'warn', until_stage: 'prep' })
  assert.deepEqual(autopilotKeep(paused({ status: 'idle' })), {})
  assert.deepEqual(autopilotKeep(null), {})
})

// F13: Continue builds from what is kept, not from the version the build paused on.
test('Continue keeps the paused version only when no other finished version of the step is kept', () => {
  const m1 = version('m1', 'mesh', { selected: true })
  const m2 = version('m2', 'mesh')
  assert.equal(continueKeepsPaused(asset([m1, m2], { mesh: 'm1' }), paused()), false) // an edit the person kept stays kept
  assert.equal(continueKeepsPaused(asset([version('m1', 'mesh'), m2]), paused()), true) // nothing kept: the paused one is kept
  assert.equal(continueKeepsPaused(asset([m1, version('m2', 'mesh', { selected: true })], { mesh: 'm2' }), paused()), false) // already kept
  const failedKept = version('m1', 'mesh', { selected: true, status: 'rejected' })
  assert.equal(continueKeepsPaused(asset([failedKept, m2], { mesh: 'm1' }), paused()), true) // the kept one is not a finished version
})

test('steps 5 and 6 are made again beside the old kept result, so Continue still keeps the paused one there', () => {
  const r1 = version('r1', 'rig', { selected: true })
  const r2 = version('r2', 'rig')
  const ap = paused({ stage: 'rig', version_id: 'r2' })
  assert.equal(continueKeepsPaused(asset([r1, r2], { rig: 'r1' }), ap), true)
  const e1 = version('e1', 'export', { selected: true })
  const e2 = version('e2', 'export')
  assert.equal(continueKeepsPaused(asset([e1, e2], { export: 'e1' }), paused({ stage: 'export', version_id: 'e2' })), true)
})
