import test from 'node:test'
import assert from 'node:assert/strict'
import { stagePlaceholder, WORDS_NOT_READ } from '../src/help'
import { waysHere, wordsReadHere } from '../src/pipeline/changeHere'
import type { AdjustParam, Version } from '../src/api'

const v = (params: Record<string, unknown> = {}, resolved: Record<string, unknown> = {}) => ({ params, resolved }) as unknown as Version

test('typed words are used on the picture steps and a one-picture 3D build only', () => {
  assert.ok(wordsReadHere('concept', 'humanoid', v()))
  assert.ok(wordsReadHere('turnaround', 'prop_rigid', v()))
  assert.ok(wordsReadHere('mesh', 'prop_rigid', v()))
  assert.ok(wordsReadHere('mesh', 'humanoid', v({}, { builder: 'trellis2' })))
  assert.ok(!wordsReadHere('mesh', 'humanoid', v({}, { builder: 'pixal3d' })))
  assert.ok(!wordsReadHere('mesh', 'humanoid', v()))
  for (const stage of ['prep', 'rig', 'export'] as const) assert.ok(!wordsReadHere(stage, 'humanoid', v()), stage)
  assert.ok(!wordsReadHere('prep', 'material', v()))
})

test('the ways offered are settings the asset has and tools its page shows', () => {
  const schema = [{ name: 'size_m' }, { name: 'face_strength', categories: ['humanoid'] }] as unknown as AdjustParam[]
  const prop = waysHere('prep', 'prop_rigid', schema, v()).map((w) => w.label)
  assert.deepEqual(prop, ['Size', 'Touch up: paint a spot'])
  const rigid = waysHere('rig', 'prop_rigid', [], { metrics: { rigid: true } } as unknown as Version).map((w) => w.label)
  assert.deepEqual(rigid, ['Moves'])
})

test('no box asks for a typed change the step does not use', () => {
  for (const c of ['humanoid', 'prop_rigid', 'quadruped', 'vehicle', 'environment', 'material']) {
    for (const s of ['prep', 'rig', 'export'] as const) assert.equal(stagePlaceholder(s, c), WORDS_NOT_READ, `${s} ${c}`)
    assert.equal(stagePlaceholder('mesh', c, false), WORDS_NOT_READ)
    for (const s of ['concept', 'turnaround', 'mesh'] as const) assert.match(stagePlaceholder(s, c), /^e\.g\. /, `${s} ${c}`)
  }
})
