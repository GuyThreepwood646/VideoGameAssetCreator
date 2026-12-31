import test from 'node:test'
import assert from 'node:assert/strict'
import type { SoftSpot } from '../src/api'
import { GRAB_SHARE, grabbedSpot, newSpot, SIZE_MAX, SIZE_MIN, stepSize, withSpotAt } from '../src/pipeline/views/softSpotTool'

const spot = (name: string, at: [number, number, number], size = 0.1): SoftSpot => ({ name, kind: 'flesh', at, size, softness: 0.5 })

test('a press near a centre grabs that spot, the nearest when two are in reach', () => {
  const spots = [spot('belly', [0, 1, 0.2]), spot('chest', [0, 1.05, 0.2])]
  assert.equal(grabbedSpot(spots, [0, 1.01, 0.2], 2), 0)
  assert.equal(grabbedSpot(spots, [0, 1.04, 0.2], 2), 1)
})

test('a press away from every centre grabs nothing, so it adds a spot', () => {
  const spots = [spot('belly', [0, 1, 0.2], 0.02)]
  assert.equal(grabbedSpot(spots, [0, 1 + GRAB_SHARE * 2 * 1.5, 0.2], 2), -1)
})

test('a small spot can still be grabbed within the minimum reach', () => {
  const spots = [spot('tip', [0, 1, 0], 0.02)]
  assert.equal(grabbedSpot(spots, [0, 1 + GRAB_SHARE * 2 * 0.9, 0], 2), 0)
})

test('moving a spot changes only its centre', () => {
  const spots = [spot('a', [0, 0, 0]), spot('b', [1, 1, 1])]
  const moved = withSpotAt(spots, 1, [2, 2, 2])
  assert.deepEqual(moved[1].at, [2, 2, 2])
  assert.equal(moved[0], spots[0])
  assert.deepEqual(spots[1].at, [1, 1, 1])
})

test('a new spot takes a name no other spot has', () => {
  assert.equal(newSpot([spot('spot 2', [0, 0, 0])], [0, 0, 0]).name, 'spot 3')
})

test('the size steps by half a percent and stays within the solver range', () => {
  assert.equal(stepSize(0.12, -1), 0.115)
  assert.equal(stepSize(SIZE_MIN, -1), SIZE_MIN)
  assert.equal(stepSize(SIZE_MAX, 1), SIZE_MAX)
  assert.ok(SIZE_MIN >= 0.02)
})
