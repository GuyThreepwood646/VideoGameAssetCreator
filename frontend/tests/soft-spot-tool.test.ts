import test from 'node:test'
import assert from 'node:assert/strict'
import type { SoftSpot } from '../src/api'
import { GRAB_SHARE, grabbedSpot, mirrorSpot, nameProblem, newSpot, SIZE_MAX, SIZE_MIN, stepSize, uniqueName, withSpotAt } from '../src/pipeline/views/softSpotTool'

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

test('a mirrored spot is reflected about the model middle, not about zero', () => {
  const copy = mirrorSpot([], spot('chest (L)', [0.3, 1.4, 0.1]), 0.1, 1.8)
  assert.ok(copy)
  assert.equal(copy.name, 'chest (R)')
  assert.deepEqual(copy.at, [-0.1, 1.4, 0.1])
})

test('mirroring twice gives a new name, and a spot on the middle is not mirrored', () => {
  const belly = spot('belly', [0.3, 1, 0.2])
  const first = mirrorSpot([belly], belly, 0, 1.8)
  assert.ok(first)
  const second = mirrorSpot([belly, first], belly, 0, 1.8)
  assert.equal(second?.name, 'belly (mirror) 2')
  assert.equal(mirrorSpot([], spot('navel', [0.02, 1, 0.2]), 0, 1.8), null)
})

test('names must be filled in and different before the list can be saved', () => {
  assert.equal(nameProblem([spot('a', [0, 0, 0]), spot('b', [0, 0, 0])]), null)
  assert.match(nameProblem([spot('a', [0, 0, 0]), spot('a ', [0, 0, 0])]) ?? '', /Two spots are called "a"/)
  assert.match(nameProblem([spot(' ', [0, 0, 0])]) ?? '', /needs a name/)
  assert.equal(uniqueName([spot('x', [0, 0, 0]), spot('x 2', [0, 0, 0])], 'x'), 'x 3')
})
