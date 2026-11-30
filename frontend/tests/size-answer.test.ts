import test from 'node:test'
import assert from 'node:assert/strict'
import { GRID_OTHER_SIZE, sizeAnswer, sizeInWords, sizeShown } from '../src/sizeAnswer'
import { SIZE_INFO, sizeFromDescription } from '../src/help'

test('a field left alone or emptied answers nothing', () => {
  assert.equal(sizeAnswer(null, { size_m: '' }), null)
  assert.equal(sizeAnswer({ size_m: 2 }, { size_m: ' ' }), null)
  assert.equal(sizeAnswer(null, { size_m: '0' }), null)
  assert.deepEqual(sizeAnswer(null, { size_m: '2.5' }), { size_m: 2.5 })
})

test('a building answers footprint and height, and Automatic takes each back', () => {
  const one = sizeAnswer(null, { grid_footprint: '2x2' })
  assert.deepEqual(one, { grid_footprint: '2x2' })
  const both = sizeAnswer(one, { grid_height: '3' })
  assert.deepEqual(both, { grid_footprint: '2x2', grid_height: 3 })
  assert.deepEqual(sizeAnswer(both, { grid_footprint: 'auto' }), { grid_height: 3 })
  assert.equal(sizeAnswer({ grid_height: 3 }, { grid_height: 'auto' }), null)
})

test('the line under the field says what is read and from where, and whose size is used', () => {
  const said = sizeInWords({ size_m: 0.5, axis: 'horizontal', word: 'long', source: 'object', because: 'the usual size of a box' }, (v) => v)
  assert.equal(said, '0.5 m long: the usual size of a box')
  assert.match(sizeShown(null, said), /^The app reads 0\.5 m long: the usual size of a box\./)
  assert.match(sizeShown({ size_m: 2 }, said), /^Your answer is used\./)
})

test('the example a building is given for another size is one the app reads', () => {
  const example = /"([^"]+)"/.exec(GRID_OTHER_SIZE)![1]
  const found = sizeFromDescription(`a stone hut, ${example}`, SIZE_INFO.environment.size_m)
  assert.deepEqual(found && [found.value, found.word], [6, 'across'])
})
