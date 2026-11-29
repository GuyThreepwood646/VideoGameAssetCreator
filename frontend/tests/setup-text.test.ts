import { test } from 'node:test'
import assert from 'node:assert/strict'
import { hostState, modelSize, setSizeText } from '../src/setupText.ts'

test('a model size of nothing is never shown as 1 MB', () => {
  assert.equal(modelSize(0), '0 MB')
  assert.equal(modelSize(1000), '1 MB')
  assert.equal(modelSize(71_028_192_994), '71.0 GB')
})

test('a model set says what is to get and what it is in all', () => {
  assert.equal(setSizeText({ complete: false, remaining: 71e9, total: 71e9 }), '71.0 GB to get, 71.0 GB in all')
  assert.equal(setSizeText({ complete: false, remaining: 0, total: 5e9 }), 'nothing to get, 5.0 GB in all')
  assert.equal(setSizeText({ complete: true, remaining: 0, total: 5e9 }), 'all there')
})

test('the computer row is ready only when Blender is there', () => {
  assert.equal(hostState({ blender: null, unity: null }), 'Not set up')
  assert.equal(hostState({ blender: null, unity: 'C:/Unity.exe' }), 'Not set up: Blender is missing')
  assert.equal(hostState({ blender: 'C:/blender.exe', unity: null }), 'Only Blender is set up (Unity is optional)')
  assert.equal(hostState({ blender: 'C:/blender.exe', unity: 'C:/Unity.exe' }), 'Ready')
})
