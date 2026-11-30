import { test } from 'node:test'
import assert from 'node:assert/strict'
import type { Gpu } from '../src/api'
import { gpuStatusText } from '../src/GpuCards.tsx'
import { allCardless, hostState, modelSize, setSizeText } from '../src/setupText.ts'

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

test('a card tile says there is no card instead of idle or off', () => {
  const g = { enabled: true, queued: 0, current_job: null } as Gpu
  assert.equal(gpuStatusText(g), 'Idle')
  assert.equal(gpuStatusText({ ...g, no_card: true }), 'No graphics card')
  assert.equal(gpuStatusText({ ...g, enabled: false, no_card: true }), 'No graphics card')
  assert.equal(allCardless({ a: { no_card: true }, b: { no_card: true }, host: {} }), true)
  assert.equal(allCardless({ a: { no_card: true }, b: { no_card: false }, host: {} }), false)
})
