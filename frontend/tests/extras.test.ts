import { test } from 'node:test'
import assert from 'node:assert/strict'
import type { ExtraItem } from '../src/api'
import { extraButton, extraSize, extraStateWord } from '../src/extrasText.ts'

const item: ExtraItem = {
  id: 'pixal3d', name: 'Four-view 3D builder (Pixal3D)', what: '', licence: 'MIT', page: 'https://example.org', size: 7461629924,
  size_about: false, installed: false, how: 'download', blocked: '', note: '', state: 'idle', text: '', fraction: 0, error: null,
}

test('an extra download says its size, with "about" when it is not pinned', () => {
  assert.equal(extraSize(item), '7.5 GB')
  assert.equal(extraSize({ ...item, size: 53_000_000, size_about: true }), 'About 53 MB')
})

test('an extra download says done or failed plainly and offers to try again', () => {
  assert.equal(extraStateWord({ ...item, installed: true, state: 'done' }), 'Done: installed')
  assert.equal(extraStateWord({ ...item, state: 'failed' }), 'Failed')
  assert.equal(extraButton({ ...item, state: 'failed' }), 'Try again')
  assert.equal(extraButton({ ...item, state: 'stopped' }), 'Carry on')
  assert.equal(extraButton({ ...item, id: 'item_finder' }), 'Download and set up')
})
