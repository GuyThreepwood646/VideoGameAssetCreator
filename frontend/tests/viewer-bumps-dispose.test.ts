// The Bumps (normals) material is shared by every viewer and must be released when the viewer closes.
// Checked on the source: the viewer's unmount cleanup, the block that disposes the other viewer-owned objects, names it.
import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

const viewer = readFileSync(new URL('../src/Viewer.tsx', import.meta.url), 'utf8')

test('the viewer disposes the shared Bumps material when it closes', () => {
  const start = viewer.indexOf('controlsRef.current = null')
  assert.ok(start > 0, 'unmount cleanup not found')
  const end = viewer.indexOf('handlesRef.current = null', start)
  const cleanup = viewer.slice(start, end)
  assert.match(cleanup, /normalMaterial\.dispose\(\)/)
})
