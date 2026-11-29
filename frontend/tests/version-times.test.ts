// The version line shows when a version was made and how long the making took (PL-192).
import test from 'node:test'
import assert from 'node:assert/strict'
import { duration, madeAt } from '../src/components/ui'

test('the made time is the exact local date and 24-hour time', () => {
  const iso = new Date(2026, 10, 28, 8, 58, 30).toISOString()
  assert.equal(madeAt(iso), '28 Nov 2026, 08:58')
  assert.equal(madeAt(null), '')
  assert.equal(madeAt('not a date'), '')
})

test('a length of time is shown in minutes and seconds, with no guess when a time is missing or backwards', () => {
  assert.equal(duration('2026-11-28T08:00:00Z', '2026-11-28T08:13:20Z'), '13 min 20 s')
  assert.equal(duration('2026-11-28T08:00:00Z', '2026-11-28T08:00:45Z'), '45 s')
  assert.equal(duration('2026-11-28T08:00:00Z', '2026-11-28T09:05:00Z'), '1 h 5 min')
  assert.equal(duration(null, '2026-11-28T08:13:20Z'), '')
  assert.equal(duration('2026-11-28T08:13:20Z', '2026-11-28T08:00:00Z'), '')
})
