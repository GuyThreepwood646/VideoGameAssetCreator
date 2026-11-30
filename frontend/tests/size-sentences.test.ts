// The new-asset form reads a size from the description with the same rules as the backend (reference.parse_size): both
// run the table of invented sentences in backend/tests/data/size_sentences.json.
import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { SIZE_INFO, sizeFromDescription } from '../src/help'

type Row = { category: string; text: string; parse: [number, string | null, string | null] | null }

const rows = (JSON.parse(readFileSync(new URL('../../backend/tests/data/size_sentences.json', import.meta.url), 'utf8')) as { rows: Row[] }).rows

test('the form reads the same size as step 4 from every sentence in the shared table', () => {
  assert.ok(rows.length >= 40)
  for (const row of rows) {
    const found = sizeFromDescription(row.text, SIZE_INFO[row.category].size_m)
    assert.deepEqual(found && [found.value, found.axis, found.word], row.parse, row.text)
  }
})
