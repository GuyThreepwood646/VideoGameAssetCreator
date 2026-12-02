import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { lightTestNote } from '../src/lightTest'

const of = (light_test: unknown) => ({ emission_map: { made: true, light_test } })

test('a busy card, a missing card and a failed drawing are said in one plain line', () => {
  for (const why of ['busy', 'no_card', 'failed']) {
    assert.equal(
      lightTestNote(of({ used: false, why, reason: 'the card stayed busy.' })),
      'The check for which parts give off light could not run: the card stayed busy. Press Try again to run it.',
    )
  }
})

test('a missing reason still makes a whole sentence', () => {
  assert.equal(lightTestNote(of({ used: false, why: 'failed' })), 'The check for which parts give off light could not run: the drawing failed. Press Try again to run it.')
})

test('nothing is said when it ran, when no editor is installed, or on a version without the record', () => {
  assert.equal(lightTestNote(of({ used: true })), null)
  assert.equal(lightTestNote(of({ used: true, why: 'busy', reason: 'x' })), null)
  assert.equal(lightTestNote(of({ used: false, why: 'no_editor', reason: 'x' })), null)
  assert.equal(lightTestNote(of({ used: false, why: 'other', reason: 'x' })), null)
  assert.equal(lightTestNote(of({ used: false, reason: 'x' })), null)
  for (const m of [null, undefined, {}, { emission_map: null }, { emission_map: {} }]) assert.equal(lightTestNote(m), null)
})

test('the step 4 version shows it', () => {
  const src = readFileSync(new URL('../src/pipeline/StagePanel.tsx', import.meta.url), 'utf8')
  assert.match(src, /stage === 'prep' && lightTestNote\(active\.metrics\) &&/)
})
