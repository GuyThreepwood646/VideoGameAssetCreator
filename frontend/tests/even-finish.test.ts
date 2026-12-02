import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import type { Check, Version } from '../src/api'
import { checkFix, checkSentence, checkSeverity, evenFinishNow, failingTier, firstFailing, isNote, looksGood, paramPlain, SIMPLE_PARAMS } from '../src/help'

// The finished-model pass (backend vgac/evenfinish.py) on the step 4 page: the setting's words, what the version did, and the
// note that counts against nothing.

const note: Check = { id: 'paint_even', name: 'paint_even', passed: false, ok: false, value: 'card', limit: null, vars: { why: 'the graphics card could not finish the job' } } as Check
const bad: Check = { id: 'texture_padding', name: 'texture_padding', passed: false, ok: false, value: 2, limit: 8 } as Check
const good: Check = { id: 'texture_sharp', name: 'texture_sharp', passed: true, ok: true, value: 0.8, limit: 0.5 } as Check
const prep = (even_finish: unknown): Version => ({ stage: 'prep', metrics: { even_finish }, files: {}, params: {} }) as unknown as Version

test('the version line says what the pass did, in the setting\'s words', () => {
  assert.equal(evenFinishNow(prep({ used: true, passes: 2 })), 'This version: the light was evened out.')
  assert.equal(evenFinishNow(prep({ used: true, passes: 1 })), 'This version: the light was partly evened out.')
  assert.equal(evenFinishNow(prep({ used: false, why: 'card' })), 'This version: the light was not evened out.')
  // no record: the pass was not asked for, so nothing is said
  assert.equal(evenFinishNow(prep(undefined)), null)
  assert.equal(evenFinishNow({ ...prep({ used: true }), stage: 'mesh' } as Version), null)
})

test('the note reads as a whole sentence with its reason, a warning, with the clean-up button', () => {
  assert.equal(checkSentence(note), 'The light was not evened out, because the graphics card could not finish the job.')
  assert.equal(checkSentence({ ...note, vars: {} }), 'The light was not evened out, because something went wrong while the light was evened out.')
  assert.equal(checkSeverity(note), 'warn')
  const fix = checkFix(note)
  assert.deepEqual(fix && { stage: fix.stage, params: fix.params, label: fix.label }, { stage: 'prep', params: { even_finish: true }, label: 'Try again with the light evened out' })
})

test('the note counts against nothing: no first failing sentence, no tier, the version still looks good', () => {
  assert.equal(isNote(note), true)
  assert.equal(isNote(bad), false)
  const withNote = { checks: [good, note] }
  assert.equal(firstFailing(withNote), null)
  assert.equal(failingTier(withNote), null)
  assert.equal(looksGood(withNote), true)
  // a real failure beside it is still the reason, never the note
  const both = { checks: [note, bad] }
  assert.equal(firstFailing(both), checkSentence(bad))
  assert.equal(looksGood(both), false)
})

test('the setting is a simple step 4 setting, named in plain words', () => {
  assert.ok(SIMPLE_PARAMS.prep.includes('even_finish'))
  assert.equal(paramPlain('even_finish'), 'Even out the light in the colours')
})

test('Automatic names what the kind of asset does, wherever the setting is drawn', () => {
  const src = readFileSync(new URL('../src/pipeline/FineTune.tsx', import.meta.url), 'utf8')
  assert.match(src, /c\?\.even_finish \? 'Automatic \(on for this kind of asset\)' : 'Automatic \(off for this kind of asset\)'/)
  // the three-way choice is in AdjustField, which the new-asset step settings draw through with the category
  assert.match(src, /case 'boolean':\n\s+if \(AUTO_BOOLEANS\[p\.name\]\)/)
  // the change line under the form says On, Off or Automatic, never true or none
  assert.match(src, /p\.type === 'boolean' && AUTO_BOOLEANS\[p\.name\] \? 'Automatic' : 'none'/)
  assert.match(src, /p\.type === 'boolean' \? \(v \? 'On' : 'Off'\)/)
  const choice = readFileSync(new URL('../src/pipeline/StepSettingsChoice.tsx', import.meta.url), 'utf8')
  assert.match(choice, /<AdjustField key=\{p\.name\}[^\n]*category=\{cat\} \/>/)
})

test('on the step page the note is in no tier and no count: its own Note list, a grey dot', () => {
  const ui = readFileSync(new URL('../src/components/ui.tsx', import.meta.url), 'utf8')
  assert.match(ui, /const failing = shown\.filter\(\(c\) => !isNote\(c\)\)/)
  assert.match(ui, /<div className="field-label">Note<\/div>/)
  const line = readFileSync(new URL('../src/components/CheckLine.tsx', import.meta.url), 'utf8')
  assert.match(line, /state=\{isNote\(check\) \? 'none' :/)
})

test('the before-and-after block shows the colour before the pass only when the pass was used', () => {
  const src = readFileSync(new URL('../src/pipeline/views/MeshView.tsx', import.meta.url), 'utf8')
  assert.match(src, /const evened = !!\(version\.metrics\?\.even_finish as \{ used\?: boolean \} \| undefined\)\?\.used && !!version\.files\.base_color_lit/)
  assert.match(src, /\[evened \? 'base_color_lit' : 'base_color_original', 'Before: shadows painted in'\]/)
})
