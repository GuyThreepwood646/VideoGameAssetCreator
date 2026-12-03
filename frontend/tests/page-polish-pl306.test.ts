// Narrow and touch page rules, the wording of the own-picture button, and the step 4 tint control.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'

import { PICTURE_CHOICE, SIMPLE_PARAMS, TINT_WORDS } from '../src/help.ts'

const read = (p: string) => readFileSync(new URL(p, import.meta.url), 'utf8').replace(/\r\n/g, '\n')
const css = read('../src/styles-tech.css')

test('the own-picture button says instead once the step has a picture', () => {
  assert.equal(PICTURE_CHOICE.addInstead, 'Use my own picture instead')
  assert.match(read('../src/pipeline/OwnPictures.tsx'), /hasPicture \? PICTURE_CHOICE\.addInstead : PICTURE_CHOICE\.addOwn/)
})

test('finger-sized targets follow the width as well as the pointer, and info icons keep their shape', () => {
  const block = css.slice(css.indexOf('@media (max-width: 900px), (pointer: coarse) {\n  .topbar .view-menu-button'))
  assert.match(block, /\.asset-head button:not\(\.info-btn\),\n  \.stage-main button:not\(\.link, \.info-btn\),/)
  assert.match(block, /min-height: 44px;/)
})

test('all six steps and the four ways on fit a phone', () => {
  assert.match(css, /\.stage-rail \.rail-stages \{\n    display: grid;\n    grid-template-columns: repeat\(3, minmax\(0, 1fr\)\);/)
  assert.match(css, /\.drawn-panel \.drawn-actions:not\(\.col\) \{\n    display: grid;\n    grid-template-columns: repeat\(2, minmax\(0, 1fr\)\);/)
})

test('the tint is a step 4 setting shown by default, whose empty value reads as painted', () => {
  assert.ok(SIMPLE_PARAMS.prep.includes('tint'))
  const source = read('../src/pipeline/FineTune.tsx')
  assert.match(source, /tint: \{ reading: TINT_WORDS\.reading/)
  assert.deepEqual([TINT_WORDS.reading(0), TINT_WORDS.reading(30), TINT_WORDS.reading(-20)], ['as painted', '30% lighter', '20% darker'])
  assert.match(read('../src/help.ts'), /tint: H\('Lighter or darker colours', 'Lightens or darkens the finished colours of the model, not your pictures/)
  assert.match(read('../src/mock/data.ts'), /name: 'tint'/)
})
