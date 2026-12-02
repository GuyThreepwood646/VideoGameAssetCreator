// The New asset form's automatic name: a picture of only part of a thing is named from the whole thing step 1 draws,
// and anything else keeps the usual name.
import test from 'node:test'
import assert from 'node:assert/strict'
import { autoName, newAssetName } from '../src/pages/ProjectPage'

test('a part picture is named from the noun of its description', () => {
  assert.equal(newAssetName('the front of a red sports car', true), 'Red sports car')
  assert.equal(newAssetName('The back half of an old bus, with rust.', true), 'Old bus')
  assert.equal(newAssetName("a knight's head", true), 'Knight')
})

test('a whole picture, or a part with no noun to read, keeps the usual name', () => {
  for (const prompt of ['the front of a red sports car', 'a woman in a yellow sweater', '']) {
    assert.equal(newAssetName(prompt, false), autoName(prompt), prompt)
  }
  for (const prompt of ['', '   ', 'the front of']) {
    assert.equal(newAssetName(prompt, true), autoName(prompt), prompt)
  }
  assert.equal(newAssetName('', true), '')
})
