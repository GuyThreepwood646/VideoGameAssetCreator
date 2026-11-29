// Hover: four motions, the description words that set the start values, the slider words, the setup form and
// the rig step wiring the four values through.
import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { HOVER_MOTIONS, HOVER_OFF, hoverCategory, hoverDefault, hoverOn, hoverWords } from '../src/pipeline/hover'

const read = (p: string) => readFileSync(new URL(p, import.meta.url), 'utf8')

test('the four motions are bob, sway, tilt and circle', () => {
  assert.deepEqual([...HOVER_MOTIONS], ['bob', 'sway', 'tilt', 'circle'])
  assert.deepEqual(HOVER_OFF, { bob: 0, sway: 0, tilt: 0, circle: 0 })
})

test('a floating name or description starts a gentle bob, and a boat starts bob plus tilt', () => {
  assert.deepEqual(hoverDefault('Hover craft', 'a futuristic craft'), { ...HOVER_OFF, bob: 0.3 })
  assert.deepEqual(hoverDefault('orb', 'a floating magic orb'), { ...HOVER_OFF, bob: 0.3 })
  assert.deepEqual(hoverDefault('drone', ''), { ...HOVER_OFF, bob: 0.3 })
  assert.deepEqual(hoverDefault('rowing boat', ''), { ...HOVER_OFF, bob: 0.3, tilt: 0.3 })
})

test('other words start with no hover, and a word inside another word does not count', () => {
  assert.equal(hoverDefault('wooden cart', 'a plain cart with wheels'), null)
  assert.equal(hoverDefault('boathouse', 'a shed'), null)
  assert.equal(hoverDefault('knight', 'a knight with a shield'), null)
})

test('all four at zero is no hover; any one above zero is hover', () => {
  assert.equal(hoverOn(HOVER_OFF), false)
  assert.equal(hoverOn({ ...HOVER_OFF, circle: 0.1 }), true)
  assert.equal(hoverOn(null), false)
})

test('hover applies to objects with no skeleton only', () => {
  assert.equal(hoverCategory('vehicle'), true)
  assert.equal(hoverCategory('prop_rigid'), true)
  assert.equal(hoverCategory('humanoid'), false)
  assert.equal(hoverCategory(null), false)
})

test('the slider reads from none to a lot', () => {
  assert.equal(hoverWords(0), 'None')
  assert.equal(hoverWords(0.2), 'A little')
  assert.equal(hoverWords(0.5), 'Some')
  assert.equal(hoverWords(1), 'A lot')
})

test('the setup form sends the four values, and the rig step saves them with the parts', () => {
  const projectPage = read('../src/pages/ProjectPage.tsx')
  assert.match(projectPage, /hover: hoverShown \? hoverValues : HOVER_OFF/)
  const card = read('../src/pipeline/HoverSetting.tsx')
  assert.match(card, /api\.saveVersionParts\(version\.id, loaded\.placed, value\)/)
  assert.match(read('../src/pipeline/MovesPanel.tsx'), /<HoverSetting version=\{version\} \/>/)
})
