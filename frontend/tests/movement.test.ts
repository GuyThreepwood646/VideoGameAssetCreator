// "How does it move?": the choices, the hover and the notes each one brings, and where the question is asked and shown.
import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createElement, isValidElement, type ReactElement, type ReactNode } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { HOVER_OFF } from '../src/pipeline/hover'
import { MOVEMENTS, movementHover, movementLabels, movementNotes, toggleMovement } from '../src/pipeline/movement'
import { MovementChoices } from '../src/pipeline/MovementQuestion'
import { MovementGuide } from '../src/pipeline/GuidePanel'
import { TERM_HELP } from '../src/help'

const read = (p: string) => readFileSync(new URL(p, import.meta.url), 'utf8')
const ids = MOVEMENTS.map((m) => m.id as string)

test('the choices are the same as the backend takes, in the same order', () => {
  const py = /^MOVEMENTS = \(([^)]*)\)/m.exec(read('../../backend/vgac/declared_parts.py'))![1]
  assert.deepEqual(ids, [...py.matchAll(/"(\w+)"/g)].map((m) => m[1]))
})

test('several can be ticked, and Does not move stands alone', () => {
  assert.deepEqual(toggleMovement(['wings'], 'jets'), ['jets', 'wings'])
  assert.deepEqual(toggleMovement(['jets', 'wings'], 'none'), ['none'])
  assert.deepEqual(toggleMovement(['none'], 'wheels'), ['wheels'])
  assert.deepEqual(toggleMovement(['wheels'], 'wheels'), [])
  assert.equal(movementLabels(['wings', 'jets']), 'Rockets or jets, Wings (flies)')
})

test('hover and rotors alone bob, water bobs and tilts, and nothing else hovers', () => {
  assert.deepEqual(movementHover(['hover']), { ...HOVER_OFF, bob_z: 0.3 })
  assert.deepEqual(movementHover(['hover', 'water']), { ...HOVER_OFF, bob_z: 0.3, tilt: 0.3 })
  for (const id of ids.filter((x) => !['hover', 'water', 'rotors'].includes(x))) assert.equal(movementHover([id]), null, id)
  assert.deepEqual(movementHover(['rotors']), { ...HOVER_OFF, bob_z: 0.3 })
  assert.equal(movementHover(['wings', 'rotors']), null)
})

test('every choice says plainly what the app does with it', () => {
  for (const id of ids) assert.equal(movementNotes([id]).length, 1, id)
  assert.match(movementNotes(['legs'])[0], /cannot walk/)
  assert.match(movementNotes(['tracks'])[0], /do not turn/)
  assert.equal(movementNotes([]).length, 0)
  assert.ok(TERM_HELP.movement)
})

test('every choice is a button that says whether it is ticked, and pressing one ticks it', () => {
  let got: string[] = []
  const markup = renderToStaticMarkup(createElement(MovementChoices, { value: ['hover'], onChange: () => {} }))
  assert.equal([...markup.matchAll(/<button/g)].length, ids.length)
  assert.equal([...markup.matchAll(/aria-pressed="true"/g)].length, 1)
  const tree = MovementChoices({ value: ['wheels'], onChange: (next) => (got = next) }) as ReactElement<{ children: ReactNode }>
  const buttons = (tree.props.children as ReactNode[]).filter(isValidElement) as ReactElement<{ onClick: () => void }>[]
  buttons[ids.indexOf('jets')].props.onClick()
  assert.deepEqual(got, ['wheels', 'jets'])
})

test('the guide names the answer on step 1 and says what happens to it on step 5', () => {
  const at = (stage: 'concept' | 'rig', movement: string[]) => renderToStaticMarkup(createElement(MovementGuide, { stage, movement }))
  assert.match(at('concept', ['tracks']), /How it moves: Tracks/)
  assert.match(at('rig', ['tracks']), /do not turn/)
  assert.equal(at('rig', []), '')
})

test('the setup form asks vehicles in place of the Hover tick, and the asset page can change the answer', () => {
  const form = read('../src/pages/ProjectPage.tsx')
  assert.match(form, /How does it move\?/)
  assert.match(form, /asksMovement && movement\.length \? \{ movement \}/)
  assert.match(form, /hoverCategory\(category\) && !asksMovement && \(/)
  assert.match(read('../src/pages/AssetPage.tsx'), /<MovementSetting /)
  assert.match(read('../src/pipeline/MovementQuestion.tsx'), /updateAsset\(asset\.id, \{ movement: draft! \}\)/)
})
