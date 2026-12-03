// Hover: the sliders and circle tick, the description words that set the start values, the rig step's button that
// opens and closes the controls, and the setup form and rig step wiring the values through.
import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createElement, isValidElement, type ReactElement, type ReactNode } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { canCircle, HOVER_LABEL, HOVER_MOTIONS, HOVER_OFF, HOVER_START, hoverCategory, hoverDefault, hoverOn, hoverWords, sameHover, speedWords } from '../src/pipeline/hover'
import { HoverCard } from '../src/pipeline/HoverSetting'

const read = (p: string) => readFileSync(new URL(p, import.meta.url), 'utf8')

test('the sliders are Bob X, Bob Y, Bob Z (up) and Tilt, and the circle is a tick', () => {
  assert.deepEqual([...HOVER_MOTIONS], ['bob_x', 'bob_y', 'bob_z', 'tilt'])
  assert.deepEqual(HOVER_MOTIONS.map((m) => HOVER_LABEL[m].name), ['Bob X', 'Bob Y', 'Bob Z', 'Tilt'])
  assert.deepEqual(HOVER_OFF, { bob_x: 0, bob_y: 0, bob_z: 0, tilt: 0, circle: false, speed: 0.5 })
  assert.deepEqual(HOVER_MOTIONS.map((m) => HOVER_LABEL[m].does), ['Side to side', 'Forward and back', 'Up and down', HOVER_LABEL.tilt.does])
})

test('a floating name or description starts a gentle bob up and down, and a boat adds tilt', () => {
  assert.deepEqual(hoverDefault('Hover craft', 'a futuristic craft'), { ...HOVER_OFF, bob_z: 0.3 })
  assert.deepEqual(hoverDefault('orb', 'a floating magic orb'), { ...HOVER_OFF, bob_z: 0.3 })
  assert.deepEqual(hoverDefault('drone', ''), { ...HOVER_OFF, bob_z: 0.3 })
  assert.deepEqual(hoverDefault('rowing boat', ''), { ...HOVER_OFF, bob_z: 0.3, tilt: 0.3 })
})

test('other words start with no hover, and a word inside another word does not count', () => {
  assert.equal(hoverDefault('wooden cart', 'a plain cart with wheels'), null)
  assert.equal(hoverDefault('boathouse', 'a shed'), null)
  assert.equal(hoverDefault('knight', 'a knight with a shield'), null)
})

test('every slider at zero is no hover, even with the circle ticked', () => {
  assert.equal(hoverOn(HOVER_OFF), false)
  assert.equal(hoverOn({ ...HOVER_OFF, circle: true }), false)
  assert.equal(hoverOn({ ...HOVER_OFF, bob_y: 0.1 }), true)
  assert.equal(hoverOn(null), false)
})

test('speed has its own words, does not turn hover on, and counts as a change', () => {
  assert.equal(hoverOn({ ...HOVER_OFF, speed: 1 }), false)
  assert.deepEqual([0, 0.3, 0.5, 0.7, 1].map(speedWords), ['Very slow', 'Slow', 'Normal', 'Fast', 'Very fast'])
  assert.equal(sameHover(HOVER_START, { ...HOVER_START, speed: 0.8 }), false)
  const { speed: _, ...older } = HOVER_START // values saved before the slider existed run at the middle
  assert.equal(sameHover(HOVER_START, older as typeof HOVER_START), true)
})

test('a circle needs both Bob X and Bob Y', () => {
  assert.equal(canCircle({ ...HOVER_OFF, bob_x: 0.5 }), false)
  assert.equal(canCircle({ ...HOVER_OFF, bob_y: 0.5 }), false)
  assert.equal(canCircle({ ...HOVER_OFF, bob_x: 0.5, bob_y: 0.2 }), true)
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

// The card has no state of its own, so it can be rendered and its buttons pressed directly.
type Props = Parameters<typeof HoverCard>[0]
const props = (over: Partial<Props>): Props => ({
  open: false, value: HOVER_OFF, dirty: false, busy: false, saved: false,
  onOpen: () => {}, onChange: () => {}, onSave: () => {}, onTurnOff: () => {}, ...over,
})
const html = (over: Partial<Props>) => renderToStaticMarkup(createElement(HoverCard, props(over)))

type El = ReactElement<{ children?: ReactNode; onClick?: () => void }>
function buttons(node: ReactNode): El[] {
  if (Array.isArray(node)) return node.flatMap(buttons)
  if (!isValidElement<{ children?: ReactNode; onClick?: () => void }>(node)) return []
  return [...(node.type === 'button' ? [node] : []), ...buttons(node.props.children)]
}
const press = (over: Partial<Props>, label: string) => {
  const found = buttons(HoverCard(props(over))).find((b) => b.props.children === label)
  assert.ok(found, `no button ${label}`)
  found.props.onClick?.()
}

test('closed, the card is the one button Make it hover, and pressing it asks to open', () => {
  const closed = html({})
  assert.equal(closed.match(/<button/g)?.length, 1)
  assert.match(closed, />Make it hover</)
  assert.doesNotMatch(closed, /type="range"/)
  let opened = 0
  press({ onOpen: () => opened++ }, 'Make it hover')
  assert.equal(opened, 1)
})

test('open, the card shows the four sliders, the circle tick, Speed and a way to turn hover off', () => {
  const open = html({ open: true, value: HOVER_START })
  assert.equal(open.match(/type="range"/g)?.length, 5) // four motions and Speed
  for (const label of ['Bob X', 'Bob Y', 'Bob Z', 'Tilt', 'Move in a circle', 'Speed', 'Save how it hovers', 'Turn hover off']) assert.ok(open.includes(label), label)
  assert.doesNotMatch(open, />Make it hover</)
  assert.match(open, /type="checkbox" disabled=""/)
  assert.doesNotMatch(html({ open: true, value: { ...HOVER_START, bob_x: 0.5, bob_y: 0.5 } }), /type="checkbox" disabled/)
  let off = 0
  press({ open: true, value: HOVER_START, onTurnOff: () => off++ }, 'Turn hover off')
  assert.equal(off, 1)
})

test('the card starts open only for an object that already hovers, and turning it off closes it', () => {
  const card = read('../src/pipeline/HoverSetting.tsx')
  assert.match(card, /setOpen\(hoverOn\(hover\)\)/)
  assert.match(card, /setValue\(HOVER_START\)/)
  assert.match(card, /save\(HOVER_OFF\)[\s\S]*setOpen\(false\)/)
})

test('the setup form sends the values, and the rig step saves them with the parts', () => {
  const projectPage = read('../src/pages/ProjectPage.tsx')
  assert.match(projectPage, /hover: hoverShown \? hoverValues : HOVER_OFF/)
  const card = read('../src/pipeline/HoverSetting.tsx')
  assert.match(card, /api\.saveVersionParts\(version\.id, loaded\.placed, next\)/)
  assert.match(read('../src/pipeline/MovesPanel.tsx'), /<HoverSetting key=\{version\.id\} version=\{version\} \/>/)
})
