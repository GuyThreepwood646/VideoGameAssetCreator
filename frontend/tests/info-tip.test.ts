// The info icon's tooltip beside its icon (windows over 700 px; narrower ones show it as a sheet) stays where it
// can be seen.
import test from 'node:test'
import assert from 'node:assert/strict'
import { tipPlace } from '../src/tipPlace'

const edges = (icon: number, from: number, to: number) => {
  const p = tipPlace(icon, from, to)
  return [icon + p.left, icon + p.left + p.width]
}

test('the tooltip starts at the icon when there is room', () => {
  assert.deepEqual(edges(40, 0, 1280), [40, 320])
})

test('in a narrow space the tooltip moves left only as far as it has to, wherever the icon is', () => {
  for (const icon of [0, 40, 150, 200, 360]) {
    const [l, r] = edges(icon, 0, 375)
    assert.ok(l >= 8 && r <= 367, `${icon}: ${l} to ${r}`)
  }
  assert.deepEqual(edges(200, 0, 375), [87, 367])
})

test('inside a scrolling column the tooltip keeps to the column, narrowing when it must', () => {
  assert.deepEqual(edges(250, 240, 768), [250, 530])
  assert.deepEqual(edges(100, 0, 240), [8, 232])
})
