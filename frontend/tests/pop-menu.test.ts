// Small pop-up menus (Light, View): placed by the stylesheet inside their toolbar, and closing that a touch cannot trigger by accident.
import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { isOutsideClick } from '../src/popMenu'

const read = (p: string) => readFileSync(new URL(p, import.meta.url), 'utf8')

test('a click inside the wrapper (the button or the pop-up) never closes the menu, a click outside does', () => {
  const inside = {}
  const wrap = { contains: (n: unknown) => n === inside }
  assert.equal(isOutsideClick(wrap, inside), false)
  assert.equal(isOutsideClick(wrap, {}), true)
  assert.equal(isOutsideClick(null, {}), false)
})

test('the Light and View menus close on a click, not on pointerdown, so a touch scroll or drag leaves them open', () => {
  for (const f of ['../src/components/LightPicker.tsx', '../src/ViewMenu.tsx']) {
    const src = read(f)
    assert.ok(!/addEventListener\(\s*'pointerdown'/.test(src), f + ' must not close on pointerdown')
    assert.ok(/addEventListener\(\s*'click'/.test(src), f + ' closes on click')
    assert.ok(/isOutsideClick/.test(src), f + ' uses the shared outside test')
  }
})

test('the Light menu is placed by the stylesheet under its toolbar, as wide as its tiles, never by window coordinates', () => {
  const src = read('../src/components/LightPicker.tsx')
  assert.ok(!/getBoundingClientRect|innerWidth|innerHeight|style=\{place\}/.test(src), 'no placement maths in the component')
  const css = read('../src/styles.css').split('\r\n').join('\n')
  const rules = [...css.matchAll(/([^{}]*\.viewer-light-pop[^{}]*)\{([^}]*)\}/g)].map((m) => m[2]).join('\n')
  assert.ok(!/position: fixed/.test(rules), 'not fixed to the window at any width')
  assert.match(rules, /position: absolute/)
  assert.match(rules, /width: max-content/)
  assert.match(rules, /max-width: calc\(100% - 2 \* var\(--s2\)\)/)
  assert.match(css, /\n\.viewer-toolbar \{[^}]*position: relative/)
  assert.match(css, /\.viewer:has\(\.viewer-light-pop\) \{[^}]*overflow: visible/)
})

test('the Light menu tiles are finger-sized on touch screens', () => {
  const css = read('../src/styles.css')
  assert.match(css, /@media \(hover: none\)[^{]*\{[^}]*\.viewer-light-tile \{[^}]*min-height: 44px/)
})

test('on a phone the top bar links have a tap area of at least 24 px and a drop-down never grows wider than the window', () => {
  const css = read('../src/styles.css').split('\r\n').join('\n')
  const narrow = css.slice(css.indexOf('@media (max-width: 700px) {\n  :root {\n    --control-md'))
  assert.match(narrow, /\.topnav a \{[^}]*padding: 5px 0/)
  assert.match(narrow, /(^|\n)  select \{[^}]*max-width: 100%/)
})
