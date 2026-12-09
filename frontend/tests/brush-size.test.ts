// The brush size slider (PL-358): 1 mm steps under 1 cm for fine work on a face, coarser above, today's largest
// sizes kept, and the size written with its unit beside the slider.
import test from 'node:test'
import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { sizeStops, sizeText, stopIndex } from '../src/paint/brushSize'
import { BRUSH_MAX, BRUSH_MIN, DEFAULT_PAINT } from '../src/paint/paintSession'
import { BrushSize } from '../src/pipeline/views/BrushBar'

const mm = (r: number) => Math.round(r * 1000)

test('the paint slider runs from 1 mm to 20 cm, 1 mm apart below 1 cm', () => {
  const stops = sizeStops(BRUSH_MIN, BRUSH_MAX)
  assert.equal(mm(stops[0]), 1)
  assert.equal(mm(stops[stops.length - 1]), 200)
  assert.deepEqual(stops.filter((r) => r <= 0.01).map(mm), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
  for (let i = 1; i < stops.length; i++) assert.ok(stops[i] > stops[i - 1], 'stops grow')
  // coarser above 1 cm, a step at most a fifth of the size
  for (let i = 1; i < stops.length; i++) if (stops[i - 1] >= 0.01) assert.ok(stops[i] - stops[i - 1] <= stops[i - 1] * 0.2 + 1e-9, `step after ${mm(stops[i - 1])} mm`)
})

test('the shape slider keeps its 1 cm to 40 cm range', () => {
  const stops = sizeStops(0.01, 0.4)
  assert.equal(mm(stops[0]), 10)
  assert.equal(mm(stops[stops.length - 1]), 400)
})

test('a size finds its nearest stop, and the defaults are stops', () => {
  const stops = sizeStops(BRUSH_MIN, BRUSH_MAX)
  assert.equal(mm(stops[stopIndex(stops, DEFAULT_PAINT.radius)]), 20)
  assert.equal(mm(stops[stopIndex(stops, 0.0031)]), 3)
  assert.equal(stopIndex(stops, 5), stops.length - 1)
  assert.equal(stopIndex(stops, 0), 0)
})

test('the size reads in millimetres under 1 cm and centimetres from there', () => {
  assert.equal(sizeText(0.001), '1 mm')
  assert.equal(sizeText(0.009), '9 mm')
  assert.equal(sizeText(0.01), '1 cm')
  assert.equal(sizeText(0.012), '1.2 cm')
  assert.equal(sizeText(0.2), '20 cm')
})

test('the slider shows the size with its unit and moves by stops', () => {
  const html = renderToStaticMarkup(createElement(BrushSize, { radius: 0.003, min: BRUSH_MIN, max: BRUSH_MAX, label: 'Brush size', onChange: () => {} }))
  assert.match(html, /<output[^>]*>3 mm<\/output>/)
  assert.match(html, /aria-valuetext="3 mm"/)
  assert.match(html, /min="0"/)
  assert.match(html, /step="1"/)
  assert.match(html, new RegExp(`max="${sizeStops(BRUSH_MIN, BRUSH_MAX).length - 1}"`))
})

test('minus and plus step one stop, and stop at the ends', () => {
  const at1 = renderToStaticMarkup(createElement(BrushSize, { radius: BRUSH_MIN, min: BRUSH_MIN, max: BRUSH_MAX, label: 'Brush size', onChange: () => {} }))
  assert.match(at1, /<button[^>]*disabled=""[^>]*aria-label="Smaller brush"/)
  assert.doesNotMatch(at1, /<button[^>]*disabled=""[^>]*aria-label="Larger brush"/)
  const atMax = renderToStaticMarkup(createElement(BrushSize, { radius: BRUSH_MAX, min: BRUSH_MIN, max: BRUSH_MAX, label: 'Brush size', onChange: () => {} }))
  assert.match(atMax, /<button[^>]*disabled=""[^>]*aria-label="Larger brush"/)
})
