import test from 'node:test'
import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import type { AdjustParam, Asset, Version } from '../src/api'
import { FineTune } from '../src/pipeline/FineTune'

const VIEWS_SCHEMA: AdjustParam[] = [
  {
    name: 'views',
    type: 'multiselect',
    label: 'Views',
    default: ['front', 'left', 'back', 'right', 'quarter'],
    options: ['front', 'left', 'back', 'right', 'quarter', 'quarter2'],
  } as AdjustParam,
]

const ASSET = { id: 'a1', name: 'Hero', category: 'humanoid', style_preset: 'painted', platform_target: 'pc_mid', stages: {} } as unknown as Asset

function renderTurnaround(params: Record<string, unknown>): string {
  const target = { id: 'v1', asset_id: 'a1', stage: 'turnaround', params, metrics: {}, files: {}, status: 'done' } as unknown as Version
  return renderToStaticMarkup(
    createElement(FineTune, { stage: 'turnaround', schema: VIEWS_SCHEMA, target, asset: ASSET, refData: null, suggestion: null, disabled: false, onSubmit: () => {} }),
  )
}

function isChecked(html: string, optionLabel: string): boolean {
  const escaped = optionLabel.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const match = html.match(new RegExp(`<input[^>]*/>${escaped}`))
  assert.ok(match, `expected checkbox for ${optionLabel}`)
  return /\bchecked(?:=""|\b)/.test(match[0])
}

test('FineTune does not pre-tick quarter2 when second_quarter is omitted or false', () => {
  const omitted = renderTurnaround({ views: ['front', 'left', 'back', 'right', 'quarter'] })
  assert.equal(isChecked(omitted, 'Three-quarter'), true)
  assert.equal(isChecked(omitted, 'Three-quarter (other side)'), false)

  const disabled = renderTurnaround({ views: ['front', 'left', 'back', 'right', 'quarter'], second_quarter: false })
  assert.equal(isChecked(disabled, 'Three-quarter (other side)'), false)
})

test('FineTune pre-ticks quarter2 when second_quarter is true', () => {
  const enabled = renderTurnaround({ views: ['front', 'left', 'back', 'right', 'quarter'], second_quarter: true })
  assert.equal(isChecked(enabled, 'Three-quarter (other side)'), true)
})
