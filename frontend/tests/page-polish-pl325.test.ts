// The finished asset's ready lines, the line beside Apply, wording by kind of asset, and the narrow and touch rules.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { MemoryRouter } from 'react-router'

import type { Asset, Category, Check, StageId, Version } from '../src/api'
import { autopilotLine, PICTURE_BUILD, rememberCategories, stageGerund } from '../src/help.ts'
import { appliedLine } from '../src/pipeline/applied.ts'
import { FinishCard } from '../src/pipeline/AutopilotPanel'
import { attentionItems, readiness } from '../src/pipeline/finish.ts'
import { assetWord } from '../src/pipeline/views/TurnaroundView'

const read = (p: string) => readFileSync(new URL(p, import.meta.url), 'utf8').replace(/\r\n/g, '\n')

function finished(tier: 'likely' | 'look'): Asset {
  const check = { id: 'model_whole', name: 'model_whole', passed: false, severity: 'warn', tier, message: 'Holes.', help: 'Holes.' } as unknown as Check
  const v = (stage: StageId) => ({ id: stage, asset_id: 'a', stage, status: 'done', params: {}, files: {}, metrics: { checks: stage === 'mesh' ? [check] : [] }, selected: true, created_at: '2026-12-01T00:00:00' }) as unknown as Version
  const ids: StageId[] = ['concept', 'turnaround', 'mesh', 'prep', 'rig', 'export']
  return { id: 'a', name: 'Cottage', category: 'environment', platform_target: 'pc_mid', project_id: 'p', stages: Object.fromEntries(ids.map((s) => [s, [v(s)]])), selected: Object.fromEntries(ids.map((s) => [s, s])) } as unknown as Asset
}

test('the status line and the finish card say ready or not ready from one source', () => {
  for (const tier of ['likely', 'look'] as const) {
    const a = finished(tier)
    const state = readiness(attentionItems(a))
    assert.equal(state.ready, tier === 'look')
    const html = renderToStaticMarkup(createElement(MemoryRouter, null, createElement(FinishCard, { asset: a, byAutopilot: true, onMakeVariant: () => undefined })))
    assert.ok(html.includes(state.title) && html.includes(state.next))
    assert.equal(html.includes('Download the files or hand them'), state.ready)
  }
  assert.equal(readiness(attentionItems(finished('likely'))).status.includes('ready to hand'), false)
  assert.match(read('../src/pages/AssetPage.tsx'), /readiness\(attentionItems\(asset\)\)[\s\S]{0,200}state\.status/)
})

test('the line beside Apply follows the new version', () => {
  assert.equal(appliedLine(3, 'running'), 'Applied. Version 3 is being made.')
  assert.equal(appliedLine(3, 'done'), 'Done: version 3 is made.')
  assert.equal(appliedLine(3, 'error'), 'Version 3 did not finish.')
  const fineTune = read('../src/pipeline/FineTune.tsx')
  assert.match(fineTune, /'Applying\.\.\.'/)
  assert.match(fineTune, /role="status">\n\s+<span className="ok-text">\{applied\.line\}/)
  assert.match(read('../src/pipeline/StagePanel.tsx'), /setAppliedTo\(\{ from: active\.id, id: out\.version\.id \}\)/)
})

test('words fit the kind of asset', () => {
  rememberCategories([{ id: 'vehicle', rig_engine: 'hinge' }, { id: 'humanoid', rig_engine: 'make_it_animatable' }] as unknown as Category[])
  assert.equal(stageGerund('rig', 'vehicle'), 'Making it move')
  assert.equal(stageGerund('rig', 'humanoid'), 'Adding a skeleton')
  assert.match(autopilotLine('rig', null, { category: 'vehicle' }), /^Autopilot: making it move, step 5/)
  assert.deepEqual(['humanoid', 'vehicle', 'winged', 'environment'].map(assetWord), ['character', 'vehicle', 'creature', 'asset'])
  assert.equal(PICTURE_BUILD.whatPlaceholder('environment'), 'a stone cottage')
  assert.match(PICTURE_BUILD.whatHint('prop_rigid'), /^For example: a stone lantern\./)
  assert.equal(PICTURE_BUILD.whatPlaceholder('vehicle'), 'a sports car')
})

test('long paths wrap, the stacked card has no fixed height, and small controls take a finger', () => {
  const css = read('../src/styles.css')
  assert.match(css, /\.unity-handoff-line > span,\n\.finish-deliver > span \{\n  min-width: 0;\n  overflow-wrap: anywhere;/)
  assert.match(css, /\.picture-build-drawing > span > \.muted \{\n  display: block;/)
  assert.match(css, /button\.link\.tap::after,\n  \.more-menu > summary::after \{[^}]*height: max\(100%, 44px\);/)
  assert.match(read('../src/styles-tech.css'), /@media \(min-width: 701px\) and \(max-width: 1100px\) \{[\s\S]*?\.guide-body,\n  \.finish-bar \.guide-body \{\n    flex: none;/)
})
