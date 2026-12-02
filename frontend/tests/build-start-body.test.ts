// Every start of the automatic build says what it stops for and how far it builds.
import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

const read = (path: string) => readFileSync(new URL(path, import.meta.url), 'utf8')

test('the test character build names its stopping rule and its last step', () => {
  const src = read('../src/components/ModelsPanel.tsx')
  assert.match(src, /startAutopilot\(asset\.id, \{ stop_on: 'block', until_stage: 'export' \}\)/)
})

test('no build start in the app is sent without a body', () => {
  const files = ['../src/components/ModelsPanel.tsx', '../src/pages/AssetPage.tsx', '../src/pages/ProjectPage.tsx', '../src/pipeline/StagePanel.tsx']
  for (const f of files) assert.doesNotMatch(read(f), /startAutopilot\([\w.]+\)/, f)
})
