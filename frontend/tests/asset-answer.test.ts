// AssetPage shows only the answer about the asset on the page, and never an older answer after a newer one.
// Found 2026-12-01 in the performance audit (item I): a reload for the previous asset could land on the next one.
import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { AnswerGate } from '../src/assetAnswer'

test('the answer for the asset on the page is shown', () => {
  const gate = new AnswerGate()
  const t = gate.issue('a')
  assert.equal(gate.accept(t, 'a'), true)
})

test('an answer for the previous asset is dropped after the page moved on', () => {
  const gate = new AnswerGate()
  const old = gate.issue('a')
  const next = gate.issue('b')
  assert.equal(gate.accept(old, 'b'), false) // the page shows b now; a's answer must not land on it
  assert.equal(gate.accept(next, 'b'), true)
})

test('an older answer that arrives after a newer one is dropped', () => {
  const gate = new AnswerGate()
  const first = gate.issue('a')
  const second = gate.issue('a')
  assert.equal(gate.accept(second, 'a'), true)
  assert.equal(gate.accept(first, 'a'), false)
})

test('a failed older answer does not show an error after a newer answer', () => {
  const gate = new AnswerGate()
  const first = gate.issue('a')
  const second = gate.issue('a')
  gate.accept(second, 'a')
  assert.equal(gate.isCurrent(first, 'a'), false)
})

test('AssetPage clears the pending reload when the asset changes and checks answers with the gate', () => {
  const page = readFileSync(new URL('../src/pages/AssetPage.tsx', import.meta.url), 'utf8')
  const mount = page.indexOf('pageAidRef.current = aid')
  assert.ok(mount > 0, 'the asset change handler not found')
  assert.match(page.slice(mount, mount + 400), /window\.clearTimeout\(reloadTimer\.current\)/)
  assert.match(page, /answers\.current\.accept\(ticket, pageAidRef\.current\)/)
})
