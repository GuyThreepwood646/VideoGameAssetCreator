import test from 'node:test'
import assert from 'node:assert/strict'
import { stagePlaceholder, WORDS_NOT_READ } from '../src/help'
import { cardLines, confirm, confirmedHere, primaryOf, submitTyped, usualSeconds, type ReadItem, type ReadResult } from '../src/pipeline/changeConfirm'

const item = (kind: ReadItem['kind']): ReadItem => ({ action: kind, kind, line: 'Line', scope: '', keeps: '', words: 'words' })
const result = (...kinds: ReadItem['kind'][]): ReadResult => ({ actions: kinds.map(item), params: { springs: false }, not_understood: [], instead: '' })

function deps(takes = true) {
  const calls: unknown[] = []
  return {
    calls,
    read: (text: string) => {
      calls.push(`read ${text}`)
      return Promise.resolve(result('adjust'))
    },
    adjust: (params: Record<string, unknown>) => {
      calls.push(['adjust', params])
      return Promise.resolve(takes)
    },
    again: () => {
      calls.push('again')
      return Promise.resolve(takes)
    },
    open: () => {
      calls.push('open')
    },
  }
}

test('typing and Enter read the words and start nothing', async () => {
  const d = deps()
  await submitTyped(d, '  the cape should not sway ')
  assert.deepEqual(d.calls, ['read the cape should not sway'])
  assert.equal(submitTyped(d, '   '), null)
  assert.equal(d.calls.length, 1)
})

test('only the press does anything; the words are cleared only when the server took it', async () => {
  const d = deps()
  assert.equal(await confirm(d, result('adjust', 'open'), { arm_pose: 'open', springs: true }), true)
  assert.deepEqual(d.calls, [['adjust', { arm_pose: 'open', springs: false }]])
  assert.equal(await confirm(deps(false), result('adjust')), false)
  assert.equal(await confirm(deps(false), result('again')), false)
  const o = deps()
  assert.equal(await confirm(o, result('open')), false)
  assert.deepEqual(o.calls, ['open'])
  const n = deps()
  assert.equal(await confirm(n, result('none')), false)
  assert.deepEqual(n.calls, [])
  assert.equal(primaryOf(result('none')), null)
})

test('the card says where the new version ends up from the state, and counts the changes', () => {
  const kept = cardLines({ ...result('adjust', 'adjust'), kept: { none_kept: false, from_kept: true } }, 'slower', [], 'about 2 minutes')
  assert.equal(kept.heading, '2 changes in one new version')
  assert.ok(kept.notes.some((x) => x.includes('not kept until you keep it')))
  assert.ok(kept.notes.some((x) => x.includes('about 2 minutes')))
  const none = cardLines({ ...result('adjust'), kept: { none_kept: true, from_kept: false } }, 'slower', [], '')
  assert.ok(none.notes.some((x) => x.includes('so the new version is kept')))
  assert.ok(!none.notes.some((x) => x.includes('not kept until')))
  const other = cardLines({ ...result('again'), kept: { none_kept: false, from_kept: false }, busy: true }, 'x', ['Arm pose'], '')
  assert.ok(other.notes.some((x) => x.includes('not the kept one')))
  assert.ok(other.notes.some((x) => x.includes('already waiting or running')))
  assert.ok(other.notes.some((x) => x.includes('are not sent by this button')))
})

test('words that turn on not, only, except or leave are shown in full', () => {
  for (const text of ["the cape shouldn't sway", 'do not remove it', 'only the walk', 'all except the head', 'leave the face alone'])
    assert.equal(cardLines(result('adjust'), text, [], '').youTyped, text)
  assert.equal(cardLines(result('adjust'), 'all moves slower', [], '').youTyped, '')
})

test('words are read and confirmed at steps 4 and 5 only, and the examples there are of kinds that are read', () => {
  assert.ok(confirmedHere('prep', 'humanoid') && confirmedHere('rig', 'vehicle'))
  for (const s of ['concept', 'turnaround', 'mesh', 'export'] as const) assert.ok(!confirmedHere(s, 'humanoid'), s)
  assert.ok(!confirmedHere('prep', 'material'))
  for (const c of ['humanoid', 'prop_rigid', 'quadruped', 'vehicle', 'environment']) {
    assert.match(stagePlaceholder('prep', c), /^e\.g\. .*(scratches|dirt|stripes|rust|moss)/)
    assert.match(stagePlaceholder('rig', c), /^e\.g\. .*(should be stiff|should (slide )?open)/)
    assert.equal(stagePlaceholder('export', c), WORDS_NOT_READ)
  }
})

test('a time is named only when it rests on runs on this machine', () => {
  assert.equal(usualSeconds('prep', { estimate_seconds: 20, estimate_basis: 'default' }, { estimates: { prep: 20 }, estimate_basis: { prep: 'default' } }), null)
  assert.equal(usualSeconds('prep', { estimate_seconds: 400, estimate_basis: 'history' }, null), 400)
  assert.equal(usualSeconds('rig', { estimate_seconds: 90 }, { estimates: { rig: 31 }, estimate_basis: { rig: 'history' } }), 31)
  assert.ok(cardLines(result('adjust'), 'slower', [], '').notes.some((x) => x.includes('can take some minutes')))
})
