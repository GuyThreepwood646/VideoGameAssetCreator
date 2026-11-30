// Typed changes at steps 4 and 5: words are read, the person sees what was understood, and only their press on that
// does anything. Typing and Enter reach `submitTyped`, which can read and nothing else. No React here.
import type { StageId } from '../api'

export type ReadItem = {
  action: string
  kind: 'adjust' | 'again' | 'open' | 'none'
  line: string
  scope: string
  keeps: string
  words: string
  params?: Record<string, unknown>
  find?: string
  knob?: string
  stage?: string
  ui?: string
}
export type ReadResult = {
  actions: ReadItem[]
  params: Record<string, unknown>
  not_understood: string[]
  instead: string
  kept?: { none_kept: boolean; from_kept: boolean }
  busy?: boolean
}

export function confirmedHere(stage: StageId, category: string): boolean {
  return (stage === 'prep' || stage === 'rig') && category !== 'material'
}

// Enter and the box's own button. Given only the reader, so nothing can start from here.
export function submitTyped(deps: { read: (text: string) => Promise<ReadResult> }, text: string): Promise<ReadResult> | null {
  const words = text.trim()
  return words ? deps.read(words) : null
}

export type Primary = { kind: 'adjust' | 'again' | 'open'; label: string; item: ReadItem }

// The one thing the main button does: the settings change, else a new skeleton, else going to the tool.
export function primaryOf(result: ReadResult): Primary | null {
  const of = (kind: ReadItem['kind']) => result.actions.find((a) => a.kind === kind)
  const adjust = of('adjust')
  if (adjust) return { kind: 'adjust', label: 'Make this change', item: adjust }
  const again = of('again')
  if (again) return { kind: 'again', label: 'Make a new skeleton', item: again }
  const open = of('open')
  return open ? { kind: 'open', label: 'Take me there', item: open } : null
}

// A start answers whether the server took it: the typed words are only cleared then.
export type ConfirmDeps = { adjust: (params: Record<string, unknown>) => Promise<boolean>; again: () => Promise<boolean>; open: (item: ReadItem) => void }

// The press on the card's main button. True when something was started and accepted; going to a tool starts nothing and
// keeps the words. Fine-tune settings waiting go in the same change, under what the words set.
export async function confirm(deps: ConfirmDeps, result: ReadResult, pending: Record<string, unknown> = {}): Promise<boolean> {
  const main = primaryOf(result)
  if (!main) return false
  if (main.kind === 'adjust') return deps.adjust({ ...pending, ...result.params })
  if (main.kind === 'again') return deps.again()
  deps.open(main.item)
  return false
}

// The step's usual time in seconds, only when it rests on runs on this machine; the stated default can be far out.
export function usualSeconds(
  stage: StageId,
  info: { estimate_seconds?: number; estimate_basis?: string } | null | undefined,
  suggestion: { estimates: Record<string, number>; estimate_basis?: Record<string, string> } | null | undefined,
): number | null {
  if (info?.estimate_basis === 'history' && info.estimate_seconds) return info.estimate_seconds
  if (suggestion?.estimate_basis?.[stage] === 'history') return suggestion.estimates[stage] ?? null
  return null
}

// Words whose meaning turns on a small word are shown in full before the button.
const TURNING = /\b(not|only|except|leave)\b|n['’]t\b/i

export function cardLines(result: ReadResult, typed: string, pending: string[], wait: string): { heading: string; youTyped: string; notes: string[] } {
  const main = primaryOf(result)
  const changes = result.actions.filter((a) => a.kind === 'adjust').length
  const runs = main?.kind === 'adjust' || main?.kind === 'again'
  const notes: string[] = []
  if (result.actions.some((a) => /\b(left|right)\b/i.test(`${a.line} ${a.words}`))) notes.push('Left and right mean the character’s own, not the screen’s.')
  if (pending.length) {
    notes.push(
      main?.kind === 'adjust'
        ? `Your Fine-tune changes go in the same new version: ${pending.join(', ')}. Where both set one thing, what you typed is used.`
        : `Your Fine-tune changes (${pending.join(', ')}) are not sent by this button. They stay in the form.`,
    )
  }
  if (runs) {
    if (result.kept?.none_kept) notes.push('No result of this step is kept yet, so the new version is kept.')
    else notes.push('This version stays, and the new one is not kept until you keep it.')
    if (result.kept && !result.kept.none_kept && !result.kept.from_kept) notes.push('You are looking at a version that is not the kept one: the change is made from this one.')
    if (result.busy) notes.push('Another run of this step is already waiting or running; this one goes after it.')
    notes.push(wait ? `Nothing has started. This step usually takes ${wait}.` : 'Nothing has started. This step can take some minutes.')
  } else notes.push('Nothing has started.')
  return { heading: changes > 1 ? `${changes} changes in one new version` : '', youTyped: TURNING.test(typed) ? typed.trim() : '', notes }
}
