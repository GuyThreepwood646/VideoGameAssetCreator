// Words for the System page (components/ModelsPanel.tsx, HealthPanel.tsx), kept apart so they can be tested without a
// browser.
import type { HealthInstance, ModelSet } from './api'

// Decimal units. Anything above nothing is at least 1 MB; nothing is 0 MB.
export function modelSize(n: number): string {
  return n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : `${n > 0 ? Math.max(1, Math.round(n / 1e6)) : 0} MB`
}

export function setSizeText(s: Pick<ModelSet, 'complete' | 'remaining' | 'total'>): string {
  if (s.complete) return 'all there'
  return s.remaining > 0 ? `${modelSize(s.remaining)} to get, ${modelSize(s.total)} in all` : `nothing to get, ${modelSize(s.total)} in all`
}

// What the computer's own row (Blender and Unity) says when no job runs on it. Unity is optional.
export function hostState(inst: Pick<HealthInstance, 'blender' | 'unity'>): string {
  if (inst.blender) return inst.unity ? 'Ready' : 'Only Blender is set up (Unity is optional)'
  return inst.unity ? 'Not set up: Blender is missing' : 'Not set up'
}

export const NO_CARD_STATUS = 'No graphics card'
export const NO_CARD_DETAIL = 'No working NVIDIA graphics card or driver was found on this computer, so its steps cannot run.'

// Whether no card is there at all: the computer's own row ("host") is not a card.
export function allCardless(instances: Record<string, Pick<HealthInstance, 'no_card'>>): boolean {
  const cards = Object.entries(instances).filter(([name]) => name !== 'host')
  return cards.length > 0 && cards.every(([, i]) => i.no_card)
}
