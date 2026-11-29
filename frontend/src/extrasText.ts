// Words for the extra downloads (components/ExtraDownloads.tsx), kept apart so they can be tested without a browser.
import type { ExtraItem } from './api'

// Decimal units, as the models panel counts them.
export function extraSize(i: ExtraItem): string {
  const n = i.size >= 1e9 ? `${(i.size / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(i.size / 1e6))} MB`
  return i.size_about ? `About ${n}` : n
}

export function extraStateWord(i: ExtraItem): string {
  if (i.installed) return 'Done: installed'
  if (i.state === 'working') return 'Working'
  if (i.state === 'failed') return 'Failed'
  if (i.state === 'stopped') return 'Stopped'
  return 'Not installed'
}

export function extraButton(i: ExtraItem): string {
  if (i.state === 'failed') return 'Try again'
  if (i.state === 'stopped') return 'Carry on'
  return i.id === 'item_finder' ? 'Download and set up' : 'Download'
}
