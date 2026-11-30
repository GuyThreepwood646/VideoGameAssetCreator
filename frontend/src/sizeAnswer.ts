// The rules behind the "How big is it?" field, kept apart so they can be tested alone.
import type { AssetSize, SizeReading } from './api'

// The grid lists stop at 4 by 4 squares and 4 m; a size written in the description has no such limit, since step 4 scales
// the model to it before fitting the grid. The words wide, long or tall are what make it read (backend parse_size).
export const GRID_OTHER_SIZE = 'For another size, write it in the description with wide, long or tall, for example "6 m wide", and leave these on Automatic.'

// The answer after one control changed; null when nothing is answered any more (nothing is then sent or stored).
export function sizeAnswer(value: AssetSize | null, change: { size_m?: string; grid_footprint?: string; grid_height?: string }): AssetSize | null {
  if (change.size_m !== undefined) {
    const n = Number(change.size_m)
    return change.size_m.trim() !== '' && Number.isFinite(n) && n > 0 ? { size_m: n } : null
  }
  const next: AssetSize = { ...(value ?? {}) }
  if (change.grid_footprint !== undefined) {
    if (change.grid_footprint === 'auto') delete next.grid_footprint
    else next.grid_footprint = change.grid_footprint
  }
  if (change.grid_height !== undefined) {
    if (change.grid_height === 'auto') delete next.grid_height
    else next.grid_height = Number(change.grid_height)
  }
  return Object.keys(next).length ? next : null
}

export function sizeInWords(r: SizeReading, metres: (v: number) => string | number): string {
  return `${metres(r.size_m)} m ${r.word}: ${r.because}`
}

export function sizeShown(value: AssetSize | null, reading: string): string {
  if (!value) return reading ? `The app reads ${reading}. Change it only if that is wrong.` : ''
  return `Your answer is used.${reading ? ` The app would read ${reading}.` : ''}`
}
