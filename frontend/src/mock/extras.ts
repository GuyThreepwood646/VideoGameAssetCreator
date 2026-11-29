// GET /api/extras in the demo: one installed, one to download, one that needs a zip (backend/vgac/extras.py).
import type { ExtraItem } from '../api'

const row = (id: string, name: string, size: number, over: Partial<ExtraItem> = {}): ExtraItem => ({
  id, name, size, what: 'Demo entry.', licence: 'CC0 1.0', page: 'https://example.org', size_about: false, installed: false,
  how: 'download', blocked: '', note: '', state: 'idle', text: '', fraction: 0, error: null, ...over,
})

export const extraDownloads: ExtraItem[] = [
  row('pixal3d', 'Add the four-view builder (Pixal3D)', 7_461_629_924, { licence: 'MIT; image encoder under the DINOv3 License (Meta)' }),
  row('animation_ual1', 'Universal Animation Library (Standard)', 53_000_000, { how: 'zip', size_about: true, note: 'itch.io hands the file over after a click.' }),
  row('item_finder', 'Item finder', 1_064_000_000, { licence: 'Apache-2.0 models; open source packages' }),
  row('creature_clips', 'Mesh2Motion animal clips', 402_356, { installed: true }),
]
