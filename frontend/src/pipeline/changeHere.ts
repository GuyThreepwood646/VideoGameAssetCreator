// Where a typed change is used, and what does work on a step where it is not. The same rule as the server's
// (backend change_words.py), which refuses such a change before a version is made.
import { settingsOf, type AdjustParam, type StageId, type Version } from '../api'
import { knobShown } from '../help'

export function wordsReadHere(stage: StageId, category: string, target: Pick<Version, 'params' | 'resolved'>): boolean {
  const material = category === 'material'
  if (stage === 'concept' || (stage === 'turnaround' && !material)) return true
  if (stage !== 'mesh' || material) return false
  const ran = settingsOf(target)
  const engine = ran.engine ?? 'trellis'
  if (engine === 'upload') return true // a change to your own model builds a new one; the server decides
  const builder = ran.builder ?? (category === 'humanoid' ? 'pixal3d' : 'trellis2')
  return engine === 'trellis' && builder === 'trellis2'
}

export const NOT_READ_NOTE = 'Typed changes are not used at this step yet, so Enter starts nothing.'
export const READ_NOTE = 'Enter shows what your words would do. Nothing runs until you press the button under it.'
export const NOTHING_STARTED = 'Nothing was started: your words would not change this result.'

// One way that does work: a Fine-tune setting (knob), a tool on this page (find, a CSS selector) or another step (to).
export type Way = { label: string; knob?: string; find?: string; to?: StageId }

const WAYS: Partial<Record<StageId, Way[]>> = {
  mesh: [
    { label: 'Step 1: change the picture', to: 'concept' },
    { label: '3D builder', knob: 'builder' },
    { label: 'Triangles', knob: 'target_faces' },
  ],
  prep: [
    { label: 'Size', knob: 'size_m' },
    { label: 'Front side', knob: 'face_yaw' },
    { label: 'Pivot', knob: 'pivot' },
    { label: 'Face painting', knob: 'face_strength' },
    { label: 'Touch up: paint a spot', find: '[data-testid="touch-up"]' },
  ],
  rig: [
    { label: 'Moves', find: '.moves-panel' },
    { label: 'Hit boxes', knob: 'hitboxes' },
    { label: 'Arm pose', knob: 'arm_pose' },
    { label: 'Separate an arm', find: '.shape-tab' },
  ],
  export: [
    { label: 'Detail levels', knob: 'lods' },
    { label: 'Collision shape', knob: 'collider' },
    { label: 'Movement shape', knob: 'movement_shape' },
    { label: 'File kinds', knob: 'formats' },
    { label: 'Sprite sheet', knob: 'sprites' },
  ],
}

// The ways offered on this asset's step: settings it does not have, and tools its page does not show, are left out.
export function waysHere(stage: StageId, category: string, schema: AdjustParam[], target: Pick<Version, 'metrics'>): Way[] {
  const shown = new Set(schema.filter((p) => knobShown(p, category)).map((p) => p.name))
  const rigid = target.metrics?.rigid === true
  return (WAYS[stage] ?? []).filter((w) => (w.knob ? shown.has(w.knob) : w.find === '.shape-tab' ? !rigid : true))
}
