// "How does it move?" for vehicles. The keys mirror backend/vgac/declared_parts.py (MOVEMENTS); the backend words the
// step 1 picture, the moving parts and the hover from the answer, or from the description when nothing is ticked.
import { HOVER_START, type HoverValues } from './hover'

export const MOVEMENT_CATEGORY = 'vehicle'

export const MOVEMENTS = [
  { id: 'wheels', label: 'Wheels' },
  { id: 'tracks', label: 'Tracks (like a tank)' },
  { id: 'hover', label: 'Hover (floats)' },
  { id: 'jets', label: 'Rockets or jets' },
  { id: 'legs', label: 'Legs (walks)' },
  { id: 'rails', label: 'Rails' },
  { id: 'water', label: 'Sails or water' },
  { id: 'wings', label: 'Wings (flies)' },
  { id: 'rotors', label: 'Propellers or rotors' },
  { id: 'none', label: 'Does not move' },
] as const

export function movementLabels(list: string[]): string {
  return MOVEMENTS.filter((m) => list.includes(m.id)).map((m) => m.label).join(', ')
}

// Ticking "Does not move" clears the others, and ticking any other clears it.
export function toggleMovement(list: string[], id: string): string[] {
  if (list.includes(id)) return list.filter((x) => x !== id)
  if (id === 'none') return ['none']
  const next = [...list.filter((x) => x !== 'none'), id]
  return MOVEMENTS.map((m) => m.id as string).filter((m) => next.includes(m))
}

// The hover an answer starts with: on the water it bobs and tilts, hovering it bobs.
export function movementHover(list: string[]): HoverValues | null {
  if (list.includes('water')) return { ...HOVER_START, tilt: 0.3 }
  // A drone or a helicopter hangs in the air; a plane with wings or anything that stands on the ground does not.
  const hangs = list.includes('rotors') && !list.some((m) => ['wheels', 'tracks', 'legs', 'rails', 'wings'].includes(m))
  return list.includes('hover') || hangs ? { ...HOVER_START } : null
}

const NOTES: Record<string, string> = {
  wheels: 'Wheels: step 5 cuts each wheel free so it spins, and step 6 says how fast to turn them for the speed it drives. If one is missed, click on it there: the wheels already found are kept.',
  rails: 'Rails: step 5 cuts each wheel free so it spins. No track is drawn or made.',
  tracks: 'Tracks: they are part of the body and do not turn or roll.',
  hover: 'Hover: the whole vehicle bobs gently. Change how much on step 5.',
  water: 'Sails or water: the whole vehicle bobs and rocks gently. Change how much on step 5. Sails do not move.',
  jets: 'Rockets or jets: lit nozzles can go into the glow map made in step 4. There is no flame effect or movement.',
  legs: 'Legs: a vehicle has no skeleton, so its legs stay stiff and it cannot walk. For legs that walk, make it as a Many-legged creature or a Person or humanoid instead.',
  wings: 'Wings: they are part of the body and do not flap or fold.',
  rotors: 'Propellers or rotors: with no wings or wheels ticked, the whole vehicle bobs gently. The blades are part of the body: they do not turn.',
  none: 'Does not move: no moving parts and no hover are added, and step 5 is left out.',
}

// What the app does with each answer, in plain words.
export function movementNotes(list: string[]): string[] {
  return MOVEMENTS.filter((m) => list.includes(m.id)).map((m) => NOTES[m.id])
}
