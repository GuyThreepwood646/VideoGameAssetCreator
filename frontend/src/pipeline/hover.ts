// Hover: a whole-object loop for an object that floats. One slider each for Bob X (side to side), Bob Y (up and down),
// Bob Z (forward and back) and Tilt, mixed freely, and a "Move in a circle" tick. The axes are Unity's (Y up). Every
// slider at 0 is no hover. The rules mirror backend/vgac/declared_parts.py (HOVER_MOTIONS, HOVER_WORDS, HOVER_START,
// HOVER_CATEGORIES).

export const HOVER_MOTIONS = ['bob_x', 'bob_y', 'bob_z', 'tilt'] as const
export type HoverMotion = (typeof HOVER_MOTIONS)[number]
export type HoverValues = Record<HoverMotion, number> & { circle: boolean }

export const HOVER_OFF: HoverValues = { bob_x: 0, bob_y: 0, bob_z: 0, tilt: 0, circle: false }
// What "Make it hover" starts with: a gentle bob up and down.
export const HOVER_START: HoverValues = { ...HOVER_OFF, bob_y: 0.3 }

// The slider's name and what it does, for the labels.
export const HOVER_LABEL: Record<HoverMotion, { name: string; does: string }> = {
  bob_x: { name: 'Bob X', does: 'Side to side' },
  bob_y: { name: 'Bob Y', does: 'Up and down' },
  bob_z: { name: 'Bob Z', does: 'Forward and back' },
  tilt: { name: 'Tilt', does: 'Rocks in place, and leans the way it is travelling' },
}

export const HOVER_CATEGORIES = ['prop_rigid', 'prop_articulated', 'vehicle', 'environment'] as const
const HOVER_WORD = /\b(hover|hovers|hovering|hovercraft|float|floats|floating|levitate|levitates|levitating|boat|boats|drone|drones)\b/i
const BOAT_WORD = /\b(boat|boats)\b/i

export function hoverCategory(category: string | null | undefined): boolean {
  return (HOVER_CATEGORIES as readonly string[]).includes(category ?? '')
}

// The values a new asset starts with when the name or description names something that floats: a gentle bob up and
// down, with tilt too for a boat. Null when nothing names it (the rules match backend default_hover).
export function hoverDefault(name: string, prompt: string): HoverValues | null {
  const text = `${name} ${prompt}`
  if (!HOVER_WORD.test(text)) return null
  return BOAT_WORD.test(text) ? { ...HOVER_START, tilt: 0.3 } : { ...HOVER_START }
}

export function hoverOn(v: HoverValues | null | undefined): boolean {
  return !!v && HOVER_MOTIONS.some((m) => v[m] > 0)
}

// A circle is Bob X and Bob Z taking turns, so it needs both above none.
export function canCircle(v: HoverValues): boolean {
  return v.bob_x > 0 && v.bob_z > 0
}

export function sameHover(a: HoverValues, b: HoverValues): boolean {
  return a.circle === b.circle && HOVER_MOTIONS.every((m) => a[m] === b[m])
}

// The slider's words: none at the left end, a lot at the right.
export function hoverWords(v: number): string {
  if (v <= 0) return 'None'
  if (v < 0.34) return 'A little'
  if (v < 0.67) return 'Some'
  return 'A lot'
}
