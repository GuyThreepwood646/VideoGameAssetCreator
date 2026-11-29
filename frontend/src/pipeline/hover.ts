// Hover: a whole-object loop for an object that floats. Four motions with one slider each, mixed freely:
// bob (up and down), sway (side to side), tilt (rocking in place) and circle (a slow horizontal drift). All four at 0 is
// no hover. The rules mirror backend/vgac/declared_parts.py (HOVER_MOTIONS, HOVER_WORDS, HOVER_START, HOVER_CATEGORIES).

export const HOVER_MOTIONS = ['bob', 'sway', 'tilt', 'circle'] as const
export type HoverMotion = (typeof HOVER_MOTIONS)[number]
export type HoverValues = Record<HoverMotion, number>

export const HOVER_OFF: HoverValues = { bob: 0, sway: 0, tilt: 0, circle: 0 }

// The slider's name and what it does, for the labels.
export const HOVER_LABEL: Record<HoverMotion, { name: string; does: string }> = {
  bob: { name: 'Bob', does: 'Up and down' },
  sway: { name: 'Sway', does: 'Side to side' },
  tilt: { name: 'Tilt', does: 'Rocks in place, and leans into the sway and circle' },
  circle: { name: 'Circle', does: 'A slow drift in a circle, level with the ground' },
}

export const HOVER_CATEGORIES = ['prop_rigid', 'prop_articulated', 'vehicle', 'environment'] as const
const HOVER_WORD = /\b(hover|hovers|hovering|hovercraft|float|floats|floating|levitate|levitates|levitating|boat|boats|drone|drones)\b/i
const BOAT_WORD = /\b(boat|boats)\b/i

export function hoverCategory(category: string | null | undefined): boolean {
  return (HOVER_CATEGORIES as readonly string[]).includes(category ?? '')
}

// The values a new asset starts with when the name or description names something that floats: a gentle bob, or bob
// plus tilt for a boat. Null when nothing names it (the rules match backend default_hover).
export function hoverDefault(name: string, prompt: string): HoverValues | null {
  const text = `${name} ${prompt}`
  if (!HOVER_WORD.test(text)) return null
  return BOAT_WORD.test(text) ? { ...HOVER_OFF, bob: 0.3, tilt: 0.3 } : { ...HOVER_OFF, bob: 0.3 }
}

export function hoverOn(v: HoverValues | null | undefined): boolean {
  return !!v && HOVER_MOTIONS.some((m) => v[m] > 0)
}

// The slider's words: none at the left end, a lot at the right.
export function hoverWords(v: number): string {
  if (v <= 0) return 'None'
  if (v < 0.34) return 'A little'
  if (v < 0.67) return 'Some'
  return 'A lot'
}
