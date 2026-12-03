// Hover: a whole-object loop for an object that floats. One slider each for Bob X (side to side), Bob Y (forward and
// back), Bob Z (up and down: Z is always up) and Tilt, mixed freely, a "Move in a circle" tick and a Speed slider. Every
// motion slider at 0 is no hover; Speed alone does not turn it on. The rules mirror backend/vgac/declared_parts.py
// (HOVER_MOTIONS, HOVER_SPEED, HOVER_WORDS, HOVER_START, HOVER_CATEGORIES).

export const HOVER_MOTIONS = ['bob_x', 'bob_y', 'bob_z', 'tilt'] as const
export type HoverMotion = (typeof HOVER_MOTIONS)[number]
export type HoverValues = Record<HoverMotion, number> & { circle: boolean; speed?: number }

// Speed 0 is half speed (a 4 second loop), the middle the 2 second loop, 1 double speed (about 1 second). Values saved
// before the slider existed have none: they run at the middle.
export const HOVER_SPEED_START = 0.5
export const HOVER_OFF: HoverValues = { bob_x: 0, bob_y: 0, bob_z: 0, tilt: 0, circle: false, speed: HOVER_SPEED_START }
// What "Make it hover" starts with: a gentle bob up and down.
export const HOVER_START: HoverValues = { ...HOVER_OFF, bob_z: 0.3 }

// The slider's name and what it does, for the labels.
export const HOVER_LABEL: Record<HoverMotion, { name: string; does: string }> = {
  bob_x: { name: 'Bob X', does: 'Side to side' },
  bob_y: { name: 'Bob Y', does: 'Forward and back' },
  bob_z: { name: 'Bob Z', does: 'Up and down' },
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

// A circle is Bob X and Bob Y taking turns, so it needs both above none.
export function canCircle(v: HoverValues): boolean {
  return v.bob_x > 0 && v.bob_y > 0
}

export function hoverSpeed(v: HoverValues): number {
  return v.speed ?? HOVER_SPEED_START
}

export function sameHover(a: HoverValues, b: HoverValues): boolean {
  return a.circle === b.circle && hoverSpeed(a) === hoverSpeed(b) && HOVER_MOTIONS.every((m) => a[m] === b[m])
}

// The Speed slider's words, slow at the left end, fast at the right.
export function speedWords(v: number): string {
  if (v < 0.2) return 'Very slow'
  if (v < 0.4) return 'Slow'
  if (v <= 0.6) return 'Normal'
  if (v <= 0.8) return 'Fast'
  return 'Very fast'
}

// The slider's words: none at the left end, a lot at the right.
export function hoverWords(v: number): string {
  if (v <= 0) return 'None'
  if (v < 0.34) return 'A little'
  if (v < 0.67) return 'Some'
  return 'A lot'
}
