export const TIP_WIDTH = 280
const TIP_MARGIN = 8

// Where the tooltip goes so that all of it stays between `from` and `to` (window x): its width, and its left edge
// measured from the icon's. It starts at the icon and moves left only as far as it has to.
export function tipPlace(icon: number, from: number, to: number): { left: number; width: number } {
  const width = Math.min(TIP_WIDTH, to - from - 2 * TIP_MARGIN)
  const x = Math.max(from + TIP_MARGIN, Math.min(icon, to - TIP_MARGIN - width))
  return { left: x - icon, width }
}
