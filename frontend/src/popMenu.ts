// Shared rule for small pop-up menus that hang off a button (the viewer's Light menu, the top bar's View menu).

/** True when a click landed outside the menu's wrapper, so it should close. Anything inside (button or pop-up) never does. */
export function isOutsideClick(wrap: { contains(node: unknown): boolean } | null, target: unknown): boolean {
  return !!wrap && !wrap.contains(target)
}
