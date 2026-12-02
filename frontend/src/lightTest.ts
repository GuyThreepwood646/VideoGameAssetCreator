// The clean-up's light test (backend glow_edit.py: which parts of a building's picture give off light). When it could not
// run for a reason another try can change, the version says so in one line (words in help.ts); with no editor installed
// there is nothing to say.
import { LIGHT_TEST_TEXT } from './help'

const SAID = new Set(['busy', 'no_card', 'failed'])

export function lightTestNote(metrics: Record<string, unknown> | null | undefined): string | null {
  const map = metrics?.emission_map as { light_test?: { used?: boolean; why?: string; reason?: string } } | null | undefined
  const t = map?.light_test
  if (!t || t.used !== false || !t.why || !SAID.has(t.why)) return null
  return LIGHT_TEST_TEXT.couldNotRun((t.reason ?? '').trim().replace(/[.\s]+$/, '') || LIGHT_TEST_TEXT.noReason)
}
