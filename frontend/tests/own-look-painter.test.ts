// The new-asset form sends a painter only when the person picked one, and asks for the suggestion with the project, so
// the project's own painter is not overridden by a suggestion nobody chose.
import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

const page = readFileSync(new URL('../src/pages/ProjectPage.tsx', import.meta.url), 'utf8')

test('the form sends concept_model only for a painter the person picked', () => {
  assert.match(page, /\.\.\.\(model && !fromPicture && !fromModel \? \{ concept_model: model \} : \{\}\)/)
  assert.doesNotMatch(page, /concept_model: chosenModel/)
})

test('the suggestion is asked for with the project', () => {
  assert.match(page, /api\.suggest\(\{ category, style, platform, project_id: project\.id \}\)/)
})
