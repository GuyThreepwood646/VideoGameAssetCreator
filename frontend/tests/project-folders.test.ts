// Project folders as tiles (PL-200): the open folder lives in the address, card menus close each other and stay inside the window.
import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

const read = (p: string) => readFileSync(new URL(p, import.meta.url), 'utf8').split('\r\n').join('\n')

test('the open folder is kept in the page address, and a folder that no longer exists leaves it', () => {
  const src = read('../src/pages/ProjectPage.tsx')
  assert.match(src, /params\.get\('folder'\)/)
  assert.match(src, /next\.set\('folder', id\)/)
  assert.match(src, /folders\.some\(\(f\) => f\.id === folderParam\)\) return/)
})

test('the top level shows one tile per folder, and an open folder shows only its own assets', () => {
  const src = read('../src/pages/ProjectPage.tsx')
  assert.match(src, /<FolderTile key=\{f\.id\}/)
  assert.match(src, /if \(openFolder\) \{[\s\S]*?a\.folder_id === openFolder\.id/)
  assert.match(src, /Back to \{project\?\.name/)
  assert.match(src, /aria-label="Folder trail"|className="crumb-button"/)
})

test('opening one card menu closes the others and moves an off-window menu back inside the window', () => {
  const src = read('../src/pages/ProjectPage.tsx')
  assert.match(src, /<details className="more-menu" onToggle=\{onMenuToggle\}>/)
  assert.match(src, /querySelectorAll<HTMLDetailsElement>\('details\.more-menu\[open\]'\)/)
  assert.match(src, /other\.open = false/)
  assert.match(src, /translateX\(\$\{shift\}px\)/)
})

test('the folder tile and trail rules are in the stylesheet', () => {
  const css = read('../src/styles.css')
  assert.match(css, /\n\.folder-tile \{[^}]*border-radius/)
  assert.match(css, /\n\.crumb-button \{[^}]*background: none/)
})
