// The finish card's "What you get" list and "Using it in Unity" lines (plan 2.4).
//
// The export stage writes both: metrics.finish_lines (at most six {id, text, state, term}) and metrics.unity_howto
// (three or more lines; a flying creature gets a fourth). Older exports have neither, so the same lines are built here from what the export, prep and rig
// versions do report: the size check, the Unity report's assigned textures, clips and controller, the collider and
// the files. A line whose facts are missing is left out rather than guessed.
import { creditText, selectedVersion, STAGES, type Asset, type AssetSummary, type Check, type CheckTier, type FinishLine, type LibraryHairMetrics, type StageId, type Version } from '../api'
import { checkFix, checkPassed, checkSentence, isNote, joinAnd, measuredSize, metres, movesPlain, sizeAxisOf, type FixAction } from '../help'

export type UnityClip = { name: string; loop?: boolean }
export type UnityParam = string | { name: string; type?: string }
export type UnityReport = {
  ok?: boolean
  prefab?: string
  avatar?: string
  // 3.6: how the humanoid skeleton was mapped.
  avatar_mapping?: 'explicit' | 'auto' | 'generic' | string
  humanoidValid?: boolean
  // 3.1: the maps the importer put on the material (metallic_smoothness among them once it is connected).
  texturesAssigned?: string[]
  // 3.3: each clip and whether it loops, and the controller that was built.
  clips?: (UnityClip | string)[]
  // The controller: a path string from older importers, an object from newer ones.
  controller?: string | { path?: string; states?: string[]; parameters?: UnityParam[]; locomotion?: unknown; roles?: unknown; moreMoves?: unknown; applyRootMotion?: boolean } | null
  avatar_mapping_by?: 'names' | 'shape' | string
  hitboxCount?: number
  movementShape?: string
  // 3.4: the collision shapes on the prefab, lightmap UVs and how detail levels change.
  colliderCount?: number
  colliderKinds?: string[]
  secondaryUV?: boolean
  lodFadeMode?: string
  importer_version?: string | number
  warnings?: string[]
  errors?: string[]
}

export const RIGGED_CATEGORIES = /^(humanoid|quadruped|winged|multileg|serpent)$/
// Clips that should loop (3.3): the plan's cyclic names, matched anywhere in the clip name.
export const CYCLIC_CLIP = /(idle|walk|run|trot|jog|sprint|swim|slither|crawl|fly|flap|glide|hover|loop)/i

export function unityReport(v: Version | undefined): UnityReport | null {
  const r = v?.metrics.unity_report
  return r && typeof r === 'object' ? (r as UnityReport) : null
}

export function checksOf(v: Version | undefined): Check[] {
  return v && Array.isArray(v.metrics.checks) ? (v.metrics.checks as Check[]) : []
}

const STAGES_WITH_FINISH_CHECKS: StageId[] = ['export', 'prep', 'rig']

// A check by id among the kept export, prep and rig versions.
export function findCheck(asset: Asset, id: string): Check | null {
  for (const s of STAGES_WITH_FINISH_CHECKS) {
    const c = checksOf(selectedVersion(asset, s)).find((x) => (x.id ?? x.name) === id)
    if (c) return c
  }
  return null
}

// Every failing check on the kept versions of all six steps, counted one way everywhere: the finish card's "needs a
// look" list, the finished bar on the earlier step pages and this number are the same set.
export function failingCheckCount(asset: Asset): number {
  return attentionItems(asset).length
}

export type AttentionItem = { stage: StageId; check: Check; id: string; text: string; rank: number; tier: CheckTier }

// What changes the finished character comes first: which way it faces, the face, materials, paint, the rig; then the rest.
const ATTENTION_ORDER: RegExp[] = [
  /^(facing|facing_tests|clips_face_forward)$/,
  /^(face_|hair_|eyes?_|bald_picture|straight_on|look_applied$)/,
  /^(metal_mixed|materials_connected|albedo_range|normal_map_upright|textures_full_size)$/,
  /^(texture_sharp|texture_colour_matches_picture|texture_matches_picture|bake_matches|baked_light|even_lighting|soft_light|hist_dist|texture_padding|atlas_used|coverage|mirror_iou)$/,
  /^(bones|single_root|weight_coverage|max_influences|weights_normalised|rig_restore|clips|library_clips|clips_loop|controller_ready|springs|springs_shipped|joins|limb_joins|legs_moved|wings_found|movement_shape|placement_exact|unity_humanoid_avatar|hitbox_.+)$/,
]

export function attentionRank(id: string): number {
  const i = ATTENTION_ORDER.findIndex((re) => re.test(id))
  return i < 0 ? ATTENTION_ORDER.length : i
}

// Every failed check on the version kept for each step. A failure on a version that is not the kept one does not count.
// A check that two steps both report (a clean-up check repeated by the hand-off, say) is one item, with the value from the
// latest step that reports it: if that step passes it, the item is gone. The tier is the backend's (check_tiers.py); a
// check from a payload that has none is worth a look, never decided here.
// A check that could not be measured (backend quality.not_measured): a note with its reason, never a problem. It never
// makes an asset not ready, never adds to the count and never stops autopilot.
export function isUnmeasured(check: Check): boolean {
  return check.vars?.measured === false
}

// The kept checks of every step, one per check id: the latest step that reports it wins.
function latestChecks(asset: Asset): Map<string, { stage: StageId; check: Check }> {
  const latest = new Map<string, { stage: StageId; check: Check }>()
  for (const stage of STAGES) {
    for (const c of checksOf(selectedVersion(asset, stage))) latest.set(c.id ?? c.name, { stage, check: c })
  }
  return latest
}

export function attentionItems(asset: Asset): AttentionItem[] {
  const ctx = { platform: asset.platform_target, category: asset.category }
  const out: AttentionItem[] = []
  for (const [id, { stage, check }] of latestChecks(asset)) {
    // Notes stay off the finished card, except wheels on a vehicle that should float: from words nothing else says it, and
    // as advice it stays out of every count that makes an asset need a look.
    if (checkPassed(check) || isUnmeasured(check) || (isNote(check) && id !== 'wheels_left')) continue
    out.push({ stage, check, id, text: checkSentence(check, ctx), rank: attentionRank(id), tier: isNote(check) ? 'advice' : check.tier ?? 'look' })
  }
  return out.sort((a, b) => a.rank - b.rank || STAGES.indexOf(a.stage) - STAGES.indexOf(b.stage))
}

// The checks that could not be measured, as plain notes ("Not measured: ... was not checked, because ...").
export function notMeasuredNotes(asset: Asset): string[] {
  const ctx = { platform: asset.platform_target, category: asset.category }
  const out: string[] = []
  for (const { check } of latestChecks(asset).values()) {
    if (!checkPassed(check) && isUnmeasured(check)) out.push(checkSentence(check, ctx))
  }
  return out
}

// Whether a finished asset is ready, for every line that says so: a "likely to show in the game" item means not ready.
export function readiness(items: AttentionItem[]): { ready: boolean; title: string; status: string; next: string } {
  const ready = !items.some((i) => i.tier === 'likely')
  return ready
    ? { ready, title: 'Your asset is ready', status: 'Your asset is ready to hand to the game.', next: 'Download the files or hand them to your game engine.' }
    : { ready, title: 'Your asset is not ready yet', status: 'Your asset is not ready yet: something is likely to show in the game.', next: 'Fix what is likely to show before you use it; the files can still be downloaded as they are.' }
}

// How many failed checks count against the asset, by tier. The project card and its filter read this: a "likely" or a
// "look" item means the asset needs a look; advice never does.
export function assetAttention(asset: AssetSummary | Asset): { likely: number; look: number } {
  const items = attentionItems(asset as Asset)
  return { likely: items.filter((i) => i.tier === 'likely').length, look: items.filter((i) => i.tier === 'look').length }
}


// The short line a person reads for a check: the first sentence without its brackets, cut at the first comma, semicolon
// or colon when it is long, and at a word as a last resort. Never an ellipsis: the rest is the "Why".
export function oneLine(text: string, max = 100): string {
  const first = (text.replace(/\s*\([^)]*\)/g, '').split(/(?<=[.!?])\s+(?=[A-Z])/)[0] ?? text).trim().replace(/[.:;,]+$/, '')
  if (first.length <= max) return first
  const clause = first.slice(25).search(/[,;:]/)
  if (clause >= 0 && clause + 25 <= max + 20) return first.slice(0, clause + 25)
  const cut = first.slice(0, max)
  return cut.slice(0, Math.max(cut.lastIndexOf(' '), 40)).replace(/\s+(and|or|of|the|a|to|so|that|in|on|with)$/i, '')
}

export const TIER_ORDER: CheckTier[] = ['likely', 'look', 'advice']

// The items of each tier, in the order the finished page shows them.
export function itemsByTier(items: AttentionItem[]): Record<CheckTier, AttentionItem[]> {
  return { likely: items.filter((i) => i.tier === 'likely'), look: items.filter((i) => i.tier === 'look'), advice: items.filter((i) => i.tier === 'advice') }
}

const COUNT_WORDS = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten']
const countWord = (n: number) => COUNT_WORDS[n] ?? String(n)

// The one-line verdict. A "likely to show" item means not ready; "worth a look" items mean ready with things to check; advice
// never changes the status. It never says the asset failed.
export function verdictLine(items: AttentionItem[]): string {
  if (items.length === 0) return 'Ready to use. Every check passed.'
  const t = itemsByTier(items)
  const n = t.likely.length
  const m = t.look.length
  const k = t.advice.length
  const likely = n ? `${countWord(n)} ${n === 1 ? 'thing is' : 'things are'} likely to show in the game` : ''
  const look = m ? `${countWord(m)} ${m === 1 ? 'thing' : 'things'} worth a look` : ''
  const advice = k ? `${countWord(k)} ${k === 1 ? 'note is' : 'notes are'} advice only` : ''
  const cap = (x: string) => x[0].toUpperCase() + x.slice(1)
  if (n) return `Not ready to use yet. ${cap([likely, look, advice].filter(Boolean).join(', '))}.`
  if (m) return `Ready to use, with ${[look, advice].filter(Boolean).join(', ')}.`
  return `Ready to use. ${cap(advice)}.`
}

// (The clean-up's old `facing` check compared the turn with the test that chose it, so it is not read here any more.)
const FACING_IDS = ['facing_tests', 'clips_face_forward']

// The facing checks that exist on the kept versions.
export function facingChecks(asset: Asset): Check[] {
  const out: Check[] = []
  for (const stage of STAGES) for (const c of checksOf(selectedVersion(asset, stage))) if (FACING_IDS.includes(c.id ?? c.name)) out.push(c)
  return out
}

// True only when a facing check exists and every one that exists passed. Never says more than the checks do.
export function facesForward(asset: Asset): boolean {
  const fc = facingChecks(asset)
  return fc.length > 0 && fc.every(checkPassed)
}

// The step whose kept version holds a check, so a message can say where it is (UI-12).
export function findCheckStage(asset: Asset, id: string): StageId | null {
  for (const s of STAGES_WITH_FINISH_CHECKS) {
    if (checksOf(selectedVersion(asset, s)).some((x) => (x.id ?? x.name) === id)) return s
  }
  return null
}

export function unityClips(rep: UnityReport | null): UnityClip[] {
  if (!rep || !Array.isArray(rep.clips)) return []
  return rep.clips.map((c) => (typeof c === 'string' ? { name: c } : c)).filter((c) => c && typeof c.name === 'string')
}

export function controllerParams(rep: UnityReport | null): string[] {
  const c = rep?.controller
  // An older importer wrote only the controller's path: a controller exists but its parameters are unknown.
  const ps = c && typeof c === 'object' ? c.parameters : undefined
  if (!Array.isArray(ps)) return []
  // Newer importers write "Attack:Trigger"; the name is before the colon.
  return ps
    .map((p) => (typeof p === 'string' ? p : p?.name))
    .filter((p): p is string => typeof p === 'string')
    .map((p) => p.split(':')[0])
}

const TRIGGER_ORDER = ['Attack', 'Hit', 'Die', 'Jump']
const TRIGGER_WORDS: Record<string, string> = { Attack: 'Attack', Hit: 'Get hit', Die: 'Die', Jump: 'Jump' }
const LOCO_VERBS: [RegExp, string][] = [
  [/idle/i, 'stands still'],
  [/walk/i, 'walks'],
  [/run|trot|jog|sprint/i, 'runs'],
]

// What the controller does: the locomotion moves that exist and the one-off triggers. Null without Speed.
export function controllerMoves(rep: UnityReport | null, clipNames: string[]): { loco: string[]; triggers: string[] } | null {
  const params = controllerParams(rep)
  if (!params.includes('Speed')) return null
  const names = clipNames.length ? clipNames : unityClips(rep).map((c) => c.name)
  const loco = LOCO_VERBS.filter(([re]) => names.some((n) => re.test(n))).map(([, verb]) => verb)
  const triggers = TRIGGER_ORDER.filter((t) => params.includes(t))
  return { loco: loco.length ? loco : ['stands still', 'walks', 'runs'], triggers }
}

const num = (x: unknown): number | null => (typeof x === 'number' && Number.isFinite(x) ? x : null)

function clipNamesOf(exp: Version): string[] {
  const m = exp.metrics.clips
  if (Array.isArray(m)) return m.map((c) => (typeof c === 'string' ? c : (c as { name?: string })?.name)).filter((c): c is string => typeof c === 'string')
  return unityClips(unityReport(exp)).map((c) => c.name)
}

function sanitize(raw: unknown): FinishLine[] {
  if (!Array.isArray(raw)) return []
  return raw
    .filter((l): l is FinishLine => !!l && typeof l === 'object' && typeof (l as FinishLine).text === 'string')
    .map((l, i): FinishLine => ({ id: String(l.id ?? i), text: l.text, state: l.state === 'warn' ? 'warn' : 'ok', term: typeof l.term === 'string' ? l.term : undefined, check: typeof l.check === 'string' ? l.check : undefined }))
    .slice(0, 6)
}

// The card's lines. The words "front facing forward" are taken off any line when a facing check failed, whoever wrote it.
export function finishLines(asset: Asset): FinishLine[] {
  const lines = baseFinishLines(asset)
  if (!facingChecks(asset).some((c) => !checkPassed(c))) return lines
  return lines.map((l) => ({ ...l, text: l.text.replace(/,? ?front facing forward/i, '') }))
}

function baseFinishLines(asset: Asset): FinishLine[] {
  const exp = selectedVersion(asset, 'export')
  if (!exp) return []
  if (Array.isArray(exp.metrics.finish_lines)) return sanitize(exp.metrics.finish_lines)

  const lines: FinishLine[] = []
  const rep = unityReport(exp)
  const ctx = { platform: asset.platform_target, category: asset.category }
  const failed = (c: Check | null) => !!c && !checkPassed(c)
  const warnFrom = (id: string, c: Check, term?: string): FinishLine => ({ id, text: checkSentence(c, ctx), state: 'warn', term, check: c.id ?? c.name })

  // 1. Size, and the front when prep checked it (3.2).
  const axis = sizeAxisOf(asset.category)
  const size = axis && axis !== 'grid' ? measuredSize(selectedVersion(asset, 'prep')?.metrics, asset.category) : null
  if (size) {
    const sc = findCheck(asset, 'size_m') ?? findCheck(asset, 'height_m')
    const facing = findCheck(asset, 'facing_tests')
    const bad = failed(sc) ? sc : failed(facing) ? facing : null
    lines.push({
      id: 'size',
      text: `Real size: ${metres(size.value)} m ${size.word}${facesForward(asset) ? ', front facing forward' : ''}.`,
      state: bad ? 'warn' : 'ok',
      term: 'size_m',
      check: bad ? (bad.id ?? bad.name) : undefined,
    })
  }
  // 1b. Scenery on a grid: snapped with its anchor on the corner, or the grid check that failed.
  if (axis === 'grid') {
    const pm = selectedVersion(asset, 'prep')?.metrics
    const gf = findCheck(asset, 'grid_fit')
    if (failed(gf)) lines.push(warnFrom('grid', gf!, 'grid'))
    else if (pm?.grid_fit === true) {
      const g = num(pm.grid_m) ?? num(gf?.vars?.grid)
      lines.push({ id: 'grid', text: `Snaps to a ${g !== null ? metres(g) + ' m ' : ''}grid, pivot on the corner, ready for baked lighting.`, state: 'ok', term: 'grid' })
    }
  }

  // 2. Surface: metal and shine reach Unity (3.1).
  const mc = findCheck(asset, 'materials_connected')
  if (mc && !checkPassed(mc)) lines.push(warnFrom('surface', mc, 'metal_shine'))
  else if (mc || rep?.texturesAssigned?.includes('metallic_smoothness')) lines.push({ id: 'surface', text: 'Looks right in Unity: colour, bumps, shadows, metal and shine are connected.', state: 'ok', term: 'metal_shine' })

  // 3. Movement: loops and the controller (3.3).
  if (RIGGED_CATEGORIES.test(asset.category)) {
    const loops = findCheck(asset, 'clips_loop')
    const ctrl = findCheck(asset, 'controller_ready')
    const moves = controllerMoves(rep, clipNamesOf(exp))
    if (failed(loops)) lines.push(warnFrom('movement', loops!, 'loop'))
    else if (failed(ctrl)) lines.push(warnFrom('movement', ctrl!, 'animator_controller'))
    else if (moves) {
      const t = moves.triggers
      const oneOff = t.length ? `; the ${joinAnd(t.map((x) => TRIGGER_WORDS[x] ?? x))} triggers each play that move once` : ''
      lines.push({ id: 'movement', text: `Ready to move: in Unity's Animator, set the Speed value and the character ${joinAnd(moves.loco)}${oneOff}.`, state: 'ok', term: 'animator_controller' })
    }
  }

  // 3b. Creature moves (3.7). Humanoids get the shared animations line instead.
  const rig = selectedVersion(asset, 'rig')
  if (rig && RIGGED_CATEGORIES.test(asset.category) && asset.category !== 'humanoid') {
    const moves = movesPlain(rig.metrics.clips)
    const missing = movesPlain(rig.metrics.missing_clips)
    const cc = findCheck(asset, 'clips')
    if (missing.length || failed(cc)) lines.push({ id: 'moves', text: cc && failed(cc) ? checkSentence(cc, ctx) : `Moves: ${moves.length ? joinAnd(moves) + '; ' : ''}could not make ${joinAnd(missing)}.`, state: 'warn', term: 'moves', check: 'clips' })
    else if (moves.length) lines.push({ id: 'moves', text: `Moves: ${joinAnd(moves)}.`, state: 'ok', term: 'moves' })
  }

  // 4. Collision: the body shape for moving and the hit boxes (4.2) when the rig fitted them.
  const hb = hitboxSummary(asset)
  if (hb) {
    const shape = movementShapeWord(exp.params.movement_shape, hb.movement_default)
    const boxes = hb.mode === 'simple' ? 'hit boxes (invisible shapes that show where a hit lands) for the head and body' : `${hb.count} hit boxes (invisible shapes that show where a hit lands) that follow the animation`
    const cover = findCheck(asset, 'hitbox_cover')
    const over = findCheck(asset, 'hitbox_overreach')
    const bad = failed(cover) ? cover : failed(over) ? over : null
    if (bad) lines.push(warnFrom('collision', bad, 'hitboxes'))
    else lines.push({ id: 'collision', text: shape ? `Bumps into things (collision): a ${shape} for moving and ${boxes}.` : `Bumps into things (collision): ${boxes}.`, state: 'ok', term: 'hitboxes' })
  }
  // 4b. Props and scenery: the collision shapes the export chose (3.4), or the first failing collision check.
  const cp = findCheck(asset, 'collider_present')
  if (!hb && exp.params.collider !== 'none' && exp.metrics.collider_shape !== 'none') {
    const bad = ['collider_present', 'openings_clear', 'collider_count', 'collider_triangles'].map((id) => findCheck(asset, id)).find(failed)
    if (bad) lines.push(warnFrom('collision', bad, bad.id === 'collider_present' ? 'collider' : (bad.id ?? 'collider')))
    else {
      const phrase = collisionPhrase(exp, rep, !!cp)
      if (phrase) {
        const open = findCheck(asset, 'openings_clear')
        const opened = open && checkPassed(open) && num(open.vars?.openings) !== 0
        lines.push({ id: 'collision', text: `Collision: ${phrase}${opened ? ', and doorways and gaps stay open' : ''}.`, state: 'ok', term: 'collider' })
      }
    }
  }

  // 4c. Attachment points on rigged characters and creatures (hands, back, head...).
  const sk = exp.metrics.sockets as { count?: number; names?: string[] } | undefined
  if (sk && typeof sk === 'object' && sk.count && Array.isArray(sk.names) && sk.names.length) {
    const words: Record<string, string> = { Socket_Hand_R: 'right hand', Socket_Hand_L: 'left hand', Socket_Forearm_R: 'right forearm', Socket_Forearm_L: 'left forearm', Socket_Back: 'back', Socket_Hip_L: 'left hip', Socket_Hip_R: 'right hip', Socket_Head: 'head', Socket_Chest: 'chest', Socket_Mouth: 'mouth' }
    const names = sk.names.map((n) => words[n] ?? n.replace(/^Socket_/, '').replace(/_/g, ' ').toLowerCase())
    lines.push({ id: 'sockets', text: `Sockets (attachment points): ${joinAnd(names)}, ready for weapons and gear.`, state: 'ok', term: 'socket' })
  }

  // 5a. Lighting (3.9): painted-on shadows removed by prep, or still in the colours.
  const bl = findCheck(asset, 'baked_light')
  if (failed(bl)) lines.push(warnFrom('lighting', bl!, 'baked_light'))
  else if ((selectedVersion(asset, 'prep')?.metrics.even_finish as { used?: boolean } | undefined)?.used === true) lines.push({ id: 'lighting', text: "Lighting: evened out, so it reacts to your game's lights.", state: 'ok', term: 'even_finish' })
  else if (selectedVersion(asset, 'prep')?.metrics.delight_applied === true) lines.push({ id: 'lighting', text: "Lighting: painted-on shadows removed, so it reacts to your game's lights.", state: 'ok', term: 'baked_light' })

  // 5. Category special: shared human animations (3.6).
  if (asset.category === 'humanoid') {
    const av = findCheck(asset, 'unity_humanoid_avatar')
    const isHuman = av ? checkPassed(av) : rep?.avatar ? /human/i.test(rep.avatar) : null
    if (isHuman === true) {
      const own = num(av?.vars?.own)
      const shared = num(av?.vars?.shared) ?? 0
      const fmt = (x: number) => x.toLocaleString('en-US')
      const text = own === null
        ? `Unity reads the skeleton as a person, so its ${fmt(num(av?.value) ?? 0)} human moves work on this character.`
        : shared > 0
          ? `Unity reads the skeleton as a person: its ${fmt(own)} own moves and the ${fmt(shared)} shared moves in the clip file all play on it. Moves from the other animation pack can be added one at a time under Moves.`
          : `Unity reads the skeleton as a person: its ${fmt(own)} own moves all play on it.`
      lines.push({ id: 'shared_animations', text, state: 'ok', term: 'avatar', check: undefined })
    } else if (isHuman === false) {
      lines.push({ id: 'shared_animations', text: 'Shared animations: not available for this character; it still walks and idles.', state: 'warn', term: 'avatar', check: av ? (av.id ?? av.name) : undefined })
    }
  }

  // Hair as its own material (vgac/hairmat.py): its texels per cm and the one more draw call.
  const hm = selectedVersion(asset, 'prep')?.metrics.hair_material as { use?: boolean; tex?: number; texels_per_cm?: number } | undefined
  if (hm?.use && exp.metrics.hair_material) {
    lines.push({ id: 'hair_material', text: `Hair material (its own texture and shader): ${num(hm.texels_per_cm)?.toFixed(1) ?? 'more'} texels per cm on the hair, one more draw call per character.`, state: 'ok', term: 'hair_material' })
  }

  // Hair from the library (docs/HAIR-LIBRARY-PLAN.md section 6): the style, its own material, whether it sways, and
  // the credit to the style's author.
  const lib = selectedVersion(asset, 'prep')?.metrics.hair_library as LibraryHairMetrics | undefined
  if (lib?.attached) {
    const bound = findCheck(asset, 'hair_bound')
    const sway = num(bound?.vars?.groups_swaying) ?? 0
    const name = lib.name ?? (lib.style ?? '').replace(/_/g, ' ')
    if (failed(bound)) lines.push(warnFrom('hair_library', bound!, 'hair_library'))
    else
      lines.push({
        id: 'hair_library',
        text: `Hair from the library (ready-made hairstyles): "${name}"${num(lib.triangles) !== null ? `, ${num(lib.triangles)!.toLocaleString('en-US')} triangles` : ''}, in its own material${sway > 0 ? ', and it sways with spring bones (small extra bones that sway on their own)' : ', moving with the head'}.${creditText(lib.credit) ? ` Credit: ${creditText(lib.credit)}.` : ''}`,
        state: 'ok',
        term: 'hair_library',
      })
  }

  // 6. Engine files.
  const files: string[] = []
  if (exp.files.fbx) files.push('FBX (Unity, Godot)')
  if (exp.files.glb) files.push('GLB (web)')
  if (exp.files.prefab || exp.files.unitypackage || rep?.prefab) files.push('a ready Unity prefab')
  if (files.length) lines.push({ id: 'files', text: `Files: ${joinAnd(files)}.`, state: 'ok', term: 'formats' })

  // Six lines as the backend writes them, seven when the lighting line is there too.
  return lines.slice(0, 6 + (lines.some((l) => l.id === 'lighting') ? 1 : 0) + (lines.some((l) => l.id === 'sockets') ? 1 : 0)
    + (lines.some((l) => l.id === 'hair_material') ? 1 : 0) + (lines.some((l) => l.id === 'hair_library') ? 1 : 0))
}

const PRIMITIVE_WORD: Record<string, string> = { box: 'one box', sphere: 'one ball', capsule: 'one capsule', hull: 'one wrapped shape' }

// The collision in a few words (3.4): "one box", "3 fitted shapes", "its exact shape". From the export metrics
// (collider_count, collider_shape, collider_kinds), else the Unity report (colliderCount, colliderKinds), else the
// older collider_parts count. Null when nothing says or there is no collision.
export function collisionPhrase(exp: Version, rep: UnityReport | null, present = false): string | null {
  const m = exp.metrics
  const shape = typeof m.collider_shape === 'string' ? m.collider_shape : null
  if (shape === 'none') return null
  const kinds = (Array.isArray(m.collider_kinds) ? m.collider_kinds : Array.isArray(rep?.colliderKinds) ? rep!.colliderKinds : []).filter((k): k is string => typeof k === 'string')
  const count = num(m.collider_count) ?? num(rep?.colliderCount) ?? num(m.collider_parts) ?? (Array.isArray(m.colliders) ? m.colliders.length : null) ?? (present ? 1 : null)
  if (shape === 'mesh' || (kinds.length === 1 && kinds[0] === 'mesh')) return 'its exact shape'
  if (count === null || count <= 0) return null
  if (count > 1) return `${count.toLocaleString('en-US')} fitted shapes`
  const kind = kinds[0] ?? (shape === 'trunk' ? 'capsule' : 'hull')
  return PRIMITIVE_WORD[kind] ?? 'one wrapped shape'
}

type HitboxMetrics = { count: number; mode?: string; fallback?: boolean; movement_default?: string }

// metrics.hitboxes on the kept rig version when it fitted some (4.2).
export function hitboxSummary(asset: Asset): HitboxMetrics | null {
  const h = selectedVersion(asset, 'rig')?.metrics.hitboxes as Partial<HitboxMetrics> & { failed?: boolean } | undefined
  if (!h || typeof h !== 'object' || h.failed || h.mode === 'none' || !num(h.count)) return null
  return { count: num(h.count)!, mode: h.mode, fallback: h.fallback, movement_default: h.movement_default }
}

// "standing capsule", "lying capsule" or "box"; null for none.
function movementShapeWord(chosen: unknown, fallback: string | undefined): string | null {
  const k = typeof chosen === 'string' && chosen !== 'auto' ? chosen : (fallback ?? 'upright')
  return k === 'none' ? null : k === 'along' ? 'lying capsule' : k === 'box' ? 'box' : 'standing capsule (capsule collider)'
}

// The Fix for a warn line: its named check, else the check with the line's id, when that check failed.
export function finishLineFix(asset: Asset, line: FinishLine): FixAction | null {
  if (line.state !== 'warn') return null
  const c = findCheck(asset, line.check ?? line.id)
  return c ? checkFix(c) : null
}

// The showcase scene the Unity import placed the asset in (PHOTOREAL-PLAN phase 1), as one plain line.
export function showcaseLine(exp: Version | undefined): string | null {
  const path = (unityReport(exp) as { showcase?: unknown } | null)?.showcase
  return typeof path === 'string' && path ? `Open the scene \`VGAC Showcase\` (in \`${path.replace(/\/[^/]*$/, '')}\`) to see it in good light.` : null
}

// "Using it in Unity": the export's own lines, else the controller lines (3.3) when a Speed controller was built;
// then the showcase line when there is a showcase scene.
export function unityHowto(asset: Asset): string[] | null {
  const lines = unityHowtoLines(asset)
  const show = showcaseLine(selectedVersion(asset, 'export'))
  return show ? [...(lines ?? []), show] : lines
}

function unityHowtoLines(asset: Asset): string[] | null {
  const exp = selectedVersion(asset, 'export')
  if (!exp) return null
  const own = exp.metrics.unity_howto
  if (Array.isArray(own)) {
    const lines = own.filter((l): l is string => typeof l === 'string' && l.trim().length > 0)
    return lines.length ? lines : null
  }
  const rep = unityReport(exp)
  const moves = controllerMoves(rep, clipNamesOf(exp))
  if (!moves) return null
  const prefab = rep?.prefab ?? exp.files.prefab
  const out = [
    'Open the project in Unity Hub with Add > Add project from disk; New project makes an empty one.',
    prefab ? `Drag the prefab from \`${prefab}\` into your scene.` : 'Drag the prefab into your scene.',
    'Drag the .prefab, not the .fbx with the same name: the model file shows its collision shape as a white block.',
    'In your movement script, set the speed every frame: `animator.SetFloat("Speed", speed);`',
  ]
  const [first, ...rest] = moves.triggers.filter((t) => t !== 'Jump' || asset.category === 'humanoid')
  if (first) out.push(`For one-off moves, call \`animator.SetTrigger("${first}");\`${rest.length ? ` (or ${rest.map((t) => `\`"${t}"\``).join(', ')})` : ''}.`)
  if (hitboxSummary(asset)) out.push('Hit boxes are trigger colliders named Hit_Head, Hit_Chest and so on under the bones; check the name in OnTriggerEnter to know where a hit landed.')
  return out
}
