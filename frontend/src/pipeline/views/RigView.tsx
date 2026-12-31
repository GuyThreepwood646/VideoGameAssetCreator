import { useCallback, useEffect, useMemo, useState } from 'react'
import { api, libraryUrl, type ItemSuggestionState, type SoftSpot, type SuggestionAnswer, type Version, settingsOf } from '../../api'
import { Info } from '../../components/Info'
import { Disclosure } from '../../components/ui'
import { CellSheet } from '../../components/CellSheet'
import { useRefData } from '../../refdata'
import { clipLabel, joinAnd, libraryMissingLine, movesLine, movesPlain, movesSourceLine, PLACING_STILL } from '../../help'
import { MovesPanel } from '../MovesPanel'
import Viewer, { hitShapesOf, type BoneSegment, type BonesSpace, type ClipInfo, type HitboxDoc } from '../../Viewer'
import { isMultiPoint, pointTool } from '../../declaredPoints'
import type { ViewerModel } from '../../viewerTool'
import { DeclaredPointsPanel, SuggestionBlock, useDeclaredPoints } from './DeclaredPoints'
import { SoftSpotsPanel } from './SoftSpotsPanel'
import { modelCentreX, modelHeight, softSpotTool } from './softSpotTool'
import { useEditHistory } from '../../editHistory'
import { askLabel, canAsk, isRunning, pendingSuggestion, suggestionPoints } from '../../suggestion'
import { useRef } from 'react'
import type { Vec3 } from '../../movingRegion'
import { growHighlight, type CutRow, type HighlightPart, type MovingGroup } from '../../movingHighlight'
import type { RegionHighlight } from '../../regionOverlay'
import * as THREE from 'three'

type RigInfo = { template?: string; bone_segments?: BoneSegment[]; bone_segments_gltf?: BoneSegment[]; bones?: BoneSegment[] }
// metrics.hitboxes on the rig version (4.2).
type HitboxSummary = { count?: number; mode?: string; fit?: string; fallback?: boolean; failed?: boolean; regions_found?: ({ id?: string; label?: string } | string)[] }

// A JSON file of this version, fetched once per url; null until it arrives or when it is missing.
function useJsonFile<T>(url: string | undefined): { data: T | null; error: string | null } {
  const [state, setState] = useState<{ data: T | null; error: string | null }>({ data: null, error: null })
  useEffect(() => {
    let alive = true
    setState({ data: null, error: null })
    if (!url) return
    fetch(url)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`)
        return r.json() as Promise<T>
      })
      .then((d) => alive && setState({ data: d, error: null }))
      .catch((e) => alive && setState({ data: null, error: e instanceof Error ? e.message : String(e) }))
    return () => {
      alive = false
    }
  }, [url])
  return state
}

// The hit box line under the intro (4.2 states): null when there is nothing to say (no skeleton, older versions).
function hitboxLine(summary: HitboxSummary | null, doc: HitboxDoc | null): { text: string; warn: boolean } | null {
  const mode = summary?.mode ?? doc?.mode
  const count = typeof summary?.count === 'number' ? summary.count : (doc?.count ?? (doc ? hitShapesOf(doc).length : undefined))
  if (summary?.failed) return { text: 'We could not fit hit boxes on this skeleton; it still has its body shape for moving.', warn: true }
  if (mode === 'none') return { text: 'No hit boxes. The body shape still keeps it out of walls.', warn: false }
  if (count === undefined || count === 0) return null
  if (summary?.fallback ?? doc?.fallback) return { text: 'Hit boxes: one for the body and one for the head. We could not tell the limbs apart on this skeleton.', warn: false }
  return { text: `Hit boxes: ${count} invisible shapes that show where a hit lands, fitted to the body. They move with the skeleton so hits land where they look.`, warn: false }
}

export function RigView({ version, category }: { version: Version; category?: string }) {
  // A category with no skeleton (a building, a prop) does not animate, so the movement question is not asked (F7).
  const { ref } = useRefData()
  const hasSkeleton = !category || !ref || ref.categories.find((c) => c.id === category)?.rig_engine !== 'none'
  const animGlb = libraryUrl(version.files.anim_glb)
  const glb = animGlb ?? libraryUrl(version.files.glb)
  const rigInfoUrl = libraryUrl(version.files.rig_info)
  const strip = libraryUrl(version.files.bend_strip ?? version.files.bend_test)
  const animStrip = libraryUrl(version.files.anim_strip)
  const [bones, setBones] = useState<BoneSegment[] | null>(null)
  const [bonesSpace, setBonesSpace] = useState<BonesSpace>('gltf')
  const [rigError, setRigError] = useState<string | null>(null)
  const hitFile = useJsonFile<HitboxDoc>(libraryUrl(version.files.hitboxes))
  const clipFile = useJsonFile<{ clips?: ClipInfo[] }>(animGlb ? libraryUrl(version.files.anim_clips) : undefined)

  useEffect(() => {
    let alive = true
    setBones(null)
    setRigError(null)
    if (!rigInfoUrl) return
    fetch(rigInfoUrl)
      .then((r) => {
        if (!r.ok) throw new Error(`rig_info HTTP ${r.status}`)
        return r.json() as Promise<RigInfo>
      })
      .then((info) => {
        if (!alive) return
        // Prefer the glTF-axis segments; older rig_info only has Blender's (the viewer then also tries Z up).
        const gltf = Array.isArray(info.bone_segments_gltf) && info.bone_segments_gltf.length > 0
        const segs = (gltf ? info.bone_segments_gltf : (info.bone_segments ?? info.bones)) ?? []
        setBonesSpace(gltf ? 'gltf' : 'unknown')
        setBones(segs.filter((b) => Array.isArray(b.head) && Array.isArray(b.tail)))
      })
      .catch((e) => alive && setRigError(e instanceof Error ? e.message : String(e)))
    return () => {
      alive = false
    }
  }, [rigInfoUrl])

  const m = version.metrics
  const boneCount = typeof m.bones === 'number' ? m.bones : bones?.length
  const template = settingsOf(version).template_label ?? m.template ?? settingsOf(version).template
  const summary = m.hitboxes && typeof m.hitboxes === 'object' ? (m.hitboxes as HitboxSummary) : null
  const hitDoc = hitFile.data && hitFile.data.mode !== 'none' ? hitFile.data : null
  const hbLine = hitboxLine(summary, hitFile.data)
  const hitNames = hitShapesOf(hitDoc).map((h) => h.label || h.region || h.name || '?')
  // The rig stage renames humanoid bones by geometry (metrics.rig_restore.bone_names).
  const restore = m.rig_restore && typeof m.rig_restore === 'object' ? (m.rig_restore as { bone_names?: { corrected?: boolean } }) : null
  const namesFixed = restore?.bone_names?.corrected === true
  const moves = movesLine(m.clips)
  const movesFrom = movesSourceLine(m)
  const missing = movesPlain(m.missing_clips)
  // A humanoid whose shared clip library is not on this PC (the check library_missing says the same in the check list).
  const libMissing = Array.isArray(m.library_missing) && m.library_missing.length > 0
  // rig.carry (WP-27): a rig on a separated clean-up keeps the rig the arm was separated on, or says why it could not.
  const carried = m.rig_method === 'carry'
  const carryWhy = typeof m.carry_why === 'string' ? m.carry_why : null
  // WP-75: the rig step separates an arm the 3D build joined to the body, or says why it left it joined.
  const sepRec = m.separation && typeof m.separation === 'object' ? (m.separation as { message?: unknown }) : null
  const sepLine = typeof sepRec?.message === 'string' ? sepRec.message : null
  const clipData = clipFile.data
  const [clipReq, setClipReq] = useState<{ name: string; n: number } | null>(null)
  // Hanging parts (WP-20 step 5): while a part is being placed, the viewer's pointer tool takes the left button.
  const dp = useDeclaredPoints(version)
  // The suggested worn item (WP-69 follow-up): asked for once a rig is done; shown as pending points until kept or dismissed.
  const [sugg, setSugg] = useState<SuggestionAnswer | null>(null)
  const suggestedFor = useRef<string | null>(null)
  // Opening the page only reads the suggestion; it starts nothing. The button asks (askSuggestion).
  useEffect(() => {
    if (version.status !== 'done') return
    let alive = true
    api
      .getSuggestion(version.id)
      .then((a) => alive && setSugg(a))
      .catch(() => alive && setSugg(null))
    return () => {
      alive = false
    }
  }, [version.id, version.status])
  // While the suggestion is queued or running, read it again every few seconds.
  useEffect(() => {
    if (!isRunning(sugg)) return
    const t = window.setTimeout(() => {
      api
        .getSuggestion(version.id)
        .then((a) => setSugg(a))
        .catch(() => undefined)
    }, 4000)
    return () => window.clearTimeout(t)
  }, [sugg, version.id])
  useEffect(() => {
    const ps = pendingSuggestion(sugg)
    if (!ps?.item || suggestedFor.current === `${version.id}:${ps.item}`) return
    suggestedFor.current = `${version.id}:${ps.item}`
    dp.setPendingPoints(ps.item, suggestionPoints(ps))
  }, [sugg, version.id, dp])
  async function keepSuggestion(s: ItemSuggestionState) {
    if (!s.item) return
    if (!dp.parts?.some((p) => p.name === s.item)) {
      const declared = [...(dp.parts ?? []).map((p) => ({ name: p.name, kind: p.kind })), { name: s.item, kind: 'stiff' }]
      await api.updateAsset(version.asset_id, { parts: declared })
      await dp.reloadParts()
    }
    dp.keepStiffPoints(s.item)
    setSugg(await api.markSuggestion(version.id, 'kept'))
  }
  async function askSuggestion() {
    setSugg(await api.startSuggestion(version.id))
  }
  async function dismissSuggestion(s: ItemSuggestionState) {
    if (s.item) dp.discardStiffPoints(s.item)
    setSugg(await api.markSuggestion(version.id, 'dismissed'))
  }
  const { setPoint, addStiffPoint, pending } = dp
  const [viewerModel, setViewerModel] = useState<ViewerModel | null>(null)
  const [markName, setMarkName] = useState<string | null>(null)
  const [softSpots, setSoftSpotsState] = useState<SoftSpot[]>([])
  const softSpotsRef = useRef<SoftSpot[]>([])
  const setSoftSpots = useCallback((next: SoftSpot[]) => {
    softSpotsRef.current = next
    setSoftSpotsState(next)
  }, [])
  // Undo and redo (Ctrl+Z, Ctrl+Y) for the soft spots: adding, moving, removing and changing them, until they are saved.
  const { history: softHistory, activate: activateSoft } = useEditHistory()
  useEffect(() => softHistory.clear(), [version.id, softHistory])
  const editSoftSpots = useCallback(
    (label: string, before: SoftSpot[], next: SoftSpot[], key?: string) => {
      setSoftSpots(next)
      softHistory.record({ label, key, undo: () => setSoftSpots(before), redo: () => setSoftSpots(next) })
      activateSoft()
    },
    [setSoftSpots, softHistory, activateSoft],
  )
  const [placingSoft, setPlacingSoft] = useState(false)
  // The model's height and left-right middle in the space spot centres use, measured once per loaded model.
  const modelBox = useMemo(() => ({ height: modelHeight(viewerModel), centreX: modelCentreX(viewerModel) }), [viewerModel])
  // Showing the baked soft-motion copy (`<anim>_soft.glb`, softgate.soft_glb_of) instead of the stiff moves; the
  // number changes with every bake so the view loads the new copy.
  // Kept per version, so opening another version starts on its stiff moves.
  const [previewFor, setPreviewFor] = useState<string | null>(null)
  const previewSoft = previewFor === version.id
  const setPreviewSoft = (on: boolean) => setPreviewFor(on ? version.id : null)
  const [softBake, setSoftBake] = useState(0)
  const softGlb = version.files.anim_glb ? libraryUrl(version.files.anim_glb.replace(/\.glb$/i, '_soft.glb')) : undefined
  const shownGlb = previewSoft && !placingSoft && softGlb ? `${softGlb}?bake=${softBake}` : glb
  // The bar on top of the 3D view, where the soft-spot controls go while spots are edited (BrushBar.tsx).
  const [softBar, setSoftBar] = useState<HTMLDivElement | null>(null)
  const [showSoftOverlay, setShowSoftOverlay] = useState(true)
  // A stiff or moving part takes one point per click and stays in placing mode; a sway part takes its one point and leaves it.
  const markKind = dp.parts?.find((p) => p.name === markName)?.kind ?? null
  const markTool = useMemo(
    () =>
      placingSoft && viewerModel
        ? softSpotTool({ height: modelBox.height, spots: softSpotsRef, show: setSoftSpots, commit: editSoftSpots })
        : markName && viewerModel
          ? pointTool((p) => {
              if (markKind && isMultiPoint(markKind)) addStiffPoint(markName, p)
              else {
                setPoint(markName, p)
                setMarkName(null)
              }
            })
          : null,
    [placingSoft, markName, markKind, viewerModel, modelBox.height, setPoint, addStiffPoint, setSoftSpots, editSoftSpots, setMarkName],
  )
  // The stiff regions (WP-69) grown from every stiff point, saved or still pending, drawn over the model before keeping.
  const pointsOf = useCallback(
    (kinds: string[]) => (dp.parts ?? []).filter((p) => kinds.includes(p.kind)).flatMap((p) => [...(p.locations ?? []), ...(pending[p.name] ?? [])]),
    [dp.parts, pending],
  )
  const stiffPoints = useMemo(() => pointsOf(['stiff']), [pointsOf])
  // The points of each hinged or sliding part, in placing order: its saved points, then the ones not yet kept. Wheels
  // are found from their round shape when the rig is made again, so they are not drawn here.
  const movingGroups = useMemo<MovingGroup[]>(
    () =>
      (dp.parts ?? [])
        .filter((p) => p.kind === 'hinge' || p.kind === 'slide')
        .map((p) => ({ part: p.name, points: [...(p.locations ?? []), ...(pending[p.name] ?? [])].filter((q) => q.length === 3).map((q) => [q[0], q[1], q[2]] as Vec3) }))
        .filter((g) => g.points.length > 0),
    [dp.parts, pending],
  )
  const cutRows = useMemo(() => cutRowsOf(version), [version])
  const regionHighlight = useMemo(() => {
    const base = highlightOf(viewerModel, stiffPoints, movingGroups, cutRows)
    if (!showSoftOverlay || !softSpots.length) return base
    return [...base, ...softSpotHighlightOf(viewerModel, softSpots.filter((s) => s.applied !== false))]
  }, [viewerModel, stiffPoints, movingGroups, cutRows, showSoftOverlay, softSpots])
  const clipInfo = useMemo(() => (Array.isArray(clipData?.clips) ? clipData.clips.filter((c) => c && typeof c.name === 'string') : null), [clipData])

  return (
    <div className="rig-view" onPointerDownCapture={dp.activate} onFocusCapture={dp.activate}>
      {typeof m.points_note === 'string' && <div className="tool-note small">{m.points_note}</div>}
      <div className="view-intro muted small">
        {hasSkeleton
          ? <>Does the movement look natural? Press play in the viewer, or look at the bent poses below. {animGlb ? 'The viewer shows the animated model.' : ''}</>
          : <>This object has no skeleton, so it does not animate. Its moving parts, if it has any, are the pieces listed below.</>}
        <Info term="term.skeleton" />
      </div>
      {(hbLine || moves || missing.length > 0 || namesFixed || libMissing || carried || carryWhy || sepLine) && (
        <div className="rig-lines small">
          {carried && (
            <div>
              Kept from the skeleton the arm was separated on: the same bones, and only how the surface follows the bones (skin weights) near the cut was
              redone. "Make it move again" makes the whole skeleton from scratch.
            </div>
          )}
          {!carried && carryWhy && <div>Made from scratch, not kept from the rig the arm was separated on: {carryWhy}.</div>}
          {sepLine && <div>{sepLine}</div>}
          {libMissing && (
            <div>
              <span className="warn-mark">CHECK</span>
              {libraryMissingLine()}
            </div>
          )}
          {namesFixed && (
            <div>
              Bone names: corrected to the standard names, so other tools recognise the skeleton.
              <Info term="term.bone_names" />
            </div>
          )}
          {hbLine && (
            <div>
              {hbLine.warn && <span className="warn-mark">CHECK</span>}
              {hbLine.text}
              <Info term="term.hitboxes" />
            </div>
          )}
          {moves && (
            <div>
              {moves}
              <Info term="term.moves" />
            </div>
          )}
          {moves && movesFrom && (
            <div>
              {movesFrom}
              <Info term="term.clips_source" />
            </div>
          )}
          {missing.length > 0 && (
            <div>
              <span className="warn-mark">CHECK</span>
              Some moves could not be made: {joinAnd(missing)}.
            </div>
          )}
        </div>
      )}
      {glb ? <Viewer url={shownGlb ?? glb} bones={bones} bonesSpace={bonesSpace} height={440} hitboxes={hitDoc} clipInfo={clipInfo} defaultClip={animGlb ? 'walk' : undefined} clipRequest={clipReq} barRef={hasSkeleton ? setSoftBar : undefined} tool={markTool} onToolExit={() => { setMarkName(null); setPlacingSoft(false) }} onModelLoaded={setViewerModel} highlight={regionHighlight} /> : <div className="placeholder-box">No 3D model in this version.</div>}
      <SuggestionBlock suggestion={sugg?.state ?? null} running={isRunning(sugg)} done={version.status === 'done'} busy={dp.busy} canAsk={canAsk(sugg)} askText={askLabel(sugg)} onAsk={askSuggestion} onKeep={keepSuggestion} onDismiss={dismissSuggestion} />
      <DeclaredPointsPanel dp={dp} done={version.status === 'done'} markName={markName} onMark={setMarkName} />
      {hasSkeleton && glb && (
        <SoftSpotsPanel
          version={version}
          spots={softSpots}
          onSpotsChange={setSoftSpots}
          onSpotsEdit={(label, next, key) => editSoftSpots(label, softSpotsRef.current, next, key)}
          history={softHistory}
          placing={placingSoft}
          onTogglePlacing={() => {
            setMarkName(null)
            setPlacingSoft((p) => !p)
          }}
          showOverlay={showSoftOverlay}
          onToggleOverlay={() => setShowSoftOverlay((s) => !s)}
          bar={softBar}
          height={modelBox.height}
          centreX={modelBox.centreX}
          preview={previewSoft}
          onPreview={setPreviewSoft}
          onBaked={() => setSoftBake((n) => n + 1)}
        />
      )}
      <MovesPanel version={version} previewClips={clipInfo ? clipInfo.map((c) => c.name) : null} onPlay={(name) => setClipReq((r) => ({ name, n: (r?.n ?? 0) + 1 }))} playOff={markTool && viewerModel?.meshes.some((m) => (m as THREE.SkinnedMesh).isSkinnedMesh) ? PLACING_STILL : undefined} />
      {rigError && <div className="muted small">The bones picture could not be shown. Make the moves again on this step.</div>}
      {hitFile.error && version.files.hitboxes && <div className="muted small">The hit boxes could not be shown. Make the moves again on this step.</div>}
      <div className="rig-side">
        <div>
          <div className="field-label">
            Skeleton
            <Info term="term.bones" />
          </div>
          <div className="small">
            {boneCount !== undefined ? `${boneCount} bones` : 'bone count unknown'}
            {template ? `, ${/^mixamo$/i.test(String(template)) ? 'standard human skeleton (Mixamo)' : `${String(template)} skeleton`}` : ''}
          </div>
          {bones && bones.length > 0 && (
            <Disclosure label="Bone names">
              <div className="bone-list small mono">{bones.map((b) => b.name ?? '?').join(', ')}</div>
            </Disclosure>
          )}
          {hitNames.length > 0 && (
            <Disclosure label="Hit box list">
              <ul className="small">
                {hitNames.map((n, i) => (
                  <li key={i}>{n}</li>
                ))}
              </ul>
            </Disclosure>
          )}
        </div>
      </div>
      {animStrip && (
        <div className="bend-strip">
          <div className="field-label">
            Animation frames
            <Info term="term.clips" />
          </div>
          <div className="strip-scroll strip-scroll-sheet">
            <CellSheet
              src={animStrip}
              cell={256}
              alt="animation frames, one row per move"
              label={(r, c) => {
                const info = clipInfo?.[r]
                return info ? `${info.label || clipLabel(info.name)}, frame ${c + 1}` : `Frame ${c + 1}`
              }}
            />
          </div>
        </div>
      )}
      {strip && (
        <div className="bend-strip">
          <div className="field-label">
            Bent poses (35 and 90 degrees per limb)
            <Info term="term.bend_test" />
          </div>
          <div className="strip-scroll">
            <CellSheet src={strip} cell={384} alt="the skeleton, then the model bent 35 and 90 degrees" label={(_r, c) => ['Skeleton', 'Bent 35 degrees', 'Bent 90 degrees'][c] ?? `Pose ${c + 1}`} />
          </div>
        </div>
      )}
    </div>
  )
}

// The pieces the rig step cut for this version (metrics.moving_cut.parts), each with its part name and node.
function cutRowsOf(version: Version): CutRow[] {
  const cut = version.metrics?.moving_cut as { parts?: unknown } | undefined
  const parts = cut?.parts
  const rows = Array.isArray(parts) ? (parts as Partial<CutRow>[]) : []
  return rows.filter((r): r is CutRow => typeof r.name === 'string' && typeof r.node === 'string')
}

// The highlight over the model, one entry per mesh that has triangles to draw (movingHighlight.ts). Each mesh is passed
// with its own name and positions; the stiff points and the moving groups are grown there.
function highlightOf(model: ViewerModel | null, stiffPoints: number[][], groups: MovingGroup[], cut: CutRow[]): RegionHighlight[] {
  if (!model) return []
  const parts: HighlightPart<THREE.Mesh>[] = []
  for (const m of model.meshes) {
    const pos = m.geometry?.getAttribute('position') as THREE.BufferAttribute | undefined
    if (!pos || pos.count === 0) continue
    const index: ArrayLike<number> = m.geometry.index ? (m.geometry.index.array as ArrayLike<number>) : Array.from({ length: pos.count }, (_, i) => i)
    parts.push({ mesh: m, meshName: m.name, positions: pos.array as Float32Array, index })
  }
  const stiff = stiffPoints.filter((p) => p.length === 3).map((p) => [p[0], p[1], p[2]] as Vec3)
  return growHighlight(parts, stiff, groups, cut)
}

// Live spherical vertex-influence preview for soft-tissue spots on the 3D viewer.
function softSpotHighlightOf(model: ViewerModel | null, spots: SoftSpot[]): RegionHighlight[] {
  if (!model || !spots.length) return []
  const height = modelHeight(model)
  const out: RegionHighlight[] = []
  for (const m of model.meshes) {
    const pos = m.geometry?.getAttribute('position') as THREE.BufferAttribute | undefined
    if (!pos || pos.count === 0) continue
    const idx = m.geometry.index
    const triCount = idx ? Math.floor(idx.count / 3) : Math.floor(pos.count / 3)
    const picked: number[] = []
    for (let t = 0; t < triCount; t++) {
      const a = idx ? idx.getX(t * 3) : t * 3
      const b = idx ? idx.getX(t * 3 + 1) : t * 3 + 1
      const c = idx ? idx.getX(t * 3 + 2) : t * 3 + 2
      const cx = (pos.getX(a) + pos.getX(b) + pos.getX(c)) / 3
      const cy = (pos.getY(a) + pos.getY(b) + pos.getY(c)) / 3
      const cz = (pos.getZ(a) + pos.getZ(b) + pos.getZ(c)) / 3
      for (const s of spots) {
        const r = s.size * height
        const dx = cx - s.at[0]
        const dy = cy - s.at[1]
        const dz = cz - s.at[2]
        if (dx * dx + dy * dy + dz * dz <= r * r) {
          picked.push(a, b, c)
          break
        }
      }
    }
    if (picked.length) out.push({ mesh: m, triangles: new Uint32Array(picked) })
  }
  return out
}
