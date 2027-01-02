import { openFolderAndSay, say } from '../notify'
import { useEffect, useRef, useState, type FormEvent, type SyntheticEvent } from 'react'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router'
import { assetAttention } from '../pipeline/finish'
import { api, ApiError, itemsApi, libraryUrl, selectedVersion, stageState, stepsFor, STYLE_MODELS, MODEL_KINDS, MODEL_MAX_MB, type AssetSummary, type Category, type EditChoice, type ItemDetect, type PeopleShows, type PlatformId, type Project, type ProjectFolder, type Suggestion, type Job, type UnityProjectImport } from '../api'
import { ImageDrop, nameFromFile, type PickedImage } from '../components/ImageDrop'
import { FeaturePhotos } from '../components/FeaturePhotos'
import { UnityProjectPanel } from '../components/UnityProject'
import { featureCrop, foundPeople, usedFeatures, type FeatureSlot, type StartFrom } from '../featurePhotos'
import { SIZE_ADVICE, sizeNote } from '../pictureSize'
import { SizeField } from '../components/SizeField'
import type { AssetSize } from '../api'
import { Info } from '../components/Info'
import { ChipInput, Disclosure, ErrorText, Field, SubmitTextarea, useAsync } from '../components/ui'
import { useEvents } from '../events'
import { autopilotDefault, rememberAutopilotDefault, rememberConceptModel } from '../guide'
import { CATEGORY_HELP, exampleName, examplePrompts, fmtDuration, joinAnd, plainJargon, modelLabel, PICTURE_BUILD, PICTURE_POSITION_GUIDE, platformConsequence, platformPlain, PROMPT_TEMPLATE, stagePlainFor, suggestFallback, totalEstimate } from '../help'
import { hairNotes } from '../hairNotes'
import { editLoras, loraDefaults } from '../editLoras'
import { NounLine, PictureBuild } from '../components/PictureBuild'
import { addonChoices, addonsToSend, asked, buildBody, buildReady, drawnAnew, EMPTY_FORM, footerLine, loneFaceDrawn, notInLookLine, noun, nounLineShown, nounSent, nudgeLine, photosToSend, photosWhileAsked, pictureHintEnd, poseFirstSent, formQuestion, routeOf, secondQuestion, type BuildForm } from '../pictureBuild'
import { EditLoras } from '../pipeline/EditLoras'
import { useMyAddons } from '../pipeline/AddMyAddon'
import { HairFormRow, hairFormState, hairLibraryOffer, useHairLibraryCheck } from '../pipeline/HairSetting'
import { StepSettingsChoice } from '../pipeline/StepSettingsChoice'
import { HOVER_OFF, HOVER_START, type HoverValues, hoverCategory, hoverDefault, hoverOn } from '../pipeline/hover'
import { MOVEMENT_CATEGORY, movementHover, movementNotes } from '../pipeline/movement'
import { MovementChoices } from '../pipeline/MovementQuestion'
import { HoverControls } from '../pipeline/HoverControls'
import { mergeStepParams, type StepParams } from '../pipeline/stepSettings'
import { differentLook, lookLabelForStyle, presetById, projectStyleFor, syncLook, usePresets, type LookChoice } from '../presets'
import { categoryLabel, useRefData } from '../refdata'
import { useConfirm } from '../components/Confirm'
import { FaceMattersTick } from '../components/FaceMattersTick'
import { useBusyDelete } from '../components/useBusyDelete'
import { PcFileButton } from '../components/PcFileButton'

// Shown as soon as Repeating surface is chosen, so nobody picks it for a rock or a bush and is surprised by a flat swatch.
const MATERIAL_NOTE = `${CATEGORY_HELP.material.meaning} ${CATEGORY_HELP.material.why}`
// Categories whose objects have moving parts named from the item (declared_parts.item_defaults); their note says so.
const MOVING_PARTS_CATEGORIES = ['vehicle', 'prop_articulated']

export default function ProjectPage() {
  const { pid = '' } = useParams()
  const { data: project, error: perr, reload: reloadProject } = useAsync(() => api.getProject(pid), [pid])
  const [params, setParams] = useSearchParams()
  const [unityOpen, setUnityOpen] = useState(params.get('unity') === '1')
  const [unityNotice, setUnityNotice] = useState('')
  const unityRef = useRef<HTMLDivElement>(null)
  // "Export to Unity" jobs started from this page, by job id, so their outcome can be said in words.
  const sends = useRef(new Map<string, { name: string; vid: string }>())
  const sayOutcome = async (job: Job) => {
    const sent = sends.current.get(job.id)
    if (!sent || (job.status !== 'done' && job.status !== 'error' && job.status !== 'cancelled')) return
    sends.current.delete(job.id)
    const got = (await api.getVersion(sent.vid).catch(() => null))?.metrics.unity_project_import as UnityProjectImport | undefined
    say(unityOutcome(sent.name, job, got))
  }
  const exportToUnity = async (asset: AssetSummary) => {
    if (!project?.unity_project_path) {
      setUnityNotice(`Associate this project with a Unity project first, then use Export to Unity on ${asset.name} again.`)
      setUnityOpen(true)
      window.setTimeout(() => unityRef.current?.scrollIntoView({ block: 'start' }), 0)
      return
    }
    const version = selectedVersion(asset, 'export')
    if (!version) return
    try {
      const job = await api.sendToUnity(version.id)
      sends.current.set(job.id, { name: asset.name, vid: version.id })
      say(`Sending ${asset.name} to your Unity project...`)
      // It may have ended before the answer arrived.
      void sayOutcome(await api.getJob(job.id))
    } catch (e) {
      say(e instanceof Error ? e.message : String(e))
    }
  }
  const { data: assets, error, reload } = useAsync(async () => {
    const list = await api.listAssets(pid)
    // The list may omit the stage versions; fetch the full objects when so.
    return Promise.all(list.map((a) => (a.stages ? Promise.resolve(a) : api.getAsset(a.id).catch(() => a))))
  }, [pid])
  // Folders inside the project (PL-195); an empty list is a project with no folders, shown as before.
  const { data: folders, reload: reloadFolders } = useAsync(() => api.listFolders(pid), [pid])
  const reloadAll = () => {
    reload()
    reloadFolders()
  }
  // The folder open in the explorer view (PL-200) is kept in the address (?folder=<id>), so a reload stays in it.
  const folderParam = params.get('folder') ?? ''
  const openFolder = folders?.find((f) => f.id === folderParam) ?? null
  const goFolder = (id: string | null, replace = false) => {
    const next = new URLSearchParams(params)
    if (id) next.set('folder', id)
    else next.delete('folder')
    setParams(next, { replace })
  }
  // A folder that was deleted, here or elsewhere, leaves the address and the page shows the project's top level.
  useEffect(() => {
    if (!folders || !folderParam || folders.some((f) => f.id === folderParam)) return
    const next = new URLSearchParams(params)
    next.delete('folder')
    setParams(next, { replace: true })
  }, [folders, folderParam, params, setParams])
  const { ref } = useRefData()
  const { presets } = usePresets()
  const [filter, setFilter] = useState<AssetFilter>('all')
  const [query, setQuery] = useState('')
  const confirm = useConfirm()

  // Any version finishing for an asset of this project refreshes the grid. A job
  // end sends a job event and a version event; the short delay folds them into one reload.
  const reloadRef = useRef(reload)
  useEffect(() => {
    reloadRef.current = reload
  })
  const reloadTimer = useRef<number | null>(null)
  const reloadSoon = () => {
    if (reloadTimer.current != null) return
    reloadTimer.current = window.setTimeout(() => {
      reloadTimer.current = null
      reloadRef.current()
    }, 150)
  }
  useEffect(
    () => () => {
      if (reloadTimer.current != null) window.clearTimeout(reloadTimer.current)
      reloadTimer.current = null
    },
    [],
  )
  useEvents(
    (ev) => {
      if (ev.type === 'job') void sayOutcome(ev.job)
      if (ev.type === 'version' && assets?.some((a) => a.id === ev.version.asset_id)) reloadSoon()
      if (ev.type === 'job' && (ev.job.status === 'done' || ev.job.status === 'error' || ev.job.status === 'cancelled') && assets?.some((a) => a.id === ev.job.asset_id)) reloadSoon()
    },
    [assets],
  )

  return (
    <div className="project-layout">
      <section className="col col-wide">
        <div className="row-between">
          <h1 className="page-title">
            <Link to="/" className="crumb">
              Projects
            </Link>
            <span className="crumb-sep">/</span>
            {openFolder ? (
              <>
                <button type="button" className="crumb-button" onClick={() => goFolder(null)}>
                  {project?.name ?? '...'}
                </button>
                <span className="crumb-sep">/</span>
                {openFolder.name}
              </>
            ) : (
              project?.name ?? '...'
            )}
          </h1>
          {project && (
            <span className="muted small">
              {presetById(presets, project.style_lock.preset)?.label ?? 'Custom'} look, {platformPlain(project.platform_target).split(':')[0]}
              <Info term={'platform.' + project.platform_target} />. <Link to={`/?edit=${project.id}`}>Look and settings</Link>
              <Info term="term.style_lock" />
            </span>
          )}
        </div>
        {project && (
          <div ref={unityRef} className="unity-bar">
            <button type="button" className="small-btn" aria-expanded={unityOpen} onClick={() => setUnityOpen((v) => !v)}>
              {project.unity_project_path ? `Unity project: ${project.unity_project_path.split(/[\\/]/).filter(Boolean).pop()}` : 'Associate with Unity project'}
            </button>
            {unityOpen && <UnityProjectPanel key={project.id} project={project} notice={unityNotice} onSaved={reloadProject} />}
          </div>
        )}
        <ErrorText error={perr ?? error} />
        {confirm.dialog}
        <FoldersPanel pid={pid} folders={folders ?? []} onChanged={reloadAll} confirm={confirm} />
        {openFolder && (
          <div className="folder-back row-gap">
            <button type="button" className="small-btn" onClick={() => goFolder(null)}>
              Back to {project?.name ?? 'the project'}
            </button>
            <span className="muted small">
              {openFolder.asset_count === 1 ? '1 asset' : `${openFolder.asset_count} assets`} in {openFolder.name}
            </span>
          </div>
        )}
        {assets && assets.length >= 3 && (
          <div className="asset-tools row-gap" role="group" aria-label="Filter the assets">
            <div className="segmented">
              {(['all', 'progress', 'needs', 'ready'] as AssetFilter[]).map((f) => (
                <button key={f} type="button" aria-pressed={filter === f} onClick={() => setFilter(f)}>
                  {FILTER_LABEL[f]}
                </button>
              ))}
            </div>
            {assets.length >= 8 && <input type="search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search assets" aria-label="Search assets" />}
          </div>
        )}
        <div className="asset-grid">
          {assets && (() => {
            const q = query.trim().toLowerCase()
            const matches = (a: AssetSummary) => (filter === 'all' || assetStatus(a) === filter) && (!q || a.name.toLowerCase().includes(q))
            const filtering = filter !== 'all' || !!q
            const top = assets.filter((a) => !a.base_asset_id || !assets.some((b) => b.id === a.base_asset_id))
            const cardFor = (a: AssetSummary) => (
              <AssetGroup key={a.id} base={a} variants={assets.filter((v) => v.base_asset_id === a.id)} categoryName={categoryLabel(ref, a.category)} onChanged={reloadAll} folders={folders ?? []} onExportToUnity={exportToUnity} />
            )
            // While filtering, every matching asset shows on its own (inside the open folder, if one is open); otherwise variants stack under their base asset.
            if (filtering) return (openFolder ? assets.filter((a) => a.folder_id === openFolder.id) : assets).filter(matches).map((a) => <AssetCard key={a.id} asset={a} categoryName={categoryLabel(ref, a.category)} onChanged={reloadAll} folders={folders ?? []} onExportToUnity={exportToUnity} />)
            // An open folder shows only its own assets (PL-200).
            if (openFolder) {
              const items = top.filter((a) => a.folder_id === openFolder.id)
              if (items.length === 0) return <p className="muted small" style={{ gridColumn: '1 / -1', margin: 0 }}>Empty folder.</p>
              return items.map(cardFor)
            }
            // A project with no folders (or no assets) keeps the plain grid. Otherwise the top level is one tile per
            // folder, then the assets in no folder (PL-195, PL-200).
            if (!folders || folders.length === 0 || assets.length === 0) return top.map(cardFor)
            const known = new Set(folders.map((f) => f.id))
            const noFolder = top.filter((a) => !a.folder_id || !known.has(a.folder_id))
            return (
              <>
                {folders.map((f) => (
                  <FolderTile key={f.id} folder={f} onOpen={() => goFolder(f.id)} />
                ))}
                {noFolder.length > 0 && <FolderHeading name="No folder" />}
                {noFolder.map(cardFor)}
              </>
            )
          })()}
          {assets && assets.length === 0 && (
            <div className="empty-state">
              <h2 className="card-title">
                No assets yet
                <Info term="term.asset" />
              </h2>
              <p className="muted">An asset is one thing for your game: a character, a creature, a prop. Describe your first one on the right; one sentence is enough.</p>
            </div>
          )}
        </div>
      </section>
      <aside className="col col-side">{project && <CreateAssetForm project={project} assets={assets ?? null} folders={folders ?? []} />}</aside>
    </div>
  )
}

// Folders inside the project (PL-195). Optional: a project with none shows only the "Folders" line above the grid.
// Names are plain text; deleting a folder keeps its assets, which go back to no folder.
function FoldersPanel({ pid, folders, onChanged, confirm }: { pid: string; folders: ProjectFolder[]; onChanged: () => void; confirm: Confirm }) {
  const [name, setName] = useState('')
  const [editing, setEditing] = useState<string | null>(null)
  const [editName, setEditName] = useState('')
  const [error, setError] = useState<unknown>(null)
  const run = async (action: () => Promise<unknown>) => {
    setError(null)
    try {
      await action()
      onChanged()
    } catch (err) {
      setError(err)
    }
  }
  return (
    <details className="folder-panel small">
      <summary>Folders{folders.length > 0 ? `: ${folders.length}` : ''}</summary>
      <div className="folder-panel-body">
        <p className="muted small">
          A folder groups assets that belong together, such as weapons or buildings. Folders are optional and only one level deep. Deleting a folder keeps its assets.
        </p>
        {folders.length === 0 && <p className="muted small">No folders yet.</p>}
        {folders.map((f) => (
          <div key={f.id} className="row-gap" style={{ flexWrap: 'wrap', alignItems: 'center' }}>
            {editing === f.id ? (
              <form
                className="row-gap"
                onSubmit={(e) => {
                  e.preventDefault()
                  if (!editName.trim()) return
                  void run(() => api.renameFolder(f.id, editName.trim())).then(() => setEditing(null))
                }}
              >
                <input value={editName} autoFocus aria-label={`New name for ${f.name}`} maxLength={60} onChange={(e) => setEditName(e.target.value)} onKeyDown={(e) => e.key === 'Escape' && setEditing(null)} />
                <button type="submit" className="primary small-btn">Save</button>
                <button type="button" className="link small" onClick={() => setEditing(null)}>Cancel</button>
              </form>
            ) : (
              <>
                <strong>{f.name}</strong>
                <span className="muted small">{f.asset_count === 1 ? '1 asset' : `${f.asset_count} assets`}</span>
                <button type="button" className="link small" onClick={() => { setEditing(f.id); setEditName(f.name) }}>
                  Rename
                </button>
                <button
                  type="button"
                  className="link small"
                  onClick={async () => {
                    const ok = await confirm.ask({ title: `Delete the folder ${f.name}?`, body: 'Its assets stay in the project and go back to no folder. The folder name is removed.', confirmLabel: 'Delete folder', danger: true })
                    if (ok) await run(() => api.deleteFolder(f.id))
                  }}
                >
                  Delete
                </button>
              </>
            )}
          </div>
        ))}
        <form
          className="row-gap"
          style={{ flexWrap: 'wrap' }}
          onSubmit={(e) => {
            e.preventDefault()
            if (!name.trim()) return
            void run(() => api.createFolder(pid, name.trim())).then(() => setName(''))
          }}
        >
          <input value={name} aria-label="New folder name" placeholder="New folder name" maxLength={60} onChange={(e) => setName(e.target.value)} />
          <button type="submit" className="small-btn" disabled={!name.trim()}>
            Add folder
          </button>
        </form>
        <ErrorText error={error} />
      </div>
    </details>
  )
}

// The heading over the assets in no folder; spans the whole grid row.
function FolderHeading({ name }: { name: string }) {
  return (
    <h2 className="card-title" style={{ gridColumn: '1 / -1', margin: 'var(--s2) 0 0' }}>
      {name}
    </h2>
  )
}

// One folder on the project's top level (PL-200): a tile the person taps to open it, like a folder in a file explorer.
function FolderTile({ folder, onOpen }: { folder: ProjectFolder; onOpen: () => void }) {
  return (
    <button type="button" className="folder-tile" onClick={onOpen} aria-label={`Open the folder ${folder.name}`}>
      <span className="folder-tile-art" aria-hidden="true" />
      <span className="asset-name">{folder.name}</span>
      <span className="muted small">{folder.asset_count === 0 ? 'Empty' : folder.asset_count === 1 ? '1 asset' : `${folder.asset_count} assets`}</span>
    </button>
  )
}

// Opening one card's "..." menu closes any other open one (PL-200), and the menu is moved in from the window's edge.
function onMenuToggle(e: SyntheticEvent<HTMLDetailsElement>) {
  const menu = e.currentTarget
  if (!menu.open) return
  document.querySelectorAll<HTMLDetailsElement>('details.more-menu[open]').forEach((other) => {
    if (other !== menu) other.open = false
  })
  placeMenu(menu)
}

// A card's menu opens to the left of its "..." button, so one on the left-most card would run past the window's edge.
// It is shifted back inside the window's side margins. The phone sheet is fixed to the window already and is left alone.
function placeMenu(menu: HTMLDetailsElement) {
  const pop = menu.querySelector<HTMLElement>('.more-pop')
  if (!pop) return
  pop.style.transform = ''
  if (getComputedStyle(pop).position !== 'absolute') return
  const margin = 8
  const rect = pop.getBoundingClientRect()
  const width = document.documentElement.clientWidth
  const shift = rect.left < margin ? margin - rect.left : rect.right > width - margin ? width - margin - rect.right : 0
  if (shift) pop.style.transform = `translateX(${shift}px)`
}

export type AssetFilter = 'all' | 'progress' | 'needs' | 'ready'
const FILTER_LABEL: Record<AssetFilter, string> = { all: 'All', progress: 'In progress', needs: 'Needs a look', ready: 'Ready' }

function assetStatus(a: AssetSummary): Exclude<AssetFilter, 'all'> {
  const sts = stepsFor(a.category, a.make_it_move !== false, a.build_views).map((x) => stageState(a, x))
  if (sts.includes('error')) return 'needs'
  if (sts.every((x) => x === 'done')) {
    // Finished, but a check the app counts against it (likely to show, or worth a look) means it needs a look.
    const att = assetAttention(a)
    return att.likely + att.look > 0 ? 'needs' : 'ready'
  }
  return 'progress'
}

type Confirm = ReturnType<typeof useConfirm>
type ExportToUnity = (asset: AssetSummary) => void

// What an "Export to Unity" job came to, in one line.
function unityOutcome(name: string, job: Pick<Job, 'status' | 'error'>, got: UnityProjectImport | undefined): string {
  if (job.status === 'cancelled') return `Export to Unity of ${name} was cancelled.`
  if (got?.state === 'sent') return `${name} was sent to your open Unity project. It finishes importing when you switch to Unity.`
  if (job.status === 'done' && got?.ok) return `Imported ${name} into your Unity project: ${got.prefab ?? 'see Assets'}.`
  return `${name} could not be imported into Unity: ${got?.error || job.error || 'no reason given'}`
}

// A base asset with its variants stacked behind a "+n variants" badge (grouped by base_asset_id).
function AssetGroup({ base, variants, categoryName, onChanged, folders, onExportToUnity }: { base: AssetSummary; variants: AssetSummary[]; categoryName: string; onChanged: () => void; folders: ProjectFolder[]; onExportToUnity: ExportToUnity }) {
  const [open, setOpen] = useState(false)
  return (
    <>
      <AssetCard asset={base} categoryName={categoryName} onChanged={onChanged} folders={folders} onExportToUnity={onExportToUnity} badge={variants.length > 0 ? { text: `+${variants.length} variant${variants.length === 1 ? '' : 's'}`, open, toggle: () => setOpen((v) => !v) } : undefined} />
      {variants.length > 0 && open && (
        <div className="variant-strip" aria-label={`variants of ${base.name}`}>
          {variants.map((v) => (
            <AssetCard key={v.id} asset={v} categoryName={`variant: ${v.variant_change ?? ''}`} onChanged={onChanged} onExportToUnity={onExportToUnity} />
          ))}
        </div>
      )}
    </>
  )
}

function AssetCard({ asset, categoryName, onChanged, onExportToUnity, badge, folders = [] }: { asset: AssetSummary; categoryName: string; onChanged: () => void; onExportToUnity: ExportToUnity; badge?: { text: string; open: boolean; toggle: () => void }; folders?: ProjectFolder[] }) {
  const [renaming, setRenaming] = useState(false)
  const busyDelete = useBusyDelete()
  const [name, setName] = useState(asset.name)
  const concept = selectedVersion(asset, 'concept')
  const thumb = libraryUrl(concept?.files.cutout ?? concept?.files.image)
  // The checkerboard shows through a picture that has not arrived yet; a placeholder shimmer stands in until it does.
  const [thumbLoaded, setThumbLoaded] = useState(false)
  const steps = stepsFor(asset.category, asset.make_it_move !== false, asset.build_views)
  const { ref: refData } = useRefData()
  const movesByDefaultOff = refData?.categories.find((c) => c.id === asset.category)?.moves_by_default === false
  const doneSteps = steps.filter((x) => stageState(asset, x) === 'done').length
  return (
    <div className="asset-card-wrap">
      <Link to={`/assets/${asset.id}`} className="asset-card">
        <div className={'asset-thumb checker' + (thumb && !thumbLoaded ? ' thumb-loading' : '')}>{thumb ? <img src={thumb} alt="" onLoad={() => setThumbLoaded(true)} onError={() => setThumbLoaded(true)} /> : <span className="muted small">no picture yet</span>}</div>
        <div className="asset-name">{asset.name}</div>
        <div className="muted small">{categoryName}</div>
        {(() => {
          const sts = steps.map((x) => stageState(asset, x))
          const failedAt = sts.indexOf('error')
          const att = sts.every((x) => x === 'done') ? assetAttention(asset) : { likely: 0, look: 0 }
          const label = failedAt >= 0 ? `Needs a look: ${stagePlainFor(steps[failedAt], asset.category)}`
            : sts.some((x) => x === 'running') ? 'Working'
            : att.likely ? `Not ready to use yet: ${att.likely} likely to show in the game`
            : att.look ? `Needs a look: ${att.look} worth a look`
            : sts.every((x) => x === 'done') ? 'Ready' : sts.every((x) => x === 'none') ? 'Not started' : 'In progress'
          return <div className={'small ' + (failedAt >= 0 || att.likely || att.look ? 'bad-text' : 'muted')}>{label}</div>
        })()}
        <div className="stage-dots" role="img" aria-label={`${doneSteps} of ${steps.length} steps done`} title={`${doneSteps} of ${steps.length} steps done`}>
          {steps.map((s) => {
            const st = stageState(asset, s)
            return <span key={s} className={'sdot sdot-' + st} title={`${stagePlainFor(s, asset.category)}: ${st === 'none' ? 'not started' : st === 'done' ? 'done' : st === 'running' ? 'working' : 'failed'}`} />
          })}
        </div>
      </Link>
      <div className="asset-card-tools">
        {badge && (
          <button type="button" className="chip chip-accent" aria-expanded={badge.open} onClick={badge.toggle} title="Show or hide the variants of this asset">
            {badge.text}
          </button>
        )}
        <details className="more-menu" onToggle={onMenuToggle}>
          <summary aria-label={`More actions for ${asset.name}`} title="More actions">...</summary>
          <div className="status-pop more-pop card-pop">
            <button type="button" className="link small" onClick={() => setRenaming(true)}>
              Rename
            </button>
          {movesByDefaultOff && (
            <label className="small tile-toggle more-check" title="Adds a skeleton and moves (step 5). Off means the clean-up leads straight to Hand off">
              <input
                type="checkbox"
                aria-label="Make it move"
                checked={asset.make_it_move === true}
                onChange={(e) => void api.updateAsset(asset.id, { make_it_move: e.target.checked }).then(onChanged)}
              />{' '}
              Make it move
            </label>
          )}
          <label className="small tile-toggle more-check" title="Show this asset's picture on the project's tile on the Projects page">
            <input
              type="checkbox"
              aria-label="Show on the project tile"
              checked={asset.show_on_project !== false}
              onChange={(e) => void api.updateAsset(asset.id, { show_on_project: e.target.checked }).then(onChanged)}
            />{' '}
            Show on the project tile
          </label>
          {folders.length > 0 && (
            <label className="small tile-toggle more-check" title="Put this asset in one of the project's folders, or in no folder">
              Folder{' '}
              <select
                aria-label="Folder"
                value={asset.folder_id ?? ''}
                onChange={(e) => void api.updateAsset(asset.id, { folder_id: e.target.value || null }).then(onChanged)}
              >
                <option value="">No folder</option>
                {folders.map((f) => (
                  <option key={f.id} value={f.id}>
                    {f.name}
                  </option>
                ))}
              </select>
            </label>
          )}

            <button type="button" className="link small" title="Opens the folder that holds every step's files for this asset" onClick={(e) => {
                e.currentTarget.closest('details')?.removeAttribute('open')
                void openFolderAndSay(() => api.openAssetFolder(asset.id), `the folder of ${asset.name}`)
              }}>
              Show in folder
            </button>
            {stageState(asset, 'export') === 'done' && selectedVersion(asset, 'export')?.files.fbx && (
              <button type="button" className="link small" title="Imports the finished asset into this project's Unity project" onClick={(e) => {
                  e.currentTarget.closest('details')?.removeAttribute('open')
                  onExportToUnity(asset)
                }}>
                Export to Unity
              </button>
            )}
            <Link className="small" to={`/assets/${asset.id}`} title="Open the asset, then use Make a variant for a copy with one change">
              Make a variant
            </Link>
            <button
              type="button"
              className="link small"
              onClick={async () => {
                const first = { title: `Delete ${asset.name}?`, body: 'Its versions and files in the library are deleted. Files already exported stay. This cannot be undone.', confirmLabel: 'Delete asset', danger: true }
                if ((await busyDelete.run({ kind: 'asset', id: asset.id, name: asset.name }, first)) !== 'cancelled') onChanged()
              }}
            >
              Delete
            </button>
          </div>
        </details>
      </div>
      {busyDelete.dialog}
      {renaming && (
        <form
          className="asset-rename"
          onSubmit={async (e) => {
            e.preventDefault()
            if (name.trim()) await api.updateAsset(asset.id, { name: name.trim() }).catch(() => undefined)
            setRenaming(false)
            onChanged()
          }}
        >
          <input value={name} autoFocus aria-label="Asset name" onChange={(e) => setName(e.target.value)} onKeyDown={(e) => e.key === 'Escape' && setRenaming(false)} />
          <button type="submit" className="primary small-btn">Save</button>
        </form>
      )}
    </div>
  )
}

// A name cut at the first place the description starts adding detail (a comma, "with", "in", "wearing"...), so it is
// never cut mid-phrase ("Grumpy goblin merchant", not "Grumpy goblin merchant with"). At most six words.
const NAME_STOP = /\s+(with|in|on|of|for|and|that|who|which|wearing|holding|carrying|from|by|at|to|made|using)\s+/i
export function autoName(prompt: string): string {
  const first = prompt.split(/[,.;:\n]/)[0].trim().replace(/^(an?|the)\s+/i, '')
  const head = first.split(NAME_STOP)[0].trim()
  const words = head.split(/\s+/).filter(Boolean).slice(0, 6).join(' ')
  return words ? words.charAt(0).toUpperCase() + words.slice(1) : ''
}

// For a picture of only part of a thing, the name comes from the whole thing step 1 draws, read from the description
// ("the front of a red sports car" is named "Red sports car"); with no noun to read, the usual name.
export function newAssetName(prompt: string, part: boolean): string {
  return autoName((part && noun(prompt)[1]) || prompt)
}

// The kind the project has most of; null for an empty project (UX-08).
export function mostUsedCategory(assets: AssetSummary[]): string | null {
  const counts = new Map<string, number>()
  for (const a of assets) counts.set(a.category, (counts.get(a.category) ?? 0) + 1)
  let best: string | null = null
  for (const [id, n] of counts) if (best === null || n > (counts.get(best) ?? 0)) best = id
  return best
}

// The picker's categories under their headings, in the backend's order.
export function groupCategories(list: Category[]): Array<{ name: string; items: Category[] }> {
  const out: Array<{ name: string; items: Category[] }> = []
  for (const c of list) {
    const name = c.group ?? 'Other'
    const g = out.find((x) => x.name === name)
    if (g) g.items.push(c)
    else out.push({ name, items: [c] })
  }
  return out
}

function CreateAssetForm({ project, assets, folders }: { project: Project; assets: AssetSummary[] | null; folders: ProjectFolder[] }) {
  const navigate = useNavigate()
  const { ref, error: refError } = useRefData()
  const [name, setName] = useState('')
  const [category, setCategory] = useState('')
  const [look, setLook] = useState<LookChoice>({ style: '', chosen: false })
  const style = look.style
  const setStyle = (id: string) => setLook({ style: id, chosen: true })
  const [platform, setPlatform] = useState<PlatformId>(project.platform_target)
  const [prompt, setPrompt] = useState('')
  const [parts, setParts] = useState<string[]>([])
  // Sent only when the person typed parts: otherwise the backend names the moving part from the item (F15).
  const [partsTyped, setPartsTyped] = useState(false)
  const [model, setModel] = useState<string>('')
  // The folder the new asset goes in ('' = no folder); only offered when the project has folders (PL-195).
  const [folderId, setFolderId] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<unknown>(null)
  const [suggestion, setSuggestion] = useState<Suggestion | null>(null)
  const [autopilot, setAutopilot] = useState(autopilotDefault())
  const [startFrom, setStartFrom] = useState<StartFrom>('words')
  // Feature photos (a face, a body, an outfit): one combined first picture, or the face close-up for step 4.
  const [featureSlots, setFeatureSlots] = useState<FeatureSlot[]>([])
  // The person's own LoRAs for combining the feature photos (edit_addons); only shown when photos are chosen.
  const [combineLoras, setCombineLoras] = useState<Record<string, EditChoice>>({})
  // A 3D model the person has (step 3 "Use my own 3D model"): sent after the asset is made.
  const [modelFile, setModelFile] = useState<File | null>(null)
  const [modelProgress, setModelProgress] = useState<number | null>(null)
  const [picture, setPicture] = useState<PickedImage | null>(null)
  // "What does your picture show?" (pictureBuild.ts): the answers, whether the person changed the noun line read from
  // the description, and how much of a person the picture shows (the nudge while The whole thing is chosen).
  const [buildForm, setBuildForm] = useState<BuildForm>(EMPTY_FORM)
  const [nounEdited, setNounEdited] = useState(false)
  const [people, setPeople] = useState<{ picture: PickedImage; shows: PeopleShows | null } | null>(null)
  const peopleShows = people && people.picture === picture ? people.shows : null
  // Carried items in the description (a sword, a quiver): made separately unless the person keeps them on the body.
  const [found, setFound] = useState<ItemDetect | null>(null)
  const [itemChoice, setItemChoice] = useState<'separate' | 'keep'>('separate')
  // Hair from the library (ready-made hairstyles): offered only where the app can use it; off unless chosen.
  const [hairChoice, setHairChoice] = useState<'model' | 'library'>('model')
  // "The face matters": on unless the person says the face is hidden or too simple to gain from the face pass.
  const [faceMatters, setFaceMatters] = useState(true)
  // "Make it move" (the skeleton and moves): asked only for a solid object or building, where it is off by default.
  const [moveOn, setMoveOn] = useState(false)
  const [buildViews, setBuildViews] = useState<'all_sides' | 'front_back' | 'single'>('all_sides')
  // Hover: the tick is null until the person ticks it (the name and description decide, hoverDefault); the
  // sliders start from the description's values until the person moves one.
  const [hoverTick, setHoverTick] = useState<boolean | null>(null)
  const [hoverEdited, setHoverEdited] = useState<HoverValues | null>(null)
  const hoverFromWords = hoverDefault(name, prompt)
  const hoverShown = hoverTick ?? hoverOn(hoverFromWords)
  const hoverValues: HoverValues = hoverEdited ?? hoverFromWords ?? HOVER_START
  // A vehicle is asked how it moves instead of the Hover tick; nothing ticked leaves it to the description.
  const [movement, setMovement] = useState<string[]>([])
  const asksMovement = category === MOVEMENT_CATEGORY
  const movingHover = asksMovement ? movementHover(movement) : null
  const { presets, unavailable: presetsUnavailable, error: presetsError } = usePresets()
  const [lookOpen, setLookOpen] = useState(false)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [poseFirst, setPoseFirst] = useState(false)
  // Settings changed for each step of the automatic build (only the changed values).
  const [stepSettings, setStepSettings] = useState<StepParams>({})
  // The project's ready-made look names the asset style new assets default to. It stays unknown until the looks have
  // loaded, so the form never starts on the first look in the list.
  const projectLook = presetById(presets, project.style_lock.preset)
  const projectStyleId = projectStyleFor(presets, presets !== null || presetsUnavailable || presetsError !== null, project.style_lock, ref?.styles[0]?.id)
  const differs = differentLook(look, projectStyleId)

  useEffect(() => {
    if (!ref) return
    // Wait for the project's assets, so the default is its most-used kind, not a guess that then jumps.
    if (!category && ref.categories[0] && assets) {
      const first = ref.categories.find((c) => c.id === mostUsedCategory(assets)) ?? ref.categories.find((c) => c.id === 'humanoid') ?? ref.categories[0]
      setCategory(first.id)
      setParts([])
      setPartsTyped(false)
    }
  }, [ref, category, assets])

  // The look follows the project's unless the person has picked one; it is set when the looks arrive, not before.
  useEffect(() => {
    setLook((cur) => syncLook(cur, projectStyleId))
  }, [projectStyleId])

  // Suggestion updates as category, style or platform change.
  useEffect(() => {
    if (!category || !style) return
    let alive = true
    api.suggest({ category, style, platform, project_id: project.id }).then(
      (s) => alive && setSuggestion(s),
      () => alive && setSuggestion(suggestFallback(category, style, platform, ref)),
    )
    return () => {
      alive = false
    }
  }, [category, style, platform, ref, project.id, project.style_lock])

  // As the person types, look for carried-item words (the list lives in the backend's data/items.yaml).
  useEffect(() => {
    if (!prompt.trim() || !category) {
      setFound(null)
      return
    }
    let alive = true
    const t = window.setTimeout(() => {
      itemsApi.detect(prompt, category).then(
        (d) => alive && setFound(d.items.length ? d : null),
        () => alive && setFound(null),
      )
    }, 350)
    return () => {
      alive = false
      window.clearTimeout(t)
    }
  }, [prompt, category])

  // The nudge: how much of the main person the picture shows, read once per picture. No finder, or a failed one: no line.
  useEffect(() => {
    if (startFrom !== 'picture' || !picture || category !== 'humanoid') return
    let alive = true
    api.findPeople(picture.dataUrl).then(
      (r) => alive && setPeople({ picture, shows: r.shows ?? null }),
      () => undefined,
    )
    return () => {
      alive = false
    }
  }, [picture, category, startFrom])

  const changeCategory = (id: string) => {
    setCategory(id)
    setSize(null)
    setParts([])
    setPartsTyped(false)
  }

  const cat = ref?.categories.find((c) => c.id === category)
  const budget = cat?.budgets?.[platform] ?? suggestion?.budgets
  const examples = examplePrompts(category)
  // "How big is it?": only the person's own answer is sent; the field shows the app's reading otherwise.
  const [size, setSize] = useState<AssetSize | null>(null)
  const chosenModel = model || suggestion?.model || ''
  const overridden = !!model && !!suggestion && model !== suggestion.model
  // The six painters, plus the suggested one if the backend names a model this list does not know.
  const modelOptions: string[] = [...STYLE_MODELS]
  if (suggestion?.model && !modelOptions.includes(suggestion.model)) modelOptions.push(suggestion.model)
  const optionLabel = (m: string) => (suggestion && m === suggestion.model && !(STYLE_MODELS as readonly string[]).includes(m) ? suggestion.model_label : modelLabel(m))

  const fromPicture = startFrom === 'picture'
  const fromModel = startFrom === 'model'
  // The Hair row is always shown for a humanoid. Its library choice is offered only where the app can use it, else disabled with the reason.
  const hairRow = category === 'humanoid'
  const hairRule = fromModel ? { ok: false, reason: 'A 3D model you bring is used as it is.' } : hairLibraryOffer(prompt, style, category)
  const hairState = hairFormState(hairRule, useHairLibraryCheck(platform, hairRow && hairRule.ok), platform)
  // The question shows only for a picture the person has, in a category and look that offer it.
  const shape = formQuestion(startFrom, cat, style)
  const form: BuildForm | null = shape ? { ...buildForm, shows: shape.part ? buildForm.shows : 'whole', drawing: shape.drawing && !!buildForm.drawing, what: nounSent(prompt, nounEdited, buildForm.what) } : null
  const formAsked = !!form && asked(form)
  // A part or a drawing: a new picture is drawn, so the noun line shows and the face tick moves beside the question.
  const partShown = !!form && drawnAnew(form)
  const ready = !!category && (fromModel ? !!modelFile && category !== 'material' : fromPicture ? !!picture && (!form || buildReady(category, form)) : !!prompt.trim())
  const chosenFeatures = usedFeatures(featureSlots, startFrom, category)
  // Feature photos cannot be used when step 1 is drawn from one picture: never sent then (photosToSend).
  const features = photosToSend(chosenFeatures, formAsked)
  const photos = photosWhileAsked(chosenFeatures, formAsked)
  // The add-ons (LoRAs) for combining or drawing from the picture: those that start on for this kind of asset show as on,
  // and whenever the list is shown every switch is sent as the person left it ('off' and {} included).
  // A drawing from the picture shows the list only when the person has any; the photo-combining list shows as before.
  const myLoras = useMyAddons((features.length > 0 || formAsked) && !fromModel)
  const loraListShown = !fromModel && (features.length > 0 || (formAsked && editLoras(myLoras).length > 0))
  const loraStartsOn = loraDefaults(editLoras(myLoras), 'edit_addons', category)
  // Until the list has loaded nothing is sent, so the backend's own defaults stand.
  const combineChoices = addonsToSend(editLoras(myLoras).map((e) => e.id), loraStartsOn, combineLoras, loraListShown && myLoras !== null)
  // What step 1 does: draws the whole thing (a part, or the lone face photo of a person), changes the picture, or neither.
  const route = routeOf(form) ?? (loneFaceDrawn(cat, style, fromPicture && !!picture, features) ? 'part' : null)
  // "2." goes to the picture question where it has its tiles, else to the description box.
  const second = secondQuestion(startFrom, shape)
  const lookLine = fromPicture ? notInLookLine(cat, style, lookLabelForStyle(presets, style, style)) : null
  const fallbackName = newAssetName(prompt, partShown) || (fromPicture && picture ? nameFromFile(picture.name) : '') || (fromModel && modelFile ? nameFromFile(modelFile.name) : '') || 'Untitled'

  const submit = async (e: FormEvent) => {
    e.preventDefault()
    if (!ready) return
    setBusy(true)
    setError(null)
    try {
      const finalName = name.trim() || fallbackName
      const a = await api.createAsset(project.id, {
        name: finalName,
        category,
        style_preset: style,
        // Sent only when the person chose a look other than the project's, so the backend knows it is on purpose.
        ...(differs ? { different_look: true } : {}),
        platform_target: platform,
        prompt: prompt.trim(),
        ...(folderId ? { folder_id: folderId } : {}),
        ...(partsTyped ? { parts: parts.map((name) => ({ name })) } : {}),
        // Only a painter the person picked: sent otherwise, the suggestion would count as their choice from then on.
        ...(model && !fromPicture && !fromModel ? { concept_model: model } : {}),
        ...(fromPicture && picture ? { image: picture.dataUrl } : {}),
        // A box round the main person cuts the photo first; the people found are recorded with it (no box = the whole photo).
        ...(features.length && !fromModel
          ? {
              features: features.map((f) => {
                const crop = featureCrop(f, category)
                const found = foundPeople(f).length
                return { role: f.role, image: f.picture!.dataUrl, ...(f.note.trim() ? { note: f.note.trim() } : {}), ...(crop ? { crop } : {}), ...(found ? { people_found: found } : {}) }
              }),
            }
          : {}),
        ...(combineChoices ? { edit_addons: combineChoices } : {}),
        ...(form && buildBody(category, form) ? { build: buildBody(category, form) } : {}),
        ...(found?.items.length ? { items: itemChoice } : {}),
        ...(hairRow && hairState.usable && hairChoice === 'library' ? { hair: 'library' as const } : {}),
        ...(category === 'humanoid' && !faceMatters ? { face_matters: false } : {}),
        ...(size ? { size } : {}),
        ...(cat?.moves_by_default === false && moveOn ? { make_it_move: true } : {}),
        ...(category !== 'material' && buildViews !== 'all_sides' ? { build_views: buildViews } : {}),
        // Hover: sent whenever the category can float, so a tick off is an explicit none.
        ...(hoverCategory(category) && !asksMovement ? { hover: hoverShown ? hoverValues : HOVER_OFF } : {}),
        ...(asksMovement && movement.length ? { movement } : {}),
        // A vehicle's hover follows the answer; the sliders are sent only when the person moved one.
        ...(movingHover && hoverEdited ? { hover: hoverEdited } : {}),
      })
      rememberConceptModel(a.id, model && model !== suggestion?.model ? model : null)
      if (fromModel && modelFile) {
        // A face photo with a model is the step 4 face close-up only: nothing is drawn for a model the person has.
        if (features[0]) await api.setFaceCloseup(a.id, features[0].picture!.dataUrl, true)
        // The model is read on step 3; Autopilot can carry on from there once the model is in.
        setModelProgress(0)
        try {
          await api.uploadModel(a.id, modelFile, setModelProgress)
        } finally {
          setModelProgress(null)
        }
        navigate(`/assets/${a.id}/mesh`)
        return
      }
      rememberAutopilotDefault(autopilot)
      if (autopilot) {
        // Build it automatically. A backend without the endpoint (404) just lands on the asset page.
        try {
          // Pose for 3D first is one of the step settings; a setting the person changed under the step settings wins.
          const stage_params = mergeStepParams(poseFirstSent(fromPicture, category, poseFirst, form) ? { turnaround: { pose_ready: true } } : undefined, stepSettings)
          await api.startAutopilot(a.id, { stop_on: 'block', until_stage: 'export', stage_params })
        } catch (err) {
          if (!(err instanceof ApiError && err.status === 404)) console.warn('autopilot did not start', err)
        }
      }
      navigate(`/assets/${a.id}`)
    } catch (err) {
      setError(err)
    } finally {
      setBusy(false)
    }
  }

  return (
    <form className="card" onSubmit={submit}>
      <h2 className="card-title">New asset</h2>
      <ErrorText error={refError} />
      <div className="field">
        <span className="field-label">
          Start from
          <Info term="term.start_from" />
        </span>
        <div className="choice-row" role="radiogroup" aria-label="Start from">
          <label className="check-item">
            <input type="radio" name="start-from" checked={startFrom === 'words'} onChange={() => setStartFrom('words')} />
            <span>A description</span>
          </label>
          <label className="check-item">
            <input type="radio" name="start-from" checked={fromPicture} onChange={() => setStartFrom('picture')} />
            <span>A picture I have</span>
          </label>
          <label className="check-item">
            <input type="radio" name="start-from" checked={fromModel} onChange={() => setStartFrom('model')} />
            <span>A 3D model I have</span>
          </label>
        </div>
      </div>
      {fromModel && (
        <label className="field">
          <span className="field-label">
            Your model
            <Info term="term.own_model" />
          </span>
          <input type="file" accept={MODEL_KINDS.join(',')} onChange={(e) => setModelFile(e.target.files?.[0] ?? null)} />
          <span className="row-gap">
            <PcFileButton kinds={MODEL_KINDS} what="model" onFile={setModelFile} />
          </span>
          <span className="field-hint">
            GLB, glTF, FBX or OBJ, up to {MODEL_MAX_MB} MB; for an OBJ, or a model whose pictures are separate files, a zip with all of them. The asset opens on step 3 while Blender reads it, and steps 1 and 2 get pictures of it. Autopilot does not start: start it from step 3 once your model is in.
          </span>
          {modelProgress !== null && (
            <span className="small" role="status">
              Sending {Math.round(modelProgress * 100)}% <progress value={modelProgress} max={1} aria-label="Sending your model" />
            </span>
          )}
        </label>
      )}
      {fromPicture && (
        <ImageDrop
          value={picture}
          onChange={setPicture}
          label="Your picture"
          hint={`${PICTURE_POSITION_GUIDE} The app cuts it out and checks it is ready for 3D. ${SIZE_ADVICE}${pictureHintEnd(cat, style)}`}
        />
      )}
      {fromPicture && sizeNote(picture) && <div className="tool-note small">{sizeNote(picture, category !== 'humanoid' || faceMatters)}</div>}
      <Field label="1. What are you making?" term={'category.' + category}>
        <div className="category-tiles" role="radiogroup" aria-label="What are you making?">
          {groupCategories(ref?.categories ?? []).map((g) => (
            <div key={g.name} className="category-group" role="group" aria-label={g.name}>
              <div className="category-group-name">{g.name}</div>
              <div className="category-group-tiles">
                {g.items.map((c) => (
                  <button key={c.id} type="button" role="radio" aria-checked={category === c.id} aria-pressed={category === c.id} className="category-tile" onClick={() => changeCategory(c.id)}>
                    {c.label}
                  </button>
                ))}
              </div>
              {cat && g.items.some((c) => c.id === cat.id) && (
                <div className="field-hint category-note">{cat.label}: {cat.id === 'material' ? MATERIAL_NOTE : MOVING_PARTS_CATEGORIES.includes(cat.id) ? 'no skeleton; its moving parts (a lid, a door, a wheel) turn or slide once they are marked in step 5.' : cat.rig_engine === 'none' ? 'no skeleton; it will not animate.' : 'it will get a skeleton and can be animated.'}</div>
              )}
            </div>
          ))}
        </div>
      </Field>
      {lookLine && <div className="muted small">{lookLine}</div>}
      {form && (
        <PictureBuild
          cat={cat}
          look={style}
          value={form}
          onChange={setBuildForm}
          disabled={busy}
          what="outside"
          number={second === 'question' ? '2. ' : ''}
          photos
          nudge={nudgeLine(category, form, peopleShows)}
          beside={partShown && category === 'humanoid' ? <FaceMattersTick checked={faceMatters} onChange={setFaceMatters} /> : null}
          whatField={
            category !== 'humanoid' ? (
              <>
                <Field label={`${PICTURE_BUILD.whatLabel} (required)`} term="term.what_is_it_note" hint={PICTURE_BUILD.whatHint(category)}>
                  <SubmitTextarea ctrlEnter rows={2} value={prompt} onChange={(e) => setPrompt(e.target.value)} placeholder={PICTURE_BUILD.whatPlaceholder(category)} aria-label={PICTURE_BUILD.whatLabel} />
                </Field>
                {nounLineShown(prompt, nounEdited) && (
                  <NounLine
                    category={category}
                    description={prompt}
                    value={buildForm.what}
                    edited={nounEdited}
                    disabled={busy}
                    onChange={(text) => {
                      setNounEdited(true)
                      setBuildForm((f) => ({ ...f, what: text }))
                    }}
                  />
                )}
              </>
            ) : null
          }
        />
      )}
      {partShown && category !== 'humanoid' ? null : fromPicture || fromModel ? (
        <Field label={`${second === 'describe' ? '2. ' : ''}${fromModel ? 'Describe your model (optional)' : 'Describe your picture (optional)'}`} term="term.what_is_it_note" hint="For example: a knight in red armour with a round shield.">
          <SubmitTextarea ctrlEnter rows={2} value={prompt} onChange={(e) => setPrompt(e.target.value)} placeholder={fromModel ? 'A few words about your model' : 'A few words about your picture'} aria-label={fromModel ? 'Describe your model' : 'Describe your picture'} />
        </Field>
      ) : (
        <Field label="2. Describe it" term="term.prompt" hint="One sentence is enough. Enter adds a line; Ctrl+Enter creates the asset.">
          <SubmitTextarea ctrlEnter rows={4} value={prompt} onChange={(e) => setPrompt(e.target.value)} placeholder={`e.g. ${examples[0].charAt(0).toLowerCase()}${examples[0].slice(1)}`} aria-label="Description" autoFocus />
          <div className="muted small">Template: {PROMPT_TEMPLATE}</div>
        </Field>
      )}
      {asksMovement && (
        <div className="field">
          <span className="field-label">
            {shape ? PICTURE_BUILD.movesOn : 'How does it move? (optional)'}
            <Info term="term.movement" />
          </span>
          <MovementChoices value={movement} onChange={setMovement} />
          <span className="field-hint">{partShown ? PICTURE_BUILD.movesOnPartHint : 'Tick all that fit. With nothing ticked, the app goes by your description.'}</span>
          {movementNotes(movement).map((n) => (
            <span className="field-hint" key={n}>
              {n}
            </span>
          ))}
          {movingHover && <HoverControls value={hoverEdited ?? movingHover} onChange={setHoverEdited} />}
        </div>
      )}
      {photos.note ? (
        <div className="field feature-photos-unused" role="status">
          <span className="field-hint">{photos.note}</span>
          <button type="button" className="small-btn" disabled={busy} onClick={() => setFeatureSlots([])}>
            {PICTURE_BUILD.removePhotos}
          </button>
        </div>
      ) : photos.shown ? (
        <FeaturePhotos slots={featureSlots} onChange={setFeatureSlots} startFrom={startFrom} category={category} disabled={busy} />
      ) : null}
      {loraListShown && (
        <EditLoras
          purpose={formAsked ? 'Your picture-edit add-ons (LoRAs)' : 'Your photo-combining add-ons (LoRAs)'}
          entries={editLoras(myLoras)}
          choices={addonChoices(loraStartsOn, combineLoras)}
          startsOn={loraStartsOn}
          disabled={busy}
          onChange={(id, choice) => setCombineLoras((cur) => ({ ...cur, [id]: choice }))}
        />
      )}
      <Field label="3. Name (optional)" hint={`We will call it "${fallbackName}" if you leave this empty.`}>
        <input value={name} onChange={(e) => setName(e.target.value)} placeholder={fallbackName === 'Untitled' ? exampleName(category) : fallbackName} />
      </Field>
      {folders.length > 0 && (
        <Field label="Folder (optional)" hint="Put the new asset in one of this project's folders.">
          <select value={folderId} onChange={(e) => setFolderId(e.target.value)}>
            <option value="">No folder</option>
            {folders.map((f) => (
              <option key={f.id} value={f.id}>
                {f.name}
              </option>
            ))}
          </select>
        </Field>
      )}
      <SizeField category={category} prompt={prompt} value={size} onChange={setSize} />
      {hairNotes(prompt, style, category).map((n) => (
        <div className="muted small hair-note" key={n.id} data-note={n.id}>
          Good to know: {n.text}
          <Info term="term.hair_pictures" />
        </div>
      ))}
      {hairRow && <HairFormRow value={hairChoice} onChange={setHairChoice} state={hairState} platform={platform} />}
      {category === 'humanoid' && !partShown && <FaceMattersTick checked={faceMatters} onChange={setFaceMatters} />}
      {category !== 'material' && !fromModel && (
        <Field label="Views for 3D">
          <select value={buildViews} onChange={(e) => setBuildViews(e.target.value as 'all_sides' | 'front_back' | 'single')}>
            <option value="all_sides">All sides (4 views — full turnaround)</option>
            <option value="front_back">Front + Back (2 views — faster)</option>
            <option value="single">Single view (skip step 2 — fastest)</option>
          </select>
        </Field>
      )}
      {cat?.moves_by_default === false && (
        <label className="check-item" title="Off for most objects: they need no skeleton. On adds a skeleton and moves in step 5">
          <input type="checkbox" checked={moveOn} onChange={(e) => setMoveOn(e.target.checked)} />
          <span>
            Make it move <span className="muted small">(off by default; turn on for an object that needs a skeleton and moves)</span>
          </span>
          <Info term="term.make_it_move" />
        </label>
      )}
      {hoverCategory(category) && !asksMovement && (
        <div className="col" style={{ gap: 6 }}>
          <label className="check-item" title="A loop for something that floats: bob side to side, forward and back, up and down, and tilt, mixed as you like, at the speed you choose">
            <input type="checkbox" checked={hoverShown} onChange={(e) => setHoverTick(e.target.checked)} />
            <span>
              Hover <span className="muted small">(a loop for something that floats; turning it on also turns Make it move on)</span>
            </span>
            <Info term="term.hover" />
          </label>
          {hoverShown && (
            <div style={{ marginLeft: 28 }}>
              <HoverControls value={hoverValues} onChange={setHoverEdited} />
            </div>
          )}
        </div>
      )}
      {fromPicture && category === 'humanoid' && autopilot && !partShown && (
        <label className="check-item" title="Redraws your picture in an A-pose (arms held out and angled down, open empty hands) before the other views are made">
          <input type="checkbox" checked={poseFirst} onChange={(e) => setPoseFirst(e.target.checked)} />
          <span>
            Hands hidden or holding something? Pose for 3D first{' '}
            <span className="muted small">(off by default; it removes extra arms, claws and tools, and can recolour a black-and-white picture. Autopilot stops after step 2 so you can check the redraw)</span>
          </span>
        </label>
      )}
      {found && found.items.length > 0 && (
        <ExtraChip summary={itemChoice === 'separate' ? `We will make ${joinAnd(found.items.map((i) => i.label))} as its own item.` : `${joinAnd(found.items.map((i) => i.label))} stays part of the body.`}>
          <ItemsLine found={found} choice={itemChoice} onChoice={setItemChoice} />
        </ExtraChip>
      )}
      {!fromPicture && !fromModel && (
        <div className="examples">
          <span className="muted small">Examples:</span>
          {examples.map((ex) => (
            <button key={ex} type="button" className="example-btn" onClick={() => setPrompt(ex)} title="Click to use this description">
              {ex}
            </button>
          ))}
        </div>
      )}
      <div className="settings-summary small">
        <span>
          <strong>{projectLook && style === projectStyleId ? projectLook.label : lookLabelForStyle(presets, style, 'Custom look')}</strong> look, {platformPlain(platform).split(':')[0]}
          {suggestion ? `, ${fmtDuration(totalEstimate(suggestion.estimates, ref))} to a finished asset` : ''}.
        </span>
        <button type="button" className="link small tap" aria-expanded={settingsOpen} onClick={() => setSettingsOpen((v) => !v)}>
          {settingsOpen ? 'Hide' : 'Change'}
        </button>
      </div>
      {differs && (
        <div className="notice small" role="status">
          This asset will use the <strong>{lookLabelForStyle(presets, style, 'Custom look')}</strong> look, not this project's look (
          <strong>{projectLook?.label ?? lookLabelForStyle(presets, projectStyleId, 'Custom look')}</strong>).{' '}
          <button type="button" className="link small" onClick={() => setLook({ style: projectStyleId!, chosen: false })}>
            Use the project's look
          </button>
        </div>
      )}
      {settingsOpen && (
        <>
      <div className="grid-2">
        {projectLook && style === projectStyleId && !lookOpen ? (
          <Field label="Look" term="term.look" hint="New assets start with this look. You can pick another for one asset.">
            <div className="look-default">
              <strong>{projectLook.label}</strong> <span className="muted">(this project's look)</span>{' '}
              <button type="button" className="link small" onClick={() => setLookOpen(true)}>
                Use a different look for this asset
              </button>
            </div>
          </Field>
        ) : (
          <Field label="Look" term="term.look" hint={projectLook ? (style === projectStyleId ? `This project's look: ${projectLook.label}.` : `Different from this project's look (${projectLook.label}).`) : undefined}>
            <select value={style} onChange={(e) => setStyle(e.target.value)}>
              {ref?.styles.map((s) => (
                <option key={s.id} value={s.id}>
                  {lookLabelForStyle(presets, s.id, s.label)}
                  {projectLook && s.id === projectStyleId ? ' (this project)' : ''}
                </option>
              ))}
            </select>
          </Field>
        )}
        <Field label="Platform" term={'platform.' + platform} hint={budget && budget.triangles ? `${budget.triangles.toLocaleString('en-US')} triangles, ${budget.texture} px texture` : budget ? `No triangle limit, ${budget.texture} px texture` : platformConsequence(platform)}>
          <select value={platform} onChange={(e) => setPlatform(e.target.value as PlatformId)}>
            {(ref?.platforms ?? []).map((p) => (
              <option key={p.id} value={p.id}>
                {platformPlain(p.id)}
              </option>
            ))}
          </select>
        </Field>
      </div>
      {suggestion && !fromPicture && (
        <div className="suggest-line">
          {overridden ? (
            <>
              Model: <strong>{modelLabel(model)}</strong>
              <Info term={'model.' + model} /> (your choice; suggested: {suggestion.model_label})
            </>
          ) : (
            <>
              Suggested: <strong>{suggestion.model_label}</strong>
              <Info term={'model.' + suggestion.model} /> because {plainJargon(suggestion.reason)}
            </>
          )}
          ; {fmtDuration(totalEstimate(suggestion.estimates, ref))} to a finished asset. <span className="muted">Change the model under Advanced.</span>
        </div>
      )}
      {suggestion?.recipe_plain && (
        <div className="recipe-line small">
          How the look is built: {suggestion.recipe_plain}
          <Info term="term.recipe" />
        </div>
      )}
      {(suggestion?.recipe_notes ?? []).map((note) => (
        <div className="suggest-line muted" key={note}>Good to know: {note}</div>
      ))}
        </>
      )}
      <Disclosure label="Advanced">
        <div className="col">
          <Field
            label="Model (the painter)"
            term="term.concept_model"
            hint={
              suggestion ? (
                <>
                  Suggested: {suggestion.model_label} because {plainJargon(suggestion.reason)}. Pick another to override it; you can change it later under Fine-tune.
                  {overridden && (
                    <>
                      {' '}
                      <button type="button" className="link small" onClick={() => setModel('')}>
                        Use the suggestion
                      </button>
                    </>
                  )}
                </>
              ) : (
                'Which AI image model paints the first picture. You can change it later under Fine-tune.'
              )
            }
          >
            <span className="row-gap">
              <select value={chosenModel} onChange={(e) => setModel(e.target.value === suggestion?.model ? '' : e.target.value)} aria-label="Model">
                {!chosenModel && <option value="">choosing...</option>}
                {modelOptions.map((m) => (
                  <option key={m} value={m}>
                    {optionLabel(m)}
                    {suggestion && m === suggestion.model ? ' (suggested)' : ''}
                  </option>
                ))}
              </select>
              {chosenModel && <Info term={'model.' + chosenModel} />}
            </span>
          </Field>
          <Field label="Parts" term="term.parts" hint={cat && MOVING_PARTS_CATEGORIES.includes(cat.id) ? 'Pieces that move. Left empty, the moving part is named from the item: a gate gets a gate leaf, a chest a lid. Enter adds one.' : 'Pieces that must move or swap on their own. Enter adds one.'}>
            <ChipInput
              value={parts}
              onChange={(v) => {
                setParts(v)
                setPartsTyped(true)
                // A named moving part (a lid, a door, a wheel) turns Make it move on: those parts are made in step 5.
                if (category) void api.partsMove(category, v).then((r) => { if (r.moving) setMoveOn(true) }).catch(() => undefined)
              }}
              placeholder="e.g. weapon"
            />
          </Field>
        </div>
      </Disclosure>
      <label className="check-item autopilot-check">
        <input type="checkbox" checked={autopilot} onChange={(e) => setAutopilot(e.target.checked)} />
        <span>
          Build it automatically after creating
          <Info term="term.autopilot" />
          <span className="muted small block">Runs every step and only stops if something needs you.</span>
        </span>
      </label>
      {autopilot && <StepSettingsChoice category={category} platform={platform} look={style} stages={ref?.stages ?? null} disabled={busy} onChange={setStepSettings} />}
      <div className="row-gap form-footer">
        <button type="submit" className="primary" disabled={busy || !ready}>
          {busy ? (fromModel && modelProgress !== null ? 'Sending your model...' : 'Creating...') : fromModel ? 'Create and read my model' : autopilot ? 'Create and make it' : 'Create asset'}
        </button>
        <span className="muted small">
          {footerLine(route, autopilot, 'block') ?? (fromModel ? 'Next: Blender reads your model and takes pictures of it for steps 1 and 2.' : autopilot ? 'Next: every step runs by itself.' : fromPicture ? (features.some((f) => f.role !== 'face') ? 'Next: we draw one picture from your picture and your feature photos.' : 'Next: we cut out your picture and check it is ready for 3D.') : features.length ? 'Next: we draw one picture from your feature photos and description.' : 'Next: we paint the first picture.')}
        </span>
        <ErrorText error={error} />
      </div>
    </form>
  )
}

// The quiet line under the description when it names carried items (docs/CHARACTER-PARTS-RESEARCH.md 6.2).
// A detected extra shown as one line with a Change toggle, so the form does not grow while typing (UI-11).
function ExtraChip({ summary, children }: { summary: string; children: React.ReactNode }) {
  const [open, setOpen] = useState(false)
  return (
    <div className="extra-chip">
      <div className="small">
        <span className="chip chip-accent">{summary}</span>{' '}
        <button type="button" className="link small tap" aria-expanded={open} onClick={() => setOpen((v) => !v)}>
          {open ? 'Hide' : 'Change'}
        </button>
      </div>
      {open && children}
    </div>
  )
}

function ItemsLine({ found, choice, onChoice }: { found: ItemDetect; choice: 'separate' | 'keep'; onChoice: (c: 'separate' | 'keep') => void }) {
  const names = found.items.map((i) => i.label)
  return (
    <div className="items-line" role="group" aria-label="Carried items">
      <p className="small">
        {found.sentence ?? `Weapons work best as their own asset: ${names.join(', ')}.`}
        <Info term="term.items" />
      </p>
      <div className="choice-row" role="radiogroup" aria-label="What to do with the items">
        <label className="check-item">
          <input type="radio" name="items-choice" checked={choice === 'separate'} onChange={() => onChoice('separate')} />
          <span>Make them separately (recommended)</span>
        </label>
        <label className="check-item">
          <input type="radio" name="items-choice" checked={choice === 'keep'} onChange={() => onChoice('keep')} />
          <span>Keep them part of the body</span>
        </label>
      </div>
      <p className="muted small">
        {choice === 'separate'
          ? `Found: ${found.items.map((i) => `${i.phrase} (${i.place.toLowerCase()})`).join('; ')}. Clothes that bend with the body stay part of it.`
          : 'They will be painted and built as part of the body, so they bend with it and cannot be held.'}
      </p>
    </div>
  )
}
