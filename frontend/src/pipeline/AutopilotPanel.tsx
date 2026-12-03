// Autopilot: the "Make it" action, the running/paused card that replaces the
// guide while the autopilot owns the asset, and the finishing moment card.
import { Fragment, useContext, useState, type ReactNode } from 'react'
import { Link } from 'react-router'
import { api, firstStaleStage, holdsYourPictures, libraryUrl, selectedVersion, stepsFor, stoppedVersions, STAGES, versionsOf, type Asset, type AutopilotBody, type AutopilotState, type Check, type CompleteBody, type Job, type StageId, type StageInfo, type StopOn, type Version } from '../api'
import { BeautyPicture } from '../components/BeautyPicture'
import { Info } from '../components/Info'
import { PictureTap, PictureViewer, Zoomable, type PictureItem } from '../components/PictureViewer'
import { Disclosure, PlainChecks, ResumeButton, StopButton, TrafficDot, type FixRequest } from '../components/ui'
import { autopilotLine, autopilotSecondsLeft, checkFix, checkPassed, DRAWN, fixTooltip, fmtDuration, humanError, isNote, plainJargon, stagePlain, STOP_ON_OPTIONS } from '../help'
import { drawWholeOffered, isDrawn, redrawFailure, redrawRunning, yourPicture } from '../pictureBuild'
import { DrawWholeOffer } from '../components/PictureBuild'
import { useRefData } from '../refdata'
import Viewer from '../Viewer'
import { ViewerPausedContext } from '../previewLight'
import { versionLook } from '../recipe'
import { useConfirm } from '../components/Confirm'
import { attentionItems, finishLineFix, finishLines, notMeasuredNotes, unityHowto, verdictLine } from './finish'
import { TieredChecks } from './TieredChecks'
import { redoNote } from './startOver'
import { StepSettingsChoice } from './StepSettingsChoice'
import { type StepParams } from './stepSettings'
import { UnityHandoff, unityImportOf } from './UnityHandoff'
import { Deliverables, deliverableKeys } from './views/ExportView'

export type AutopilotActions = {
  start: (body?: AutopilotBody) => void
  stop: () => void
  // After a Stop: carry on from the step that was stopped.
  resume: () => void
  // Go back: make this earlier step again and rebuild everything after it.
  resumeFrom: (stage: StageId) => void
  // Delete the step's stopped versions, then make that step and every step after it again.
  startAgain: (stage: StageId) => void
  fixAndContinue: (fix: FixRequest) => void
  continueAnyway: () => void
  dismiss: () => void
  // A step 1 picture drawn from the person's picture (one function each, asked first when later steps are finished):
  // draw it again from that picture with the newest answers, open Change the answers (with Only part of it pressed for
  // "Draw the whole thing"), open Change something on the drawing, or use the person's picture as it is.
  // complete, redraw and useAsIs say whether the drawing was asked for (false when the person said no or it was refused).
  // complete sends a new step 1 picture from the person's picture with these answers (build null: used as it is).
  complete: (body: CompleteBody) => Promise<boolean> | void
  redraw: (v: Version) => Promise<boolean> | void
  changeAnswers: (v: Version, part?: boolean) => void
  editDrawing: (v: Version) => void
  useAsIs: (v: Version) => Promise<boolean> | void
}

// Which card a paused or failed build shows for a step 1 picture drawn from the person's picture. The version's mark
// decides, never its status: a first drawing that was only stopped, then set aside, gets the error card too.
export function drawnCard(asset: Asset, ap: AutopilotState | null | undefined): 'stop' | 'error' | null {
  const v = ap ? autopilotVersion(asset, ap) : undefined
  if (!ap || !v || v.stage !== 'concept' || !isDrawn(v)) return null
  if (ap.status === 'error') return 'error'
  return ap.status === 'paused' && !ap.stopped_by_user && v.status === 'done' ? 'stop' : null
}

// The end and the stopping rule the person chose, sent again by every start of a running or paused build, so a start never
// falls back to the defaults ("block", up to the last step).
export function autopilotKeep(ap: AutopilotState | null | undefined): Pick<AutopilotBody, 'stop_on' | 'until_stage'> {
  return ap && ap.status !== 'idle' ? { stop_on: ap.stop_on as StopOn, until_stage: ap.until_stage as StageId } : {}
}

// Steps 5 and 6 are made again beside the old result, which stays kept until the new one passes (autopilot.stale), so an
// older kept version there never means the person chose it over the paused one.
const KEPT_UNTIL_NEW_PASSES: StageId[] = ['rig', 'export']

// Whether Continue keeps the paused version first: only when no other finished version of its step is kept.
export function continueKeepsPaused(asset: Asset, ap: AutopilotState | null | undefined): boolean {
  const vid = ap?.version_id
  const s = autopilotStage(ap)
  if (!vid || !s) return false
  const kept = selectedVersion(asset, s)
  if (kept?.id === vid) return false
  return !kept || kept.status !== 'done' || KEPT_UNTIL_NEW_PASSES.includes(s)
}

export function isAutopilotActive(ap: AutopilotState | null | undefined): boolean {
  return !!ap && (ap.status === 'running' || ap.status === 'paused' || ap.status === 'error')
}

export function autopilotStage(ap: AutopilotState | null | undefined): StageId | null {
  const s = ap?.stage
  return s && STAGES.includes(s as StageId) ? (s as StageId) : null
}

export function firstStageWithoutKept(asset: Asset): StageId | null {
  for (const s of STAGES) if (!asset.selected?.[s] && !versionsOf(asset, s).some((v) => v.selected)) return s
  return null
}

export function isFinished(asset: Asset): boolean {
  const e = selectedVersion(asset, 'export')
  return !!e && e.status === 'done'
}

// Find the version the autopilot is on (any stage).
export function autopilotVersion(asset: Asset, ap: AutopilotState | null | undefined): Version | undefined {
  if (!ap?.version_id) return undefined
  for (const s of STAGES) {
    const v = versionsOf(asset, s).find((x) => x.id === ap.version_id)
    if (v) return v
  }
  return undefined
}

// Seconds the autopilot would take from the first stage without a kept result.
export function makeItEstimate(asset: Asset, stages: StageInfo[] | null, estimates: Record<string, number> | null): number {
  const from = firstStageWithoutKept(asset)
  if (!from) return 0
  return autopilotSecondsLeft(from, 0, 'export', stages, estimates)
}

// "Make it": the one button that runs everything. Primary unless told otherwise.
export function MakeItAction({ asset, stages, estimates, busy, primary, onStart }: { asset: Asset; stages: StageInfo[] | null; estimates: Record<string, number> | null; busy: boolean; primary: boolean; onStart: (body: AutopilotBody) => void }) {
  const [stopOn, setStopOn] = useState<StopOn>('block')
  const [changing, setChanging] = useState(false)
  // The settings the person changed for each step; sent with every start, so a start with nothing changed uses the usual ones.
  const [steps, setSteps] = useState<StepParams>({})
  const est = makeItEstimate(asset, stages, estimates)
  const opt = STOP_ON_OPTIONS.find((o) => o.id === stopOn) ?? STOP_ON_OPTIONS[0]
  return (
    <div className="make-it">
      <button type="button" className={primary ? 'primary' : ''} disabled={busy} onClick={() => onStart({ stop_on: stopOn, until_stage: 'export', stage_params: steps })} title="Runs every remaining step and keeps each result that passes its checks">
        Make it
        {est > 0 && <span className="btn-est">{fmtDuration(est)}</span>}
      </button>
      <div className="make-it-line muted small">
        Runs every step and only stops if something needs you.
        <Info term="term.autopilot" />
      </div>
      {!changing ? (
        <div className="make-it-stop small muted">
          {opt.id === 'block' ? 'Stops for serious problems.' : opt.id === 'warn' ? 'Stops for any warning.' : 'Never stops for checks.'}{' '}
          <button type="button" className="link small" onClick={() => setChanging(true)}>
            Change
          </button>
        </div>
      ) : (
      <label className="make-it-stop small">
        <select value={stopOn} onChange={(e) => setStopOn(e.target.value as StopOn)} aria-label="When the autopilot should stop" title={opt.hint} disabled={busy}>
          {STOP_ON_OPTIONS.map((o) => (
            <option key={o.id} value={o.id}>
              {o.label}
            </option>
          ))}
        </select>
        <Info term="term.stop_on" />
      </label>
      )}
      <StepSettingsChoice category={asset.category} platform={asset.platform_target} look={asset.style_preset} stages={stages} disabled={busy} onChange={setSteps} />
    </div>
  )
}

type CardProps = {
  asset: Asset
  stage: StageId
  autopilot: AutopilotState
  jobs: Job[]
  stages: StageInfo[] | null
  estimates: Record<string, number> | null
  busy: boolean
  actions: AutopilotActions
  // A Fix that opens a tool (2.5) goes here instead of "Fix and continue".
  onOpenTool?: (fix: FixRequest) => void
}

// "Go back to an earlier step": pick a step that already ran; it is made again and everything after it is
// rebuilt. Shown on the stopped and paused autopilot cards.
export function ResumeFrom({ asset, upTo, stages, busy, onResumeFrom }: { asset: Asset; upTo: StageId | null; stages: StageInfo[] | null; busy: boolean; onResumeFrom: (s: StageId) => void }) {
  const limit = upTo ? STAGES.indexOf(upTo) : STAGES.length
  const options = STAGES.filter((s, i) => i < limit && versionsOf(asset, s).length > 0)
  const stale = firstStaleStage(asset)
  const [pick, setPick] = useState<StageId | ''>('')
  if (!options.length) return null
  const chosen = (pick && options.includes(pick) ? pick : stale && options.includes(stale) ? stale : options[options.length - 1]) as StageId
  const name = (s: StageId) => stagePlain(s, stages?.find((x) => x.id === s) ?? null)
  return (
    <Disclosure label="Saw something off earlier? Go back to an earlier step" className="resume-from">
      <label className="small muted" htmlFor="resume-from-step">
        Go back to
      </label>
      <div className="row-gap">
        <select id="resume-from-step" value={chosen} disabled={busy} onChange={(e) => setPick(e.target.value as StageId)}>
          {options.map((s) => (
            <option key={s} value={s}>
              Step {STAGES.indexOf(s) + 1}: {name(s)}
            </option>
          ))}
        </select>
        <ResumeButton small label="Resume from there" disabled={busy} onClick={() => onResumeFrom(chosen)} title={`${redoNote(asset, chosen, name) ?? `Makes "${name(chosen)}" again and rebuilds every step after it.`} The results you have now stay in the history.`} />
      </div>
      <div className="small muted">{redoNote(asset, chosen, name) ?? 'That step is made again and every step after it is rebuilt.'}</div>
    </Disclosure>
  )
}

// The step 1 version that `version` was drawn from, walking up the parents.
function conceptOf(asset: Asset, version: Version): Version | undefined {
  const byId = new Map<string, Version>()
  for (const list of Object.values(asset.stages ?? {})) for (const v of list ?? []) byId.set(v.id, v)
  let v: Version | undefined = version
  for (let guard = 0; v && guard < 200; guard++) {
    if (v.stage === 'concept') return v
    v = v.parent_version_id ? byId.get(v.parent_version_id) : undefined
  }
  return undefined
}

// UI-47: the pause after Pose for 3D first. Your step 1 picture beside the redraw every view and the 3D model start from,
// so a lost arm or a changed colour is seen here, before the 3D build.
function RedrawPair({ asset, version }: { asset: Asset; version: Version }) {
  const [open, setOpen] = useState<number | null>(null)
  const redraw = version.files.pose_ready_picture
  if (!redraw) return null
  const original = conceptOf(asset, version)?.files.image
  const items: PictureItem[] = [...(original ? [{ src: libraryUrl(original)!, label: 'Your step 1 picture' }] : []), { src: libraryUrl(redraw)!, label: 'Drawn again for 3D' }]
  return (
    <div className="redraw-pair" aria-label="Your picture and its redraw side by side">
      {items.map((it, i) => (
        <figure key={it.label} className="redraw-pair-cell">
          <Zoomable className="redraw-pair-image" label={it.label.toLowerCase()} onOpen={() => setOpen(i)}>
            <img src={it.src} alt={it.label} />
          </Zoomable>
          <figcaption className="small">{it.label}</figcaption>
        </figure>
      ))}
      {open !== null && <PictureViewer items={items} start={open} checker={false} onClose={() => setOpen(null)} />}
    </div>
  )
}

// The stop after a drawing: the person's picture beside the picture drawn from it (tap to enlarge; one column on a phone).
export function DrawnPair({ asset, version }: { asset: Asset; version: Version }) {
  const [open, setOpen] = useState<number | null>(null)
  const yours = yourPicture(asset, version)
  const items: PictureItem[] = [...(yours ? [{ src: libraryUrl(yours)!, label: DRAWN.yours }] : []), ...(version.files.image ? [{ src: libraryUrl(version.files.image)!, label: DRAWN.drawn }] : [])]
  if (!items.length) return null
  return (
    <div className="redraw-pair drawn-pair" aria-label={DRAWN.pairLabel}>
      {items.map((it, i) => (
        <figure key={it.label} className="redraw-pair-cell">
          <PictureTap className="redraw-pair-image" src={it.src} alt={it.label} label={it.label.toLowerCase()} onOpen={() => setOpen(i)} />
          <figcaption className="small">{it.label}</figcaption>
        </figure>
      ))}
      {open !== null && <PictureViewer items={items} start={open} checker={false} onClose={() => setOpen(null)} />}
    </div>
  )
}

// While a new drawing is on its way: its bar, its message and Stop.
function RedrawProgress({ jobs, version, busy, onStop }: { jobs: Job[]; version: Version; busy: boolean; onStop: () => void }) {
  const job = jobs.find((j) => j.version_id === version.id)
  const progress = job?.progress ?? 0
  return (
    <div className="guide-progress redraw-progress">
      <div className="progress" aria-label={`progress ${Math.round(progress * 100)} percent`}>
        <div className="progress-bar" style={{ width: `${Math.round(progress * 100)}%` }} />
      </div>
      <span className="muted small">{plainJargon(job?.message) || 'waiting'}</span>
      <StopButton onClick={onStop} disabled={busy} stopping={job?.message === 'cancelling'} title="Stops the new drawing. Your picture and everything made from it stay as they are." />
    </div>
  )
}

// The clean-up step's face close-up while the autopilot still works on it (face_detail.show_closeup: files.face_closeup_draft and
// metrics.face_closeup_live of the running version), with its caption, so the autopilot card shows it as the step's own card does.
function LiveCloseup({ version }: { version: Version | undefined }) {
  const [open, setOpen] = useState(false)
  const src = libraryUrl(version?.files.face_closeup_draft ?? undefined)
  if (!version || !src) return null
  const caption = ((version.metrics?.face_closeup_live ?? null) as { caption?: string } | null)?.caption ?? 'The close-up of the face.'
  return (
    <figure className="redraw-pair-cell" aria-label="The close-up of the face">
      <Zoomable label="the close-up of the face" onOpen={() => setOpen(true)}>
        <img src={src} alt="The close-up of the face drawn for the clean-up step" style={{ maxHeight: 220 }} />
      </Zoomable>
      <figcaption className="small">{caption}</figcaption>
      {open && <PictureViewer items={[{ src, label: caption }]} start={0} checker={false} onClose={() => setOpen(false)} />}
    </figure>
  )
}

// The card shown instead of "Your next step" while the autopilot runs, is paused or stopped.
export function AutopilotCard({ asset, stage, autopilot: ap, jobs, stages, estimates, busy, actions, onOpenTool }: CardProps) {
  const confirm = useConfirm()
  const { ref } = useRefData()
  const cat = ref?.categories.find((c) => c.id === asset.category)
  const apStage = autopilotStage(ap)
  const info = (s: StageId) => stages?.find((x) => x.id === s) ?? null
  const elsewhere = apStage && apStage !== stage ? (
    <Link to={`/assets/${asset.id}/${apStage}`} className="small">
      Go to {stagePlain(apStage, info(apStage))}
    </Link>
  ) : null

  if (ap.status === 'running') {
    const job = jobs.find((j) => j.id === ap.job_id)
    const progress = job?.progress ?? 0
    const queued = job?.status === 'queued'
    const until = STAGES.includes(ap.until_stage as StageId) ? (ap.until_stage as StageId) : 'export'
    const left = apStage ? autopilotSecondsLeft(apStage, queued ? 0 : progress, until, stages, estimates) : null
    return (
      <section className="guide guide-autopilot" aria-live="polite">
        <div className="guide-body">
          <div className="guide-kicker">
            Autopilot
            <Info term="term.autopilot" />
          </div>
          <div className="guide-happened">{autopilotLine(apStage, left, { queued })}</div>
          <div className="guide-now">
            It runs every step and only stops if something needs you. You can leave this page and come back. {elsewhere}
          </div>
          <LiveCloseup version={autopilotVersion(asset, ap)} />
          <div className="guide-progress">
            <div className="progress" aria-label={`progress ${Math.round(progress * 100)} percent`}>
              <div className="progress-bar" style={{ width: `${Math.round(progress * 100)}%` }} />
            </div>
            <span className="muted small">
              {plainJargon(job?.message) || 'working'}
              {ap.stages_done.length ? ` / ${ap.stages_done.length} of ${STAGES.length} steps kept` : ''}
            </span>
          </div>
        </div>
        <div className="guide-action">
          <StopButton onClick={actions.stop} disabled={busy} stopping={job?.message === 'cancelling'} title="Stops the autopilot and the step in progress now. Everything made so far is kept, and Resume carries on from this step." />
        </div>
      </section>
    )
  }

  // Paused or errored: the reason, the failing checks with their fixes, two ways on.
  const version = autopilotVersion(asset, ap)
  const checks = version && Array.isArray(version.metrics.checks) ? (version.metrics.checks as Check[]) : []
  const failing = checks.filter((c) => !checkPassed(c) && !isNote(c))
  // "Fix and continue" only takes a re-run fix; a fix that opens a tool waits for the person.
  // An upscale makes a new step 1 picture to keep, so it is never the autopilot's own "Fix and continue".
  // A pause for the pose (before the 3D steps) offers the pose redraw as the fix and continue, whatever else fails.
  const poseAsk = ap.status === 'paused' && !!ap.reason?.startsWith('Before the 3D steps')
  const fixable = poseAsk && failing.some((c) => c.name === 'pose_for_3d' && checkFix(c) !== null) ? failing.filter((c) => c.name === 'pose_for_3d') : failing
  // A drawing from the person's picture has its own buttons; no fix of the drawing carries on by itself.
  const drawn = drawnCard(asset, ap)
  const firstFix = drawn ? null : (fixable.map((c) => checkFix(c)).find((f) => f !== null && !f.ui && f.op !== 'upscale') ?? null)
  const firstFixCheck = firstFix ? failing.find((c) => checkFix(c)?.label === firstFix.label) : undefined
  const onFix = (f: FixRequest) => (f.op === 'upscale' ? version && void api.upscale(version.id) : f.ui ? onOpenTool?.(f) : actions.fixAndContinue(f))
  const versionFailed = version?.status === 'error'
  const paused = ap.status === 'paused'
  const idx = version && apStage ? versionsOf(asset, apStage).indexOf(version) + 1 : 0
  // Another version of this step is the kept one: Continue builds from it, not from the one the build paused on.
  const keptHere = apStage ? selectedVersion(asset, apStage) : undefined
  const keptInstead = !!version && !!keptHere && keptHere.id !== version.id && keptHere.status === 'done' && !continueKeepsPaused(asset, ap)
  const stepVersions = apStage ? versionsOf(asset, apStage) : []
  const waiting = !!version && !keptInstead && version.status === 'done' && stepVersions.some((x) => x.status === 'done' && !x.selected && stepVersions.indexOf(x) > stepVersions.indexOf(version))
  // The drawing shown in the pair: the kept one when another drawing was kept while the build waited.
  const pairVersion = drawn === 'stop' && version ? (keptInstead && keptHere && isDrawn(keptHere) ? keptHere : version) : undefined
  const redrawing = drawn ? redrawRunning(asset) : undefined
  const failedRedraw = pairVersion ? redrawFailure(asset, pairVersion) : undefined
  const offerWhole = paused && !drawn && apStage === 'concept' && !!version && drawWholeOffered(cat, asset.style_preset, version)

  // The error card of a drawing that failed, or of a first drawing that was only stopped: draw it again, change the
  // answers or use the picture as it is. Never Start again (it would meet the same guard) or a delete of the picture.
  if (drawn === 'error' && version) {
    return (
      <section className="guide guide-error" aria-live="polite">
        <div className="guide-body">
          <div className="guide-kicker">
            Autopilot stopped
            <Info term="term.autopilot" />
            <span className="muted"> (step 1 of {STAGES.length}: {stagePlain('concept', info('concept'))}{idx ? `, version ${idx}` : ''})</span>
          </div>
          <div className="guide-happened">{ap.reason || DRAWN.redrawFailed}</div>
          {version.error && (
            <div className="guide-now">
              {humanError(version.error)}
              <Disclosure label="Show details" className="inline-disclosure">
                <pre className="raw-error">{version.error}</pre>
              </Disclosure>
            </div>
          )}
          {redrawing && <RedrawProgress jobs={jobs} version={redrawing} busy={busy} onStop={actions.stop} />}
          <div className="guide-now muted small">{DRAWN.muted} {elsewhere}</div>
        </div>
        <div className="guide-action guide-action-col drawn-actions">
          <button type="button" className="primary" disabled={busy || !!redrawing} onClick={() => actions.redraw(version)}>
            {DRAWN.again}
          </button>
          <button type="button" disabled={busy || !!redrawing} onClick={() => actions.changeAnswers(version)}>
            {DRAWN.answers}
          </button>
          <button type="button" disabled={busy || !!redrawing} onClick={() => actions.useAsIs(version)}>
            {DRAWN.asItIs}
          </button>
          <button type="button" className="link small" disabled={busy} onClick={actions.dismiss} title="Hide this card and steer by hand">
            {DRAWN.dismiss}
          </button>
        </div>
      </section>
    )
  }

  // Stopped by the person: one clear way on.
  if (paused && ap.stopped_by_user) {
    const unwinding = jobs.some((j) => j.asset_id === asset.id && j.status === 'running')
    const until = STAGES.includes(ap.until_stage as StageId) ? (ap.until_stage as StageId) : 'export'
    const left = apStage ? autopilotSecondsLeft(apStage, 0, until, stages, estimates) : null
    return (
      <section className="guide guide-stopped" aria-live="polite">
        <div className="guide-body">
          <div className="guide-kicker">
            Autopilot stopped by you
            <Info term="term.autopilot" />
            {apStage && (
              <span className="muted">
                {' '}
                (step {STAGES.indexOf(apStage) + 1} of {STAGES.length}: {stagePlain(apStage, info(apStage))})
              </span>
            )}
          </div>
          <div className="guide-happened">{unwinding ? 'Stopping the step in progress...' : 'Stopped. Everything made so far is kept.'}</div>
          <div className="guide-now">
            Resume carries on from {apStage ? `"${stagePlain(apStage, info(apStage))}"` : 'where it stopped'}: that step runs again from its start with the same settings, then the rest follow. {elsewhere}
          </div>
        </div>
        <div className="guide-action guide-action-col">
          <ResumeButton onClick={actions.resume} disabled={busy || unwinding} est={left !== null ? fmtDuration(left) : undefined} />
          <ResumeFrom asset={asset} upTo={apStage} stages={stages} busy={busy || unwinding} onResumeFrom={actions.resumeFrom} />
          <button type="button" className="link small" disabled={busy} onClick={actions.dismiss} title="Hide this card and steer by hand">
            Steer by hand instead
          </button>
          {apStage && stoppedVersions(asset, apStage).length > 0 && !stoppedVersions(asset, apStage).some(holdsYourPictures) && (
            <button
              type="button"
              className="link small"
              disabled={busy || unwinding}
              title="Deletes the stopped version of this step and makes it again from the start, then the rest follow"
              onClick={async () => {
                const ok = await confirm.ask({
                  title: 'Delete and start again?',
                  body: 'The stopped version of this step is deleted, with its files. This cannot be undone. The step is then made again from the start, and the steps after it follow.',
                  confirmLabel: 'Delete and start again',
                  danger: true,
                })
                if (ok) actions.startAgain(apStage)
              }}
            >
              Delete and start again
            </button>
          )}
        </div>
        {confirm.dialog}
      </section>
    )
  }
  return (
    <section className={'guide ' + (paused ? 'guide-paused' : 'guide-error')} aria-live="polite">
      <div className="guide-body">
        <div className="guide-kicker">
          {paused ? 'Autopilot paused' : 'Autopilot stopped'}
          <Info term="term.autopilot" />
          {apStage && (
            <span className="muted">
              {' '}
              (step {STAGES.indexOf(apStage) + 1} of {STAGES.length}: {stagePlain(apStage, info(apStage))}
              {idx ? `, version ${idx}` : ''})
            </span>
          )}
        </div>
        <div className="guide-happened">{ap.reason || (paused ? 'The autopilot is waiting for you.' : 'The autopilot stopped.')}</div>
        {paused && version?.status === 'done' && ap.reason?.startsWith('Step 2 redrew') && <RedrawPair asset={asset} version={version} />}
        {pairVersion && <DrawnPair asset={asset} version={pairVersion} />}
        {pairVersion && failedRedraw && !ap.reason?.startsWith(DRAWN.redrawFailed) && (
          <div className="guide-now redraw-failed" role="status">
            {DRAWN.redrawFailed} {humanError(failedRedraw.error)}
          </div>
        )}
        {drawn === 'stop' && redrawing && <RedrawProgress jobs={jobs} version={redrawing} busy={busy} onStop={actions.stop} />}
        {versionFailed && version?.error && (
          <div className="guide-now">
            {humanError(version.error)}
            <Disclosure label="Show details" className="inline-disclosure">
              <pre className="raw-error">{version.error}</pre>
            </Disclosure>
          </div>
        )}
        {failing.length > 0 && (
          <div className="guide-now">
            <PlainChecks checks={checks} ctx={{ platform: asset.platform_target, category: asset.category }} onFix={onFix} busy={busy} compact />
            {offerWhole && version && <DrawWholeOffer disabled={busy} onOpen={() => actions.changeAnswers(version, true)} />}
          </div>
        )}
        <div className="guide-now muted small">
          {drawn === 'stop'
            ? DRAWN.muted
            : paused
            ? failing.length
              ? firstFix
                ? `"${firstFix.label} and continue" fixes ${firstFixCheck?.message ? `"${firstFixCheck.message}"` : 'the first problem listed'} and carries on. You can also keep this result as it is.`
                : 'No automatic fix is known for this. Change something below, keep a result, then continue; or continue anyway.'
              : versionFailed
                ? 'Run this step again makes it once more and carries on.'
                : 'Continue when you are ready; everything made so far is kept.'
            : 'Start again to continue from where it stopped.'}{' '}
          {elsewhere}
        </div>
        {paused && keptInstead && keptHere && (
          <div className="guide-now muted small">
            Version {stepVersions.indexOf(keptHere) + 1} of this step is the kept one. Continue builds from it.
          </div>
        )}
        {paused && waiting && (
          <div className="guide-now muted small">A new version is waiting. Keep it first, then continue; or continue with this one.</div>
        )}
      </div>
      <div className="guide-action guide-action-col">
        {paused && !versionFailed && firstFix && (
          <button type="button" className="primary" disabled={busy} onClick={() => actions.fixAndContinue(firstFix)} title={`${firstFix.label}: ${fixTooltip(firstFix, stages)} Then the autopilot carries on.`}>
            {firstFix.label} and continue
          </button>
        )}
        {paused && !versionFailed && version?.status === 'done' && (
          <button type="button" className={firstFix ? 'link small' : 'primary'} disabled={busy || !!redrawing} onClick={actions.continueAnyway} title={keptInstead ? 'Runs the remaining steps from the kept version' : 'Keeps this result and runs the remaining steps'}>
            {ap.reason?.startsWith('Step 2 redrew') || drawn === 'stop' ? DRAWN.continue : 'Continue anyway'}
          </button>
        )}
        {drawn === 'stop' && pairVersion && (
          <div className="drawn-actions col">
            <button type="button" disabled={busy || !!redrawing} onClick={() => actions.redraw(pairVersion)}>
              {DRAWN.again}
            </button>
            <button type="button" disabled={busy || !!redrawing} onClick={() => actions.changeAnswers(pairVersion)}>
              {DRAWN.answers}
            </button>
            <button type="button" disabled={busy || !!redrawing} onClick={() => actions.editDrawing(pairVersion)}>
              {DRAWN.edit}
            </button>
            <button type="button" disabled={busy || !!redrawing} onClick={() => actions.useAsIs(pairVersion)}>
              {DRAWN.asItIs}
            </button>
          </div>
        )}
        {paused && (versionFailed || !version) && (
          <button type="button" className="primary" disabled={busy} onClick={() => actions.start()}>
            Run this step again and continue
          </button>
        )}
        {!paused && (
          <button type="button" className="primary" disabled={busy} onClick={() => actions.start()}>
            Start again
          </button>
        )}
        <ResumeFrom asset={asset} upTo={apStage} stages={stages} busy={busy} onResumeFrom={actions.resumeFrom} />
        <button type="button" className="link small" disabled={busy} onClick={actions.dismiss} title="Hide this card and steer by hand">
          Dismiss
        </button>
      </div>
    </section>
  )
}

// Text with `code` spans (the "Using it in Unity" lines).
function withCode(text: string): ReactNode {
  return text.split('`').map((part, i) => (i % 2 ? <code key={i}>{part}</code> : <Fragment key={i}>{part}</Fragment>))
}

// The finishing moment: turntable with the walk clip, what you get, downloads, using it in Unity, what next.
export function FinishCard({ asset, byAutopilot, onMakeVariant, onFix, busy = false, onChanged }: { asset: Asset; byAutopilot: boolean; onMakeVariant: () => void; onFix?: (fix: FixRequest) => void; busy?: boolean; onChanged?: () => void }) {
  const exp = selectedVersion(asset, 'export')
  const lines = finishLines(asset)
  const attention = attentionItems(asset)
  const notMeasured = notMeasuredNotes(asset)
  const howto = unityHowto(asset)
  const rig = selectedVersion(asset, 'rig')
  const mainFile = exp?.files.fbx ?? exp?.files.glb
  const viewerPaused = useContext(ViewerPausedContext)
  const [folderBusy, setFolderBusy] = useState(false)
  const [folderMsg, setFolderMsg] = useState('')
  const unity = unityImportOf(exp)
  const openFolder = async () => {
    if (!exp) return
    setFolderBusy(true)
    setFolderMsg('')
    try {
      const r = await api.openVersionFolder(exp.id, unity?.folder ? 'unity' : 'files')
      // The Explorer window is brought to the front (backend vgac/folders.py); when Windows refuses, say where it is.
      if (r.front === false) setFolderMsg('Opened in File Explorer. Windows kept it behind this window: click its flashing button on the taskbar.')
    } catch {
      setFolderMsg('The folder could not be opened. The files are under the library folder for this asset.')
    } finally {
      setFolderBusy(false)
    }
  }
  const glb = libraryUrl(exp?.files.anim_glb ?? exp?.files.glb ?? rig?.files.anim_glb ?? rig?.files.glb)
  // A repeating surface has no model: its tile preview stands in for one (F13).
  const tile = libraryUrl(exp?.files.tile_preview ?? selectedVersion(asset, 'mesh')?.files.tile_preview ?? selectedVersion(asset, 'prep')?.files.tile_preview)
  const stepCount = stepsFor(asset.category, asset.make_it_move !== false).length
  const clips = Array.isArray(exp?.metrics.clips) ? (exp!.metrics.clips as string[]) : []
  // The plain walk by its exact name: a looser match used to pick "crouch_walk" once more moves were offered.
  const walk = clips.find((c) => c.toLowerCase() === 'walk') ?? clips.find((c) => c.toLowerCase() === 'idle') ?? clips[0] ?? 'walk'
  // "Look:" where the chosen look changed the result (from prep, else the mesh step).
  const look = lines.some((l) => l.id === 'look') ? null : (versionLook(selectedVersion(asset, 'prep')) ?? versionLook(selectedVersion(asset, 'mesh')))
  return (
    <section className="guide guide-finished finish-card" aria-live="polite">
      <div className="guide-body">
        <div className="guide-kicker">{byAutopilot ? `Autopilot finished all ${stepCount} steps` : 'Finished'}</div>
        <div className="guide-happened finish-title">{attention.some((i) => i.tier === 'likely') ? 'Your asset is not ready yet' : 'Your asset is ready'}</div>
        <div className="finish-verdict" role="status">{verdictLine(attention)}</div>
        {notMeasured.map((t) => <div key={t} className="muted small finish-note">{t}</div>)}
        <div className="guide-now muted">
          Your {asset.name} went through all {stepCount} steps. Download the files or hand them to your game engine. Everything is kept, so you can still change any step below.
        </div>
        {exp && (
          <div className="row-gap finish-deliver">
            <button type="button" className="primary" disabled={folderBusy} onClick={openFolder} title="Opens the folder in your file explorer">
              {unity?.folder ? 'Open the Unity folder' : 'Open the asset folder'}
            </button>
            {mainFile && (
              <a className="btn" href={libraryUrl(mainFile)} download={mainFile.split('/').pop()}>
                Download {exp.files.fbx ? 'FBX' : 'GLB'}
              </a>
            )}
            <a className="btn" href={api.versionZipUrl(exp.id)} download>
              Download everything (.zip)
            </a>
            {folderMsg && <span className="muted small">{folderMsg}</span>}
            {unity ? (
              <span className="small">
                Copied to your Unity project{unity.project ? <>: <span className="mono">{unity.project}</span></> : ''}.
              </span>
            ) : (
              <Link className="small" to={`/projects/${asset.project_id}?unity=1`} title="Associate this project with a Unity project; finished assets are then imported into it">
                Set a Unity project
              </Link>
            )}
          </div>
        )}
        {exp && <UnityHandoff version={exp} assetName={asset.name} onChanged={onChanged} compact />}
        {viewerPaused ? (
          <div className="placeholder-box">The preview is paused while the Items panel is open, so only one 3D view runs at a time.</div>
        ) : glb ? (
          <Viewer url={glb} height={360} turntableDefault showBonesDefault={false} defaultClip={walk} className="finish-viewer" />
        ) : (
          tile ? <img className="finish-tile" src={tile} alt={`${asset.name}, tile preview`} /> : <div className="placeholder-box">No 3D model to show.</div>
        )}
        {exp && <BeautyPicture version={exp} name={asset.name} />}
        {(lines.length > 0 || look) && (
          <div className="finish-lines">
            <div className="field-label">
              What you get
              <Info term="term.what_you_get" />
            </div>
            <ul>
              {lines.map((l) => {
                const fix = onFix ? finishLineFix(asset, l) : null
                return (
                  <li key={l.id} className={'finish-line ' + l.state}>
                    <TrafficDot state={l.state} title={l.state === 'ok' ? 'checked' : 'needs a look'} />
                    <span className="finish-line-text">
                      {l.text}
                      {l.term && <Info term={'term.' + l.term} />}
                    </span>
                    {fix && (
                      <button type="button" className="small-btn" disabled={busy} onClick={() => onFix!(fix)} title={fixTooltip(fix)}>
                        {fix.label}
                      </button>
                    )}
                  </li>
                )
              })}
              {look && (
                <li className={'finish-line ' + (look.ok ? 'ok' : 'warn')}>
                  <TrafficDot state={look.ok ? 'ok' : 'warn'} title={look.ok ? 'checked' : 'needs a look'} />
                  <span className="finish-line-text">
                    Look: {look.ok && look.look && look.summary ? `${look.look}, ${look.summary}.` : look.sentence}
                    <Info term="term.recipe" />
                  </span>
                </li>
              )}
            </ul>
          </div>
        )}
        <div className="finish-lines finish-needs-look">
          {attention.length === 0 ? (
            <div className="finish-line ok">
              <TrafficDot state="ok" title="checked" />
              <span className="finish-line-text">Every check on all {stepCount} steps passed on the versions you kept.</span>
            </div>
          ) : (
            <>
              <div className="field-label">Checks on the versions you kept</div>
              <TieredChecks asset={asset} items={attention} stage="export" onFix={onFix} busy={busy} />
            </>
          )}
        </div>
        {exp && (
          <Disclosure label={`All files (${deliverableKeys(exp).length})`}>
            <Deliverables version={exp} />
          </Disclosure>
        )}
        {howto && (
          <Disclosure label="Using it in Unity" className="unity-howto">
            <div className="muted small">
              {howto.length === 1 ? 'One step' : `${['Two', 'Three', 'Four', 'Five', 'Six'][howto.length - 2] ?? howto.length} steps`} to put it in your game.
              <Info term="term.unity_howto" />
            </div>
            <ol>
              {howto.map((l, i) => (
                <li key={i}>{withCode(l)}</li>
              ))}
            </ol>
          </Disclosure>
        )}
        <div className="row-gap finish-actions">
          <span className="muted small">What next?</span>
          <Link className="btn" to={`/projects/${asset.project_id}`}>
            Make another
          </Link>
          <button type="button" onClick={onMakeVariant} disabled={!asset.selected?.concept} title="A copy of this asset with one change">
            Make a variant
          </button>
          <Info term="term.variant" />
        </div>
      </div>
    </section>
  )
}
