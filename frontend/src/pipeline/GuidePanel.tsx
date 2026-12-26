// "Your next step": one card that says what just happened, what to do now and the
// single primary action with a time estimate. Exactly one primary button exists on
// the page: it lives here, except in the review state where it is the "Yes, keep it"
// answer next to the picture.
import { Link } from 'react-router'
import { api, holdsYourPictures, libraryUrl, previousStage, selectedVersion, STAGES, stoppedVersions, versionsOf, type Asset, type AutopilotState, type Job, type StageId, type StageInfo, type Version, settingsOf } from '../api'
import { Info } from '../components/Info'
import { Disclosure, ResumeButton, StopButton, type FixRequest } from '../components/ui'
import { conceptCountLabel } from '../guide'
import { attentionItems, readiness, verdictLine } from './finish'
import { TieredChecks } from './TieredChecks'
import { DRAWN, failingTier, fmtDuration, humanError, looksGood, MODEL_IMPORT_SECONDS, plainJargon, stageEstimate, stageGerund, stageHelp, stagePlain, stageVerb, tryAgainLabel } from '../help'
import { mergeStepParams } from './stepSettings'
import { AutopilotCard, FinishCard, isAutopilotActive, isFinished, MakeItAction, type AutopilotActions } from './AutopilotPanel'
import { MOVEMENT_CATEGORY, movementLabels, movementNotes } from './movement'
import { pictureKind } from './startOver'


export type GuideState = 'blocked' | 'empty' | 'running' | 'stopped' | 'error' | 'review' | 'selected' | 'finished'

type Props = {
  asset: Asset
  stage: StageId
  jobs: Job[]
  // The version whose keep is being saved, if any (F23): shown as saving until the save returns.
  keepingId?: string | null
  stages: StageInfo[] | null
  estimates: Record<string, number> | null
  active: Version | undefined
  selected: Version | undefined
  busy: boolean
  baseName?: string | null
  // Autopilot: null state when the backend has no autopilot yet (apAvailable false).
  autopilot: AutopilotState | null
  apAvailable: boolean | null
  autopilotActions: AutopilotActions
  onMakeVariant: () => void
  onRun: () => void
  onRunNext: (next: StageId) => void
  onRetry: (failed: Version) => void
  // Delete the given stopped or failed version(s) and make the step again from the start (StagePanel asks first).
  onStartAgain: (gone: Version[]) => void
  // Stop this step now, run the stopped step again with the same settings, or leave it stopped.
  onStop: () => void
  onResume: () => void
  onDismissStopped: () => void
  // A check's Fix: re-run (onFix) or open a tool (onOpenTool, 2.5). Used by the finish card and the autopilot card.
  onFix?: (fix: FixRequest) => void
  onOpenTool?: (fix: FixRequest) => void
  // Reload the asset (the finish card's Unity hand-off after "Check again").
  onChanged?: () => void
  // Settings chosen for this step's first build: Make it hands them to Autopilot for this step.
  firstParams?: Record<string, unknown> | null
  // Step 1 only: how many pictures the start button draws (StagePanel's count, shared with its empty card).
  count?: number
}

// Whether the finishing card (turntable, downloads, what next) shows for this stage. Only on the last step: there the
// finished asset is the step. Earlier steps show the one-row finished bar instead (docs/STEP-FOCUS-SPEC.md), so going
// back to a step shows that step, not the finished product.
export function finishShown(asset: Asset, stage: StageId, autopilot: AutopilotState | null, jobs: Job[]): boolean {
  if (stage !== 'export' || !isFinished(asset)) return false
  if (isAutopilotActive(autopilot)) return false
  return guideState(asset, stage, jobs, undefined) !== 'running'
}

// Whether the one-row finished bar replaces the guide card: an earlier step of a finished asset, with this step's kept
// version done and nothing waiting here (a new result to judge, a running, stopped or failed version keep their card).
export function finishedBarShown(asset: Asset, stage: StageId, autopilot: AutopilotState | null, jobs: Job[], selected: Version | undefined): boolean {
  if (stage === 'export' || !isFinished(asset) || isAutopilotActive(autopilot)) return false
  return guideState(asset, stage, jobs, selected) === 'selected'
}

// "Step 3 of 6: Build the 3D model. You kept version 1, and it passed every check." with the way to the finished asset.
// The whole-asset checks of a finished asset, shown below the step's own content on steps 4 to 6 (UX-02). Earlier
// steps keep them folded in the one-row finished bar.
export function FinishedChecks({ asset, stage }: { asset: Asset; stage: StageId }) {
  const items = attentionItems(asset)
  if (items.length === 0) return null
  return (
    <Disclosure label={`${items.length} check${items.length === 1 ? '' : 's'} on the whole asset`} className="finish-bar-warn small">
      <div className="muted small">{verdictLine(items)}</div>
      <TieredChecks asset={asset} items={items} stage={stage} />
    </Disclosure>
  )
}

// Whether the finished bar's whole-asset checks move below the step's own content: the finished bar on steps 4 to 6.
export function checksBelowBar(stage: StageId): boolean {
  return STAGES.indexOf(stage) >= 3
}

function FinishedBar({ asset, stage, info, selected, saving = false, checksBelow = false }: { asset: Asset; stage: StageId; info: StageInfo | null; selected: Version | undefined; saving?: boolean; checksBelow?: boolean }) {
  const stepNo = STAGES.indexOf(stage) + 1
  const name = stagePlain(stage, info)
  const versions = versionsOf(asset, stage)
  const idx = selected ? versions.indexOf(selected) + 1 : 0
  const good = selected ? looksGood(selected.metrics) : null
  // The banner follows the same tier as the version card: likely, worth a look or advice.
  const tier = good === false ? failingTier(selected?.metrics ?? {}) : null
  const bad = tier === 'likely' ? '. A check on this step is likely to show in the game' : tier === 'look' ? '. A check on this step is worth a look' : tier === 'advice' ? '. This step has advice only' : '. A check on this step needs a look'
  const kept = saving ? 'Saving your choice of version. The one kept until the save finishes is still the one that counts.' : `You kept version ${idx}${good === true ? '. This step passed its checks' : good === false ? bad : ''}.`
  // The same list the finish card shows, so the count here and there agree.
  const items = attentionItems(asset)
  const warns = items.length
  const exp = selectedVersion(asset, 'export')
  const file = exp?.files.fbx ?? exp?.files.glb
  return (
    <section className="guide guide-finished finish-bar" aria-label={`Step ${stepNo} of ${STAGES.length}, finished asset`}>
      <div className="guide-body">
        <div className="guide-kicker">
          Step {stepNo} of {STAGES.length}: {name}
          <Info term={'stage.' + stage} />
        </div>
        <div className="guide-happened">{kept}</div>
        <div className="guide-now muted">The whole asset is finished. A change here makes a new version; the finished files stay until you rebuild the steps after it.</div>
        {warns > 0 && !checksBelow && (
          <Disclosure label={`${warns} check${warns === 1 ? '' : 's'} on the whole asset`} className="finish-bar-warn small">
            <div className="muted small">{verdictLine(items)}</div>
            <TieredChecks asset={asset} items={items} stage={stage} />
          </Disclosure>
        )}
      </div>
      <div className="guide-action finish-bar-actions">
        <Link className="btn primary" to={`/assets/${asset.id}/export`}>
          See the finished asset
        </Link>
        {file && (
          <a className="btn" href={libraryUrl(file)} download={file.split('/').pop()}>
            Download {exp?.files.fbx ? 'FBX' : 'GLB'}
          </a>
        )}
      </div>
    </section>
  )
}

// Whether a step after this one failed and has no kept result: it outranks "Make it" as the next action (UI-02).
export function laterFailed(asset: Asset, stage: StageId): boolean {
  return STAGES.slice(STAGES.indexOf(stage) + 1).some((s) => {
    const vs = versionsOf(asset, s)
    return (vs.length > 0 && vs[vs.length - 1].status === 'error' && !vs.some((v) => v.selected && v.status === 'done')) || (stoppedVersions(asset, s).length > 0 && !vs.some((v) => v.selected && v.status === 'done'))
  })
}

export function nextStage(stage: StageId): StageId | null {
  const i = STAGES.indexOf(stage)
  return i < STAGES.length - 1 ? STAGES[i + 1] : null
}

export function activeJobFor(jobs: Job[], versions: Version[]): Job | undefined {
  const ids = new Set(versions.map((v) => v.id))
  const live = jobs.filter((j) => (j.status === 'running' || j.status === 'queued') && j.version_id && ids.has(j.version_id))
  return live.find((j) => j.status === 'running') ?? live[0]
}

export function guideState(asset: Asset, stage: StageId, jobs: Job[], selected: Version | undefined): GuideState {
  const versions = versionsOf(asset, stage)
  const prev = previousStage(stage, asset.category, asset.make_it_move !== false, asset.build_views)
  const prevSelected = prev ? asset.selected?.[prev] || versionsOf(asset, prev).some((v) => v.selected) : true
  if (versions.some((v) => v.status === 'running' || v.status === 'queued') || activeJobFor(jobs, versions)) return 'running'
  // The newest thing that happened here is a Stop: offer Resume before anything else.
  if (stoppedVersions(asset, stage).length) return 'stopped'
  if (selected && selected.status === 'done') return stage === 'export' ? 'finished' : 'selected'
  if (versions.some((v) => v.status === 'done')) return 'review'
  const last = versions[versions.length - 1]
  if (last && last.status === 'error') return 'error'
  if (!prevSelected) return 'blocked'
  return 'empty'
}

export function MovementGuide({ movement, stage }: { movement: string[]; stage: 'concept' | 'rig' }) {
  if (!movement.length) return null
  if (stage === 'concept') return <div className="muted small">How it moves: {movementLabels(movement)}.</div>
  return (
    <>
      {movementNotes(movement).map((n) => (
        <div className="muted small" key={n}>
          {n}
        </div>
      ))}
    </>
  )
}

export function GuidePanel({ asset, stage, jobs, stages, estimates, active, selected, keepingId, busy, baseName, autopilot, apAvailable, autopilotActions, onMakeVariant, onRun, onRunNext, onRetry, onStartAgain, onStop, onResume, onDismissStopped, onFix, onOpenTool, onChanged, firstParams, count = 2 }: Props) {
  const info = (s: StageId) => stages?.find((x) => x.id === s) ?? null
  const versions = versionsOf(asset, stage)
  const prev = previousStage(stage, asset.category, asset.make_it_move !== false, asset.build_views)
  const next = nextStage(stage)
  const state = guideState(asset, stage, jobs, selected)
  const est = stageEstimate(stage, info(stage), estimates)

  // The autopilot owns the card while it runs, is paused or stopped.
  if (autopilot && isAutopilotActive(autopilot)) {
    return <AutopilotCard asset={asset} stage={stage} autopilot={autopilot} jobs={jobs} stages={stages} estimates={estimates} busy={busy} actions={autopilotActions} onOpenTool={onOpenTool} />
  }
  // The finishing moment, once every step is kept.
  if (finishShown(asset, stage, autopilot, jobs)) {
    return <FinishCard asset={asset} byAutopilot={autopilot?.status === 'done'} onMakeVariant={onMakeVariant} onFix={onFix} busy={busy} onChanged={onChanged} />
  }
  if (finishedBarShown(asset, stage, autopilot, jobs, selected)) {
    return <FinishedBar asset={asset} stage={stage} info={info(stage)} selected={selected} saving={!!keepingId && keepingId !== selected?.id} checksBelow={checksBelowBar(stage)} />
  }

  // "Make it" shows whenever nothing is running and the asset is not finished.
  // It is the primary button except while a result waits to be judged (review:
  // "Yes, keep it" stays primary) and after a failure (Try again stays primary).
  const makeIt =
    apAvailable !== false && state !== 'running' && state !== 'stopped' && !isFinished(asset) ? (
      <MakeItAction asset={asset} stages={stages} estimates={estimates} busy={busy} primary={state !== 'review' && state !== 'error' && !(state === 'selected' && laterFailed(asset, stage))} onStart={(body) => autopilotActions.start(firstParams ? { ...body, stage_params: mergeStepParams(body.stage_params, { [stage]: firstParams }) } : body)} />
    ) : null
  const secondary = (node: React.ReactNode) => (makeIt && state !== 'review' && state !== 'error' && !(state === 'selected' && laterFailed(asset, stage)) ? <span className="or-just">{node}</span> : node)

  let happened: string
  let now: string
  let action: React.ReactNode = null
  let extra: React.ReactNode = null
  // The step the card's action is for: this page's step, or a later step that was stopped or failed.
  let cardStage: StageId = stage

  switch (state) {
    case 'blocked': {
      happened = 'Nothing here yet.'
      now = `First ${stageVerb(prev!, info(prev!)).toLowerCase()} and keep one of the results.`
      action = (
        <Link className={'btn' + (makeIt ? '' : ' primary')} to={`/assets/${asset.id}/${prev}`}>
          Go to {stagePlain(prev!, info(prev!))}
        </Link>
      )
      break
    }
    case 'empty': {
      happened = prev ? `You kept a result from "${stagePlain(prev, info(prev))}".` : `You described "${asset.name}".`
      now = stageHelp(stage, info(stage)).meaning
      action = (
        <button type="button" className={makeIt ? '' : 'primary'} disabled={busy} onClick={onRun}>
          {stage === 'concept' ? conceptCountLabel(count) : stageVerb(stage, info(stage))}
          <span className="btn-est">{fmtDuration(est)}</span>
        </button>
      )
      break
    }
    case 'running': {
      const job = activeJobFor(jobs, versions)
      const progress = job?.progress ?? 0
      // Your own 3D model is read by Blender on this computer: seconds to a minute, not a build's minutes.
      const importing = job ? job.kind === 'mesh.upload' : versions.some((v) => (v.status === 'queued' || v.status === 'running') && settingsOf(v).engine === 'upload')
      const runEst = importing ? MODEL_IMPORT_SECONDS : est
      const left = job?.status === 'running' ? runEst * (1 - progress) : runEst
      const isVariantRepaint = stage === 'concept' && !!asset.base_asset_id && (job?.kind.includes('refine') || versions.length <= 2)
      happened = importing
        ? 'Reading your 3D model and taking pictures of it for steps 1 and 2.'
        : isVariantRepaint
          ? `We are repainting ${baseName ?? 'the original'} with your change${asset.variant_change ? ` ("${asset.variant_change}")` : ''}.`
          : `${stageGerund(stage, asset.category)}.`
      now = `${isVariantRepaint ? 'The rest of the steps run as usual. ' : ''}${job?.status === 'queued' ? (importing ? `Waiting its turn, then ${fmtDuration(runEst)}.` : (job?.instance === 'host' ? `Waiting for another job on this computer to finish, then ${fmtDuration(est)}.` : `Waiting for the graphics card, then ${fmtDuration(est)}.`)) : `${fmtDuration(left).replace(/^about /, 'About ')} left.`} You can leave this page and come back.`
      extra = (
        <div className="guide-progress">
          <div className="progress" aria-label={`progress ${Math.round(progress * 100)} percent`}>
            <div className="progress-bar" style={{ width: `${Math.round(progress * 100)}%` }} />
          </div>
          <span className="muted small">{plainJargon(job?.message) || 'working'}</span>
        </div>
      )
      const stopping = job?.message === 'cancelling'
      if (stopping) now = 'Stopping this step. Everything you kept stays.'
      action = <StopButton onClick={onStop} disabled={busy} stopping={stopping} />
      break
    }
    case 'stopped': {
      const n = stoppedVersions(asset, stage).length
      happened = 'You stopped this step.'
      now = `Nothing you kept was lost. Resume runs ${n > 1 ? `the ${n} stopped versions` : 'it'} again from the start with the same settings.`
      action = <ResumeButton onClick={onResume} disabled={busy} est={fmtDuration(est)} />
      extra = (
        <div className="muted small">
          Changed your mind?{' '}
          <button type="button" className="link small" disabled={busy} onClick={onDismissStopped} title="Sets the stopped version aside so you can start this step differently or carry on with what you have">
            Leave it stopped
          </button>
          {!stoppedVersions(asset, stage).some(holdsYourPictures) && (
            <>
              {' or '}
              <button type="button" className="link small" disabled={busy} onClick={() => onStartAgain(stoppedVersions(asset, stage))} title="Deletes the stopped version and makes this step again from the start">
                Delete and start again
              </button>
            </>
          )}
        </div>
      )
      break
    }
    case 'error': {
      const failed = versions[versions.length - 1]
      const picture = stage === 'concept' ? pictureKind(asset, failed) : null
      const retry = tryAgainLabel(stage, { count: 1, picture })
      happened = retry ? humanError(failed.error) : humanError(failed.error).replace(/ Try again\.$/, '')
      // The person's own picture cannot be drawn again, so no button that would be refused.
      now = picture === 'drawn' ? DRAWN.failedNow : retry ? 'Try again, or change the description.' : 'Add your picture again, describe the change again, or draw one from the description.'
      action = retry ? (
        <button type="button" className="primary try-again" disabled={busy} onClick={() => onRetry(failed)} data-try-again>
          {retry}
          <span className="btn-est">{fmtDuration(est)}</span>
        </button>
      ) : null
      extra = (
        <>
          {failed.error ? (
            <Disclosure label="Show details">
              <pre className="raw-error">{failed.error}</pre>
            </Disclosure>
          ) : null}
          {!holdsYourPictures(failed) && (
            <div className="muted small">
              Or{' '}
              <button type="button" className="link small" disabled={busy} onClick={() => onStartAgain([failed])} title="Deletes the failed version and makes this step again from the start">
                Delete and start again
              </button>
            </div>
          )}
        </>
      )
      break
    }
    case 'review': {
      const done = versions.filter((v) => v.status === 'done').length
      happened = stage === 'concept' && asset.base_asset_id ? `${baseName ?? 'The original'} has been repainted with your change.` : done > 1 ? `${done} results are ready.` : 'Your result is ready.'
      now = done > 1 ? 'Look at them below, click the one you like best, then answer "Happy with this?".' : 'Look at it below and answer "Happy with this?".'
      extra = <div className="muted small">The next step unlocks when you keep one.</div>
      break
    }
    case 'selected': {
      // A later step that did not finish comes first: never say "continue" into a failure (UI-02).
      const failedLater = STAGES.slice(STAGES.indexOf(stage) + 1).find((s) => {
        const vs = versionsOf(asset, s)
        return vs.length > 0 && vs[vs.length - 1].status === 'error' && !vs.some((v) => v.selected && v.status === 'done')
      })
      // A later step that was stopped: the same Resume that step's own card offers, so the cards agree (UX-06).
      const stoppedLater = STAGES.slice(STAGES.indexOf(stage) + 1).find((s) => stoppedVersions(asset, s).length > 0 && !versionsOf(asset, s).some((v) => v.selected && v.status === 'done'))
      if (!failedLater && stoppedLater) {
        const si = info(stoppedLater)
        cardStage = stoppedLater
        happened = `You stopped step ${STAGES.indexOf(stoppedLater) + 1}, ${stagePlain(stoppedLater, si)}.`
        now = 'Nothing you kept was lost. Resume runs it again from the start with the same settings.'
        action = (
          <>
            <ResumeButton disabled={busy} onClick={() => void api.resumeAsset(asset.id, stoppedLater).then(() => onChanged?.())} est={fmtDuration(stageEstimate(stoppedLater, si, estimates))} />
            <Link className="btn" to={`/assets/${asset.id}/${stoppedLater}`}>
              Go to step {STAGES.indexOf(stoppedLater) + 1}
            </Link>
          </>
        )
        break
      }
      if (failedLater) {
        const fi = info(failedLater)
        cardStage = failedLater
        const failedV = versionsOf(asset, failedLater).slice(-1)[0]
        happened = `Step ${STAGES.indexOf(failedLater) + 1}, ${stagePlain(failedLater, fi)}, did not finish.`
        now = `${humanError(failedV.error)} Your kept version here is fine; the problem is further on.`
        action = (
          <>
            {failedLater === next ? (
              <button type="button" className="primary" disabled={busy} onClick={() => onRunNext(next!)}>
                {tryAgainLabel(failedLater, { count: 1 }) ?? 'Run this step again'}
                <span className="btn-est">{fmtDuration(stageEstimate(failedLater, fi, estimates))}</span>
              </button>
            ) : null}
            <Link className={'btn' + (failedLater === next ? '' : ' primary')} to={`/assets/${asset.id}/${failedLater}`}>
              Go to step {STAGES.indexOf(failedLater) + 1}
            </Link>
          </>
        )
        break
      }
      const idx = selected ? versions.indexOf(selected) + 1 : 0
      const good = selected ? looksGood(selected.metrics) : null
      const savingNo = keepingId && keepingId !== selected?.id ? versions.findIndex((v) => v.id === keepingId) + 1 : 0
      happened = savingNo ? `Saving version ${savingNo} as the one you keep. Version ${idx} is kept until the save finishes.` : `You kept version ${idx}${good === true ? ' and it passed every check' : good === false ? ({ likely: ', though a check is likely to show in the game', look: ', though a check is worth a look', advice: ', with some advice' }[failingTier(selected?.metrics ?? {}) ?? 'look']) : ''}.`
      const nextVersions = versionsOf(asset, next!)
      const nextInfo = info(next!)
      if (nextVersions.length) {
        now = `"${stagePlain(next!, nextInfo)}" already has ${nextVersions.length} result${nextVersions.length > 1 ? 's' : ''}. Continue there.`
        action = (
          <Link className={'btn' + (makeIt ? '' : ' primary')} to={`/assets/${asset.id}/${next}`}>
            Go to {stagePlain(next!, nextInfo)}
          </Link>
        )
      } else {
        now = stageHelp(next!, nextInfo).meaning
        const nextEst = stageEstimate(next!, nextInfo, estimates)
        action = (
          <button type="button" className={makeIt ? '' : 'primary'} disabled={busy} onClick={() => onRunNext(next!)}>
            {stageVerb(next!, nextInfo)}
            <span className="btn-est">{fmtDuration(nextEst)}</span>
          </button>
        )
      }
      break
    }
    case 'finished': {
      const state = readiness(attentionItems(asset))
      happened = state.title + '.'
      now = `${state.next} Everything is kept, so you can still change any step.`
      const file = selected?.files.fbx ?? selected?.files.glb
      action = file ? (
        <a className="btn primary" href={libraryUrl(file)} download={file.split('/').pop()}>
          Download {selected?.files.fbx ? 'FBX' : 'GLB'}
        </a>
      ) : null
      break
    }
  }

  // An active version that failed while others are fine: say so quietly.
  const activeFailed = state !== 'error' && active && active.status === 'error'

  return (
    <section className={'guide guide-' + state} aria-live="polite">
      <div className="guide-body">
        <div className="guide-kicker">
          Your next step
          <span className="muted"> (step {STAGES.indexOf(cardStage) + 1} of {STAGES.length}: {stagePlain(cardStage, info(cardStage))})</span>
          <Info term={'stage.' + cardStage} />
        </div>
        <div className="guide-happened">{happened}</div>
        <div className="guide-now">{now}</div>
        {/* A vehicle on the steps its answer to "How does it move?" changes. */}
        {asset.category === MOVEMENT_CATEGORY && (cardStage === 'concept' || cardStage === 'rig') && (
          <MovementGuide movement={asset.movement ?? []} stage={cardStage} />
        )}
        {extra}
        {activeFailed && <div className="muted small">The version you are looking at failed: {humanError(active.error)}</div>}
        {apAvailable === false && state !== 'running' && <div className="muted small">Autopilot (one button that runs every step) is not available on this backend yet.</div>}
      </div>
      {(action || makeIt) && (
        <div className={'guide-action' + (makeIt && action ? ' guide-action-col' : '')}>
          {state === 'selected' && laterFailed(asset, stage) ? (<>{action}{makeIt}</>) : (<>{makeIt}{action && secondary(action)}</>)}
        </div>
      )}
    </section>
  )
}
