// The dialog for deleting an asset or a project while its steps are queued or running. It names the steps that are
// going and offers "Stop and delete", "Stop only" and "Cancel" (the project's: "Stop all and delete", "Stop all").
import { useEffect, useRef } from 'react'
import type { BusyAsset, StageInfo } from '../api'
import { DELETE_BUSY_TEXT as T, stagePlainFor } from '../help'
import { useRefData } from '../refdata'

export type BusyTarget = { kind: 'asset' | 'project'; id: string; name: string }
export type BusyResult = 'deleted' | 'stopped' | 'cancelled'

export type Shown = { target: BusyTarget; busy: BusyAsset[]; message: string; phase: 'ask' | 'stopping' | 'still' | 'error'; resolve: (r: BusyResult) => void }

function stepText(status: string): string {
  return status === 'queued' ? T.waiting : status === 'autopilot' ? T.autopilot : T.running
}

// A step is named from the app's own step names (the ones the step pages use), by its stage and the asset's category.
function stepLine(a: BusyAsset, stages: StageInfo[] | undefined): string {
  return a.steps
    .map((s) => `${s.stage ? stagePlainFor(s.stage, a.category, stages?.find((x) => x.id === s.stage)) : s.status === 'autopilot' ? T.autopilotName : T.otherStep} (${stepText(s.status)})`)
    .join(', ')
}

export function BusyDialog({ shown, onDelete, onStopOnly, onCancel }: { shown: Shown; onDelete: () => void; onStopOnly: () => void; onCancel: () => void }) {
  const isAsset = shown.target.kind === 'asset'
  const { ref: refData } = useRefData()
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    ref.current?.querySelector<HTMLElement>('button')?.focus()
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onCancel()
    }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])
  const stopping = shown.phase === 'stopping'
  return (
    <div className="overlay" onClick={() => !stopping && onCancel()}>
      <div ref={ref} tabIndex={-1} className="modal-card confirm-card" role="alertdialog" aria-modal="true" aria-labelledby="busy-title" onClick={(e) => e.stopPropagation()}>
        <h2 id="busy-title" className="overlay-title">
          {isAsset ? T.assetTitle : T.projectTitle}
        </h2>
        {shown.phase === 'error' ? (
          <p className="small">{shown.message}</p>
        ) : (
          <div className="small">
            {shown.phase === 'still' && <p>{T.stillStopping}</p>}
            <ul className="busy-steps">
              {shown.busy.map((a) => (
                <li key={a.asset_id}>
                  {!isAsset && <strong>{a.asset_name}: </strong>}
                  {stepLine(a, refData?.stages)}
                </li>
              ))}
            </ul>
            <p>{isAsset ? T.assetBody : T.projectBody}</p>
          </div>
        )}
        <div className="row-gap busy-actions">
          {shown.phase !== 'error' && (
            <button type="button" className="danger" disabled={stopping} onClick={onDelete}>
              {stopping ? T.stopping : shown.phase === 'still' ? T.tryAgain : isAsset ? T.assetDelete : T.projectDelete}
            </button>
          )}
          {shown.phase !== 'error' && (
            <button type="button" disabled={stopping} onClick={onStopOnly}>
              {isAsset ? T.assetStop : T.projectStop}
            </button>
          )}
          <button type="button" disabled={stopping} onClick={onCancel}>
            {T.cancel}
          </button>
        </div>
      </div>
    </div>
  )
}
