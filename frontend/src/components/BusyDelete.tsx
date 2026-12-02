// Delete for an asset or a project that may be working (PL-290). An idle one is deleted after the usual confirmation.
// A busy one answers 409 with the steps that are going; this dialog names them and offers "Stop and delete", "Stop only"
// and "Cancel". Deleting with stop waits for the steps to end; if some do not end in time the dialog says so and offers
// another try.
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { api, ApiError, type BusyAsset, type StageInfo } from '../api'
import { DELETE_BUSY_TEXT as T, stagePlainFor } from '../help'
import { useRefData } from '../refdata'
import { useConfirm, type ConfirmOptions } from './Confirm'

export type BusyTarget = { kind: 'asset' | 'project'; id: string; name: string }
export type BusyResult = 'deleted' | 'stopped' | 'cancelled'

type Shown = { target: BusyTarget; busy: BusyAsset[]; message: string; phase: 'ask' | 'stopping' | 'still' | 'error'; resolve: (r: BusyResult) => void }

function busyFrom(e: unknown): { busy: BusyAsset[]; message: string; still: boolean } | null {
  if (!(e instanceof ApiError) || e.status !== 409) return null
  const d = (e.body as { detail?: { busy?: BusyAsset[]; message?: string; still_stopping?: boolean } } | null)?.detail
  if (!d || !Array.isArray(d.busy)) return null
  return { busy: d.busy, message: d.message ?? '', still: !!d.still_stopping }
}

function stepText(status: string): string {
  return status === 'queued' ? T.waiting : status === 'autopilot' ? T.autopilot : T.running
}

// A step is named from the app's own step names (the ones the step pages use), by its stage and the asset's category.
function stepLine(a: BusyAsset, stages: StageInfo[] | undefined): string {
  return a.steps
    .map((s) => `${s.stage ? stagePlainFor(s.stage, a.category, stages?.find((x) => x.id === s.stage)) : s.status === 'autopilot' ? T.autopilotName : T.otherStep} (${stepText(s.status)})`)
    .join(', ')
}

// `confirmFirst` is today's confirmation for an idle one.
export function useBusyDelete(): { run: (t: BusyTarget, confirmFirst: ConfirmOptions) => Promise<BusyResult>; dialog: ReactNode } {
  const confirm = useConfirm()
  const [shown, setShown] = useState<Shown | null>(null)
  const del = (t: BusyTarget, stop: boolean) => (t.kind === 'asset' ? api.deleteAsset(t.id, stop) : api.deleteProject(t.id, stop))

  const attempt = async (t: BusyTarget, stop: boolean, resolve: (r: BusyResult) => void) => {
    setShown((s) => (s ? { ...s, phase: stop ? 'stopping' : s.phase } : s))
    try {
      await del(t, stop)
      setShown(null)
      resolve('deleted')
    } catch (e) {
      const b = busyFrom(e)
      if (b) setShown({ target: t, busy: b.busy, message: b.message, phase: b.still ? 'still' : 'ask', resolve })
      else setShown({ target: t, busy: [], message: e instanceof Error ? e.message : String(e), phase: 'error', resolve })
    }
  }

  const run = useCallback(
    async (t: BusyTarget, confirmFirst: ConfirmOptions): Promise<BusyResult> => {
      // Nothing is deleted before the person has chosen: the busy state is read first. Busy shows the busy dialog;
      // idle shows the usual confirmation, and a busy answer to the delete itself (the state changed meanwhile) shows
      // the busy dialog too.
      let busy: BusyAsset[] = []
      try {
        busy = (await (t.kind === 'asset' ? api.assetBusy(t.id) : api.projectBusy(t.id))).busy
      } catch {
        busy = []
      }
      return new Promise<BusyResult>((resolve) => {
        if (busy.length > 0) {
          setShown({ target: t, busy, message: '', phase: 'ask', resolve })
          return
        }
        void (async () => {
          if (!(await confirm.ask(confirmFirst))) return resolve('cancelled')
          await attempt(t, false, resolve)
        })()
      })
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [confirm.ask],
  )

  const close = (r: BusyResult) => {
    shown?.resolve(r)
    setShown(null)
  }
  const stopOnly = async () => {
    if (!shown) return
    try {
      await (shown.target.kind === 'asset' ? api.stopAsset(shown.target.id) : api.stopProject(shown.target.id))
      close('stopped')
    } catch (e) {
      setShown({ ...shown, phase: 'error', message: e instanceof Error ? e.message : String(e) })
    }
  }

  return {
    run,
    dialog: (
      <>
        {confirm.dialog}
        {shown && <BusyDialog shown={shown} onDelete={() => void attempt(shown.target, true, shown.resolve)} onStopOnly={() => void stopOnly()} onCancel={() => close('cancelled')} />}
      </>
    ),
  }
}

function BusyDialog({ shown, onDelete, onStopOnly, onCancel }: { shown: Shown; onDelete: () => void; onStopOnly: () => void; onCancel: () => void }) {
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
