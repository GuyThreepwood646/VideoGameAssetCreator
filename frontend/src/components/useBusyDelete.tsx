// Delete for an asset or a project that may be working. The busy state is read first: a busy one shows the dialog
// (BusyDelete.tsx); an idle one is deleted after the usual confirmation, and a busy answer to the delete itself (the state
// changed meanwhile) shows the dialog too. Deleting with stop waits for the steps to end; if some do not end in time the
// dialog says so and offers another try.
import { useCallback, useState, type ReactNode } from 'react'
import { api, ApiError, type BusyAsset } from '../api'
import { BusyDialog, type BusyResult, type BusyTarget, type Shown } from './BusyDelete'
import { useConfirm, type ConfirmOptions } from './Confirm'

function busyFrom(e: unknown): { busy: BusyAsset[]; message: string; still: boolean } | null {
  if (!(e instanceof ApiError) || e.status !== 409) return null
  const d = (e.body as { detail?: { busy?: BusyAsset[]; message?: string; still_stopping?: boolean } } | null)?.detail
  if (!d || !Array.isArray(d.busy)) return null
  return { busy: d.busy, message: d.message ?? '', still: !!d.still_stopping }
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

