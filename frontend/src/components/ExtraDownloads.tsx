// The extra downloads of the "Is everything ready?" box (backend/vgac/extras.py): the four-view 3D builder, the animation
// packs, the item finder and the animal clips. Each shows its size and licence; nothing is downloaded without its button.
import { useCallback, useEffect, useRef, useState } from 'react'
import { api, type ExtraItem } from '../api'
import { extraButton, extraSize, extraStateWord } from '../extrasText'
import { humanError } from '../help'
import { DropZone } from './PackInstall'

// `checked` changes each time the setup checks are read again, so files got elsewhere (the models panel, a script) show too.
export default function ExtraDownloads({ checked, onChanged }: { checked?: string; onChanged?: () => void }) {
  const [items, setItems] = useState<ExtraItem[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [failed, setFailed] = useState<Record<string, string>>({})
  const [upload, setUpload] = useState<{ id: string; fraction: number } | null>(null)
  const last = useRef<Record<string, boolean>>({})

  const take = useCallback(
    (next: ExtraItem[]) => {
      // Something has arrived since the last look: the checks above are read again.
      if (next.some((i) => i.installed && last.current[i.id] === false)) onChanged?.()
      last.current = Object.fromEntries(next.map((i) => [i.id, i.installed]))
      setItems(next)
    },
    [onChanged],
  )
  const load = useCallback(async () => {
    try {
      take((await api.extras()).items)
      setError(null)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }, [take])

  useEffect(() => {
    void load()
  }, [load, checked])
  const working = !!items?.some((i) => i.state === 'working')
  useEffect(() => {
    if (!working) return
    const t = window.setInterval(() => void load(), 1500)
    return () => window.clearInterval(t)
  }, [working, load])

  const act = async (id: string, f: () => Promise<{ items: ExtraItem[] }>) => {
    setFailed((m) => ({ ...m, [id]: '' }))
    try {
      take((await f()).items)
    } catch (e) {
      setFailed((m) => ({ ...m, [id]: e instanceof Error ? e.message : String(e) }))
    }
  }
  const give = async (item: ExtraItem, file: File) => {
    setUpload({ id: item.id, fraction: 0 })
    await act(item.id, () => api.extraZip(item.id, file, (fraction) => setUpload({ id: item.id, fraction })))
    setUpload(null)
  }

  if (!items) return <div className="muted small">{error ? `Could not reach the app: ${humanError(error)}` : 'Checking...'}</div>
  return (
    <ul className="setup-problems">
      {items.map((i) => (
        <li key={i.id} className="setup-problem" id={`extra-${i.id}`}>
          <div className="setup-problem-head">
            <span className={'dot ' + (i.installed ? 'ok' : i.state === 'failed' ? 'bad' : 'off')} />
            <strong>{i.name}</strong>
            <span className="muted small">{extraStateWord(i)}</span>
          </div>
          <div className="small">{i.what}</div>
          <div className="muted small">
            {i.installed ? '' : `${extraSize(i)} to download. `}Licence: {i.licence}{' '}
            <a href={i.page} target="_blank" rel="noreferrer">
              Source page
            </a>
          </div>
          {!i.installed && i.blocked && <div className="warn small">{i.blocked}</div>}
          {!i.installed && i.state === 'working' && (
            <div className="row-gap">
              <progress value={i.fraction} max={1} />
              <span className="small">{i.text}</span>
              <button type="button" className="small-btn" onClick={() => void act(i.id, () => api.extraStop(i.id))}>
                Stop
              </button>
            </div>
          )}
          {!i.installed && i.state !== 'working' && !i.blocked && i.how === 'download' && (
            <div className="row-gap">
              <button type="button" className="small-btn" onClick={() => void act(i.id, () => api.extraStart(i.id))}>
                {extraButton(i)}
              </button>
            </div>
          )}
          {!i.installed && i.how === 'zip' && (
            <div className="pack-hand">
              <div className="muted small">{i.note}</div>
              <div className="row-gap">
                <a className="small-btn" href={i.page} target="_blank" rel="noreferrer">
                  Open the download page
                </a>
              </div>
              <DropZone source={i} busy={upload !== null} onFile={(_s, f) => void give(i, f)} />
              {upload?.id === i.id && (
                <div className="row-gap">
                  <progress value={upload.fraction} max={1} />
                  <span className="small">{upload.fraction < 1 ? 'Sending the file to the app...' : 'Checking and unpacking...'}</span>
                </div>
              )}
            </div>
          )}
          {!i.installed && i.state === 'failed' && i.error && (
            <div className="error small">
              {i.error.message} {i.error.fix}
            </div>
          )}
          {!i.installed && i.state === 'stopped' && <div className="muted small">{i.text}</div>}
          {failed[i.id] && <div className="error small">{humanError(failed[i.id])}</div>}
        </li>
      ))}
    </ul>
  )
}
