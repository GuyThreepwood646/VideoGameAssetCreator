// "From the PC": on the owner's phone (docs/PHONE.md) the phone's own file chooser sees only the phone, so each upload box
// also offers this button. It browses the PC's Desktop, Downloads, Documents and Pictures (backend pc_files.py), fetches
// the chosen file and hands it to the box as a File, the same as a file chosen on the phone. Shown only on the phone:
// on the PC the window's own chooser already sees these folders.
import { useEffect, useRef, useState } from 'react'
import { api, type PcFile, type PcListing } from '../api'

let phoneCheck: Promise<boolean> | null = null
function onPhone(): Promise<boolean> {
  phoneCheck ??= api.phone().then(
    (s) => s.from_phone,
    () => false,
  )
  return phoneCheck
}

export function useOnPhone(): boolean {
  const [phone, setPhone] = useState(false)
  useEffect(() => {
    let live = true
    onPhone().then((v) => live && setPhone(v))
    return () => {
      live = false
    }
  }, [])
  return phone
}

function size(n: number): string {
  if (n < 1024 * 1024) return `${Math.max(1, Math.round(n / 1024))} KB`
  return `${(n / (1024 * 1024)).toFixed(1)} MB`
}
function when(t: number): string {
  const s = Date.now() / 1000 - t
  if (s < 3600) return `${Math.max(1, Math.round(s / 60))} min ago`
  if (s < 86400) return `${Math.round(s / 3600)} h ago`
  return new Date(t * 1000).toLocaleDateString()
}

export function PcFileButton({
  kinds,
  onFile,
  disabled = false,
  what = 'file',
}: {
  kinds: string[] // extensions, like ['.png', '.jpg']
  onFile: (f: File) => void
  disabled?: boolean
  what?: string // "picture", "zip", "model": used in the dialog's title
}) {
  const phone = useOnPhone()
  const [open, setOpen] = useState(false)
  const [picked, setPicked] = useState<string | null>(null)
  if (!phone) return null
  return (
    <>
      <button type="button" className="small-btn" disabled={disabled} onClick={() => setOpen(true)} title={`Choose a ${what} saved on the PC`}>
        From the PC
      </button>
      {picked && <span className="muted small">{picked}</span>}
      {open && (
        <PcFileDialog
          kinds={kinds}
          what={what}
          onClose={() => setOpen(false)}
          onFile={(f) => {
            setOpen(false)
            setPicked(f.name)
            onFile(f)
          }}
        />
      )}
    </>
  )
}

function PcFileDialog({ kinds, what, onClose, onFile }: { kinds: string[]; what: string; onClose: () => void; onFile: (f: File) => void }) {
  const [list, setList] = useState<PcListing | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [getting, setGetting] = useState<string | null>(null)
  const ref = useRef<HTMLDivElement>(null)

  const go = (path?: string) => {
    setError(null)
    api.pcFiles(path, kinds).then(setList, (e: unknown) => setError(e instanceof Error ? e.message : String(e)))
  }
  useEffect(() => {
    go()
    ref.current?.focus()
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const take = async (f: PcFile) => {
    setGetting(f.name)
    setError(null)
    try {
      onFile(await api.pcFile(f))
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
      setGetting(null)
    }
  }

  const atRoots = !list?.path
  return (
    <div className="overlay" onClick={onClose}>
      <div ref={ref} tabIndex={-1} className="modal-card pc-files" role="dialog" aria-modal="true" aria-labelledby="pc-files-title" onClick={(e) => e.stopPropagation()}>
        <div className="row-between">
          <h2 id="pc-files-title" className="overlay-title">
            Choose a {what} on the PC
          </h2>
          <button type="button" className="link" onClick={onClose}>
            Cancel
          </button>
        </div>
        <div className="row-gap small">
          {!atRoots && (
            <button type="button" className="small-btn" disabled={!!getting} onClick={() => go(list?.parent ?? undefined)}>
              Back
            </button>
          )}
          <span className="muted pc-files-where">{atRoots ? `Showing ${kinds.join(', ')} files` : list?.path}</span>
        </div>
        {error && (
          <div className="error small" role="alert">
            {error}
          </div>
        )}
        {getting && (
          <div className="muted small" role="status">
            Getting {getting} from the PC...
          </div>
        )}
        <ul className="pc-files-list">
          {atRoots &&
            list?.roots?.map((r) => (
              <li key={r.path}>
                <button type="button" className="pc-files-row folder" onClick={() => go(r.path)}>
                  <span>{r.name}</span>
                </button>
              </li>
            ))}
          {!atRoots &&
            list?.folders?.map((f) => (
              <li key={f.path}>
                <button type="button" className="pc-files-row folder" disabled={!!getting} onClick={() => go(f.path)}>
                  <span>{f.name}</span>
                </button>
              </li>
            ))}
          {!atRoots &&
            list?.files?.map((f) => (
              <li key={f.path}>
                <button type="button" className="pc-files-row" disabled={!!getting} onClick={() => take(f)}>
                  <span>{f.name}</span>
                  <span className="muted small">
                    {size(f.bytes)}, {when(f.modified)}
                  </span>
                </button>
              </li>
            ))}
        </ul>
        {!atRoots && list && !list.folders?.length && !list.files?.length && <div className="muted small">No folders or {kinds.join(', ')} files here.</div>}
        {list?.more && <div className="muted small">This folder holds more than the app lists. The newest files are shown.</div>}
        {atRoots && list && !list.roots?.length && <div className="muted small">The PC's Desktop, Downloads, Documents and Pictures folders could not be found.</div>}
      </div>
    </div>
  )
}
