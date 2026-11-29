import { useRef, useState } from 'react'
import { api } from './api'
import { BUG_REPORT_TEXT } from './help'

// The GitHub form that asks for the copied report (.github/ISSUE_TEMPLATE/bug_report.yml).
export const ISSUE_URL = 'https://github.com/GuyThreepwood646/VideoGameAssetCreator/issues/new?template=bug_report.yml'

// Makes the report when pressed, then shows all of it so the person can read it before copying. Nothing is copied
// until they press Copy. jobId names a failed job whose error and log end go into the report.
export function BugReportButton({ jobId, small }: { jobId?: string; small?: boolean }) {
  const [text, setText] = useState<string | null>(null)
  const [removed, setRemoved] = useState(0)
  const [busy, setBusy] = useState(false)
  const [failed, setFailed] = useState(false)
  const [copied, setCopied] = useState(false)
  const [copyFailed, setCopyFailed] = useState(false)
  const box = useRef<HTMLTextAreaElement>(null)

  async function make() {
    setBusy(true)
    setFailed(false)
    setCopied(false)
    setCopyFailed(false)
    try {
      const r = await api.report(jobId)
      setText(r.text)
      setRemoved(r.lines_removed)
    } catch {
      setFailed(true)
    } finally {
      setBusy(false)
    }
  }

  async function copy() {
    if (text == null) return
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
      setCopyFailed(false)
    } catch {
      // The browser refused the clipboard: select the text so the person can copy it by hand.
      box.current?.select()
      setCopyFailed(true)
    }
  }

  if (text == null) {
    return (
      <div className="bugreport-start">
        <button type="button" className={small ? 'small-btn' : undefined} disabled={busy} onClick={() => void make()}>
          {busy ? BUG_REPORT_TEXT.making : BUG_REPORT_TEXT.button}
        </button>
        {failed && <p className="error small">{BUG_REPORT_TEXT.failed}</p>}
      </div>
    )
  }

  return (
    <div className="bugreport">
      <div className="field-label">{BUG_REPORT_TEXT.title}</div>
      <p className="muted small">{BUG_REPORT_TEXT.explain}</p>
      <textarea ref={box} className="mono small bugreport-text" readOnly value={text} rows={14} spellCheck={false} aria-label={BUG_REPORT_TEXT.title} />
      {removed > 0 && <p className="muted small">{BUG_REPORT_TEXT.removed(removed)}</p>}
      <div className="bugreport-actions">
        <button type="button" onClick={() => void copy()}>
          {copied ? BUG_REPORT_TEXT.copied : BUG_REPORT_TEXT.copy}
        </button>
        <a href={ISSUE_URL} target="_blank" rel="noopener noreferrer">
          {BUG_REPORT_TEXT.open}
        </a>
        <button type="button" className="link small" onClick={() => setText(null)}>
          {BUG_REPORT_TEXT.close}
        </button>
      </div>
      {copyFailed && <p className="error small">{BUG_REPORT_TEXT.copyFailed}</p>}
    </div>
  )
}
