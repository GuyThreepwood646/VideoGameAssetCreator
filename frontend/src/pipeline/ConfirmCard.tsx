// What the app understood from a typed change, before anything happens: what it will do, how far it reaches, what
// stays, and the words it used. The card takes the focus, not its button, so a second Enter starts nothing.
import { useEffect, useRef } from 'react'
import { cardLines, primaryOf, type ReadItem, type ReadResult } from './changeConfirm'

type Props = {
  result: ReadResult
  typed: string
  // Fine-tune settings changed and not yet sent, by name.
  pending: string[]
  // How long the step usually takes, in words.
  wait: string
  disabled: boolean
  onConfirm: () => void
  onOpen: (item: ReadItem) => void
  onCancel: () => void
}

export function ConfirmCard({ result, typed, pending, wait, disabled, onConfirm, onOpen, onCancel }: Props) {
  const card = useRef<HTMLDivElement>(null)
  useEffect(() => {
    card.current?.focus({ preventScroll: true })
    card.current?.scrollIntoView({ block: 'nearest' })
  }, [result])
  const main = primaryOf(result)
  const lines = cardLines(result, typed, pending, wait)
  return (
    <div className="change-confirm" role="group" aria-label="What was understood" tabIndex={-1} ref={card}>
      {lines.heading && <div className="change-confirm-line">{lines.heading}</div>}
      <ul className="change-confirm-list">
        {result.actions.map((a, i) => (
          <li key={i}>
            <div className="change-confirm-line">{a.line}</div>
            {a.scope && <div className="small">{a.scope}</div>}
            {a.keeps && <div className="small muted">{a.keeps}</div>}
            <div className="small muted">From your words: &ldquo;{a.words}&rdquo;</div>
            {a !== main?.item && main?.kind !== 'open' && a.kind !== 'adjust' && a.kind !== 'none' && (
              <div className="warn-text">Not done by the button below{a.kind === 'again' ? ': ask for it on its own.' : '.'}</div>
            )}
            {a.kind === 'open' && a !== main?.item && (
              <button type="button" className="small-btn" disabled={disabled} onClick={() => onOpen(a)}>
                Take me there
              </button>
            )}
          </li>
        ))}
      </ul>
      {result.not_understood.length > 0 && (
        <div className="warn-text">Not understood, and not done: {result.not_understood.map((w) => `"${w}"`).join(', ')}.</div>
      )}
      {lines.youTyped && (
        <div className="change-confirm-typed">
          You typed: &ldquo;{lines.youTyped}&rdquo;
        </div>
      )}
      {lines.notes.map((n) => (
        <div key={n} className="small muted">
          {n}
        </div>
      ))}
      <div className="change-confirm-buttons">
        {main && (
          <button type="button" className="btn primary" disabled={disabled} onClick={onConfirm}>
            {main.label}
          </button>
        )}
        <button type="button" className="btn" onClick={onCancel}>
          Not what I meant
        </button>
      </div>
    </div>
  )
}
