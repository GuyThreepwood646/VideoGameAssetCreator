// The hover sliders, the "Move in a circle" tick and the Speed slider, shared by the setup form and the rig step.
import { canCircle, HOVER_LABEL, HOVER_MOTIONS, type HoverValues, hoverSpeed, hoverWords, speedWords } from './hover'

export function HoverControls({ value, onChange }: { value: HoverValues; onChange: (next: HoverValues) => void }) {
  const circlePossible = canCircle(value)
  return (
    <>
      {HOVER_MOTIONS.map((m) => (
        <label key={m} className="col" style={{ gap: 4, marginBottom: 8 }}>
          <span>
            <strong>{HOVER_LABEL[m].name}</strong> <span className="muted small">{HOVER_LABEL[m].does}</span>: {hoverWords(value[m])}
          </span>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={value[m]}
            onChange={(e) => onChange({ ...value, [m]: Number(e.target.value) })}
            style={{ width: '100%', minHeight: 44, touchAction: 'pan-x' }}
            aria-label={`${HOVER_LABEL[m].name}, ${HOVER_LABEL[m].does.toLowerCase()}, from none to a lot`}
          />
        </label>
      ))}
      <label className="check-item" style={{ minHeight: 44, alignItems: 'center' }}>
        <input type="checkbox" checked={value.circle && circlePossible} disabled={!circlePossible} onChange={(e) => onChange({ ...value, circle: e.target.checked })} />
        <span>
          Move in a circle{' '}
          <span className="muted small">
            {circlePossible
              ? '(Bob X and Bob Y take turns, so it goes slowly round; an oval if they differ)'
              : '(turn up both Bob X and Bob Y to use this)'}
          </span>
        </span>
      </label>
      <label className="col" style={{ gap: 4, marginTop: 8, marginBottom: 8 }}>
        <span>
          <strong>Speed</strong> <span className="muted small">How fast the whole loop plays</span>: {speedWords(hoverSpeed(value))}
        </span>
        <input
          type="range"
          min={0}
          max={1}
          step={0.05}
          value={hoverSpeed(value)}
          onChange={(e) => onChange({ ...value, speed: Number(e.target.value) })}
          style={{ width: '100%', minHeight: 44, touchAction: 'pan-x' }}
          aria-label="Speed, how fast the whole loop plays, from very slow to very fast"
        />
      </label>
    </>
  )
}
