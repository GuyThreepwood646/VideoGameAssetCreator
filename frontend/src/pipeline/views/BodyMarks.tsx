import { useCallback, useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react'
import { api, libraryUrl, type BodyMarks as Marks, type Mark, type MarkView, ApiError } from '../../api'
import { Info } from '../../components/Info'
import { oneSentence } from '../../help'
import { PictureViewer, Zoomable, type PictureItem } from '../../components/PictureViewer'
import { useEditHistory } from '../../editHistory'
import { UndoRedoButtons } from '../../components/UndoRedo'
import { changedElsewhere, snapshotState, type MarkState } from './marksHistory'
import { isDrag, nearestMark } from './marksPress'

// Mark the body (step 2): the app's marks on the front picture and one other picture (a three-quarter, side or back
// view), each draggable; all six open enlarged. The marks are a note on this version's pictures (marks.json): moving,
// placing or removing one, pressing These look right or putting the app's marks back changes this version only, and the
// app's own marks are always kept. Any mark can be removed (tap it, then Remove, or Delete on the mark), or all of a
// picture's or every picture's; a removed mark stays off, also when its picture is drawn again, until it is put back,
// moved or placed. Joint names are the person's own left and right on every picture.

const BONES: [string, string][] = [
  ['head_top', 'chin'],
  ['shoulder_L', 'shoulder_R'],
  ['shoulder_L', 'elbow_L'], ['elbow_L', 'wrist_L'], ['shoulder_R', 'elbow_R'], ['elbow_R', 'wrist_R'],
  ['shoulder_L', 'hip_L'], ['shoulder_R', 'hip_R'], ['hip_L', 'hip_R'], ['hip_L', 'groin'], ['hip_R', 'groin'],
  ['hip_L', 'knee_L'], ['knee_L', 'ankle_L'], ['hip_R', 'knee_R'], ['knee_R', 'ankle_R'],
  ['ankle_L', 'heel_L'], ['heel_L', 'toe_L'], ['ankle_R', 'heel_R'], ['heel_R', 'toe_R'],
]
const SIDE_NAMES: Record<MarkView, string> = {
  front: 'Front',
  quarter: 'Three-quarter',
  quarter2: 'Three-quarter (other side)',
  left: 'Left side',
  right: 'Right side',
  back: 'Back',
}
const VIEW_ORDER: MarkView[] = ['front', 'quarter', 'quarter2', 'left', 'right', 'back']
const FINGERTIP = /^tip_/

// Which marks a picture draws: every mark with a place, except the far side of a side picture whose marks were found
// before the app learned to leave them unplaced (the far side is behind the body, so a position there means little).
function shown(view: MarkView, joint: string, m: Mark): boolean {
  if (m.x === null || m.y === null) return false
  if ((view !== 'left' && view !== 'right') || m.source === 'you') return true
  const own = view === 'left' ? '_L' : '_R'
  return !(joint.endsWith('_L') || joint.endsWith('_R')) || joint.endsWith(own)
}

// The marks with no place on this picture that the app has none for either: placed by hand, in the panel's order.
export function unseen(data: Marks, view: MarkView): string[] {
  const marks = data.marks[view] ?? {}
  return Object.keys(data.placeholders?.[view] ?? {}).filter((j) => marks[j] && marks[j].x === null)
}

// The app's marks the person took off this picture, each of which can be put back where the app had it.
export function taken(data: Marks, view: MarkView): string[] {
  const marks = data.marks[view] ?? {}
  return Object.keys(marks).filter((j) => marks[j].removed && (data.automatic[view]?.[j]?.x ?? null) !== null)
}

// What the panel says about the marks removed from a picture, or null. A removal from an earlier version is named, so a
// picture drawn again without marks never looks as if the app found nothing.
export function removedWords(data: Marks, view: MarkView): string | null {
  const list = taken(data, view)
  if (!list.length) return null
  const empty = Object.values(data.marks[view] ?? {}).every((m) => m.x === null)
  const by = new Map(data.removed.filter((r) => r.view === view).map((r) => [r.joint, r.by]))
  const earlier = list.filter((j) => by.get(j) !== data.version_id).length
  const when = earlier === 0 ? '' : earlier === list.length ? ' on an earlier version' : ` (${earlier} of them on an earlier version)`
  const what = empty ? 'Every mark on this picture was removed' : list.length === 1 ? '1 mark was removed from this picture' : `${list.length} marks were removed from this picture`
  return `${what}${when}.`
}

// The words over each picture: only what can be seen is marked.
export const ONLY_SEEN = 'Only mark what you can see in this picture. Leave a hidden joint without a mark, or remove its mark.'

export function pictureWords(view: MarkView, found: boolean): string {
  if (found) return ONLY_SEEN
  return view === 'front'
    ? 'The app could not find the body here, so these marks are guesses. Drag the ones you can see into place and remove the rest.'
    : 'The app could not find the body here. Place only the marks you can see and leave the rest.'
}

const capital = (t: string) => t.charAt(0).toUpperCase() + t.slice(1)

type MarkFn = (view: MarkView, joint: string) => void
type Actions = {
  onMove: (view: MarkView, joint: string, x: number, y: number) => void
  onRemove: MarkFn
  onRemoveAll: (view: MarkView) => void
  onBack: MarkFn
  onBackAll: (view: MarkView) => void
  onPick: MarkFn
}
type Picked = { view: MarkView; joint: string } | null

// Under a picture: the selected mark with Remove, the marks that can be placed, the removed ones to put back, and Remove
// all. Nothing here on a version whose marks cannot be changed, except what was removed.
function MarkTools({ data, view, busy, locked, picked, actions }: { data: Marks; view: MarkView; busy: boolean; locked: boolean; picked: Picked; actions: Actions }) {
  const marks = data.marks[view] ?? {}
  const name = (j: string) => data.names[j] ?? j
  const said = removedWords(data, view)
  if (locked) return said ? <div className="body-marks-tools small muted">{said}</div> : null
  const joint = picked?.view === view && marks[picked.joint] && shown(view, picked.joint, marks[picked.joint]) ? picked.joint : null
  const list = unseen(data, view)
  const off = taken(data, view)
  const any = Object.values(marks).some((m) => m.x !== null)
  const moved = joint !== null && marks[joint].source === 'you' && (data.automatic[view]?.[joint]?.x ?? null) !== null
  return (
    <div className="body-marks-tools small">
      {any && (
        <div className="body-marks-picked" aria-live="polite">
          <span>{joint ? <strong>{capital(markTitle(name(joint), marks[joint]))}</strong> : <span className="muted">Tap a mark to select it.</span>}</span>
          {joint && (
            <button type="button" disabled={busy} onClick={() => actions.onRemove(view, joint)}>
              Remove the {name(joint)}
            </button>
          )}
          {joint && moved && (
            <button type="button" className="link" disabled={busy} onClick={() => actions.onBack(view, joint)}>
              Back to the app's place
            </button>
          )}
          <button type="button" className="link" disabled={busy} onClick={() => actions.onRemoveAll(view)}>
            Remove all marks on this picture
          </button>
        </div>
      )}
      {said && (
        <div>
          <span>{said}</span>{' '}
          <button type="button" className="chip" disabled={busy} onClick={() => actions.onBackAll(view)}>
            Put back {off.length === 1 ? `the ${name(off[0])}` : `all ${off.length}`}
          </button>
          {off.length > 1 && (
            <details>
              <summary>Put back one</summary>
              {off.map((j) => (
                <button key={j} type="button" className="chip" disabled={busy} onClick={() => actions.onBack(view, j)} title={`Puts the ${name(j)} back where the app had it`}>
                  Put back the {name(j)}
                </button>
              ))}
            </details>
          )}
        </div>
      )}
      {list.length > 0 && (
        <div>
          <span className="muted">Not seen by the app in this picture (place one only if you can see it, then drag it into place):</span>{' '}
          {list.map((j) => (
            <button
              key={j}
              type="button"
              className="chip"
              disabled={busy}
              onClick={() => {
                actions.onMove(view, j, data.placeholders![view]![j].x, data.placeholders![view]![j].y)
                actions.onPick(view, j)
              }}
              title={`Puts the ${name(j)} where it usually is, for you to drag into place`}
            >
              Place the {name(j)}
            </button>
          ))}
        </div>
      )}
    </div>
  )
}

function markClass(joint: string, m: Mark): string {
  const side = joint.endsWith('_L') ? ' mark-left' : joint.endsWith('_R') ? ' mark-right' : ' mark-middle'
  const state = m.stale ? ' mark-stale' : m.source === 'you' ? ' mark-yours' : m.guessed ? ' mark-guessed' : m.sure === false ? ' mark-unsure' : ''
  return 'body-mark' + side + state + (FINGERTIP.test(joint) ? ' mark-tip' : '')
}

function markTitle(name: string, m: Mark): string {
  if (m.stale) return `${name}: you moved this one on a picture that was drawn again; check it`
  if (m.source === 'you') return `${name}: placed by you`
  if (m.guessed) return `${name}: the app guessed this one`
  if (m.sure === false) return `${name}: the app is not sure of this one`
  return `${name}: placed by the app`
}

type PictureProps = {
  data: Marks
  view: MarkView
  busy: boolean
  locked: boolean
  picked: Picked
  actions: Actions
  // Opens this picture enlarged (the small one on the card).
  onOpen?: () => void
  // Drawn in the picture viewer: fills its stage (Fit), or at the picture's own pixels (Actual size).
  large?: boolean
  actual?: boolean
}

function onScreen(ctm: DOMMatrix, p: { x: number; y: number }): { x: number; y: number } {
  const s = new DOMPoint(p.x, p.y).matrixTransform(ctm)
  return { x: s.x, y: s.y }
}

// The marks are drawn in the picture's own pixels (the svg's viewBox) and a drag is turned back into them through the
// svg's on-screen transform, so a mark lands on the same picture point at any displayed size, small or enlarged.
function MarkedPicture({ data, view, busy: saving, locked, picked, actions, onOpen, large = false, actual = false }: PictureProps) {
  const pic = data.pictures[view]
  const marks = data.marks[view] ?? {}
  const svg = useRef<SVGSVGElement>(null)
  // A press on a mark: where it began on screen, and, once it has travelled far enough to be a drag, where the mark is.
  const [press, setPress] = useState<{ joint: string; id: number; from: { x: number; y: number }; at: { x: number; y: number } | null } | null>(null)
  const busy = saving || locked
  if (!pic?.path) return null
  const [w, h] = pic.size
  const r = Math.max(4, Math.round(w / 110))
  const at = (joint: string) => (press?.at && press.joint === joint ? press.at : (marks[joint] as { x: number; y: number }))
  const toPicture = (ev: PointerEvent) => {
    const el = svg.current
    const ctm = el?.getScreenCTM()
    if (!el || !ctm) return null
    const p = new DOMPoint(ev.clientX, ev.clientY).matrixTransform(ctm.inverse())
    return { x: Math.min(w, Math.max(0, p.x)), y: Math.min(h, Math.max(0, p.y)) }
  }
  const joints = Object.keys(marks).filter((j) => shown(view, j, marks[j]))
  // Every press on the picture comes here: on a mark, or, for a finger, near one (a mark is smaller than a fingertip).
  const down = (ev: PointerEvent<SVGSVGElement>) => {
    if (busy || press || ev.button !== 0) return
    let joint = (ev.target as Element).getAttribute('data-joint')
    const ctm = svg.current?.getScreenCTM()
    if (!joint && ev.pointerType === 'touch' && ctm) {
      const spots = joints.map((j) => ({ joint: j, ...onScreen(ctm, marks[j] as { x: number; y: number }) }))
      joint = nearestMark(spots, { x: ev.clientX, y: ev.clientY })
    }
    if (!joint) return
    ev.preventDefault()
    svg.current?.querySelector<SVGCircleElement>(`[data-joint="${joint}"]`)?.focus({ preventScroll: true })
    actions.onPick(view, joint)
    try {
      ev.currentTarget.setPointerCapture(ev.pointerId)
    } catch {
      // no capture (a pointer the browser no longer tracks): the drag still follows moves over the picture
    }
    setPress({ joint, id: ev.pointerId, from: { x: ev.clientX, y: ev.clientY }, at: null })
  }
  const move = (ev: PointerEvent<SVGSVGElement>) => {
    if (!press || ev.pointerId !== press.id) return
    if (!press.at && !isDrag(press.from, { x: ev.clientX, y: ev.clientY })) return
    const p = toPicture(ev)
    if (p) setPress({ ...press, at: p })
  }
  const up = (ev: PointerEvent<SVGSVGElement>) => {
    if (!press || ev.pointerId !== press.id) return
    const d = press
    setPress(null)
    if (!d.at) return
    const m = marks[d.joint]
    if (!m || m.x === null || m.y === null || Math.hypot(m.x - d.at.x, m.y - d.at.y) >= 0.5) {
      // A drag that moved the mark: let go of its focus, so the arrow keys change picture in the enlarged viewer
      // instead of nudging the mark.
      svg.current?.querySelector<SVGCircleElement>(`[data-joint="${d.joint}"]`)?.blur()
      actions.onMove(view, d.joint, d.at.x, d.at.y)
    }
  }
  const key = (joint: string) => (ev: KeyboardEvent<SVGCircleElement>) => {
    if (press) return // a press in progress: its release saves the position, so no key acts on it mid-drag
    if ((ev.key === 'Delete' || ev.key === 'Backspace') && !busy) {
      ev.preventDefault()
      actions.onRemove(view, joint)
      return
    }
    const step = ev.shiftKey ? 10 : 2
    const d = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[ev.key]
    const m = marks[joint]
    if (!d || !m || m.x === null || m.y === null || busy) return
    ev.preventDefault()
    actions.onMove(view, joint, Math.min(w, Math.max(0, m.x + d[0])), Math.min(h, Math.max(0, m.y + d[1])))
  }
  const stageClass = 'body-marks-stage checker' + (large ? ' large' : '') + (large && actual ? ' actual' : '')
  const stageStyle = large ? (actual ? { width: w, height: h } : undefined) : { aspectRatio: `${w} / ${h}` }
  const marked = (
      <div className={stageClass} style={stageStyle}>
        <img src={libraryUrl(pic.path)} alt={`${SIDE_NAMES[view].toLowerCase()} picture with the body marks`} draggable={false} />
        <svg
          ref={svg}
          viewBox={`0 0 ${w} ${h}`}
          role="group"
          aria-label={`Marks on the ${SIDE_NAMES[view].toLowerCase()} picture`}
          onPointerDown={down}
          onPointerMove={move}
          onPointerUp={up}
          onPointerCancel={() => setPress(null)}
        >
          {BONES.filter(([a, b]) => joints.includes(a) && joints.includes(b)).map(([a, b]) => {
            const p = at(a)!
            const q = at(b)!
            return <line key={a + b} className="body-bone" x1={p.x} y1={p.y} x2={q.x} y2={q.y} strokeWidth={r / 2.5} />
          })}
          {joints.map((joint) => {
            const m = marks[joint]
            const p = at(joint)!
            const name = data.names[joint] ?? joint
            const small = FINGERTIP.test(joint)
            const big = !small && (m.guessed || m.sure === false || m.stale)
            return (
              <circle
                key={joint}
                data-joint={joint}
                className={markClass(joint, m) + (picked?.view === view && picked.joint === joint ? ' mark-picked' : '') + (press?.at && press.joint === joint ? ' dragging' : '')}
                cx={p.x}
                cy={p.y}
                r={small ? r * 0.55 : big ? r * 1.5 : r}
                strokeWidth={r / 3}
                tabIndex={busy ? -1 : 0}
                aria-label={markTitle(name, m) + '. Drag it, or use the arrow keys. Delete removes it.'}
                onFocus={() => !busy && actions.onPick(view, joint)}
                onKeyDown={key(joint)}
              >
                <title>{markTitle(name, m)}</title>
              </circle>
            )
          })}
        </svg>
      </div>
  )
  if (large) return marked
  return (
    <figure className="body-marks-picture">
      <figcaption className="row-between small">
        <strong>{SIDE_NAMES[view]}</strong>
      </figcaption>
      {!locked && <p className="body-marks-words small">{pictureWords(view, pic.found)}</p>}
      {onOpen ? (
        <Zoomable className="body-marks-zoom" label={`the ${SIDE_NAMES[view].toLowerCase()} picture with its marks`} onOpen={onOpen}>
          {marked}
        </Zoomable>
      ) : (
        marked
      )}
      <MarkTools data={data} view={view} busy={busy} locked={locked} picked={picked} actions={actions} />
    </figure>
  )
}

function Legend() {
  return (
    <span className="body-marks-key small muted">
      <span className="key-dot mark-left" /> left <span className="key-dot mark-right" /> right <span className="key-dot mark-guessed" /> guessed or unsure{' '}
      <span className="key-dot mark-yours" /> yours
    </span>
  )
}

function handNotes(data: Marks, views: MarkView[]): string[] {
  const out: string[] = []
  for (const view of views) {
    const hands = data.hands[view]
    if (!hands || !data.pictures[view]) continue
    const sides = (view === 'left' || view === 'right' ? [view] : ['left', 'right']) as ('left' | 'right')[]
    for (const s of sides) {
      if (hands[s] && !hands[s].found) out.push(`No ${s} hand was found in the ${SIDE_NAMES[view].toLowerCase()} picture, so it has no fingertip marks.`)
    }
  }
  return out
}

type Ask = { view?: string; joint?: string | null; name?: string | null; words: string }

// Marks that all carry the same reason (three or more) read as one line naming them: "The app guessed 12 marks: left elbow, ... Check them."
export function groupAsks(asks: Ask[]): { key: string; text: string }[] {
  const byWords = new Map<string, Ask[]>()
  for (const a of asks) byWords.set(a.words, [...(byWords.get(a.words) ?? []), a])
  const out: { key: string; text: string }[] = []
  for (const [words, list] of byWords) {
    if (list.length >= 3) {
      const names = [...new Set(list.map((a) => String(a.name ?? a.joint ?? 'a mark')))]
      out.push({ key: 'group-' + words, text: `The app guessed ${names.length} marks: ${names.join(', ')}. Check them.` })
    } else {
      list.forEach((a, i) => out.push({ key: `${a.view}-${a.joint ?? i}-${words}`, text: a.name ? `${a.name.charAt(0).toUpperCase() + a.name.slice(1)}: ${a.words.charAt(0).toLowerCase() + a.words.slice(1)}` : a.words }))
    }
  }
  return out
}

export function BodyMarksPanel({ versionId, locked }: { versionId: string; locked?: boolean }) {
  const [data, setData] = useState<Marks | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [hidden, setHidden] = useState(false)
  const [busy, setBusy] = useState(false)
  const [side, setSide] = useState<MarkView>('left')
  const [open, setOpen] = useState<number | null>(null)
  const [picked, setPicked] = useState<Picked>(null)

  useEffect(() => {
    // The card keys this panel on the version, so a new version starts with fresh state.
    let live = true
    api
      .getMarks(versionId)
      .then((d) => {
        if (!live) return
        setData(d)
        if (!d.pictures.left) setSide(VIEW_ORDER.find((v) => v !== 'front' && d.pictures[v]) ?? 'left')
      })
      .catch((e: unknown) => {
        if (!live) return
        const msg = e instanceof Error ? e.message : String(e)
        // Not a character, or a version that is not finished: no panel.
        if (/human body|not done|side views step/.test(msg)) setHidden(true)
        else setError(msg)
      })
    return () => {
      live = false
    }
  }, [versionId])

  // Undo and redo: each change is saved as before, then a step remembers the marks from before and after it.
  const { history, activate } = useEditHistory()
  const dataRef = useRef<Marks | null>(null)
  const show = useCallback((d: Marks) => {
    dataRef.current = d
    setData(d)
  }, [])
  useEffect(() => {
    dataRef.current = data
  }, [data])
  const putBack = useCallback(
    async (target: MarkState) => {
      const cur = dataRef.current
      if (!cur) return
      try {
        show(await api.setMarksState(versionId, cur.rev, target))
      } catch (e: unknown) {
        if (e instanceof ApiError && e.status === 409) {
          show(await api.getMarks(versionId))
          history.clear()
        }
        throw e
      }
    },
    [history, show, versionId],
  )
  const change = useCallback(
    async (label: string, key: string | undefined, p: Promise<Marks>) => {
      const cur = dataRef.current
      setBusy(true)
      setError(null)
      try {
        const next = await p
        show(next)
        if (cur && changedElsewhere(cur, next)) {
          history.clear()
        } else if (cur) {
          const before = snapshotState(cur)
          const after = snapshotState(next)
          history.record({ label, key, undo: () => putBack(before), redo: () => putBack(after) })
        }
      } catch (e: unknown) {
        setError(e instanceof Error ? e.message : String(e))
      } finally {
        setBusy(false)
      }
    },
    [history, putBack, show],
  )
  const nameOf = (joint: string) => dataRef.current?.names[joint] ?? joint
  const onMove = useCallback(
    (view: MarkView, joint: string, x: number, y: number) =>
      void change(`move the ${nameOf(joint)}`, `move:${view}:${joint}`, api.moveMarks(versionId, [{ view, joint, x, y }])),
    [change, versionId],
  )
  const actions: Actions = {
    onMove,
    onPick: (view, joint) => setPicked({ view, joint }),
    onRemove: (view, joint) => void change(`remove the ${nameOf(joint)}`, undefined, api.removeMarks(versionId, view, joint)),
    onRemoveAll: (view) => void change(`remove all marks on the ${SIDE_NAMES[view].toLowerCase()} picture`, undefined, api.removeMarks(versionId, view)),
    onBack: (view, joint) => void change(`put back the ${nameOf(joint)}`, undefined, api.resetMarks(versionId, view, joint)),
    onBackAll: (view) => void change(`put back the removed marks on the ${SIDE_NAMES[view].toLowerCase()} picture`, undefined, api.resetMarks(versionId, view, undefined, true)),
  }
  const removeAll = () => void change('remove all marks on every picture', undefined, api.removeMarks(versionId))
  const sayAccepted = () => void change('say these look right', undefined, api.acceptMarks(versionId))
  const putBackAll = () => void change("put back the app's marks", undefined, api.resetMarks(versionId))
  const historyError = history.lastError ? (history.lastError instanceof Error ? history.lastError.message : String(history.lastError)) : null

  if (hidden) return null
  const asks = data?.to_check ?? []
  const stale = data?.stale ?? []
  const pair = data ? (['front', side] as MarkView[]).filter((v) => data.pictures[v]?.path) : []
  const notes = data ? handNotes(data, pair) : []
  const yours = !!data && Object.values(data.marks).some((v) => Object.values(v ?? {}).some((m) => m.source === 'you'))
  const anyMark = !!data && Object.values(data.marks).some((v) => Object.values(v ?? {}).some((m) => m.x !== null))
  // The front and the chosen picture, small on the card; either opens enlarged in the app's picture viewer, which steps
  // through all of this version's pictures (left and right arrows, unless a mark has the focus) with the marks still
  // drawn, draggable and removable.
  const all = data ? VIEW_ORDER.filter((v) => data.pictures[v]?.path) : []
  const enlarged: PictureItem[] = data
    ? all.map((v) => ({
        src: libraryUrl(data.pictures[v]!.path)!,
        label: `${SIDE_NAMES[v]} picture, body marks`,
        size: data.pictures[v]!.size,
        render: (actual: boolean) => <MarkedPicture data={data} view={v} busy={busy} locked={!!locked} picked={picked} actions={actions} large actual={actual} />,
        footer: (
          <div className="row-between small">
            <span className="muted">{locked ? 'The marks of this version cannot be changed.' : `${pictureWords(v, data.pictures[v]!.found)} Drag a mark to move it, or use the arrow keys (Shift for bigger steps). Delete removes it.`}</span>
            <Legend />
            <MarkTools data={data} view={v} busy={busy} locked={!!locked} picked={picked} actions={actions} />
          </div>
        ),
      }))
    : []
  return (
    <section className={'body-marks' + (data ? ` body-marks-${data.state}` : '')} aria-busy={busy || !data} onPointerDownCapture={activate} onFocusCapture={activate}>
      <div className="view-intro view-intro-flush muted small">
        <strong>Mark the body</strong> <Info term="term.body_marks" /> Where the joints are on each picture. Left and right are always the person's own, so on the back their left is on your left.
        {locked ? '' : ' Drag a mark to move it, or tap it and press Remove.'}
      </div>
      {!data && !error && <div className="muted small">Finding the marks...</div>}
      {(error || historyError) && <div className="body-marks-error small">{error ? oneSentence(`The marks could not be ${data ? 'changed' : 'shown'}: ${error}`) : historyError}</div>}
      {data && (
        <>
          <div className="body-marks-state small" aria-live="polite">
            {data.state === 'sure' && <span>The app placed these marks and is confident.</span>}
            {data.state === 'edited' && <span>{data.done || 'You changed these marks.'}</span>}
            {data.state === 'check' && (
              <>
                <strong>Please check these marks.</strong>
                <ul className="body-marks-asks">
                  {stale.map((s) => (
                    <li key={`stale-${s.view}-${s.joint}`}>
                      The {s.name} in the {SIDE_NAMES[s.view].toLowerCase()} picture: you moved it before this picture was drawn again.
                    </li>
                  ))}
                  {groupAsks(asks).map((g) => (
                    <li key={g.key}>{g.text}</li>
                  ))}
                </ul>
                {!data.stop && <div className="muted">This is only a note: Autopilot does not stop for it, because nothing uses the marks yet.</div>}
              </>
            )}
          </div>
          <div className="viewer-toolbar">
            <span className="muted small">Second picture:</span>
            {VIEW_ORDER.filter((v) => v !== 'front' && data.pictures[v]).map((v) => (
              <button key={v} type="button" aria-pressed={side === v} onClick={() => setSide(v)}>
                {SIDE_NAMES[v]}
              </button>
            ))}
            <Legend />
          </div>
          <div className="body-marks-pictures">
            {pair.map((v) => (
              <MarkedPicture key={v} data={data} view={v} busy={busy} locked={!!locked} picked={picked} actions={actions} onOpen={() => setOpen(all.indexOf(v))} />
            ))}
          </div>
          {open !== null && <PictureViewer items={enlarged} start={open} checker onClose={() => setOpen(null)} />}
          {notes.length > 0 && (
            <ul className="body-marks-notes muted small">
              {notes.map((n) => (
                <li key={n}>{n}</li>
              ))}
            </ul>
          )}
          {!locked && (
            <div className="body-marks-actions">
              <UndoRedoButtons history={history} />
              {data.state === 'check' && (
                <button type="button" disabled={busy} onClick={sayAccepted}>
                  These look right
                </button>
              )}
              {anyMark && (
                <button type="button" disabled={busy} onClick={removeAll}>
                  Remove all marks on every picture
                </button>
              )}
              {(yours || data.accepted || data.removed.length > 0) && (
                <button type="button" className="link" disabled={busy} onClick={putBackAll}>
                  Put back the app's marks
                </button>
              )}
            </div>
          )}
        </>
      )}
    </section>
  )
}
