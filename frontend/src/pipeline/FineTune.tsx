// Fine-tune (the Adjust form) with a simple layer and an Advanced disclosure.
// Applying it posts /api/versions/{vid}/adjust: a new version with these settings.
import { useEffect, useMemo, useRef, useState, type FormEvent, type ReactNode } from 'react'
import { libraryUrl, selectedVersion, type AddonChoice, type AdjustParam, type Asset, type Category, type StageId, type Suggestion, type TurnMethod, type Version, settingsOf } from '../api'
import { Info } from '../components/Info'
import { Disclosure, Field } from '../components/ui'
import { aboutSize, evenFinishNow, fmtDuration, plainJargon, gridReadout, isSimpleParam, knobShown, measuredSize, modelLabel, MOTION_BY_CATEGORY, MOVES_BY_MOTION, optionLabel, paramPlain, platformPlain, sizeHint, sizeQuestion, TINT_WORDS, totalEstimate } from '../help'
import { type RefData } from '../refdata'
import { useRecipe } from '../recipe'
import { editLoras, EDIT_KNOB_LABELS, editLoraNotes, isEditKnob, loraDefaults, type EditChoice, type EditKnob } from '../editLoras'
import { addonRows, AddonsHint, AddonsList, addonsNotUsed, TurnaroundAddons } from './Addons'
import { useMyAddons, withMyAddons } from './AddMyAddon'
import { EditLoras } from './EditLoras'
import { FrontPicker } from './FrontPicker'
import { type ToolFocus } from './openTool'
import { defaultFor } from './stepSettings'
import { RestingPosePreview } from './RestingPosePreview'

const SIZE_OPTIONS = [768, 1024, 1280, 1536, 2048]

export function FineTune({
  stage,
  schema,
  target,
  asset,
  refData,
  suggestion,
  disabled,
  onSubmit,
  focus,
  onPending,
  describedChange = '',
  resetNonce = 0,
  submitLabel,
  applied = null,
}: {
  stage: StageId
  schema: AdjustParam[]
  target: Version
  asset: Asset
  refData: RefData | null
  suggestion: Suggestion | null
  disabled: boolean
  // A returned promise keeps the button busy until the new version was asked for.
  onSubmit: (params: Record<string, unknown>) => void | Promise<unknown>
  // The version the last Apply made, said beside the button until a setting is changed again.
  applied?: { line: string; onShow: () => void } | null
  // A Fix that opens a tool (2.5): fill these params in and bring this setting into view; nothing runs.
  focus?: ToolFocus | null
  // The changed settings as they would be sent (null when nothing changed), so Make the change can take them too.
  onPending?: (params: Record<string, unknown> | null, names: string[]) => void
  // Text waiting in Describe the change: Apply and re-run sends it along.
  describedChange?: string
  // Bumped by the panel after it sent these settings with a described change: the form goes back to the version's own.
  resetNonce?: number
  // The first build of a step: its own button words, and it may run with nothing changed (the recipe's defaults).
  submitLabel?: string
}) {
  // Knobs that apply to some categories only are left out for the others (2.3); they are never sent.
  // A choice with one option left is no choice (the 3D builder lists Pixal3D only when its files are installed).
  const visible = useMemo(() => schema.filter((p) => knobShown(p, asset.category)), [schema, asset.category])
  // Reset the form only when its content changes: another version, another schema or
  // other stored settings. Asset reloads hand over new objects with the same content,
  // and those must not wipe what the person is editing.
  // Your own LoRAs (GET /api/my-addons): the step's LoRA settings list them, and say which start on for this kind of asset.
  const myAddons = useMyAddons(visible.some((p) => p.type === 'addons' || isEditKnob(p.type)))
  // A LoRA setting this version does not have starts from the LoRAs that start on for this kind of asset (the backend
  // fills the same ones in when the version is made, lora_defaults.py).
  const loraStart = (knob: string) => loraDefaults(myAddons?.addons, knob, asset.category)
  const startKey = JSON.stringify(visible.filter((p) => p.type === 'addons' || isEditKnob(p.type)).map((p) => loraStart(p.name)))
  const resetKey = `${target.id}|${JSON.stringify(visible)}|${JSON.stringify(settingsOf(target))}|${startKey}`
  const initial = useMemo(() => {
    const out: Record<string, unknown> = {}
    for (const p of visible) {
      // size_m was height_m in older versions (3.2): read the old name as an alias.
      const current = settingsOf(target)[p.name] ?? (p.name === 'size_m' ? settingsOf(target).height_m : undefined)
      // A per-category default (by_category, 3.2) wins over the knob's single default.
      const catDefault = p.by_category?.[asset.category]?.default ?? p.by_platform?.[asset.platform_target]?.default
      out[p.name] = current !== undefined ? current : catDefault !== undefined ? catDefault : p.default !== undefined ? p.default : defaultFor(p)
    }
    // Moves and body parts left empty mean "all of them" (3.7, 4.2): show every one ticked. The backend records
    // turn_left and turn_right; the knob offers them as one move, "turn".
    for (const name of ['moves', 'hitbox_regions']) {
      const p = visible.find((x) => x.name === name)
      if (!p) continue
      const cur = out[name]
      if (cur === null || cur === undefined || (Array.isArray(cur) && cur.length === 0 && settingsOf(target)[name] == null)) out[name] = shownOptions(p, out.motion).map(String)
      else if (Array.isArray(cur)) out[name] = [...new Set(cur.map((c) => (c === 'turn_left' || c === 'turn_right' ? 'turn' : String(c))))]
    }
    // Add-ons: only the choices this version made ({id: off | subtle | normal | strong}); the rest follow the recipe.
    // A setting the version does not have shows the LoRAs that start on for this kind of asset.
    for (const p of visible) if (p.type === 'addons' || isEditKnob(p.type)) out[p.name] = target.params?.[p.name] == null ? loraStart(p.name) : addonChoices(target.params[p.name])
    // A character gets Three-quarter (other side) whenever Three-quarter is drawn (turnaround with_second_quarter), so
    // the ticks show it unless this version left it out (second_quarter false).
    if (stage === 'turnaround' && asset.category === 'humanoid' && Array.isArray(out.views)) {
      const v = (out.views as unknown[]).map(String)
      if (v.includes('quarter') && !v.includes('quarter2') && target.params?.second_quarter !== false) {
        const p = visible.find((x) => x.name === 'views')
        out.views = (p?.options ?? []).filter((o) => v.includes(String(o)) || String(o) === 'quarter2')
      }
    }
    return out
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [resetKey])
  const [values, setValues] = useState<Record<string, unknown>>(initial)
  useEffect(() => setValues(initial), [initial])

  const [sending, setSending] = useState(false)
  const [touched, setTouched] = useState(false)
  const set = (k: string, v: unknown) => {
    setTouched(true)
    setValues((s) => {
      const next = { ...s, [k]: v }
      // A setting that only works with another one goes off with it, so a stale "on" is never sent.
      for (const [dep, on] of Object.entries(DEPENDS_ON)) if (on.clear && on.param === k && !on.isOn(v) && dep in next && next[dep]) next[dep] = false
      return next
    })
  }
  // Why a setting cannot be used right now (it needs another setting, or an earlier step already did its job).
  const step2Posed = stage === 'mesh' && poseReadyUpstream(asset, target)
  const blockedReason = (name: string): string | null => {
    const dep = DEPENDS_ON[name]
    if (dep && visible.some((p) => p.name === dep.param) && !dep.isOn(values[dep.param])) return dep.reason
    if (name === 'hand_edit' && step2Posed) return 'Step 2 already redrew this character with open hands (Pose for 3D first), so this is skipped.'
    return null
  }
  const changed = visible.filter((p) => JSON.stringify(values[p.name] ?? null) !== JSON.stringify(initial[p.name] ?? null))

  // Add-ons (concept) follow the recipe for this asset's look; the turnaround lists its own helpers read-only.
  const recipe = useRecipe(asset.style_preset, asset.category, asset.platform_target, stage === 'concept' || stage === 'turnaround')
  const addonsParam = visible.find((p) => p.type === 'addons')
  const painter = String(values.model ?? settingsOf(target).model ?? suggestion?.model ?? recipe?.concept.model ?? '')
  // The tested add-ons from the schema plus your own from the live list (GET /api/my-addons).
  const editParams = visible.filter((p) => isEditKnob(p.type))
  // Your LoRAs for the picture-edit uses (picture_loras.py): one choice per use, never shared between uses.
  const setEditChoice = (knob: string, id: string, choice: EditChoice) => {
    const next = { ...addonChoices(values[knob]), [id]: choice }
    if (choice === 'off') delete next[id]
    set(knob, next)
  }
  const rowsFor = (chosen: Record<string, AddonChoice>) => (addonsParam ? addonRows(withMyAddons(addonsParam.catalog ?? [], myAddons), recipe, painter, chosen) : [])
  const rows = rowsFor(addonChoices(values[addonsParam?.name ?? 'addons']))
  const setAddon = (id: string, choice: AddonChoice) => {
    if (!addonsParam) return
    const cur = addonChoices(values[addonsParam.name])
    const next = { ...cur }
    const plain = rowsFor({}).find((r) => r.entry.id === id)
    const recipeChoice: AddonChoice | null = plain ? (plain.on ? plain.strength : 'off') : null
    // Back to what the recipe gives and not chosen before: drop it, so only rows the person changed are sent.
    if (choice === recipeChoice && addonChoices(initial[addonsParam.name])[id] === undefined) delete next[id]
    else next[id] = choice
    set(addonsParam.name, next)
  }
  const turnaroundAddons = stage === 'turnaround' ? (recipe?.addon_entries ?? []).filter((e) => e.stage === 'turnaround') : []
  // How the views are turned (turn_method): the LoRA list and the angle strength follow the choice on screen.
  const turnMethod = (String(values.turn_method ?? settingsOf(target).turn_method ?? 'standard') || 'standard') as TurnMethod

  // WP-76: a rig whose hands are one lump (no finger bones) relaxes only the wrist; the rig step records the finger count per hand.
  const handFingers = target.metrics?.hand_fingers
  const restingNoFingers = Array.isArray(handFingers) && handFingers.length > 0 && handFingers.every((n) => n === 0)
  // The change line names the value before and after (a select shows its plain label).
  // In the words of the control: a yes-or-no setting reads On or Off, and an empty one Automatic where it has that choice.
  const changeText = (p: AdjustParam, v: unknown): string =>
    v === undefined || v === null || v === ''
      ? p.type === 'boolean' && AUTO_BOOLEANS[p.name] ? 'Automatic' : 'none'
      : p.type === 'select' ? optionLabel(p, v) : p.type === 'boolean' ? (v ? 'On' : 'Off') : String(v)
  const schemaHasFlag = visible.some((p) => p.simple !== undefined)
  // The concept step always shows its add-ons section (it says when nothing is tested and offers your own).
  const shown = visible.filter(
    (p) =>
      (p.type !== 'addons' || rows.length > 0 || (stage === 'concept' && !!painter)) &&
      // The angle strength belongs to the standard way of turning the views; the other two load their own LoRA at 1.0.
      !(stage === 'turnaround' && p.name === 'lora_strength' && turnMethod !== 'standard'),
  )
  const simple = shown.filter((p) => p.type !== 'addons' && isSimpleParam(stage, p, schemaHasFlag))
  // Your picture-edit LoRAs get their own section outside Advanced once you have any, so it is plain which are on.
  const ownEdit = editLoras(myAddons)
  const loraKnobs = ownEdit.length ? shown.filter((p) => isEditKnob(p.type)) : []
  const advanced = shown.filter((p) => !simple.includes(p) && !loraKnobs.includes(p))
  // The kind of asset in the words the app shows everywhere (the category's label).
  const cat0 = refData?.categories.find((c) => c.id === asset.category)
  const kindWords = cat0?.noun ? `${cat0.noun}s` : 'this kind of asset'
  // The LoRAs of a setting that are on because of their default: all the defaults when the version has no such setting
  // yet, else the ones the version records (lora_defaults.fill), while they are still as the version has them.
  const byDefault = (knob: string): string[] => {
    const recorded = target.params?.[knob] == null ? Object.keys(loraStart(knob)) : ((target.params?.[`${knob}_by_default`] as string[] | undefined) ?? [])
    const now = addonChoices(values[knob])
    const was = addonChoices(initial[knob])
    return recorded.filter((id) => now[id] !== undefined && now[id] === was[id])
  }

  // Tool focus: fill in the fix's params, open Advanced if the setting lives there, scroll to it and focus it.
  const formRef = useRef<HTMLFormElement>(null)
  const [advOpen, setAdvOpen] = useState(false)
  const [flash, setFlash] = useState<string | null>(null)
  useEffect(() => {
    if (!focus) return
    const known = Object.fromEntries(Object.entries(focus.params ?? {}).filter(([k]) => visible.some((p) => p.name === k)))
    if (Object.keys(known).length) setValues((cur) => ({ ...cur, ...known }))
    const knob = focus.knob && visible.some((p) => p.name === focus.knob) ? focus.knob : null
    if (!knob) return
    if (advanced.some((p) => p.name === knob)) setAdvOpen(true)
    const show = window.setTimeout(() => {
      const el = formRef.current?.querySelector<HTMLElement>(`[data-knob="${knob}"]`)
      if (!el) return
      const reduce = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
      el.scrollIntoView({ block: 'center', behavior: reduce ? 'auto' : 'smooth' })
      const target = el.querySelector<HTMLElement>('input:checked') ?? el.querySelector<HTMLElement>('input, select, textarea')
      target?.focus({ preventScroll: true })
      setFlash(knob)
    })
    const t = window.setTimeout(() => setFlash(null), 2500)
    return () => {
      window.clearTimeout(show)
      window.clearTimeout(t)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focus?.nonce])
  const hasSize = stage === 'concept' && simple.some((p) => p.name === 'width') && simple.some((p) => p.name === 'height')
  const simpleShown = hasSize ? simple.filter((p) => p.name !== 'height') : simple

  // The changed settings as they are sent.
  const collect = (): Record<string, unknown> => {
    const params: Record<string, unknown> = {}
    for (const p of changed) params[p.name] = values[p.name]
    // Three-quarter (other side) is added for a character unless second_quarter is false: say which the ticks mean.
    if (stage === 'turnaround' && asset.category === 'humanoid' && Array.isArray(params.views)) params.second_quarter = (params.views as unknown[]).map(String).includes('quarter2')
    // Add-ons: only the rows shown for this painter.
    if (addonsParam && addonsParam.name in params) {
      const ids = new Set(rows.map((r) => r.entry.id))
      params[addonsParam.name] = Object.fromEntries(Object.entries(addonChoices(params[addonsParam.name])).filter(([k]) => ids.has(k)))
    }
    // Picture-edit LoRAs: only the ones on your list are sent (a removed one is left out, never sent to the engine).
    if (myAddons) {
      const ids = new Set(editLoras(myAddons).map((a) => a.id))
      for (const p of editParams) if (p.name in params) params[p.name] = Object.fromEntries(Object.entries(addonChoices(params[p.name])).filter(([k]) => ids.has(k)))
    }
    // With a changed LoRA setting, the ones still on because of their default go along, so the run records them as that
    // (the backend keeps only those still on at their default's strength, lora_defaults.fill).
    for (const p of visible) if ((p.type === 'addons' || isEditKnob(p.type)) && p.name in params) params[`${p.name}_by_default`] = byDefault(p.name)
    return params
  }
  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (!changed.length && !submitLabel) return
    setTouched(false)
    const sent = onSubmit(changed.length ? collect() : {})
    if (!sent) return
    setSending(true)
    void sent.finally(() => setSending(false))
  }
  const pendingKey = changed.length ? JSON.stringify(collect()) : ''
  useEffect(() => {
    onPending?.(pendingKey ? (JSON.parse(pendingKey) as Record<string, unknown>) : null, changed.map((p) => paramPlain(p.name, p.label)))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pendingKey])
  useEffect(() => {
    if (resetNonce) setValues(initial)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [resetNonce])
  // "Both" only when there are settings to apply as well as the text.
  const withText = changed.length > 0 && describedChange.trim().length > 0

  const cat = refData?.categories.find((c) => c.id === asset.category)
  const plat = refData?.platforms.find((p) => p.id === asset.platform_target)
  const budget = cat?.budgets?.[asset.platform_target]?.triangles ?? suggestion?.budgets.triangles ?? plat?.triangles_character ?? 20000

  const renderField = (p: AdjustParam, adv: boolean) => (
    <div key={p.name} data-knob={p.name} className={'knob' + (flash === p.name ? ' knob-flash' : '') + (p.name === 'face_yaw' || p.type === 'addons' || isEditKnob(p.type) ? ' knob-wide' : '')}>
      {renderControl(p, adv)}
    </div>
  )

  const renderControl = (p: AdjustParam, adv: boolean) => {
    if (p.type === 'addons') return <AddonsList rows={rows} disabled={disabled} onChange={setAddon} notUsed={addonsNotUsed(target, p.catalog)} painter={stage === 'concept' ? painter : undefined} />
    if (isEditKnob(p.type)) {
      const knob = p.name as EditKnob
      const label = EDIT_KNOB_LABELS[knob] ?? p.label
      return (
        <EditLoras
          purpose={p.label || label}
          entries={ownEdit}
          choices={addonChoices(values[p.name]) as Record<string, EditChoice>}
          startsOn={loraStart(p.name)}
          byDefault={byDefault(p.name)}
          kindWords={kindWords}
          disabled={disabled}
          notes={editLoraNotes(target).filter((n) => n.startsWith(label))}
          onChange={(id, choice) => setEditChoice(p.name, id, choice)}
        />
      )
    }
    if (hasSize && p.name === 'width') {
      const w = Number(values.width ?? 1024)
      const opts = SIZE_OPTIONS.filter((o) => (p.min === undefined || o >= p.min) && (p.max === undefined || o <= p.max))
      if (!opts.includes(w)) opts.push(w)
      return (
        <Field key="size" label="Size" term="term.size" hint="Width and height of the picture">
          <select
            value={w}
            disabled={disabled}
            onChange={(e) => {
              const n = Number(e.target.value)
              set('width', n)
              set('height', n)
            }}
          >
            {opts
              .sort((a, b) => a - b)
              .map((o) => (
                <option key={o} value={o}>
                  {o} px{o === 1024 ? ' (recommended)' : ''}
                </option>
              ))}
          </select>
        </Field>
      )
    }
    if (stage === 'mesh' && p.name === 'target_faces' && !adv) {
      const cur = values.target_faces
      const curN = typeof cur === 'number' ? cur : null
      // Each label names the count it sends (after the knob's limits), and two levels that land on the same count
      // show once: the label used to say 15,000 while the limits sent 50,000.
      const lower = clamp(Math.round(budget / 2), p)
      const standard = clamp(budget, p)
      const higher = clamp(budget * 2, p)
      const tris = (n: number) => `${n.toLocaleString('en-US')} triangles`
      // Max detail has no triangle limit (budget 0): the builder keeps its whole mesh, so only Automatic is offered.
      const noLimit = budget === 0
      const levels: { label: string; value: number | null }[] = [
        ...(p.default === null || p.default === undefined ? [{ label: noLimit ? 'Automatic (no triangle limit)' : `Automatic (${budget.toLocaleString('en-US')} for ${stagePlainPlatform(asset.platform_target)})`, value: null }] : []),
        ...(noLimit ? [] : [
          { label: `Lower detail (${tris(lower)}, smaller file)`, value: lower },
          { label: `Standard (${tris(standard)}${standard === budget ? ', the platform budget' : ''})`, value: standard },
          { label: `Higher detail (${tris(higher)}${higher > budget ? ', over budget' : ''})`, value: higher },
        ]),
      ].filter((l, i, all) => all.findIndex((o) => o.value === l.value) === i)
      // A first build has no current model yet: its starting count is the usual one.
      if (curN !== null && !levels.some((l) => l.value === curN)) levels.push({ label: `${submitLabel ? 'Usual' : 'Current'} (${curN.toLocaleString('en-US')} triangles)`, value: curN })
      return (
        <Field key={p.name} label="Detail level (triangle count)" term="param.target_faces" hint="More triangles mean more detail and a heavier model">
          <select value={cur === null || cur === undefined ? '' : String(cur)} disabled={disabled} onChange={(e) => set('target_faces', e.target.value === '' ? null : Number(e.target.value))}>
            {levels.map((l) => (
              <option key={String(l.value)} value={l.value === null ? '' : String(l.value)}>
                {l.label}
              </option>
            ))}
          </select>
        </Field>
      )
    }
    if (stage === 'concept' && p.name === 'model') {
      return (
        <Field key={p.name} label={paramPlain('model', p.label)} term="param.model" hint="Which AI model paints the picture.">
          <select value={String(values.model ?? '')} disabled={disabled} onChange={(e) => set('model', e.target.value)}>
            {(p.options ?? []).map((o) => (
              <option key={String(o)} value={String(o)}>
                {modelLabel(String(o))}
                {suggestion && String(o) === suggestion.model ? ' (suggested)' : ''}
              </option>
            ))}
          </select>
        </Field>
      )
    }
    // Size (3.2): the question and hint come from the category; the readout says what this version measures.
    if (stage === 'prep' && (p.name === 'size_m' || p.name === 'height_m')) {
      const now = measuredSize(target.metrics, asset.category)
      const own = p.by_category?.[asset.category]
      return (
        <AdjustField
          param={p}
          value={values[p.name]}
          onChange={(v) => set(p.name, v)}
          disabled={disabled}
          labelText={own?.label || sizeQuestion(cat ?? asset.category)}
          term="param.size_m"
          hintText={
            <>
              {own?.hint || p.hint || sizeHint(cat ?? asset.category)}
              {now && <span className="size-now"> Now: {aboutSize(now.value, now.word).replace(/^About/, 'about')}.</span>}
            </>
          }
          unit="m"
        />
      )
    }
    // Scenery on a grid: the footprint knob says what this version measures on the grid.
    if (stage === 'prep' && p.name === 'grid_footprint') {
      const now = gridReadout(target.metrics)
      return (
        <AdjustField
          param={p}
          value={values[p.name]}
          onChange={(v) => set(p.name, v)}
          disabled={disabled}
          hintText={
            <>
              {p.hint || sizeHint(cat ?? asset.category)}
              {now && <span className="size-now"> Now: {now.replace(/^On the grid: /, '')}.</span>}
            </>
          }
        />
      )
    }
    if (p.name === 'face_yaw') {
      const meshGlb = libraryUrl(selectedVersion(asset, 'mesh')?.files.glb)
      const m = target.metrics ?? {}
      // "chosen" marks the turn prep applied, only when this version asked for Automatic.
      const wasAuto = settingsOf(target).face_yaw === undefined || settingsOf(target).face_yaw === 'auto'
      const applied = wasAuto ? (typeof m.face_yaw_applied === 'number' ? m.face_yaw_applied : undefined) : undefined
      return (
        <FrontPicker
          value={values.face_yaw}
          onChange={(v) => set('face_yaw', v)}
          options={p.options}
          optionLabels={p.option_labels}
          label={p.label && !/yaw/i.test(p.label) ? p.label : undefined}
          hint={p.hint}
          glbUrl={meshGlb}
          chosenYaw={applied ?? null}
          disabled={disabled}
        />
      )
    }
    if (stage === 'turnaround' && p.name === 'turn_method') {
      return (
        <AdjustField
          param={{ ...p, options: shownOptions(p, values.motion, values[p.name]) }}
          value={values[p.name]}
          onChange={(v) => set(p.name, v)}
          disabled={disabled}
          hintText={turnMethodHint(turnMethod)}
        />
      )
    }
    // A yes-or-no setting whose empty value means "decided for you" shows that choice as Automatic, not as an unticked box.
    const auto = AUTO_BOOLEANS[p.name]
    if (auto && p.type === 'boolean') {
      const v = values[p.name]
      const now = auto.now?.(target)
      return (
        <Field label={paramPlain(p.name, p.label)} term={`param.${p.name}`} hint={<>{p.hint ?? p.help?.meaning ?? p.description}{now ? <span className="size-now"> {now}</span> : null}</>}>
          <select value={v === true ? 'on' : v === false ? 'off' : ''} disabled={disabled} onChange={(e) => set(p.name, e.target.value === 'on' ? true : e.target.value === 'off' ? false : null)}>
            <option value="">{autoLabel(auto, cat)}</option>
            <option value="on">On</option>
            <option value="off">Off</option>
          </select>
        </Field>
      )
    }
    const blocked = blockedReason(p.name)
    return (
      <AdjustField
        param={p.name === 'moves' || p.name === 'hitbox_regions' ? { ...p, options: shownOptions(p, values.motion, values[p.name]) } : p}
        value={blocked && p.type === 'boolean' && p.name === 'hand_edit' ? false : values[p.name]}
        onChange={(v) => set(p.name, v)}
        disabled={disabled || !!blocked}
        blockedReason={blocked}
      />
    )
  }

  // The choices worth offering: the moves this way of moving can make, and the body parts this skeleton has.
  // Anything already chosen stays listed.
  function shownOptions(p: AdjustParam, motion: unknown, chosen?: unknown): NonNullable<AdjustParam['options']> {
    const all = p.options ?? []
    let keep: string[] | null = null
    if (p.options_by_category?.[asset.category]) {
      keep = p.options_by_category[asset.category].map(String)
    } else if (p.name === 'moves') {
      const mo = typeof motion === 'string' && motion ? motion : (MOTION_BY_CATEGORY[asset.category] ?? '')
      keep = (asset.category === 'humanoid' && mo === 'legs' ? MOVES_BY_MOTION.human : MOVES_BY_MOTION[mo]) ?? null
    } else if (p.name === 'hitbox_regions') {
      const hb = target.metrics?.hitboxes as { regions_found?: ({ id?: string } | string)[] } | undefined
      const found = Array.isArray(hb?.regions_found) ? hb.regions_found.map((r) => (typeof r === 'string' ? r : r?.id)).filter((r): r is string => typeof r === 'string') : []
      keep = found.length ? found : null
    }
    if (!keep) return all
    const picked = Array.isArray(chosen) ? chosen.map(String) : []
    return all.filter((o) => keep!.includes(String(o)) || picked.includes(String(o)))
  }

  return (
    <form className="finetune" onSubmit={submit} ref={formRef}>
      <div className="row-between">
        <div className="field-label">
          Fine-tune
          <Info term="term.finetune" />
        </div>
        {stage === 'concept' && suggestion && (
          <span className="muted small">
            We suggest {suggestion.model_label}, because {plainJargon(suggestion.reason)}; {fmtDuration(totalEstimate(suggestion.estimates, refData))} to a finished asset.
          </span>
        )}
      </div>
      {visible.length === 0 && <div className="muted small">Nothing to fine-tune in this step.</div>}
      {simpleShown.some((p) => !p.group) && <div className="adjust-grid">{simpleShown.filter((p) => !p.group).map((p) => renderField(p, false))}</div>}
      {/* WP-76: the resting pose settings, with a preview of the hands before a rig run (rig step only). */}
      {simpleShown.some((p) => p.group === 'Resting pose') && (
        <fieldset className="resting-group">
          <legend>Resting pose</legend>
          {stage === 'rig' && restingNoFingers && (
            <div className="muted small">This character&apos;s hands have no fingers to bend, so only the wrist relaxes. The hand shape and finger curl set how far the wrist bends.</div>
          )}
          <div className="adjust-grid">{simpleShown.filter((p) => p.group === 'Resting pose').map((p) => renderField(p, false))}</div>
          {stage === 'rig' && (
            <RestingPosePreview
              versionId={target.id}
              noFingers={restingNoFingers}
              settings={Object.fromEntries(['arm_pose', 'hand_pose', 'finger_curl'].filter((k) => k in values).map((k) => [k, values[k]]))}
            />
          )}
        </fieldset>
      )}
      {stage === 'concept' && addonsParam && painter && (
        <AddonsHint
          rows={rows}
          painter={painter}
          onShow={() => {
            setAdvOpen(true)
            window.setTimeout(() => formRef.current?.querySelector<HTMLElement>(`[data-knob="${addonsParam.name}"]`)?.scrollIntoView({ block: 'center' }))
          }}
        />
      )}
      {loraKnobs.length > 0 && (
        <div className="your-loras" data-your-loras>
          <div className="adjust-grid">{loraKnobs.map((p) => renderField(p, false))}</div>
        </div>
      )}
      {(advanced.length > 0 || turnaroundAddons.length > 0) && (
        <Disclosure label={advanced.length ? `Advanced (${advanced.length} more setting${advanced.length > 1 ? 's' : ''})` : 'Advanced'} open={advOpen} onToggle={setAdvOpen}>
          {advanced.length > 0 && <AdvancedGroups params={advanced} render={(p) => renderField(p, true)} />}
          <TurnaroundAddons entries={turnaroundAddons} method={turnMethod} />
        </Disclosure>
      )}
      <div className="row-gap">
        <button type="submit" disabled={disabled || sending || (!changed.length && !submitLabel)} title={submitLabel ? 'Builds this step with the settings shown' : withText ? 'Re-runs with these settings and the change you described' : 'Re-runs with these settings'}>
          {sending ? 'Applying...' : submitLabel ?? (withText ? 'Apply both and re-run' : 'Apply and re-run')}
        </button>
        <button type="button" disabled={!changed.length} onClick={() => setValues(initial)}>
          Reset
        </button>
        <span className="muted small">{withText && changed.length ? 'Your described change goes with it. ' : ''}{changed.length ? `${changed.length} changed: ${changed.map((p) => `${paramPlain(p.name, p.label)}: ${changeText(p, initial[p.name])} to ${changeText(p, values[p.name])}`).join(', ')}` : submitLabel ? 'the usual settings for your look and platform' : 'no changes yet'}</span>
      </div>
      {applied && !sending && !touched && (
        <div className="row-gap small applied-line" role="status">
          <span className="ok-text">{applied.line}</span>
          <button type="button" className="link small tap" onClick={applied.onShow}>
            Show it
          </button>
        </div>
      )}
    </form>
  )
}

// The headings of the Advanced settings (UX-15). A setting not listed goes under Other.
export const ADVANCED_GROUPS: Array<{ name: string; knobs: string[] }> = [
  { name: 'Picture and views', knobs: ['model', 'seed', 'width', 'height', 'steps', 'readiness_block', 'prompt_override', 'views', 'turn_method', 'lora_strength', 'auto_reroll', 'pose_ready', 'neutral_mouth', 'view_addons', 'pose_addons', 'addons'] },
  { name: 'Shape', knobs: ['engine', 'builder', 'camera_angle', 'input_view', 'target_faces', 'upsample', 'head_build', 'head_crop', 'hand_edit', 'remesh', 'size_m', 'face_yaw', 'grid_footprint', 'grid_height', 'grid_m', 'symmetric', 'pivot', 'smooth_angle', 'head_triangles', 'hand_triangles'] },
  { name: 'Surface and textures', knobs: ['texture_size', 'tex_steps', 'padding', 'shading', 'even_finish', 'tint', 'delight', 'pbr_fix', 'rebake', 'source_project'] },
  { name: 'Face', knobs: ['face_detail', 'face_strength', 'face_density', 'face_closeup', 'face_closeup_guided', 'face_addons', 'quarter_pictures', 'face_sides'] },
  { name: 'Hair', knobs: ['hair_detail', 'hair_strength', 'hair_material'] },
  { name: 'Skeleton and moves', knobs: ['template', 'group_per_vertex', 'bottom_center_origin', 'bend_test', 'motion', 'moves', 'clips_source', 'move_size', 'move_speed', 'hitboxes', 'hitbox_fit', 'hitbox_regions', 'part_legs', 'springs', 'head_sway', 'arm_pose', 'hand_pose', 'finger_curl', 'neutral_pose'] },
  { name: 'Files for the game', knobs: ['lods', 'collider', 'collider_max_parts', 'movement_shape', 'formats', 'unity', 'drive_prefab', 'clips_library', 'sprites', 'sprite_directions', 'sprite_frames', 'sprite_size'] },
]

export function groupAdvanced<T extends { name: string }>(params: T[]): Array<{ name: string; items: T[] }> {
  const out: Array<{ name: string; items: T[] }> = []
  for (const g of [...ADVANCED_GROUPS, { name: 'Other', knobs: [] as string[] }]) {
    const items = params.filter((p) => (g.name === 'Other' ? !ADVANCED_GROUPS.some((x) => x.knobs.includes(p.name)) : g.knobs.includes(p.name)))
    if (items.length) out.push({ name: g.name, items })
  }
  return out
}

// Advanced settings under small headings; the yes-or-no ones in one column, the rest in the grid. One group needs no heading.
function AdvancedGroups({ params, render }: { params: AdjustParam[]; render: (p: AdjustParam) => ReactNode }) {
  const groups = groupAdvanced(params)
  return (
    <>
      {groups.map((g) => {
        const flags = g.items.filter((p) => p.type === 'boolean')
        const rest = g.items.filter((p) => p.type !== 'boolean')
        return (
          <section key={g.name} className="adv-group" aria-label={groups.length > 1 ? g.name : undefined}>
            {groups.length > 1 && <h4 className="adv-group-name">{g.name}</h4>}
            {rest.length > 0 && <div className="adjust-grid">{rest.map(render)}</div>}
            {flags.length > 0 && <div className="adv-flags">{flags.map(render)}</div>}
          </section>
        )
      })}
    </>
  )
}

// Settings that only work while another setting is on (the backend ignores them otherwise). `clear` turns the
// dependent one off with it; without it the dependent keeps its tick and is shown greyed with the reason.
const DEPENDS_ON: Record<string, { param: string; isOn: (v: unknown) => boolean; reason: string; clear?: boolean }> = {
  neutral_mouth: { param: 'pose_ready', isOn: (v) => v === true, reason: 'Turn on Pose for 3D first to use this.', clear: true },
  hand_triangles: { param: 'head_triangles', isOn: (v) => v !== false, reason: 'Works only while Weighted decimation (more triangles on the head) is on.' },
}

// Yes-or-no settings whose empty value means "decided for you" (the backend picks by category or look), shown as
// Automatic / On / Off so an empty value never looks like Off. `now` says what the version shown actually did. `label` may
// depend on the kind of asset, when the category decides.
type AutoBoolean = { label: string | ((category?: Category) => string); now?: (v: Version) => string | null }
function autoLabel(entry: AutoBoolean, category?: Category): string {
  return typeof entry.label === 'function' ? entry.label(category) : entry.label
}

const AUTO_BOOLEANS: Record<string, AutoBoolean> = {
  even_finish: {
    label: (c) => (c?.even_finish ? 'Automatic (on for this kind of asset)' : 'Automatic (off for this kind of asset)'),
    now: evenFinishNow,
  },
  source_project: {
    label: 'Automatic (on for characters, buildings and rigid props on smooth looks)',
    now: (v) => (v.stage !== 'prep' || typeof v.metrics?.srcproject_applied !== 'boolean' ? null : v.metrics.srcproject_applied ? 'This version: painted from your pictures.' : 'This version: not painted from your pictures.'),
  },
  head_build: { label: 'Automatic (off)' },
  pbr_fix: {
    label: 'Automatic (on for realistic looks)',
    now: (v) => (v.stage !== 'prep' || typeof v.metrics?.pbr_fix_applied !== 'boolean' ? null : v.metrics.pbr_fix_applied ? 'This version: colours were kept in the real-material range.' : 'This version: colours were left as drawn.'),
  },
  remesh: {
    label: 'Automatic (on, except for scenery)',
    now: (v) => (v.stage !== 'mesh' || typeof settingsOf(v).remesh !== 'boolean' ? null : settingsOf(v).remesh ? 'This version: the surface was rebuilt as one closed shell.' : 'This version: the surface was left as built.'),
  },
}

// Whether the side views this 3D step builds on were made with Pose for 3D first: the turnaround above `target` in its
// lineage, or the kept one for a first build. The 3D step skips its own hand redraw then (stages/mesh.py).
function poseReadyUpstream(asset: Asset, target: Version): boolean {
  const all = new Map<string, Version>()
  for (const list of Object.values(asset.stages ?? {})) for (const v of list ?? []) all.set(v.id, v)
  let v: Version | undefined = target
  for (let guard = 0; v && guard < 100; guard++) {
    if (v.stage === 'turnaround') return settingsOf(v).pose_ready === true
    v = v.parent_version_id ? all.get(v.parent_version_id) : undefined
  }
  return (selectedVersion(asset, 'turnaround')?.resolved ?? selectedVersion(asset, 'turnaround')?.params)?.pose_ready === true
}

// A stored add-ons value as {id: choice}, keeping only the four known choices.
function addonChoices(raw: unknown): Record<string, AddonChoice> {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return {}
  const out: Record<string, AddonChoice> = {}
  for (const [k, v] of Object.entries(raw as Record<string, unknown>)) if (v === 'off' || v === 'subtle' || v === 'normal' || v === 'strong') out[k] = v
  return out
}

function stagePlainPlatform(id: string): string {
  return platformPlain(id).split(':')[0].toLowerCase() || id
}

function clamp(n: number, p: AdjustParam): number {
  if (p.min !== undefined) n = Math.max(p.min, n)
  if (p.max !== undefined) n = Math.min(p.max, n)
  return n
}

const UNCHANGED_WHEN_EMPTY: Partial<Record<string, { reading: (n: number) => string; low: string; high: string; line: string }>> = {
  tint: { reading: TINT_WORDS.reading, low: TINT_WORDS.darker, high: TINT_WORDS.lighter, line: TINT_WORDS.line },
}

export function AdjustField({
  param: p,
  value,
  onChange,
  disabled,
  labelText,
  hintText,
  term: termOverride,
  unit,
  blockedReason,
  category,
}: {
  param: AdjustParam
  value: unknown
  onChange: (v: unknown) => void
  disabled: boolean
  labelText?: string
  hintText?: ReactNode
  term?: string
  unit?: string
  // Why the setting cannot be used right now; shown before the hint.
  blockedReason?: string | null
  // The kind of asset, for an Automatic whose meaning depends on it (AUTO_BOOLEANS).
  category?: Category
}) {
  const label = labelText ?? paramPlain(p.name, p.label)
  const term = termOverride ?? `param.${p.name}`
  const hint = hintText ?? UNCHANGED_WHEN_EMPTY[p.name]?.line ?? p.hint ?? p.help?.meaning ?? p.description
  // The internal setting name is not shown here; it stays in the developer details (the Details disclosure).
  const hintNode = (
    <>
      {blockedReason ? <span className="knob-blocked">{blockedReason} </span> : null}
      {hint}
    </>
  )
  switch (p.type) {
    case 'number':
    case 'integer': {
      const empty = value === null || value === undefined || value === ''
      // A setting whose empty value means no change shows its middle, not Automatic.
      const unchanged = UNCHANGED_WHEN_EMPTY[p.name]
      const num = empty ? NaN : typeof value === 'number' ? value : Number(value)
      const step = p.step ?? (p.type === 'integer' ? 1 : 0.01)
      const hasRange = p.min !== undefined && p.max !== undefined && p.max - p.min <= 100000
      const range = (
        <input
          type="range"
          min={p.min}
          max={p.max}
          step={step}
          value={Number.isFinite(num) ? num : unchanged ? 0 : (p.default as number) ?? p.min ?? 0}
          aria-valuetext={unchanged?.reading(num)}
          disabled={disabled}
          onChange={(e) => onChange(p.type === 'integer' ? Math.round(Number(e.target.value)) : Number(e.target.value))}
        />
      )
      return (
        <Field
          // the two-way slider reads between its ends, so its name stays plain text with the info icon after it
          label={
            unchanged ? (
              label
            ) : (
              <span className="row-between">
                {label}
                <span className="mono">{Number.isFinite(num) ? `${num}${unit ? ' ' + unit : ''}` : 'auto'}</span>
              </span>
            )
          }
          term={term}
          hint={hintNode}
        >
          <div className="slider-row">
            {hasRange && !unchanged && range}
            {hasRange && unchanged && (
              <span className="slider-with-ends">
                {range}
                <span className="slider-ends muted small">
                  <span>{unchanged.low}</span>
                  <strong className="slider-value">{unchanged.reading(num)}</strong>
                  <span>{unchanged.high}</span>
                </span>
              </span>
            )}
            <input
              type="number"
              className="num"
              min={p.min}
              max={p.max}
              step={step}
              placeholder={unchanged ? '0' : 'auto'}
              value={Number.isFinite(num) ? num : ''}
              disabled={disabled}
              onChange={(e) => onChange(e.target.value === '' ? null : Number(e.target.value))}
            />
          </div>
        </Field>
      )
    }
    case 'boolean':
      if (AUTO_BOOLEANS[p.name]) {
        // an empty value means "decided for you": Automatic, never an unticked box
        return (
          <Field label={label} term={term} hint={hintNode}>
            <select value={value === true ? 'on' : value === false ? 'off' : ''} disabled={disabled} onChange={(e) => onChange(e.target.value === 'on' ? true : e.target.value === 'off' ? false : null)}>
              <option value="">{autoLabel(AUTO_BOOLEANS[p.name], category)}</option>
              <option value="on">On</option>
              <option value="off">Off</option>
            </select>
          </Field>
        )
      }
      return (
        <Field label={label} inline term={term} hint={hintNode}>
          <input type="checkbox" checked={!!value} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
        </Field>
      )
    case 'select':
      return (
        <Field label={label} term={term} hint={hintNode}>
          <select value={String(value ?? '')} disabled={disabled} onChange={(e) => onChange(e.target.value === '' ? null : coerceOption(p, e.target.value))}>
            {(value === null || value === undefined) && <option value="">automatic</option>}
            {(p.options ?? []).map((o) => (
              <option key={String(o)} value={String(o)}>
                {optionLabel(p, o)}
              </option>
            ))}
          </select>
        </Field>
      )
    case 'multiselect': {
      const arr = Array.isArray(value) ? (value as unknown[]).map(String) : []
      return (
        <Field label={label} term={term} hint={hintNode}>
          <div className="check-row">
            {(p.options ?? []).map((o) => (
              <label key={String(o)} className="check-item">
                <input
                  type="checkbox"
                  checked={arr.includes(String(o))}
                  disabled={disabled}
                  onChange={(e) => {
                    const next = e.target.checked ? [...arr, String(o)] : arr.filter((x) => x !== String(o))
                    onChange((p.options ?? []).filter((x) => next.includes(String(x))))
                  }}
                />
                {optionLabel(p, o)}
              </label>
            ))}
          </div>
        </Field>
      )
    }
    default:
      return (
        <Field label={label} term={term} hint={hintNode}>
          <input value={Array.isArray(value) ? value.join(', ') : String(value ?? '')} placeholder={p.default === null ? 'automatic' : undefined} disabled={disabled} onChange={(e) => onChange(e.target.value)} />
        </Field>
      )
  }
}

function coerceOption(p: AdjustParam, raw: string): unknown {
  const match = (p.options ?? []).find((o) => String(o) === raw)
  return match !== undefined ? match : raw
}

// What the chosen way of turning the views means for this asset, under the choice.
function turnMethodHint(method: TurnMethod): string {
  if (method === 'sheet') return 'Draws all five sides in one picture so the clothes match. It looks more photographic, so it suits the Photoreal look best. Redrawing one side later uses the standard way.'
  if (method === 'shadow_free') return 'Turns the camera around your picture on a clean white background, with no shadows. Colours match the picture a little less closely.'
  return 'Draws one side at a time and keeps your look. Works for everything.'
}
