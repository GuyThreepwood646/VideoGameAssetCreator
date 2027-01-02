// Typed client for the VGAC backend contract (docs/API.md).

export const STAGES = ['concept', 'turnaround', 'mesh', 'prep', 'rig', 'export'] as const
export type StageId = (typeof STAGES)[number]

export const TURNAROUND_VIEWS = ['front', 'left', 'back', 'right', 'quarter', 'quarter2', 'top'] as const

// Seconds each stage usually takes, used only until GET /api/stages (estimate_seconds) has loaded or when it is
// unreachable. The backend's guidance.STAGE_GUIDE is the source; these are its numbers (measured, STATUS.md).
export const STAGE_ESTIMATE_FALLBACK: Record<StageId, number> = { concept: 25, turnaround: 180, mesh: 200, prep: 100, rig: 90, export: 120 }

// Seconds a stage usually takes: estimate_seconds from GET /api/stages, else the fallback above.
export function stageEstimateSeconds(stage: StageId, info?: Pick<StageInfo, 'estimate_seconds'> | null): number {
  const s = info?.estimate_seconds
  return typeof s === 'number' && s > 0 ? s : STAGE_ESTIMATE_FALLBACK[stage]
}

// The concept models as of this build. The backend's data/models.yaml is the source and GET /api/models serves it
// (api.models()); this list is the fallback for the pickers and the mock.
export const STYLE_MODELS = ['zturbo', 'zbase', 'klein', 'anima', 'chroma'] as const
export type StyleModel = (typeof STYLE_MODELS)[number]

// One concept model (GET /api/models), from the backend's data/models.yaml.
export type CreditEntry = {
  name: string; does: string; author: string; licence: string; link: string
  attribution_required: boolean; in_your_assets: boolean; note: string; confirmed: 'lookup' | 'records' | 'not confirmed'
}
export type CreditsAnswer = {
  summary: {
    not_legal_advice: string
    game_credit: { title: string; points: string[] }
    passing_on: { title: string; points: string[] }
    before_sharing: { title: string; points: string[] }
  }
  groups: { id: string; title: string; intro: string; entries: CreditEntry[] }[]
}
export type ModelInfo = {
  id: string
  label: string
  description: string
  name?: string
  licence: string
  version?: string
  default_steps: number | null
  negative?: boolean
}

export const PLATFORMS = ['mobile_low', 'pc_mid', 'high', 'max_detail'] as const
export type PlatformId = (typeof PLATFORMS)[number]

// A project rule (style_lock.rules): for all assets ("all") or one asset category id; `add` joins the picture prompt,
// `avoid` the negative prompt (only for picture models that take one, models.yaml negative).
export type StyleRule = { scope: string; add: string; avoid: string }

export type StyleLock = {
  prompt_block: string
  model: StyleModel
  loras: string[]
  palette: string[]
  negative: string
  rules?: StyleRule[]
  // The ready-made look this lock was filled from (GET /api/style-presets id), if any.
  preset?: string | null
  // A custom look (no preset) takes its pipeline settings from this look; the project's look by default.
  based_on?: string | null
}

// A ready-made look (GET /api/style-presets): fills the project's style lock and
// names the asset style (style_preset) new assets in the project default to.
export type LookPreset = {
  id: string
  label: string
  description: string
  style_preset: string
  style_lock: StyleLock
  example_prompt?: string
}

// Autopilot: runs every stage once from the first stage without a kept result,
// keeps results that pass, and pauses only where something needs a person.
export type AutopilotStatus = 'idle' | 'running' | 'paused' | 'done' | 'error'
export type StopOn = 'block' | 'warn' | 'never'

export type AutopilotState = {
  status: AutopilotStatus
  stage: StageId | string | null
  job_id: string | null
  version_id: string | null
  reason: string | null
  stop_on: StopOn | string
  until_stage: StageId | string
  started_at?: string | null
  updated_at?: string | null
  stages_done: string[]
  // The person pressed Stop: the card shows Resume, which carries on from the same step.
  stopped_by_user?: boolean
}

export type AutopilotBody = {
  until_stage?: StageId
  stop_on?: StopOn
  // Proposed addition (see README): run this stage once more with these params
  // (an adjust of its kept version) before continuing. Used by "Fix and continue".
  fix?: { stage: StageId; params: Record<string, unknown>; op?: 'refine'; instruction?: string }
  // Go back to this step: it is made again (built on what is kept before it) and every step after it is
  // rebuilt. The old results stay in the history, set aside.
  from_stage?: StageId
  // Settings chosen for a step's first build; Autopilot uses them when it starts that step afresh.
  stage_params?: Partial<Record<StageId, Record<string, unknown>>>
}

// Where and how assets land in the project's Unity project: the folder under Assets, subfolders by project folder and by
// asset type, and the preview scene.
export type UnitySettings = {
  folder: string
  by_type: boolean
  by_folder: boolean
  preview_scene: boolean
  import_format?: 'fbx' | 'glb_gltfast'
}

// A folder inside a project (PL-195): one level deep, made, renamed and deleted by the person. asset_count counts the
// assets in it; deleting a folder keeps its assets (they go back to no folder).
export type ProjectFolder = {
  id: string
  project_id: string
  name: string
  asset_count: number
}

export type Project = {
  id: string
  name: string
  created_at: string
  style_lock: StyleLock
  platform_target: PlatformId
  // Decision D12: the Unity project every export is imported into (absolute folder), or null.
  unity_project_path?: string | null
  unity_settings?: UnitySettings
  // Summary for the Projects page (GET /api/projects only; absent on older backends): asset count, up to
  // four library paths of the newest assets' kept concept pictures, and the newest asset or version time.
  asset_count?: number
  covers?: string[]
  last_activity?: string
}

export type VersionStatus = 'queued' | 'running' | 'done' | 'error' | 'rejected'

// How the app can fix a failing check. A re-run fix names a stage and params; a tool fix (`ui`) opens an editor
// instead (2.5): the parts editor, or the front picker in prep. `label` is the button text (fix_label in the
// backend); without one the button reads "Fix automatically". `knob` is an optional Fine-tune setting to focus.
export interface DeclaredPart {
  name: string
  // Left out when creating an asset: the backend takes it from the name (lid: hinge, wheels: spin, drawer: slide).
  kind?: 'separate' | 'sway' | 'stiff' | 'hinge' | 'spin' | 'slide' | string
}

// A declared part on one version (WP-20): GET/PUT /api/versions/{vid}/parts. A location is three metres in the rig GLB's
// rest pose (y up), or null when no point is set.
// A stiff part takes a list of points (locations); a sway part takes one (location). A moving part (hinge, spin, slide,
// WP-29) takes points like a stiff part, plus its hinge side, whether the model shows it open, its opening angle in
// degrees (hinge) and how far it slides out as a share of its depth (slide).
export type HingeSide = 'auto' | 'back' | 'front' | 'left' | 'right' | 'top' | 'bottom'
export type PlacedPart = {
  name: string
  kind: string
  location: number[] | null
  locations?: number[][]
  side?: HingeSide
  open_at_rest?: boolean
  angle?: number
  distance?: number
}
// hover: the Hover settings this version runs with (its own, else the asset's), null when none is set.
export type HoverValues = { bob_x: number; bob_y: number; bob_z: number; tilt: number; circle: boolean; speed?: number }
export type VersionParts = { version_id: string; category: string; parts: PlacedPart[]; placed: PlacedPart[]; applies_to_rig: boolean; hover?: HoverValues | null }
// The suggested worn item on a rig version (WP-69 follow-up, item_suggest.py): what the rig page reads. `state` is null
// when nothing is to be shown; `installed` false means the finder is not set up (the page says nothing then).
export type SuggestedItem = { type: string; label: string }
export type ItemSuggestionState = {
  state: 'queued' | 'running' | 'done' | 'failed' | 'dismissed' | 'kept' | 'none'
  item?: string
  label?: string
  phrase?: string
  vertices?: number
  share?: number
  large?: boolean
  found?: boolean
  points?: number[][]
  reason?: string
  job_id?: string
}
export type SuggestionAnswer = { version_id: string; installed: boolean; eligible: SuggestedItem[]; state: ItemSuggestionState | null }
export type PosePreviewState = { state: 'none' | 'queued' | 'running' | 'done' | 'failed'; reason?: string; settings?: Record<string, unknown>; picture?: boolean }
export type PosePreviewAnswer = { version_id: string; state: PosePreviewState }

export type FixTool = 'parts_editor' | 'front_picker' | 'hair_picker'
// op "refine": run the refine on the version the check is on with `instruction` ("Redraw it ready for 3D").
export type CheckFix = { stage?: string; params?: Record<string, unknown>; label?: string; ui?: FixTool | string; knob?: string; op?: 'refine' | 'upscale'; instruction?: string }

// A quality check. The backend sends {id, name, passed, ok, value, limit, message}
// and may add help (plain sentence), fix (how the app can fix it) and severity.
export type CheckTier = 'likely' | 'look' | 'advice'
export type CheckTiers = { tiers: { id: CheckTier; label: string }[]; table: Record<string, CheckTier>; default: CheckTier; near_miss: number }

export type Check = {
  name: string
  id?: string
  passed?: boolean
  ok?: boolean
  value?: unknown
  limit?: unknown
  message?: string
  help?: string
  fix?: CheckFix | null
  // The Fix button's words when the backend puts them on the check rather than on fix.label.
  fix_label?: string
  // What a person can do about a failure, in plain words (backend fixnotes): a "Try again" button says it only runs the
  // step again; a check with no button says what to do in the app or the one step outside it. fix_kind is one of
  // rerun, by_hand, outside, legacy.
  fix_note?: string
  fix_kind?: 'rerun' | 'by_hand' | 'outside' | 'legacy'
  // Set on the first picture's checks that one redraw can fix together with others (backend data/fixes.yaml).
  fix_snippet?: string
  severity?: 'block' | 'warn'
  // How much a failed check matters (backend check_tiers.py, the one table); only on a failed check. near_miss: a measured value within 5 percent of its limit, always advice.
  tier?: CheckTier
  near_miss?: boolean
  // The plain one-line headline of the check kind (backend check_headlines.py); the numbers are under Why.
  headline?: string
  // Extra values the sentence was filled from (axis_word, missing, effect, ...).
  vars?: Record<string, unknown>
}

// One line of the finish card's "What you get" list (metrics.finish_lines on the export version, 2.4).
// `check` names a check whose Fix button a warn line shows; without it the line's id is tried.
export type FinishLine = { id: string; text: string; state: 'ok' | 'warn'; term?: string; check?: string }

// Everything a version ran with: what the person set, then what the step worked out (backend redo.used).
export function settingsOf(v: { params?: Record<string, unknown>; resolved?: Record<string, unknown> | null }): Record<string, unknown> {
  return { ...(v.params ?? {}), ...(v.resolved ?? {}) }
}
export type Version = {
  id: string
  asset_id: string
  stage: StageId
  parent_version_id: string | null
  status: VersionStatus
  // What the person set, and records of the request (source, instruction). Read what a version ran with via settingsOf.
  params: Record<string, unknown>
  // What the step worked out; null or absent for a version made before the two were kept apart.
  resolved?: Record<string, unknown> | null
  files: Record<string, string>
  metrics: Record<string, unknown>
  job_id: string | null
  error: string | null
  created_at: string
  // When the job that made this version started and finished (null when unknown): the version line shows the time taken.
  started_at?: string | null
  finished_at?: string | null
  selected: boolean
  // Stopped by the person (the Stop button). Resume puts it back in the queue with the same settings.
  stopped?: boolean
}

// "How big is it?": the person's own answer (backend vgac/asset_size.py); a building answers on the grid.
export type AssetSize = { size_m?: number; axis?: string; grid_footprint?: string; grid_height?: number }
// What the app takes the size to be from the description alone, and why (GET /api/size-reading).
export type SizeReading = { size_m: number; axis: string; word: string; source: 'description' | 'object' | 'category'; because: string }
export type Asset = {
  size?: AssetSize | null
  id: string
  project_id: string
  name: string
  category: string
  style_preset: string
  platform_target: PlatformId
  prompt: string
  // Declared parts: a name and what it is for (separate: a piece that moves or swaps; sway: a hanging part, humanoids).
  parts: DeclaredPart[]
  created_at: string
  // The painter chosen on the creation form; the default for concept runs.
  concept_model?: string | null
  // Variants: an asset derived from another with a change in the prompt.
  base_asset_id?: string | null
  variant_change?: string | null
  // Autopilot state, when the backend has the feature (null when idle).
  autopilot?: AutopilotState | null
  // Items: on an item, what it is and whose; on a character, the items set aside and attached.
  held_item?: HeldItem | null
  equipment?: Equipment | null
  // Hair from the library: the choice and the pick (absent or null: the hair is built with the 3D model, as before).
  hair?: HairChoice | null
  // "The face matters" (true unless turned off): off skips the face detail pass in step 4 (a hidden or very simple face).
  face_matters?: boolean
  // "Make it move" (the rig step): false skips it, so the clean-up leads straight to Hand off. Absent counts as on.
  make_it_move?: boolean
  // How many views step 2 draws: "all_sides" (default), "front_back" (2 views), or "single" (skips step 2).
  build_views?: 'all_sides' | 'front_back' | 'single'
  // Hover: sliders bob_x, bob_y, bob_z (up) and tilt, each 0 to 1, circle, and speed 0 to 1 (0.5 when absent); null or absent, or every slider 0, is off. Any on turns Make it move on.
  hover?: HoverValues | null
  // "How does it move?" (vehicles): the answer, else what the description says; movement_set says which.
  movement?: string[]
  movement_set?: boolean
  // "Show on the project tile" (true unless turned off): off keeps this asset's picture off the project's cover.
  show_on_project?: boolean
  // The project folder the asset is in (PL-195); null or absent is no folder.
  folder_id?: string | null
  // What the character is made of (step 1 tick boxes): the answer in force, and whether the person has given it. The
  // clean-up reads these instead of guessing from the description.
  wears_armour?: boolean
  body_is_metal?: boolean
  wears_armour_set?: boolean
  body_is_metal_set?: boolean
  // What the person's own picture shows and what should be added or different (backend partial.py), as applied last;
  // null or absent: today's route (the picture used as it is, or combined with feature photos).
  build?: PictureBuild | null
  selected: Partial<Record<StageId, string>>
  stages: Partial<Record<StageId, Version[]>>
}

// The asset list may or may not carry the stage versions; the UI copes with both.
export type AssetSummary = Omit<Asset, 'stages'> & { stages?: Asset['stages'] }

export type JobStatus = 'queued' | 'running' | 'done' | 'error' | 'cancelled'

export type Job = {
  id: string
  instance: 'a' | 'b' | 'host'
  kind: string
  asset_id: string | null
  version_id: string | null
  status: JobStatus
  progress: number
  message: string
  created_at: string
  started_at: string | null
  finished_at: string | null
  error: string | null
  // What a job that makes no version hands back (style from a picture); null otherwise.
  result?: StyleResult | null
}

// Start from your own images (docs/API.md "your own pictures"). Pictures travel as data: URLs in JSON.
export type Swatch = { hex: string; share: number }
export type PaletteResult = { palette: string[]; swatches: Swatch[]; background: string | null; pixels: number }
// GET/POST/DELETE /api/assets/{aid}/face-closeup: image is a library path (null when none was added).
export type FaceCloseup = { image: string | null; updated: number | null; size?: [number, number]; origin?: 'upload' | 'form' }
// Mark the body (step 2): GET/PUT /api/versions/{id}/marks, POST .../marks/remove and /reset, PUT .../marks/state. Positions are pixels of
// the cut-out picture of that view (x right, y down); joint names are the person's own left and right (on the back their
// left is on the picture's left). A mark the app could not see on a picture other than the front has x and y null (seen
// false); placeholders gives where to put it when the person places it. state: sure (the app is confident), check (please
// check), edited (you moved or checked them).
export type MarkView = 'front' | 'quarter' | 'quarter2' | 'left' | 'right' | 'back'
export type Mark = { x: number | null; y: number | null; source: 'app' | 'you'; sure: boolean | null; guessed: boolean; stale: boolean; seen: boolean; removed: boolean }
// A mark the person took off, and the version they did it on.
export type RemovedMark = { view: MarkView; joint: string; by: string }
export type MarkAsk = { view: MarkView; joint: string | null; name: string | null; why: string[]; guessed: boolean; words: string }
export type BodyMarks = {
  version_id: string
  // The marks' revision, and the one a change started from (null on a read).
  rev: string
  rev_from: string | null
  // What the person did to the marks, in words; empty when the app's stand.
  done: string
  removed: RemovedMark[]
  state: 'sure' | 'check' | 'edited'
  pictures: Partial<Record<MarkView, { path: string | null; size: [number, number]; found: boolean }>>
  marks: Partial<Record<MarkView, Record<string, Mark>>>
  automatic: Partial<Record<MarkView, Record<string, { x: number | null; y: number | null }>>>
  placeholders: Partial<Record<MarkView, Record<string, { x: number; y: number }>>>
  to_check: MarkAsk[]
  stale: { view: MarkView; joint: string; name: string }[]
  tests: Record<string, boolean>
  hands: Partial<Record<MarkView, Record<'left' | 'right', { found: boolean; score?: number }>>>
  names: Record<string, string>
  required: string[]
  accepted: boolean
  stop: boolean
}
export type MarkMove = { view: MarkView; joint: string; x: number; y: number }

export type StyleResult = { description: string; words: number; palette: string[]; swatches: Swatch[]; model: string; applied: boolean }
export type StyleFromImage = PaletteResult & { job: Job | null; needs_review_engine: boolean; message?: string }

export type Category = {
  id: string
  label: string
  // The app's plain word for this kind of asset ("character", "prop"; backend reference.CATEGORY_NOUNS).
  noun?: string
  // The heading it sits under in the picker (backend reference.CATEGORY_GROUPS).
  group?: string
  rig_engine: string
  symmetric: boolean
  pose_block: string
  size_m: number
  parts_default: string[]
  budgets: Record<string, { triangles: number; texture: number }>
  // Null when the category file leaves them out.
  views?: string[] | null
  lod_ratios?: number[] | null
  topology?: 'quad' | 'triangle' | 'none' | string | null
  input_view_default?: 'concept' | 'front' | 'quarter' | string | null
  // Stages this category does not have (material: turnaround). Runs build on the stage before them.
  skips?: string[]
  // Whether a new asset of this category gets Make it move (the rig step) on; false for a solid object or building.
  moves_by_default?: boolean
  // How size_m is measured (3.2): height is the Y extent, horizontal the larger of X and Z, longest the largest of
  // all three; grid means the grid sets it (environment). With the question and hint the size knob shows.
  size_axis?: 'height' | 'horizontal' | 'longest' | 'grid' | string | null
  size_label?: string | null
  size_hint?: string | null
  // "tall", "long" or "across".
  size_word?: string | null
  // Whether Automatic evens out the light in the finished colours for this kind of asset (category key even_finish).
  even_finish?: boolean
  // The looks in which a picture of part of it is drawn whole (part), a whole picture is changed as asked (change), and
  // a drawing is finished (drawing), with the chips of "What should be added or different?". Null: none of it.
  complete?: { part: string[]; change: string[]; drawing: string[]; chips: { label: string; text: string }[] } | null
}

export type StylePreset = { id: string; label: string; model: string; prompt_block: string }

export type Platform = {
  id: string
  label: string
  // 0 means no triangle limit (unlimited: true, Max detail).
  triangles_character: number
  triangles_prop: number
  texture: number
  unlimited?: boolean
}

// One entry of a stage's adjust_schema. "JSON-schema-like list of params with
// type/min/max/default": the UI accepts a few aliases (key/id for name, enum for options).
export type AdjustParam = {
  name: string
  label?: string
  type: 'number' | 'integer' | 'boolean' | 'select' | 'multiselect' | 'string' | 'addons' | 'edit_addons'
  // type 'addons' (concept): every concept add-on the app knows. The value is {id: off | subtle | normal | strong}.
  catalog?: AddonEntry[]
  min?: number
  max?: number
  step?: number
  default?: unknown
  options?: (string | number)[]
  description?: string
  help?: HelpText
  simple?: boolean
  // A named group of settings shown together under one heading (WP-76: Resting pose).
  group?: string
  // Plain words for select and multiselect values ({value: label}); help.ts OPTION_LABELS is the fallback.
  option_labels?: Record<string, string>
  // The categories this knob applies to; absent means every category (2.3).
  categories?: string[]
  // A select whose choices depend on the kind of asset (turnaround turn_method): {category: the options offered}.
  options_by_category?: Record<string, (string | number)[]>
  // A one-line hint shown under the control, when the backend has one.
  hint?: string
  // Per-category settings of a knob (prep size_m, 3.2): the axis it measures, its default, the axis word and the
  // question and hint the control shows. Without a categories list the knob applies to the categories listed here.
  by_category?: Record<string, { axis?: 'height' | 'horizontal' | 'longest' | string; default?: number; word?: 'tall' | 'long' | 'across' | string; label?: string; hint?: string }>
  // Per-platform defaults of a switch (platforms.yaml `defaults`, Max detail turns surface_calm on).
  by_platform?: Record<string, { default?: boolean }>
}

export type HelpText = { meaning?: string; why?: string; technical?: string }

export type StageInfo = {
  id: StageId
  label: string
  adjust_schema: AdjustParam[]
  plain_name?: string
  plain_verb?: string
  technical_short?: string
  help?: HelpText
  estimate_seconds?: number
  // "history" when the time rests on runs on this machine, "default" when it is only the stated figure.
  estimate_basis?: 'history' | 'default'
  // Set when the time with both cards and with one differ by 30 percent: "about 5 minutes with both cards, about 17 minutes with one".
  estimate_note?: string
}

export type Suggestion = {
  model: string
  model_label: string
  reason: string
  budgets: { triangles: number; texture: number }
  estimates: Record<string, number>
  estimate_basis?: Record<string, 'history' | 'default'>
  total_minutes?: number
  platform_label?: string
  category_label?: string
  // The recipe's plain sentence ("Pixel-art character: small crisp textures ..."), when the backend has recipes.
  recipe_plain?: string
  recipe_notes?: string[]
}

// Recipes (GET /api/recipe, backend reference.recipe_public): how the chosen look carries through every step.
export type StrengthName = 'subtle' | 'normal' | 'strong'
export type AddonChoice = 'off' | StrengthName
// How the turnaround's views are drawn (backend stages/turnaround.py TURN_METHODS).
export type TurnMethod = 'standard' | 'sheet' | 'shadow_free'

export type AddonEntry = {
  id: string
  label: string
  help: HelpText
  stage: 'concept' | 'turnaround' | 'edit'
  // Picture-edit LoRAs (GET /api/my-addons): what the file was made for and the warning for a plain Qwen-Image one.
  made_for?: MadeFor
  warning?: string
  base_models: string[]
  strengths: Record<StrengthName, number>
  default_strength: StrengthName
  required: boolean
  trigger: string
  licence: string
  source: string
  // Turnaround only: the way of turning the views that loads it (turn_method); absent means every way.
  turn_method?: TurnMethod | null
  // Only on GET /api/recipe addon_entries: whether the recipe switches it on, and at which step.
  on?: boolean
  strength?: StrengthName
  // True for the person's own add-ons (GET /api/my-addons), which also carry the file name ComfyUI lists them under.
  mine?: boolean
  file_name?: string
  added_at?: string
  // Your own add-ons only: how the file is kept (see AddonPlacement).
  placement?: AddonPlacement
  // Your own add-ons only: the kinds of assets and step settings it starts on in (backend lora_defaults.py).
  start_on?: StartOn
}

// Which kinds of assets (category ids) and step settings one of your LoRAs starts on in (PUT /api/my-addons/{id}/start-on).
export type StartOn = { categories: string[]; uses: string[] }

// How one of your LoRA files is kept: 'in_place' (used where it is, in one of your LoRA folders). `note` is the plain sentence to
// show, and says when the file is gone.
export type AddonPlacement = { mode: 'in_place' | ''; note: string; source: string; source_missing: boolean; file_missing: boolean }

// Your own add-ons (backend user_addons.py, docs/API.md "your own LoRAs").
export type MyAddonsListing = {
  addons: AddonEntry[]
  // The picture-edit model a LoRA can be made for (user_addons.listing: edit_models).
  edit_models?: { id: string; label: string }[]
  // The LoRA folders the person linked (lora_folders.py), each with its state.
  folders: LoraFolderState[]
  strengths: Record<StrengthName, number>
  painters: { id: string; label: string }[]
}
// What the short form can start with, read from the file's header (never its data).
export type AddonPrefill = { label: string; base_models: string[]; trigger: string; family: string; painter_note: string; made_for?: MadeFor | ''; warning?: string }
// A LoRA file in one of the person's LoRA folders that is not set up yet (GET /api/my-addons/available).
export type AvailableAddon = { folder: string; file_name: string; path: string; bytes: number; prefill?: AddonPrefill; error?: string }
// Set up a LoRA from one of the folders: the name ComfyUI lists it under, and that folder (as the list gives it).
export type MyAddonIn = { file_name: string; folder: string; label: string; base_models: string[]; trigger?: string; default_strength?: StrengthName; source?: string; made_for?: MadeFor | '' }
export type MyAddonChange = Omit<MyAddonIn, 'file_name' | 'folder'>
export type RemovedAddon = { removed: string; file_name: string; file_kept: boolean; file_removed: boolean; mode: string; message: string }

// The person's LoRA folders (backend lora_folders.py): each folder's state, and what to do about ComfyUI after a change.
export type LoraFolderState = { path: string; exists: boolean; readable: boolean; lora_files: number; problem: string }
export type LoraRestartNote = { card: string; state: 'restart' | 'starts_later' | 'not_app' | 'external'; text: string }
// The app on the owner's phone over NordVPN Meshnet (backend phone.py). `found`: this PC's Meshnet addresses now.
export type PhoneState = {
  on: boolean
  address: string | null
  phone_ip: string | null
  port: number
  found: { address: string; adapter: string }[]
  listening: boolean
  error: string | null
  url: string | null
  firewall_command: string | null
  remove_command: string
  from_phone: boolean
}
// Files on this PC for the phone's upload boxes (backend pc_files.py): the person's Desktop, Downloads, Documents and Pictures.
export type PcFolder = { name: string; path: string }
export type PcFile = { name: string; path: string; bytes: number; modified: number }
export type PcListing = { roots?: PcFolder[]; path?: string; name?: string; parent?: string | null; folders?: PcFolder[]; files?: PcFile[]; more?: boolean }
export type LoraFolders = { folders: LoraFolderState[]; max_folders: number; restart: LoraRestartNote[]; restart_cards: string[]; note: string; message?: string; added?: string; removed?: string }

// Your LoRAs for the picture-edit uses (picture_loras.py). Each use has its own choice; a LoRA is for picture edits when its stage is edit.
export type EditChoice = 'off' | 'subtle' | 'normal' | 'strong'
// What a picture-edit LoRA was made for (user_addons.MADE_FOR_EDIT / MADE_FOR_PLAIN). Plain also covers "not sure".
export type MadeFor = 'qwen_image_edit' | 'qwen_image'
export type EditLora = { id: string; label: string; stage?: string; warning?: string; mine?: boolean; file_name?: string; made_for?: string; default_strength?: StrengthName; start_on?: StartOn }
export type EditListing = { addons: EditLora[]; edit_models?: { id: string; label: string }[] }
export type Recipe = {
  id: string
  style: string
  category: string
  platform: string
  plain: string
  concept: { model: string; steps: number | null; prompt_block: string; negative: string }
  addons: { id: string; strength: StrengthName }[]
  turnaround: { lora_strength: number; prompt_suffix: string }
  mesh: {
    triangle_scale: number
    triangle_floor: number
    triangles: number | null
    budget_triangles: number | null
    texture_cap: number | null
    texture: number | null
    budget_texture: number | null
    normal_map: boolean
  }
  surface: { shading: 'smooth' | 'flat'; delight: string; pbr_fix: boolean }
  addon_entries: AddonEntry[]
}

// metrics.unity_project_import on an export version. "sent": the project was open, so the files wait in the project
// for the open Editor to import them; "imported" or "failed" once it has. Older exports have only ok and error.
export type UnityHandoffState = 'sent' | 'imported' | 'failed'
export type UnityProjectImport = {
  ok?: boolean | null
  state?: UnityHandoffState
  project?: string
  request_id?: string
  folder?: string
  prefab?: string
  error?: string
  note?: string
}

// Thumbs up or down on a finished version (POST /api/versions/{vid}/feedback),
// stored in metrics.feedback. It only records which results the person liked.
export type Thumbs = 'up' | 'down' | null
export type Feedback = { thumbs: Thumbs; note?: string | null; at?: string | null }
export type FeedbackBody = { thumbs: Thumbs; note?: string }

export function versionFeedback(v: Pick<Version, 'metrics'>): Feedback | null {
  const f = v.metrics?.feedback
  if (!f || typeof f !== 'object') return null
  const fb = f as { thumbs?: unknown; note?: unknown; at?: unknown }
  const thumbs = fb.thumbs === 'up' || fb.thumbs === 'down' ? fb.thumbs : null
  return { thumbs, note: typeof fb.note === 'string' ? fb.note : null, at: typeof fb.at === 'string' ? fb.at : null }
}

// One finished asset in the gallery (GET /api/gallery): every asset with a
// finished export version, newest first. Paths are library-relative.
export type GalleryItem = {
  asset_id: string
  asset_name: string
  project_id: string
  project_name: string
  category: string
  style_preset: string
  platform_target: PlatformId | string
  created_at: string
  finished_at: string | null
  export_version_id?: string
  thumbnail: string | null
  preview: string | null
  delivered_to: string | null
  fbx: string | null
  glb: string | null
}

export type ServerEvent =
  | { type: 'job'; job: Job }
  | { type: 'version'; version: Version }
  | { type: 'autopilot'; asset_id: string; autopilot: AutopilotState }
  | { type: 'gpus'; gpus: Gpu[] }

// Graphics cards (GET /api/gpus). A card turned off hands its work to the other card; a step only it can do waits.
// Kinds of work a card may do (Advanced): pictures = concept, turnaround and material steps; model = mesh;
// rigging = rig; review = the local judge.
export const GPU_KINDS = ['pictures', 'model', 'rigging', 'review'] as const
export type GpuKind = (typeof GPU_KINDS)[number]
export type GpuCurrentJob = {
  id: string
  kind: string
  stage: string
  op: string
  material: boolean
  asset_id: string | null
  asset_name: string | null
  progress: number
  message: string
}
export type Gpu = {
  instance: string
  gpu: string
  url: string
  enabled: boolean
  reachable: boolean
  vram_total_mb?: number | null
  vram_free_mb?: number | null
  // Where the figures come from and the card's used memory (see HealthMemory): the panel shows used_gb when the
  // source is "card", so it agrees with the Checks list.
  memory?: HealthMemory
  current_job_id: string | null
  current_job?: GpuCurrentJob | null
  // Something other than the app is using the card now (the driver's view of the whole card).
  busy_outside?: boolean
  queued: number
  // No working NVIDIA card on this computer, so this card's steps cannot run.
  no_card?: boolean
  can_run: string[]
  note: string
  allowed_kinds: GpuKind[]
  possible_kinds: GpuKind[]
  effective_kinds: GpuKind[]
  kind_notes: Partial<Record<GpuKind, string>>
  free_after_job: boolean
  // Keep the picture models in memory between graphs (the engine starts with --cache-ram). Applies when the app next
  // starts this engine. keep_loaded_how: "app" (the app starts it that way), "unsupported" (its ComfyUI has no such
  // flag) or "none" (the app cannot start it). keep_loaded_flag: what to add to the launch arguments of an engine you
  // start yourself (ComfyUI Desktop). keep_loaded_applied: the running engine has it (null: not known).
  keep_loaded?: boolean
  keep_loaded_how?: 'app' | 'unsupported' | 'none'
  keep_loaded_flag?: string
  keep_loaded_applied?: boolean | null
  // The card's ComfyUI: started by itself with the app and when a step needs it (when can_start), stopped only if the app started it
  // (owned). "off" when the card is turned off in the app.
  state?: GpuEngineState
  owned?: boolean
  can_start?: boolean
  // Shut down an engine the app started after this many minutes without work; 0 = never.
  stop_when_idle_minutes?: number
  last_error?: string
  // True when the card's ComfyUI was found at another address than the configured one (config discover).
  found_by_card?: boolean
  // A plain setup problem, for example another ComfyUI on the other card holding this card's port.
  setup_problem?: string
  // The default card: new work goes here first for every step it can run (PUT /api/gpus).
  is_default?: boolean
  // Shared by every card: a card with nothing to do takes waiting work from a busy card it can run.
  share_when_busy?: boolean
}

// GET /api/setup: "Is everything ready?" (backend/vgac/preflight.py).
// 'optional': an extra the app works without (never a fault); the item may carry an offer that opens a guided panel.
export type SetupState = 'ok' | 'warn' | 'fail' | 'unknown' | 'optional'
export type SetupGroup = 'tools' | 'engines' | 'models' | 'storage'
export type SetupItem = {
  id: string
  group: SetupGroup
  label: string
  state: SetupState
  detail: string
  fix: string
  needed_for: string[]
  technical: string
  // Optional extras (vgac/packs.py kit id): `kit` is set whenever the item has a guided panel; `offer` only while it is missing.
  kit?: string
  offer?: { kit: string; button: string }
  // The setting that fixes this item (a key of PUT /api/setup/settings), or '' when it is not one the person can give.
  setting?: string
  // A model or LoRA row: the entry of the download list it is (for "Set model location") and which file is in use.
  spec_id?: string
  can_choose?: boolean
  in_use?: { kind: 'app' | 'renamed' | 'own' | 'earlier'; path?: string }
}
// What the app has and lacks on a machine that may be new (backend/vgac/firstrun.py).
export type FirstRunItem = { id: string; label: string; detail: string; fix: string; setting: string; needed_for: string[] }
// The test character, read from its asset: "Ready" on the setup card means it ran to the end.
export type TestCharacter = { state: 'not_run' | 'running' | 'passed' | 'failed'; asset_id?: string; stage: string | null; reason: string | null; passed: boolean | null }
export type FirstRun = {
  state: 'settings_problem' | 'not_set_up' | 'partly_set_up' | 'ready'
  fresh: boolean
  settings_problem: string
  missing: FirstRunItem[]
  optional: FirstRunItem[]
  configured: { id: string; label: string }[]
  unchecked: number
  steps: { stage: string; plain: string; can_run: boolean; missing: string[]; message: string }[]
  // Settings saved that the running app uses only after it restarts.
  restart_needed: string[]
  test_character?: TestCharacter
}
export type SetupReport = {
  summary: { ok: boolean; fails: number; warns: number; unknown: number; affected: string[] }
  items: SetupItem[]
  groups: { id: SetupGroup; label: string }[]
  checked_at: string
  first_run?: FirstRun
  // Said first when no working NVIDIA card is found; '' or absent when one is.
  no_card?: string
}
// PUT /api/setup/settings: one value checked and saved. `applies`: 'now', or 'next_start' (after the app restarts).
export type ToolCopy = { path: string; version: string; source: string; usable: boolean; tested: boolean; reason: string; best?: boolean }
export type ToolInstall = {
  state: 'idle' | 'working' | 'done' | 'failed' | 'stopped'
  text: string
  fraction: number
  bytes_done: number
  error: { code: string; message: string; fix: string } | null
}
export type BlenderTool = {
  current: string
  found: ToolCopy[]
  changed: { kind: string; from: string; to: string; tested: boolean; usable: boolean; message: string } | null
  offer: { available: boolean; version: string; from: string; page: string; steam_page: string; store_page: string; size_mb: number; licence: string; goes_to: string; needs_admin: boolean; unconfirmed: string }
  install: ToolInstall | null
}
export type UnityTool = {
  current: string
  found: ToolCopy[]
  guide: { hub_installed: boolean; download_page: string; terms_page: string; licence_line: string; wanted_version: string; loses_without: string; cannot_install: string; steps: string[] }
}

export type ComfyCopy = {
  id: string; kind: string; source: string; name: string; folder: string; version: string; python: string; has_trellis: boolean
  running: number[] | boolean | null; problems?: string[]
}
export type ComfyFind = {
  found: ComfyCopy[]
  answering: { port: number; devices: string[] }[]
  choices: { id: string; name: string; available: boolean; recommended: boolean; text: string }[]
  current: Record<string, { comfy_dir: string; cuda_device: number | null }>
}
export type HardwareCard = { index: number; name: string; short: string; memory_gb: number; bus: string }
export type HardwareLayout = {
  engines: { name: string; gpu: string; card: number | null; role: string }[]
  stage_instances: Record<string, string>; material_stage_instances: Record<string, string>
  judge_instance: string; instance_capabilities: Record<string, string[]>; min_free_ram_gb: number
}
export type HardwarePlan = {
  hardware: { cards: HardwareCard[]; ram_total_gb: number; ram_free_gb: number; other_cards: string[]; undriven_nvidia?: string[]; smi_problem: string }
  plan: {
    status: 'ok' | 'warn' | 'cannot'
    engines: { name: string; card: number; gpu: string; memory_gb: number; role: string; steps: string }[]
    min_free_ram_gb: number; messages: { level: 'info' | 'warn' | 'bad'; text: string }[]; explain: string[]; ignored: number[]
  }
  current: HardwareLayout | null; already: boolean; can_accept: boolean; problem: string
}
export type HardwareChoice = { use?: number[]; three_d?: number; min_free_ram_gb?: number }
export type ComfyCheck = { ok: boolean; problems: string[]; torch: string }
export type ComfyPacksReport = {
  packs: { id: string; name: string; present: boolean; outdated?: boolean; bone_fix?: '' | 'needed' | 'unknown'; requirements?: string[] }[]
  python: { checked: boolean; adds: { name: string; to: string }[]; changes: { name: string; from: string; to: string }[]; note: string }
}
export type ComfyInstallStep = { id: string; label: string; download_bytes: number; done: boolean }
export type ComfyInstallStatus = {
  state: 'idle' | 'working' | 'done' | 'failed' | 'stopped' | 'unfinished'
  step: string; text: string; error: { code: string; message: string; fix: string } | null; choice: string
  bytes_done: number; bytes_total: number; warnings: string[]
  engines: { name: string; card: number; gpu: string; port: number }[]; steps: ComfyInstallStep[]
}
export type ComfyInstallOffer = {
  version: string; goes_to: string; hosts: string[]; download_bytes: number; needs_bytes: number; licence: string
  needs_admin: boolean; ready: boolean; missing: string[]; status: ComfyInstallStatus; packs_outdated?: string[]
}

export type ModelItem = {
  id: string; name: string; size: number; gate: string; page: string; licence: string; publisher: boolean; note: string
  state: 'present' | 'missing' | 'differs' | 'checking'; path: string; reused: boolean; check: string; accepted: boolean
  source?: string // a link or copy the app made: the person's file it came from
  placed?: 'link' | 'copy'
  older?: string // missing here, but an earlier copy is there and the app uses it
  can_choose?: boolean // the person may point the app at a file of their own for this entry
  chosen?: boolean // the file at `path` is one the person pointed at
  yours?: boolean // ... and it is not the published file
  renamed?: boolean // the published file is here under another name (its checksum matched)
  covered?: boolean // not here, but an earlier copy stands in: the published file is optional
}
// A file the engine cannot read where it is: what can be done for it (POST /api/model-sets/choose answers this instead of refusing).
export type PlaceOptions = { can_link: boolean; same_drive: boolean; can_copy: boolean; size: number; free: number; target: string; add_folder: string; message: string }
// What a chosen folder holds of one set (nothing is saved by looking).
export type FolderScan = {
  folder: string
  found: { id: string; name: string; path: string; how: 'name' | 'size'; size_matches: boolean; problem: string; readable: boolean; can_link: boolean; already: boolean; ok: boolean }[]
  missing: { id: string; name: string }[]
}
export type ModelJob = { state: string; text: string; fraction: number; bytes_done: number; bytes_total: number; error: { code: string; message: string; fix: string } | null }
export type ModelSet = {
  id: string; name: string; what: string; required: boolean; gate: string; items: ModelItem[]; total: number; remaining: number
  need: number; free: number | null; enough_space: boolean; job: ModelJob | null; complete: boolean
  covered: number; covered_size: number // files an earlier copy stands in for (optional, not counted in `remaining`)
}
export type ModelSets = {
  sets: ModelSet[]
  gates: Record<string, { notice: string[]; phrase: string }>
  models_folder: string
  reads: string[]
  verify: { state: string; done: number; total: number; current: string }
  copying?: Record<string, { state: string; done: number; total: number; error: string }>
  test_character: TestCharacter
}

export type SettingChange = {
  key: string
  label: string
  changed: boolean
  from: string | number | null
  to: string | number | null
  applies: 'now' | 'next_start'
  message: string
  restart_needed: string[]
  missing: { id: string; message: string; setting: string }[]
}
export type GpuEngineState = 'running' | 'starting' | 'stopped' | 'failed' | 'off'
export type GpuPatch = { enabled?: boolean; allowed_kinds?: GpuKind[]; free_after_job?: boolean; keep_loaded?: boolean; stop_when_idle_minutes?: number }
// default_instance null: each step's usual card.
export type GpuSharingPatch = { default_instance?: string | null; share_when_busy?: boolean }

// again_of (Try again): start from the settings the person set on that version.
export type RunStageBody = { parent_version_id?: string; params?: Record<string, unknown>; count?: number; again_of?: string }
// reference_image (experimental): a data: URL the concept refine passes to the edit model as a second picture.
// `views` (Check all sides): several views redrawn together in one new version.
export type RefineBody = { instruction: string; view?: string; views?: string[]; mask_png?: string; params?: Record<string, unknown>; reference_image?: string; fix_for?: string[]; edit_addons?: Record<string, EditChoice> }
// POST /api/versions/{vid}/fix-plan: the one redraw instruction for the ticked failed checks. `dropped` are ticks that could not be joined.
export type FixPlan = { instruction: string | null; used: string[]; snippets: string[]; dropped: { check: string; reason: string; text: string }[]; words: number; max_changes: number }
export type DeleteResult = { ok: boolean; deleted: string }
// The 409 body of a delete while work is going on: which steps of which assets, and whether a stop is still under way.
export type BusyAsset = { asset_id: string; asset_name: string; category: string; steps: { stage: StageId | null; status: 'queued' | 'running' | 'autopilot' }[] }
export type RunResult = { job: Job; version: Version }
// The Shape tab (WP-26): the parameters sent to the server, the preview's cut start per arm, and the log a separated
// version carries (metrics.shape_log).
export type SoftSpot = {
  name: string
  kind: 'flesh' | 'hanging' | string
  at: [number, number, number]
  size: number
  softness?: number
  applied?: boolean
  reason?: string
}

export type ShapeBody = { operation: 'separate'; side: 'L' | 'R' | 'both'; gap: number; start: number }
export type ShapeArm = { shoulder: number[]; elbow: number[]; upper_arm_m: number; cut_start: number[]; axis: number[]; half_band_m: number; radius_m: number }
export type ShapePreview = { arms: Partial<Record<'L' | 'R', ShapeArm>>; messages: string[] }
export type ShapeLog = {
  operation: string
  parameters: { side: string; gap: number; start: number }
  rig_version: string
  engine: { ok: boolean; changed: boolean; cuts: number; skipped: string[]; open_edges: number | null; bad_edges: number | null; pieces: number | null; new_crossings: number | null; caps_placed: number }
  messages: string[]
}
// A step 1 picture drawn again from the person's own picture (POST /api/assets/{aid}/stages/concept/complete). build null: the
// picture used as it is. Every answer left out comes from the newest answers (the newest drawn version's mark).
export type CompleteBody = { image?: string; from_version?: string; build?: PictureBuild | null; movement?: string[]; wears_armour?: boolean; face_matters?: boolean; edit_addons?: Record<string, EditChoice> }

// A feature photo given with a new asset (backend vgac/compose.py): what the person's own picture is of.
export type FeatureRole = 'face' | 'body' | 'outfit' | 'other'
export type FeaturePhoto = { role: FeatureRole; image: string; note?: string; crop?: PersonBox; people_found?: number }
// A box in a picture's own pixels (people.py): the person the form suggests, or the box the person set.
export type PersonBox = { x: number; y: number; w: number; h: number }
// The people the form found in a feature photo (POST /api/people). Only status ok has people and a suggested box.
// shows: how much of the main person the picture shows (the nudge on the form); null when nobody was found.
export type PeopleResult = { status: 'ok' | 'none' | 'unavailable' | 'failed'; picture: { width: number; height: number }; people: { box: PersonBox; score: number }[]; main: number | null; suggested: PersonBox | null; shows?: PeopleShows | null }
export type PeopleShows = 'face' | 'chest' | 'thighs' | 'knees' | 'whole'
// What the person's picture shows (backend partial.py BUILD_KEYS): only part of it, drawn whole, or the whole thing with
// changes. what: the noun line with its article ("a red sports car", at most 120 letters; "" for a person or the whole
// thing); details: what should be added or different (at most 400 letters).
export type PictureBuild = { shows: 'part' | 'whole'; drawing: boolean; what: string; details: string }
// The mark on a step 1 version drawn from the person's picture, or that picture used as it is (metrics.drawn). Drawn:
// shows is there; completed: drawn, and `for` is the version's own id (a variant's copy names another).
export type DrawnMark = {
  for?: string
  replaces?: string
  applied?: boolean
  answers?: { build?: PictureBuild | null; movement?: string[] | null; face_matters?: boolean | null; wears_armour?: boolean | null }
  shows?: 'part' | 'whole'
  drawing?: boolean
  category?: string
  guide?: boolean
}
export type VariantResult = { asset: Asset; job: Job; version: Version }

export class ApiError extends Error {
  status: number
  body: unknown
  constructor(status: number, message: string, body?: unknown) {
    super(message)
    this.status = status
    this.body = body
  }
}

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, {
    method,
    headers: body !== undefined ? { 'content-type': 'application/json' } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  })
  if (!res.ok) {
    let detail: unknown = null
    let message = `${method} ${path} -> HTTP ${res.status}`
    try {
      detail = await res.json()
      const d = detail as { detail?: unknown; error?: unknown; message?: unknown }
      const text = d?.detail ?? d?.error ?? d?.message
      if (typeof text === 'string') message = text
      else if (typeof (text as { message?: unknown } | undefined)?.message === 'string') message = (text as { message: string }).message
      else if (text) message = JSON.stringify(text)
    } catch {
      // not JSON
    }
    throw new ApiError(res.status, message, detail)
  }
  if (res.status === 204) return undefined as T
  return (await res.json()) as T
}

const get = <T>(path: string) => request<T>('GET', path)
const post = <T>(path: string, body?: unknown) => request<T>('POST', path, body ?? {})
const put = <T>(path: string, body: unknown) => request<T>('PUT', path, body)
const del = <T>(path: string) => request<T>('DELETE', path)

const q = (params: Record<string, string | undefined>) => {
  const s = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) if (v) s.set(k, v)
  const str = s.toString()
  return str ? '?' + str : ''
}

// Health (shape defined by the phase 0 backend)
export type HealthDevice = { name: string | null; type: string | null; vram_total: number | null; vram_free: number | null }
export type HealthInstance = {
  url: string
  gpu: string
  role: string
  reachable: boolean
  error?: string
  comfyui_version?: string | null
  devices: HealthDevice[]
  // False when the card is turned off in the app (Graphics cards).
  enabled?: boolean
  // The card's memory: from the driver ("card": every program on it) or, without nvidia-smi, the engine's own view
  // ("engine"). In GB.
  memory?: HealthMemory
  // The app has a job on this card or lent it; something other than the app is using it while the app is not.
  working?: boolean
  // What the card is doing when working: "Drawing: Build the 3D model" or "Lent to Clean up for the game".
  activity?: string | null
  busy_outside?: boolean
  // No working NVIDIA card on this computer, so this card's steps cannot run.
  no_card?: boolean
  // The computer's own row ("host") only: each program's path, or null when it is not set up.
  blender?: string | null
  unity?: string | null
}
export type HealthMemory = {
  source: 'card' | 'engine'
  total_gb: number | null
  used_gb: number | null
  free_gb: number | null
  util: number | null
  others_gb: number | null
}
export type Health = {
  ok: boolean
  version: string
  // Which backend answered: after a restart request its `restart_id` is the id the request returned.
  backend?: { pid: number; started_at: string; restart_id: string | null; launcher_restart: boolean }
  instances: Record<string, HealthInstance>
  host: { ram_total_bytes: number; ram_free_bytes: number; ram_free_gb: number; min_free_ram_gb: number; cpu_percent: number }
  queue: Record<string, { paused: boolean; enabled?: boolean; current_job_id: string | null; queued?: number; next_job_id?: string | null }>
}

// The person's saved step settings for one platform and look. `applied` is `saved` brought down to the look's limits
// for the asset's category; `notes` says plainly what was brought down.
export type StepDefaults = {
  platform: string
  look: string
  saved: Partial<Record<StageId, Record<string, unknown>>>
  applied: Partial<Record<StageId, Record<string, unknown>>>
  notes: string[]
}

export const api = {
  // Saved step settings (Choose each step's settings, "Save as my defaults")
  getStepDefaults: (platform: string, look: string, category: string) => get<StepDefaults>('/api/step-defaults' + q({ platform, look, category })),
  saveStepDefaults: (platform: string, look: string, category: string, stages: Partial<Record<StageId, Record<string, unknown>>>) =>
    put<StepDefaults>('/api/step-defaults' + q({ platform, look, category }), { stages }),
  clearStepDefaults: (platform: string, look: string, category: string) => del<StepDefaults>('/api/step-defaults' + q({ platform, look, category })),
  // Reference data
  health: () => get<Health>('/api/health'),
  report: (jobId?: string) =>
    get<{ text: string; lines_removed: number }>(jobId ? `/api/report?job_id=${encodeURIComponent(jobId)}` : '/api/report'),
  gpus: () => get<Gpu[]>('/api/gpus'),
  setGpu: (instance: string, body: GpuPatch) => put<Gpu[]>(`/api/gpus/${instance}`, body),
  setGpuSharing: (body: GpuSharingPatch) => put<Gpu[]>('/api/gpus', body),
  // Asks VGAC.exe to restart the app's engine; answers before it stops. 409 with a plain sentence when steps are running.
  restartApp: (engines: 'keep' | 'restart', force: boolean) => post<{ id: string; engines: string; restart_engines: string[] }>('/api/restart', { engines, force }),
  startGpu: (instance: string) => post<Gpu[]>(`/api/gpus/${instance}/start`),
  stopGpu: (instance: string) => post<Gpu[]>(`/api/gpus/${instance}/stop`),
  setup: (refresh = false) => get<SetupReport>('/api/setup' + (refresh ? '?refresh=1' : '')),
  setSetting: (key: string, value: string | null) => put<SettingChange>('/api/setup/settings', { key, value }),
  blenderTool: () => get<BlenderTool>('/api/tools/blender'),
  useBlender: (path: string) => post<SettingChange>('/api/tools/blender/use', { path }),
  blenderSeen: () => post<unknown>('/api/tools/blender/seen'),
  installBlender: () => post<ToolInstall>('/api/tools/blender/install'),
  stopBlender: () => post<unknown>('/api/tools/blender/stop'),
  useBlenderZip: (path: string) => post<SettingChange>('/api/tools/blender/zip', { path }),
  unityTool: () => get<UnityTool>('/api/tools/unity'),
  useUnity: (path: string) => post<SettingChange>('/api/tools/unity/use', { path }),
  hardware: (c: HardwareChoice = {}) => {
    const q = new URLSearchParams()
    if (c.use) q.set('use', c.use.join(','))
    if (c.three_d != null) q.set('three_d', String(c.three_d))
    if (c.min_free_ram_gb != null) q.set('min_free_ram_gb', String(c.min_free_ram_gb))
    const t = q.toString()
    return get<HardwarePlan>('/api/hardware' + (t ? '?' + t : ''))
  },
  hardwareAccept: (c: HardwareChoice = {}) => post<{ changed: boolean; message: string; note: string; restart_needed: boolean }>('/api/hardware/accept', c),
  comfyFind: () => get<ComfyFind>('/api/comfy'),
  comfyCheck: (id: string) => post<ComfyCheck>('/api/comfy/check', { id }),
  comfyLink: (id: string) => post<{ message: string }>('/api/comfy/link', { id }),
  comfyPacksReport: (id: string) => post<ComfyPacksReport>('/api/comfy/packs/report', { id }),
  comfyPacksApply: (id: string) => post<{ added: string[] }>('/api/comfy/packs/apply', { id, confirm: true }),
  comfyInstallOffer: () => get<ComfyInstallOffer>('/api/comfy/install'),
  comfyInstallStatus: () => get<ComfyInstallStatus>('/api/comfy/install/status'),
  comfyInstallStart: (choice: 'A' | 'C', id?: string) => post<ComfyInstallStatus>('/api/comfy/install/start', { choice, id }),
  comfyInstallStop: () => post<ComfyInstallStatus>('/api/comfy/install/stop', {}),
  comfyInstallUpdatePacks: () => post<{ warnings: string[]; packs_outdated: string[] }>('/api/comfy/install/update-packs', {}),
  comfyInstallEngines: () => post<{ engines: { name: string; state: string; text: string }[]; message?: string }>('/api/comfy/install/engines', {}),
  comfyInstallRemove: (alsoModels: boolean) =>
    post<{ removed: boolean; kept_models: string; message: string }>('/api/comfy/install/remove', { confirm: true, also_models: alsoModels }),
  modelSets: () => get<ModelSets>('/api/model-sets'),
  startModelSet: (id: string, phrases: Record<string, string>, only?: string[]) => post<ModelJob>(`/api/model-sets/${id}/start`, { phrases, only }),
  stopModelSet: (id: string) => post<unknown>(`/api/model-sets/${id}/stop`),
  verifyModels: () => post<unknown>('/api/model-sets/verify'),
  acceptModel: (id: string) => post<unknown>('/api/model-sets/accept', { id }),
  chooseModel: (id: string, path: string) => post<{ warning: string; needs_place?: PlaceOptions }>('/api/model-sets/choose', { id, path }),
  placeModel: (id: string, path: string, mode: 'link' | 'copy') => post<{ warning?: string; copying?: unknown }>('/api/model-sets/place', { id, path, mode }),
  unchooseModel: (id: string) => post<unknown>('/api/model-sets/unchoose', { id }),
  scanModelFolder: (setId: string, path: string) => post<FolderScan>(`/api/model-sets/${setId}/scan-folder`, { path }),
  useModelFolder: (setId: string, path: string, ids: string[]) =>
    post<{ taken: { id: string; name: string; path: string }[]; left: { id: string; name: string; reason: string }[] }>(`/api/model-sets/${setId}/use-folder`, { path, ids }),
  recordTestCharacter: (asset_id: string, passed: boolean | null) => post<unknown>('/api/model-sets/test_character', { asset_id, passed }),
  categories: () => get<Category[]>('/api/categories').then((list) => { rememberSkips(list); return list }),
  styles: () => get<StylePreset[]>('/api/styles'),
  platforms: () => get<Platform[]>('/api/platforms'),
  // With a category, the time estimates rest on past runs of that kind of asset.
  stages: (category?: string) => get<StageInfo[]>('/api/stages' + q({ category })),
  checkTiers: () => get<CheckTiers>('/api/check-tiers'),
  models: () => get<ModelInfo[]>('/api/models'),
  credits: () => get<CreditsAnswer>('/api/credits'),
  suggest: (params: { category?: string; style?: string; platform?: string; project_id?: string }) => get<Suggestion>('/api/suggest' + q(params)),
  recipe: (params: { style: string; category: string; platform: string }) => get<Recipe>('/api/recipe' + q(params)),
  sizeReading: (category: string, prompt: string) => get<SizeReading>('/api/size-reading' + q({ category, prompt })),
  stylePresets: () => get<LookPreset[]>('/api/style-presets'),

  // Projects
  listProjects: () => get<Project[]>('/api/projects'),
  createProject: (body: { name: string; style_lock?: Partial<StyleLock>; platform_target?: PlatformId; unity_project_path?: string | null }) =>
    post<Project>('/api/projects', body),
  getProject: (id: string) => get<Project>(`/api/projects/${id}`),
  updateProject: (id: string, body: Partial<Pick<Project, 'name' | 'style_lock' | 'platform_target' | 'unity_project_path' | 'unity_settings'>>) =>
    put<Project>(`/api/projects/${id}`, body),
  deleteProject: (id: string, stop = false) => del<DeleteResult>(`/api/projects/${id}${stop ? '?stop=true' : ''}`),
  assetBusy: (id: string) => get<{ busy: BusyAsset[] }>(`/api/assets/${id}/busy`),
  projectBusy: (id: string) => get<{ busy: BusyAsset[] }>(`/api/projects/${id}/busy`),
  stopProject: (id: string) => post<{ stopped: string[]; assets: string[] }>(`/api/projects/${id}/stop`, {}),

  // Folders inside a project (PL-195)
  listFolders: (pid: string) => get<ProjectFolder[]>(`/api/projects/${pid}/folders`),
  createFolder: (pid: string, name: string) => post<ProjectFolder>(`/api/projects/${pid}/folders`, { name }),
  renameFolder: (fid: string, name: string) => put<ProjectFolder>(`/api/folders/${fid}`, { name }),
  deleteFolder: (fid: string) => del<DeleteResult>(`/api/folders/${fid}`),

  // Assets
  listAssets: (pid: string) => get<AssetSummary[]>(`/api/projects/${pid}/assets`),
  createAsset: (
    pid: string,
    // image: start from a picture (a data: URL); the prompt may then be empty. features: feature photos; step 1 is
    // then one picture combined from them (compose), and a human's face photo is kept as the face close-up.
    body: { name: string; category: string; style_preset: string; platform_target?: PlatformId; prompt: string; parts?: DeclaredPart[]; concept_model?: string; image?: string; features?: FeaturePhoto[]; items?: 'separate' | 'keep'; hair?: HairSource; face_matters?: boolean; make_it_move?: boolean; build_views?: 'all_sides' | 'front_back' | 'single'; hover?: HoverValues; movement?: string[]; wears_armour?: boolean; body_is_metal?: boolean; different_look?: boolean; edit_addons?: Record<string, EditChoice>; folder_id?: string | null; size?: AssetSize; build?: PictureBuild | null },
  ) => post<Asset & { upload?: RunResult; compose?: RunResult; face_closeup?: boolean; face_closeup_too_small?: boolean }>(`/api/projects/${pid}/assets`, body),

  // The people in a feature photo, for the suggested box (backend vgac/people.py). Never blocks the form: a failure is a status.
  findPeople: (image: string) => post<PeopleResult>(`/api/people`, { image }),

  // Your own pictures
  uploadConcept: (aid: string, body: { image: string; note?: string }) => post<RunResult>(`/api/assets/${aid}/stages/concept/upload`, body),
  // Step 1 drawn whole or changed from the person's one picture, or that picture used as it is (build null).
  completeConcept: (aid: string, body: CompleteBody) => post<RunResult>(`/api/assets/${aid}/stages/concept/complete`, body),
  uploadView: (vid: string, view: string, image: string) => post<RunResult>(`/api/versions/${vid}/views/${view}/upload`, { image }),
  // Your own 3D model on step 3 (backend vgac/model_import.py): GLB, glTF, FBX, OBJ or a zip with its pictures.
  uploadModel: (aid: string, file: File, onProgress?: (fraction: number) => void) => uploadModelFile(aid, file, onProgress),
  // Declared parts on a rig version (WP-20): the asset's parts with this version's points; saving replaces them all.
  versionParts: (vid: string) => get<VersionParts>(`/api/versions/${vid}/parts`),
  saveVersionParts: (vid: string, parts: PlacedPart[], hover?: HoverValues) => put<VersionParts>(`/api/versions/${vid}/parts`, { parts, ...(hover === undefined ? {} : { hover }) }),
  getSuggestion: (vid: string) => get<SuggestionAnswer>(`/api/versions/${vid}/suggestion`),
  startSuggestion: (vid: string) => post<SuggestionAnswer>(`/api/versions/${vid}/suggestion`, {}),
  markSuggestion: (vid: string, state: 'dismissed' | 'kept') => post<SuggestionAnswer>(`/api/versions/${vid}/suggestion/${state}`, {}),
  // The resting pose preview on a rig version (WP-76, pose_preview.py): the hands in the chosen resting pose, before a rig run.
  getPosePreview: (vid: string) => get<PosePreviewAnswer>(`/api/versions/${vid}/pose-preview`),
  startPosePreview: (vid: string, settings: Record<string, unknown>) => post<PosePreviewAnswer>(`/api/versions/${vid}/pose-preview`, { settings }),
  // The same model file again, turned 90, 180 or 270 degrees (counter-clockwise seen from above).
  turnModel: (vid: string, turn: 90 | 180 | 270) => post<RunResult>(`/api/versions/${vid}/turn-model`, { turn }),
  // Your own close-up of the face (humanoids): the clean-up step's face pass paints from it instead of drawing one.
  getFaceCloseup: (aid: string) => get<FaceCloseup>(`/api/assets/${aid}/face-closeup`),
  setFaceCloseup: (aid: string, image: string, fromForm?: boolean) =>
    post<FaceCloseup>(`/api/assets/${aid}/face-closeup`, { image, ...(fromForm ? { from_form: true } : {}) }),
  removeFaceCloseup: (aid: string) => del<FaceCloseup>(`/api/assets/${aid}/face-closeup`),
  // Mark the body on a step 2 version
  getMarks: (vid: string) => get<BodyMarks>(`/api/versions/${vid}/marks`),
  moveMarks: (vid: string, moves: MarkMove[]) => put<BodyMarks>(`/api/versions/${vid}/marks`, { moves }),
  acceptMarks: (vid: string) => put<BodyMarks>(`/api/versions/${vid}/marks`, { accept: true }),
  // Undo and redo: the person's layer put back whole; refused (409) when the marks are no longer at `rev`.
  setMarksState: (vid: string, rev: string, state: { moves: (MarkMove & { stale: boolean })[]; removed: RemovedMark[]; accepted: boolean }) =>
    put<BodyMarks>(`/api/versions/${vid}/marks/state`, { rev, ...state }),
  removeMarks: (vid: string, view?: MarkView, joint?: string) => post<BodyMarks>(`/api/versions/${vid}/marks/remove`, { view, joint }),
  resetMarks: (vid: string, view?: MarkView, joint?: string, removedOnly = false) =>
    post<BodyMarks>(`/api/versions/${vid}/marks/reset`, { view, joint, removed_only: removedOnly }),
  paletteFromImage: (image: string, colors: 8 | 16 | 32 = 8) => post<PaletteResult>('/api/palette-from-image', { image, colors }),
  styleFromImage: (pid: string, image: string) => post<StyleFromImage>(`/api/projects/${pid}/style-from-image`, { image }),
  getAsset: (id: string) => get<Asset>(`/api/assets/${id}`),
  createVariant: (aid: string, body: { change: string; name?: string }) => post<VariantResult>(`/api/assets/${aid}/variants`, body),
  updateAsset: (id: string, body: Partial<Pick<Asset, 'name' | 'prompt' | 'category' | 'parts' | 'platform_target' | 'face_matters' | 'make_it_move' | 'build_views' | 'hover' | 'movement' | 'wears_armour' | 'body_is_metal' | 'show_on_project' | 'folder_id'>> & { size?: AssetSize }) =>
    put<Asset>(`/api/assets/${id}`, body),
  deleteAsset: (id: string, stop = false) => del<DeleteResult>(`/api/assets/${id}${stop ? '?stop=true' : ''}`),

  // Autopilot
  startAutopilot: (aid: string, body: AutopilotBody = {}) => post<AutopilotState>(`/api/assets/${aid}/autopilot`, body),
  getAutopilot: (aid: string) => get<AutopilotState>(`/api/assets/${aid}/autopilot`),
  // "Steer by hand instead": the autopilot goes idle for this asset and its stopped steps are set aside.
  dismissAutopilot: (aid: string) => post<AutopilotState>(`/api/assets/${aid}/autopilot/dismiss`),
  // Stop and Resume (the buttons on every step). Stop acts now: one step when `stage` is given and the autopilot
  // is not running, else everything for the asset. Resume runs the stopped step again with the same settings.
  stopAsset: (aid: string, stage?: StageId) => post<{ stopped: string[]; autopilot: AutopilotState }>(`/api/assets/${aid}/stop`, stage ? { stage } : {}),
  resumeAsset: (aid: string, stage?: StageId) => post<{ resumed: Version[]; autopilot: AutopilotState }>(`/api/assets/${aid}/resume`, stage ? { stage } : {}),
  dismissStopped: (aid: string, stage: StageId) => post<{ dismissed: number }>(`/api/assets/${aid}/stopped/dismiss`, { stage }),

  // Stages and versions
  runStage: (assetId: string, stage: StageId, body: RunStageBody = {}) =>
    post<RunResult | RunResult[]>(`/api/assets/${assetId}/stages/${stage}/run`, body),
  refine: (vid: string, body: RefineBody) => post<RunResult>(`/api/versions/${vid}/refine`, body),
  // What typed words would do on a step 4 or 5 version; starts nothing.
  readChange: (vid: string, text: string) => post<import('./pipeline/changeConfirm').ReadResult>(`/api/versions/${vid}/read-change`, { text }),
  fixPlan: (vid: string, checks: string[]) => post<FixPlan>(`/api/versions/${vid}/fix-plan`, { checks }),
  // "Upscale it": a new step 1 version, the picture made bigger and checked again.
  upscale: (vid: string) => post<RunResult>(`/api/versions/${vid}/upscale`),
  adjust: (vid: string, params: Record<string, unknown>) => post<RunResult>(`/api/versions/${vid}/adjust`, { params }),
  // Touch up save (WP-23): a new clean-up version with the painted picture; the strokes are the paint log.
  paint: (vid: string, body: { picture_png?: string; mask_png?: string; strokes: Record<string, unknown>[]; shine_png?: string; shine_mask_png?: string; metal_png?: string; metal_mask_png?: string; glow_png?: string; glow_mask_png?: string }) => post<RunResult>(`/api/versions/${vid}/paint`, body),
  // Touch up shape brushes save: a new clean-up version with the moved points and removed pieces.
  // Touch up "Describe a change": a new clean-up version with the marked area redrawn as typed. mask_png marks texels of
  // the colour picture; view is the direction the person was looking, in the model's axes.
  describe: (vid: string, body: { instruction: string; mask_png: string; view: [number, number, number]; relief: boolean }) => post<RunResult>(`/api/versions/${vid}/describe`, body),
  reshape: (vid: string, body: { meshes: { vertex_count: number; ids: number[]; from: number[]; to: number[]; removed: number[] }[] }) => post<RunResult>(`/api/versions/${vid}/reshape`, body),
  // Smooth the paint (WP-24): a new clean-up version with the painted picture smoothed inside its mask.
  smooth: (vid: string, body: { strength: 'light' | 'strong' }) => post<RunResult>(`/api/versions/${vid}/smooth`, body),
  // Separate a fused arm (WP-26): the preview computes where each cut starts (no job, no version); the apply is a job.
  shapePreview: (vid: string, body: ShapeBody) => post<ShapePreview>(`/api/versions/${vid}/shape/preview`, body),
  shape: (vid: string, body: ShapeBody) => post<RunResult>(`/api/versions/${vid}/shape`, body),
  splitProps: (vid: string, body: { names?: string[]; turns?: Record<string, number>; straighten?: boolean } = {}) =>
    post<Record<string, unknown>>(`/api/versions/${vid}/split-props`, body),
  addSoftMotion: (vid: string, body: { preset?: 'off' | 'subtle' | 'bouncy'; spots?: SoftSpot[]; auto_suggest?: boolean } = {}) =>
    post<Record<string, unknown>>(`/api/versions/${vid}/soft-motion`, body),
  getSoftSpots: (vid: string) =>
    get<{ spots: SoftSpot[]; saved: boolean; enabled: boolean; baked: boolean; preset: 'subtle' | 'bouncy'; solver_available: boolean }>(`/api/versions/${vid}/soft-spots`),
  suggestSoftSpots: (vid: string) =>
    post<{ spots: SoftSpot[]; count: number; solver_available: boolean }>(`/api/versions/${vid}/soft-spots/suggest`),
  saveSoftSpots: (vid: string, body: { spots?: SoftSpot[]; enabled?: boolean; preset?: 'subtle' | 'bouncy' }) =>
    put<{ saved: boolean; count: number; spots: SoftSpot[]; enabled: boolean; baked: boolean; left_off?: string[]; reason?: string }>(`/api/versions/${vid}/soft-spots`, body),
  export3dPrint: (vid: string, body: { height_mm?: number; format?: '3mf' | 'stl'; y_up_to_z_up?: boolean } = {}) =>
    post<Record<string, unknown>>(`/api/versions/${vid}/export-3dprint`, body),
  compressGlb: (vid: string, body: { format?: 'jpeg' | 'webp' | 'png'; quality?: number; max_size?: number; drop_surface_maps?: boolean } = {}) =>
    post<Record<string, unknown>>(`/api/versions/${vid}/compress-glb`, body),
  exportRoblox: (vid: string, body: { kind?: 'prop' | 'character' | 'accessory'; max_texture?: number; height_studs?: number; longest_studs?: number } = {}) =>
    post<Record<string, unknown>>(`/api/versions/${vid}/export-roblox`, body),
  select: (vid: string) => post<Version>(`/api/versions/${vid}/select`),
  reject: (vid: string) => post<Version>(`/api/versions/${vid}/reject`),
  // Brings back a rejected version whose making finished and whose files are there: done again, not kept (409 otherwise).
  restore: (vid: string) => post<Version>(`/api/versions/${vid}/restore`),
  // Removes a version that failed, was stopped or was rejected, with its files (409 for any other).
  deleteVersion: (vid: string) => del<DeleteResult & { deleted_ids?: string[] }>(`/api/versions/${vid}`),
  versionZipUrl: (vid: string) => `/api/versions/${vid}/zip`,
  openAssetFolder: (aid: string) => post<{ opened: boolean; folder: string; front?: boolean | null }>(`/api/assets/${aid}/open-folder`),
  sendToUnity: (vid: string) => post<Job>(`/api/versions/${vid}/send-to-unity`),
  openVersionFolder: (vid: string, where: 'files' | 'unity' = 'files') => post<{ opened: boolean; folder: string; front?: boolean | null }>(`/api/versions/${vid}/open-folder${where === 'unity' ? '?where=unity' : ''}`),
  getVersion: (vid: string) => get<Version>(`/api/versions/${vid}`),
  // In local mode the judging runs as a queued job, returned as judge_job.
  judge: (vid: string, mode: 'metrics' | 'local') => post<Version & { judge_job?: Job }>(`/api/versions/${vid}/judge`, { mode }),
  feedback: (vid: string, body: FeedbackBody) => post<Version>(`/api/versions/${vid}/feedback`, body),

  // Gallery: every finished asset across projects
  gallery: () => get<GalleryItem[]>('/api/gallery'),

  // Jobs
  listJobs: (params: { asset_id?: string; status?: string } = {}) => get<Job[]>('/api/jobs' + q(params)),
  getJob: (id: string) => get<Job>(`/api/jobs/${id}`),
  cancelJob: (id: string) => post<Job>(`/api/jobs/${id}/cancel`),

  // Your own add-ons
  myAddons: () => get<MyAddonsListing>('/api/my-addons'),
  addMyAddon: (body: MyAddonIn) => post<AddonEntry>('/api/my-addons', body),
  removeMyAddon: (id: string) => del<RemovedAddon>(`/api/my-addons/${encodeURIComponent(id)}`),
  updateMyAddon: (id: string, body: MyAddonChange) => put<AddonEntry>(`/api/my-addons/${encodeURIComponent(id)}`, body),
  setStartOn: (id: string, body: StartOn) => put<AddonEntry>(`/api/my-addons/${encodeURIComponent(id)}/start-on`, body),
  availableAddons: () => get<AvailableAddon[]>('/api/my-addons/available'),
  loraFolders: () => get<LoraFolders>('/api/lora-folders'),
  phone: () => get<PhoneState>('/api/phone'),
  pcFiles: (path?: string, kinds?: string[]) =>
    get<PcListing>(`/api/pc-files?${new URLSearchParams({ ...(path ? { path } : {}), ...(kinds?.length ? { kinds: kinds.join(',') } : {}) })}`),
  // Fetch a file from the PC and wrap it as a File, so it goes to the same upload as a file chosen on this device.
  pcFile: async (f: PcFile): Promise<File> => {
    const res = await fetch(`/api/pc-files/file?${new URLSearchParams({ path: f.path })}`)
    if (!res.ok) throw new ApiError(res.status, 'That file could not be read from the PC. It may have been moved or removed.', null)
    const blob = await res.blob()
    return new File([blob], f.name, { type: blob.type, lastModified: f.modified * 1000 })
  },
  savePhone: (body: { on: boolean; address: string | null; phone_ip: string | null }) => put<PhoneState>('/api/phone', body),
  addLoraFolder: (path: string) => post<LoraFolders>('/api/lora-folders', { path }),
  removeLoraFolder: (path: string) => post<LoraFolders>('/api/lora-folders/remove', { path }),
  pack: (kit: string) => get<PackKit>(`/api/packs/${encodeURIComponent(kit)}`),
  // Whether any of the named parts moves for this category (the setup form ticks Make it move for it). Names only.
  partsMove: (category: string, names: string[]) =>
    get<{ moving: boolean }>(`/api/declared-parts/moving?${new URLSearchParams([['category', category], ...names.map((n) => ['name', n] as [string, string])]).toString()}`),
  packStart: (kit: string, choices: string[]) => post<PackKit>(`/api/packs/${encodeURIComponent(kit)}/start`, { choices }),
  packCancel: (kit: string) => post<PackKit>(`/api/packs/${encodeURIComponent(kit)}/cancel`),
  packClean: (kit: string) => post<PackKit>(`/api/packs/${encodeURIComponent(kit)}/clean`),
  packZip: (kit: string, source: string, file: File, onProgress?: (fraction: number) => void) => uploadPackZipFile(kit, source, file, onProgress),
  extras: () => get<Extras>('/api/extras'),
  extraStart: (id: string) => post<Extras>(`/api/extras/${encodeURIComponent(id)}/start`),
  extraStop: (id: string) => post<Extras>(`/api/extras/${encodeURIComponent(id)}/stop`),
  extraZip: (id: string, file: File, onProgress?: (fraction: number) => void) => uploadZipFile<Extras>(`/api/extras/${encodeURIComponent(id)}/zip`, file, onProgress),
}

// GET /api/extras: the extra downloads of the setup box, one row each (backend/vgac/extras.py).
export type ExtraItem = {
  id: string
  name: string
  what: string
  licence: string
  page: string
  size: number
  size_about: boolean
  installed: boolean
  how: 'download' | 'zip'
  blocked: string
  note: string
  state: 'idle' | 'working' | 'done' | 'failed' | 'stopped'
  text: string
  fraction: number
  error: { code: string; message: string; fix: string } | null
}
export type Extras = { items: ExtraItem[] }

// GET /api/packs: the optional content packs the app can get for the person (backend/vgac/packs.py).
export type PackSource = { id: string; name: string; size: number; page: string; direct: boolean; needs: string[]; what: string; click_text: string; state: 'missing' | 'downloaded' | 'unpacked' }
export type PackChoice = { id: string; name: string; what: string; styles: number; sources: string[]; requires: string[]; built: boolean }
export type PackRun = {
  state: 'idle' | 'working' | 'waiting' | 'done' | 'failed' | 'cancelled'
  phase: string
  text: string
  fraction: number
  error: { code: string; message: string; fix: string } | null
  waiting_for: string[]
  choices: string[]
  bytes_done: number
  bytes_total: number
  seconds: number
}
export type PackKit = {
  id: string
  label: string
  summary: string
  run: PackRun
  sources: PackSource[]
  choices: PackChoice[]
  installed?: boolean
  count?: number
  where?: 'built' | 'project'
  packs_built?: string[]
  download_bytes: number
  free_bytes: number
  cleanable_bytes: number
  freed_bytes?: number
}

// POST /api/packs/{kit}/zip/{source}: the zip is the body, streamed from disk by the browser (as uploadAddonFile does).
function uploadPackZipFile(kit: string, source: string, file: File, onProgress?: (fraction: number) => void): Promise<PackKit> {
  return uploadZipFile<PackKit>(`/api/packs/${encodeURIComponent(kit)}/zip/${encodeURIComponent(source)}`, file, onProgress)
}

function uploadZipFile<T>(path: string, file: File, onProgress?: (fraction: number) => void): Promise<T> {
  if (isMock()) return request<T>('POST', path)
  return new Promise<T>((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', path)
    xhr.setRequestHeader('content-type', 'application/octet-stream')
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total)
    }
    xhr.onerror = () => reject(new ApiError(0, 'The file could not be sent to the app. Is the app still running?'))
    xhr.onload = () => {
      let body: unknown = null
      try {
        body = JSON.parse(xhr.responseText)
      } catch {
        // not JSON
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body as T)
      else {
        const d = (body as { detail?: unknown } | null)?.detail
        reject(new ApiError(xhr.status, typeof d === 'string' ? d : `The file could not be used (HTTP ${xhr.status}).`, body))
      }
    }
    xhr.send(file)
  })
}

export function eventsUrl(): string {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws'
  return `${proto}://${location.host}/api/ws/events`
}

// Library files. The mock registers a resolver so generated placeholder files
// (data URLs) can stand in for library paths.
let libraryResolver: ((path: string) => string | null) | null = null
export function setLibraryResolver(fn: ((path: string) => string | null) | null) {
  libraryResolver = fn
}

export function libraryUrl(path: string | null | undefined): string | undefined {
  if (!path) return undefined
  if (/^(data:|blob:|https?:\/\/|\/)/.test(path)) return path
  const resolved = libraryResolver?.(path)
  if (resolved) return resolved
  return '/api/library/' + path.split('/').map(encodeURIComponent).join('/')
}

// Helpers shared by the screens
export function versionsOf(asset: Pick<Asset, 'stages'> | AssetSummary, stage: StageId): Version[] {
  return asset.stages?.[stage] ?? []
}

// The 1-based number, among the earlier step's versions, of the version `version` was really built from (its
// parent_version_id), or 0 when it has none there (F23: not the earlier step's kept version).
export function builtFromNumber(asset: AssetSummary, prev: StageId | null, version: Version | undefined): number {
  if (!prev || !version?.parent_version_id) return 0
  const list = versionsOf(asset, prev)
  const i = list.findIndex((v) => v.id === version.parent_version_id)
  return i >= 0 ? i + 1 : 0
}

export function selectedVersion(asset: AssetSummary, stage: StageId): Version | undefined {
  const id = asset.selected?.[stage]
  const list = versionsOf(asset, stage)
  return list.find((v) => v.id === id) ?? list.find((v) => v.selected)
}

// The stage a run of `stage` builds on: the one before it, walking back over stages the category skips
// (material skips turnaround), the same rule as the backend. Without a category it is strictly the one before.
// Stages each category skips, filled from the categories call; the material default covers mock mode and the
// moment before the first fetch.
const CATEGORY_SKIPS: Record<string, string[]> = { material: ['turnaround'] }
export function rememberSkips(list: Category[]): void {
  for (const c of list) CATEGORY_SKIPS[c.id] = c.skips ?? []
}

// makeItMove false (the asset's Make it move is off) skips the rig step too, as the backend does (pipeline.skipped_stages).
export function previousStage(stage: StageId, category?: Pick<Category, 'skips'> | string | null, makeItMove = true, buildViews?: 'all_sides' | 'front_back' | 'single' | null): StageId | null {
  const skips = new Set(typeof category === 'string' ? CATEGORY_SKIPS[category] ?? [] : category?.skips ?? [])
  if (buildViews === 'single') skips.add('turnaround')
  if (!makeItMove) skips.add('rig')
  let i = STAGES.indexOf(stage) - 1
  while (i > 0 && skips.has(STAGES[i])) i -= 1
  return i >= 0 ? STAGES[i] : null
}

export type StageState = 'none' | 'running' | 'done' | 'error'

// The steps a category runs. A repeating surface skips "Check all sides" (its category file says skips: turnaround), so
// it is not counted as a step that did not finish (F13). An asset with Single view skips turnaround, and Make it move off skips rig.
export const SKIPPED_STEPS: Record<string, StageId[]> = { material: ['turnaround'] }
export function stepsFor(category: string | undefined | null, makeItMove = true, buildViews?: 'all_sides' | 'front_back' | 'single' | null): StageId[] {
  const skip: StageId[] = [
    ...(SKIPPED_STEPS[category ?? ''] ?? []),
    ...(buildViews === 'single' ? ['turnaround' as StageId] : []),
    ...(makeItMove ? [] : ['rig' as StageId]),
  ]
  return STAGES.filter((s) => !skip.includes(s))
}

export function stageState(asset: AssetSummary, stage: StageId): StageState {
  const list = versionsOf(asset, stage)
  if (list.some((v) => v.status === 'running' || v.status === 'queued')) return 'running'
  if (selectedVersion(asset, stage)?.status === 'done') return 'done'
  if (list.some((v) => v.status === 'done')) return 'done'
  if (list.length && list[list.length - 1].status === 'error') return 'error'
  return 'none'
}

// The first step whose kept result was built from an older result of the step before it (an earlier step was
// changed afterwards). null when every kept result lines up.
export function firstStaleStage(asset: AssetSummary): StageId | null {
  const byId = new Map<string, Version>()
  for (const s of STAGES) for (const v of versionsOf(asset, s)) byId.set(v.id, v)
  for (const s of STAGES) {
    const kept = selectedVersion(asset, s)
    if (!kept || kept.status !== 'done') continue
    // Walk up through changes made inside the same step to the result it was first built from.
    let v: Version = kept
    for (let guard = 0; guard < 200 && v.parent_version_id; guard++) {
      const parent = byId.get(v.parent_version_id)
      if (!parent) break // built from another asset (a variant) or unknown
      if (parent.stage !== s) {
        const keptBefore = selectedVersion(asset, parent.stage)
        if (keptBefore && keptBefore.id !== parent.id) return s
        break
      }
      v = parent
    }
  }
  return null
}

export function isStopped(v: Version): boolean {
  return v.stopped === true || (v.status === 'rejected' && v.error === 'cancelled')
}

// Stopped, then "Leave it stopped": it stays in the history, unfinished, and Resume is no longer offered.
export function isSetAside(v: Version): boolean {
  return v.status === 'rejected' && v.error === 'stopped and set aside'
}

// A version the person may remove: not kept and not in the queue. Only that version goes; what was made from it stays.

export function isRemovable(asset: AssetSummary, v: Version): boolean {
  if (v.status === 'queued' || v.status === 'running') return false
  if (v.selected || asset.selected?.[v.stage as StageId] === v.id) return false
  if (holdsOnlyCopy(asset, v)) return false
  return !laterVersions(asset, v).some((x) => x.status === 'queued' || x.status === 'running')
}

// A step 1 version that keeps the pictures the person gave (combined from them): deleting it deletes the app's copy of them.
export function holdsYourPictures(v: Version): boolean {
  return !!v.files?.compose_1
}

// The version holds the only copy of the person's pictures: no other version of the asset has them or is an upload.
export function holdsOnlyCopy(asset: AssetSummary, v: Version): boolean {
  if (!holdsYourPictures(v)) return false
  return !STAGES.flatMap((s) => versionsOf(asset, s)).some((x) => x.id !== v.id && (holdsYourPictures(x) || x.params?.source === 'upload'))
}

// The question before removing one version. Only that version goes; versions made from it stay and keep working.
export function removeVersionQuestion(position: number, failed: boolean, yourPictures = false): string {
  const what = failed ? 'It failed and made no result.' : 'Its pictures and files are deleted.'
  const gone = yourPictures ? ' The picture you gave goes with it.' : ''
  return `Delete version ${position}? ${what}${gone} Only this version is removed; versions made from it stay. This cannot be undone.`
}

// Every version made from v, at any step (later steps built on it, and changes of it), nearest first.
export function laterVersions(asset: AssetSummary, v: Version): Version[] {
  const all = STAGES.flatMap((s) => versionsOf(asset, s))
  const out: Version[] = []
  let frontier = [v.id]
  while (frontier.length) {
    const next = all.filter((x) => x.parent_version_id && frontier.includes(x.parent_version_id) && !out.includes(x))
    out.push(...next)
    frontier = next.map((x) => x.id)
  }
  return out
}

// The versions a Resume would bring back: the stopped ones at the end of the step's list. A stop that was
// followed by a fresh run is history.
export function stoppedVersions(asset: AssetSummary, stage: StageId): Version[] {
  const list = versionsOf(asset, stage)
  const out: Version[] = []
  for (let i = list.length - 1; i >= 0; i--) {
    if (!isStopped(list[i])) break
    out.unshift(list[i])
  }
  return out
}

export function isMock(): boolean {
  return import.meta.env.VITE_MOCK === '1'
}

// ---------------------------------------------------------------------------
// Add a move (rig step): the app's move library, a character's moves, your own animation files
// ---------------------------------------------------------------------------

export type MovePack = { id: string; label: string; licence: string; count: number }
export type MoveGroup = { id: string; label: string }
// One clip in the picker. preview: a PNG strip with `frames` square cells side by side; `still` is the cell shown
// when it is not playing.
export type MoveClip = {
  id: string
  pack: string
  action: string
  label: string
  group: string
  loop: boolean
  seconds: number
  name: string
  moves_character?: boolean
  preview: string | null
  frames: number
  still: number
}
export type MoveLibrary = { packs: MovePack[]; groups: MoveGroup[]; clips: MoveClip[]; previews: { ready: number; total: number; making: boolean } }
export type CharacterMove = { name: string; label: string; clip: string | null; source: 'library' | 'mine' | 'built-in'; loop: boolean; added: boolean; default: boolean; made: boolean }
export type CharacterMoves = {
  can_add: boolean
  reason: string
  instead: string[]
  rig_version: string | null
  busy: boolean
  moves: CharacterMove[]
  added: { clip: string; name: string; loop: boolean }[]
  removed: string[]
  others: { asset_id: string; name: string; added: number; removed: number }[]
  // Where Stand still comes from: 'builtin' (the app's own), 'library' (the move library's) or a library clip id.
  idle_source: string
}
export type MyMoveClip = { id: string; action: string; label: string; loop: boolean; seconds: number; preview: string | null; frames: number; still: number }
export type MyMoveFile = {
  id: string
  label: string
  file_name: string
  kind: 'fbx' | 'glb' | 'bvh'
  source: string
  recognised: number
  total: number
  sentence: string
  missing: string[]
  clips: MyMoveClip[]
  added_at: string
}
export type MyMovesListing = { files: MyMoveFile[]; responsibility: string; max_mb: number; kinds: string[] }
export type MyMoveUpdate = { label?: string; source?: string; clips?: { action: string; label: string; loop: boolean }[] }

export const movesApi = {
  library: () => get<MoveLibrary>('/api/moves/library'),
  ofAsset: (aid: string) => get<CharacterMoves>(`/api/assets/${aid}/moves`),
  change: (aid: string, body: { add?: string[]; remove?: string[]; copy_from?: string; idle?: string }) => post<RunResult>(`/api/assets/${aid}/moves`, body),
  mine: () => get<MyMovesListing>('/api/my-moves'),
  updateMine: (id: string, body: MyMoveUpdate) => put<MyMoveFile>(`/api/my-moves/${encodeURIComponent(id)}`, body),
  removeMine: (id: string) => del<{ removed: string }>(`/api/my-moves/${encodeURIComponent(id)}`),
  uploadMine: (file: File, onProgress?: (fraction: number) => void) => uploadMoveFile(file, onProgress),
}

// POST /api/my-moves/upload: the file is the body (as for your own add-ons). The backend then reads it in Blender,
// so the answer comes some seconds after the last byte is sent.
function uploadMoveFile(file: File, onProgress?: (fraction: number) => void): Promise<MyMoveFile> {
  const path = '/api/my-moves/upload?name=' + encodeURIComponent(file.name)
  if (isMock()) return request<MyMoveFile>('POST', path + '&bytes=' + file.size)
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', path)
    xhr.setRequestHeader('content-type', 'application/octet-stream')
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total)
    }
    xhr.onerror = () => reject(new ApiError(0, 'The file could not be sent to the app. Is the app still running?'))
    xhr.onload = () => {
      let body: unknown = null
      try {
        body = JSON.parse(xhr.responseText)
      } catch {
        // not JSON
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body as MyMoveFile)
      else {
        const d = (body as { detail?: unknown } | null)?.detail
        reject(new ApiError(xhr.status, typeof d === 'string' ? d : `The file could not be added (HTTP ${xhr.status}).`, body))
      }
    }
    xhr.send(file)
  })
}

// --- Items (backend vgac/items.py): characters made empty-handed and "Add an item" ---------------------------------

export type ItemFound = { type: string; label: string; word: string; phrase: string; place: string; socket: string | null }
export type ItemDetect = { checked: boolean; items: ItemFound[]; worn: string[]; sentence?: string }
export type HeldItem = { type: string; label: string; kind?: string; phrase?: string; character_id?: string; character_name?: string }
export type Attachment = {
  id: string
  item_asset_id: string
  item_name: string
  type: string
  label: string
  socket: string
  stow_socket: string | null
  position: [number, number, number]
  rotation: [number, number, number, number]
  rotation_deg: [number, number, number]
  scale: number
  // Set by hand (nudges, numbers, size): "Fit it for me" then runs only when asked.
  touched?: boolean
  fit_request?: boolean
  // What the last fit to the moves changed (backend vgac/items.py equip), in plain words in `sentence`.
  fit?: AttachmentFit | null
  // The shield was moved to the forearm for the person (a one-time note), or a better place is offered.
  notice?: string
  offer?: { socket: string; place: string; why: string }
  offer_declined?: boolean
}
export type AttachmentFit = {
  outward_cm: number
  turn_deg: number
  tilt_deg: number[]
  before_m: number
  before_clip: string
  after_m: number
  after_clip: string
  cleared: boolean
  changed: boolean
  auto: boolean
  sentence: string
}
export type SetAsideItem = { type: string; label: string; phrase: string; item_asset_id: string }
export type Equipment = {
  choice: 'separate' | 'keep' | null
  found?: { type: string; label: string; phrase: string }[]
  set_aside: SetAsideItem[]
  attachments: Attachment[]
  build?: ItemsBuild | null
}
export type ItemsBuild = { status: 'items' | 'equipping' | 'done' | 'error' | 'stopped'; item?: string; reason?: string; version_id?: string; fitting?: string }
export type GripInfo = { found: boolean; confidence?: number; sure?: boolean; method?: string; reasons?: string[]; label?: string; error?: string }
export type ItemStatus = {
  id: string
  name: string
  status: 'done' | 'making' | 'paused' | 'error' | 'started' | 'not_started'
  stage: string | null
  reason: string | null
  held_item: HeldItem | null
  glb: string | null
  fbx: string | null
  export_version_id: string | null
  grip: GripInfo | null
  thumbnail: string | null
  autopilot: string | null
}
export type ItemPlace = { socket: string; label: string }
export type ItemsPanel = {
  asset_id: string
  can_add: boolean
  reason: string | null
  category: string
  places: ItemPlace[]
  equipment: Equipment
  items: Record<string, ItemStatus>
  character_glb: string | null
  saved: boolean
  needs_update: boolean
  build: ItemsBuild | null
  others: ItemStatus[]
  types: { id: string; label: string; place: string }[]
  limit: string
  step_cm: number
  step_deg: number
  fit?: { clear_limit_cm: number; push_max_cm: number; tilt_max_deg: number; help: string }
}
export type NudgeBody = { move?: [number, number, number]; turn?: [number, number, number]; slide?: number; scale_steps?: number; big?: boolean; reset?: boolean }

export const itemsApi = {
  detect: (prompt: string, category: string) => post<ItemDetect>('/api/items/detect', { prompt, category }),
  panel: (aid: string) => get<ItemsPanel>(`/api/assets/${aid}/items`),
  add: (aid: string, body: { type?: string; description?: string; item_asset_id?: string; socket?: string; build?: boolean }) =>
    post<{ attachment: Attachment; item: Asset; panel: ItemsPanel }>(`/api/assets/${aid}/items`, body),
  update: (aid: string, attId: string, body: { socket?: string; stow_socket?: string; position?: number[]; rotation_deg?: number[]; scale?: number; keep_place?: boolean; dismiss_notice?: boolean }) =>
    put<{ attachment: Attachment; panel: ItemsPanel }>(`/api/assets/${aid}/attachments/${attId}`, body),
  nudge: (aid: string, attId: string, body: NudgeBody) => post<{ attachment: Attachment }>(`/api/assets/${aid}/attachments/${attId}/nudge`, body),
  // Put back a whole earlier record (undo and redo in the item editor).
  restore: (aid: string, attId: string, attachment: Attachment) =>
    put<{ attachment: Attachment; panel: ItemsPanel }>(`/api/assets/${aid}/attachments/${attId}/record`, { attachment }),
  remove: (aid: string, attId: string) => del<{ removed: Attachment; panel: ItemsPanel }>(`/api/assets/${aid}/attachments/${attId}`),
  apply: (aid: string) => post<RunResult>(`/api/assets/${aid}/items/apply`),
  fit: (aid: string, attId: string) => post<RunResult & { attachment: Attachment }>(`/api/assets/${aid}/attachments/${attId}/fit`),
  build: (aid: string) => post<ItemsPanel>(`/api/assets/${aid}/items/build`),
}

// --- Hair from the library (docs/HAIR-LIBRARY-PLAN.md sections 1 and 5; backend vgac/hairlib.py) -------------------

export type HairSource = 'model' | 'library'
export type BaldState = 'none' | 'missing' | 'drawing' | 'stopped' | 'failed' | 'ready'
// Asset.hair (absent or null means today's hair, built with the 3D model).
export type HairChoice = { source: HairSource; pick?: string | null; picked_at?: string | null; changed_by?: 'form' | 'page' | 'fix' | string }
export type HairKind = 'shell' | 'cards'
// One hairstyle tried on the character at the 3D step: its picture on the character and its plain fit words.
// A style's credit as the backend sends it (prep metrics hair_library.credit, the panel's candidates, the catalogue):
// {id, name, author, licence, source_url}. Plain text is still accepted. creditText gives the line shown after "Credit:",
// for example "MakeHuman team (Data Collection AB), makehumancommunity.org, CC0".
export type HairCreditInfo = { id?: string; name?: string; author?: string | null; licence?: string | null; source_url?: string | null }
export type HairCredit = string | HairCreditInfo | null | undefined
export function creditText(c: HairCredit): string {
  if (!c) return ''
  if (typeof c === 'string') return c.replace(/\.\s*$/, '')
  const licence = c.licence === 'CC0-1.0' ? 'CC0' : (c.licence ?? '')
  const host = (c.source_url ?? '').replace(/^https?:\/\//, '').replace(/^www\./, '').replace(/\/.*$/, '')
  return [c.author, host, licence].filter((x) => !!x).join(', ')
}
export type HairCandidate = { style: string; name: string; score: number; fit_words?: string | null; picture_url?: string | null; triangles: number; kind: HairKind | string; credit?: HairCredit }
export type HairPanel = {
  source: HairSource
  available: boolean
  unavailable_reason?: string | null
  family?: string | null
  family_words?: string[] | null
  pick?: string | null
  candidates: HairCandidate[]
  mesh_version_id?: string | null
  best?: string | null
  nothing_fits?: boolean
  // The style the kept Clean up result was made with.
  applied?: { style: string; score?: number | null; prep_version_id?: string | null } | null
  // Offered after the setting changed: the step to rebuild from and about how long it takes.
  rebuild?: { from_stage: StageId | string; minutes?: number | null } | null
  // Triangles kept for hair on the kept body (the backend's hair allowance), when it says.
  allowance?: number | null
  // Where the bald pictures of the kept Check all sides version stand; "Rebuild from the 3D model" only when ready.
  bald_state?: BaldState
  sentence?: string | null
  // False when the built-in hairstyles are not installed (the person's own hairstyles may still be); the panel offers to get them.
  library_installed?: boolean
}
// One catalogue entry (backend/vgac/data/hairlib/catalogue.json), as GET /api/hair-library lists it.
export type HairStyleEntry = {
  id: string
  name: string
  family: string
  kind: HairKind | string
  triangles: number
  author?: string | null
  licence?: string | null
  source_url?: string | null
  pack?: string | null
  phone_ok?: boolean
  // With ?platform= or ?asset_id=: the count really used there, and whether that is the lighter version.
  triangles_used?: number
  lite_used?: boolean
  alpha?: 'opaque' | 'cutout' | string
  fringe?: boolean
  curly?: boolean
  // Added by the person (backend my_hair.py): shown with a Yours mark, and can be edited or removed.
  own?: boolean
  parting?: string | null
  // Thumbnails by view ({front, quarter}): full URLs from the backend, or paths inside the library.
  thumbs?: Record<string, string> | string[] | null
  credit?: HairCredit
}
// GET /api/hair-library: {styles, families, installed}.
export type HairLibrary = { styles: HairStyleEntry[]; families: string[]; installed: boolean; platform?: string | null }
// The prep version's metrics.hair_library once a library hairstyle is attached (the fields the screens read).
export type HairSkinThrough = { all?: number; crown?: number; sides?: number }
export type LibraryHairMetrics = {
  attached?: boolean
  style?: string
  name?: string
  family?: string
  score?: number | null
  triangles?: number
  cap_triangles?: number
  kind?: HairKind | string
  alpha?: string
  two_sided?: boolean
  skin_through?: HairSkinThrough | number | null
  credit?: HairCredit
  extra_height_m?: number
  allowance?: number
  reused_body_of?: string | null
  error?: string | null
}
export type HairSetResult = { panel: HairPanel; started?: RunResult[]; rebuild_from?: StageId | string | null }
export type HairPickResult = { panel: HairPanel; autopilot?: AutopilotState | null }

// A hair library file (a thumbnail); data: and absolute URLs pass through, as libraryUrl does.
export function hairLibraryUrl(path: string | null | undefined): string | undefined {
  if (!path) return undefined
  if (/^(data:|blob:|https?:\/\/|\/)/.test(path)) return path
  return '/api/hair-library/files/' + path.split('/').map(encodeURIComponent).join('/')
}

// GET /api/hair-library may answer with the list itself or with {styles: [...]}.
function hairStyles(x: unknown): HairStyleEntry[] {
  const list = Array.isArray(x) ? x : x && typeof x === 'object' ? (x as { styles?: unknown }).styles : null
  return Array.isArray(list) ? (list as HairStyleEntry[]).filter((s) => s && typeof s.id === 'string') : []
}

const hairLibraryRequests = new Map<string, Promise<HairStyleEntry[]>>()
// What the New asset form needs from GET /api/hair-library?platform=: whether the built-in library is installed, and how
// many hairstyles fit that platform (the person's own ones included, as the backend counts them).
export type HairLibraryOn = { installed: boolean; styles: number }
const hairLibraryOnRequests = new Map<string, Promise<HairLibraryOn>>()

export const hairApi = {
  panel: (aid: string) => get<HairPanel>(`/api/assets/${aid}/hair`),
  setSource: (aid: string, source: HairSource) => put<HairSetResult>(`/api/assets/${aid}/hair`, { source }),
  pick: (aid: string, style: string, rebuild: boolean) => post<HairPickResult>(`/api/assets/${aid}/hair/pick`, { style, rebuild }),
  // The catalogue changes only with a backend restart, so one answer per page load (and per asset) is enough. With an
  // asset id the list holds only the styles offered on its platform, with the triangle count used there.
  library: (assetId?: string): Promise<HairStyleEntry[]> => {
    const key = assetId ?? ''
    let req = hairLibraryRequests.get(key)
    if (!req) {
      req = get<unknown>('/api/hair-library' + (assetId ? '?asset_id=' + encodeURIComponent(assetId) : '')).then(hairStyles, (e) => {
        hairLibraryRequests.delete(key)
        throw e
      })
      hairLibraryRequests.set(key, req)
    }
    return req
  },
  libraryOn: (platform: string): Promise<HairLibraryOn> => {
    let req = hairLibraryOnRequests.get(platform)
    if (!req) {
      req = get<{ installed?: boolean }>('/api/hair-library?platform=' + encodeURIComponent(platform)).then(
        (x) => ({ installed: x?.installed === true, styles: hairStyles(x).length }),
        (e) => {
          hairLibraryOnRequests.delete(platform)
          throw e
        },
      )
      hairLibraryOnRequests.set(platform, req)
    }
    return req
  },
  // Your own hairstyles (backend vgac/my_hair.py, /api/my-hair).
  mine: () => get<MyHairListing>('/api/my-hair'),
  updateMine: (id: string, body: MyHairUpdate) => put<MyHairStyle>(`/api/my-hair/${encodeURIComponent(id)}`, body).then(forgetHairLibrary),
  removeMine: (id: string) => del<{ removed: string }>(`/api/my-hair/${encodeURIComponent(id)}`).then(forgetHairLibrary),
  uploadMine: (file: File, form: MyHairForm, onProgress?: (fraction: number) => void) => uploadHairFile(file, form, onProgress).then(forgetHairLibrary),
}

// The catalogue is cached per page load; adding, changing or removing your own hairstyle makes the next read ask again.
function forgetHairLibrary<T>(x: T): T {
  hairLibraryRequests.clear()
  hairLibraryOnRequests.clear()
  return x
}

export type MyHairStyle = {
  id: string
  name: string
  family: string
  family_label: string
  fringe: boolean
  curly: boolean
  kind: string
  triangles: number
  phone_ok: boolean
  source: string
  licence: string
  file_name: string
  thumbs: Record<string, string>
  added_at: string
  has_texture: boolean
  own: true
}
export type MyHairListing = { styles: MyHairStyle[]; responsibility: string; max_mb: number; kinds: string[]; families: { id: string; label: string }[]; licences: string[] }
export type MyHairForm = { label: string; family: string; fringe: boolean; curly: boolean; source: string; licence: string }
export type MyHairUpdate = { label?: string; family?: string; fringe?: boolean; curly?: boolean; source?: string; licence?: string }

// POST /api/assets/{aid}/stages/mesh/upload: the model file is the body. The answer comes once the last byte is in;
// Blender then reads it in a job (the version starts queued).
export const MODEL_KINDS = ['.glb', '.gltf', '.fbx', '.obj', '.zip']
export const MODEL_MAX_MB = 400
function uploadModelFile(aid: string, file: File, onProgress?: (fraction: number) => void): Promise<RunResult> {
  const path = `/api/assets/${aid}/stages/mesh/upload?` + new URLSearchParams({ name: file.name }).toString()
  if (isMock()) return request<RunResult>('POST', path + '&bytes=' + file.size)
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', path)
    xhr.setRequestHeader('content-type', 'application/octet-stream')
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total)
    }
    xhr.onerror = () => reject(new ApiError(0, 'The file could not be sent to the app. Is the app still running?'))
    xhr.onload = () => {
      let body: unknown = null
      try {
        body = JSON.parse(xhr.responseText)
      } catch {
        // not JSON
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body as RunResult)
      else {
        const d = (body as { detail?: unknown } | null)?.detail
        reject(new ApiError(xhr.status, typeof d === 'string' ? d : `The model could not be added (HTTP ${xhr.status}).`, body))
      }
    }
    xhr.send(file)
  })
}

// POST /api/my-hair/upload: the file is the body, the form fields are in the query (as for your own animation files).
// The backend reads the mesh in Blender and draws its pictures, so the answer comes some seconds after the last byte.
function uploadHairFile(file: File, form: MyHairForm, onProgress?: (fraction: number) => void): Promise<MyHairStyle> {
  const q = new URLSearchParams({ name: file.name, label: form.label, family: form.family, fringe: String(form.fringe), curly: String(form.curly), source: form.source, licence: form.licence })
  const path = '/api/my-hair/upload?' + q.toString()
  if (isMock()) return request<MyHairStyle>('POST', path + '&bytes=' + file.size)
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', path)
    xhr.setRequestHeader('content-type', 'application/octet-stream')
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total)
    }
    xhr.onerror = () => reject(new ApiError(0, 'The file could not be sent to the app. Is the app still running?'))
    xhr.onload = () => {
      let body: unknown = null
      try {
        body = JSON.parse(xhr.responseText)
      } catch {
        // not JSON
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body as MyHairStyle)
      else {
        const d = (body as { detail?: unknown } | null)?.detail
        reject(new ApiError(xhr.status, typeof d === 'string' ? d : `The hairstyle could not be added (HTTP ${xhr.status}).`, body))
      }
    }
    xhr.send(file)
  })
}
