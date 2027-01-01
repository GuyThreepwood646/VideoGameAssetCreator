# Advanced concepts

This is the deeper half of the [README](../README.md). You do not need any of it to make assets; read it when you want to change how the app is set up, run it from source, or understand what happens inside each step.

Contents:

1. [How the app is put together](#how-the-app-is-put-together)
2. [Settings files](#settings-files)
3. [One graphics card](#one-graphics-card)
4. [Styles, models and add-ons](#styles-models-and-add-ons)
5. [What each step does under the hood](#what-each-step-does-under-the-hood)
6. [Sending assets straight into Unity](#sending-assets-straight-into-unity)
7. [Running from source](#running-from-source)
8. [The API](#the-api)
9. [Project layout](#project-layout)

---

## How the app is put together

The app is four services on your own PC. The starter (`VGAC.exe`) starts one thing itself, the backend, and shows the state of all four in a small status window. The backend starts ComfyUI: every card that is on and set up gets its engine when the app starts, and an engine you stopped starts again the next time the app starts.

| Service | Address | What it does |
|---|---|---|
| **ComfyUI A** ("engine A") | `http://127.0.0.1:8188` | Builds 3D models (TRELLIS.2, Hunyuan3D). Started and stopped by the app, like engine B |
| **ComfyUI B** ("engine B") | `http://127.0.0.1:8189` | Pictures, side views and rigging (Z-Image, Qwen-Image-Edit, SkinToken). The same ComfyUI install launched a second time on the other card, by the backend from the engine settings in `local/machine.json` |
| **Backend** | `http://127.0.0.1:8765` | Python (FastAPI). Holds the job queue, runs Blender and Unity, stores everything in `library/` |
| **App screens** | served by the backend | React and Three.js, built into `frontend/dist` |

Work is split into three queues: `a`, `b` and `host` (Blender and Unity on the PC itself). Each queue runs one job at a time, so a card never runs two models at once. A job waits while free system RAM is below `min_free_ram_gb`, and jobs left running by a crash are put back in the queue on restart.

The **System** page shows each card, lets you switch one off, and picks a default card. With **"Use the other card when one is busy"** ticked, a waiting step moves to an idle card that can do it.

When the app (`VGAC.exe` or the `desktop/` window) starts the backend, the backend starts every card's ComfyUI that is on and has `engine` settings; it also starts one when a step needs it and nothing answers. A backend run from source starts one only when a step needs it or it is asked to. On quit, the launcher stops only the processes it started, and the backend stops only the ComfyUI copies it started. **Restart backend** in the launcher, for a backend the launcher started, stops the backend's whole process tree, so a ComfyUI the backend started stops too; the new backend starts it again. If the backend process ends by itself, the app does not stop those copies: they keep running and stay recorded as the app's (`engines.json` in the library folder). A ComfyUI the app did not start is never stopped by the app.

**Restart from the System page.** The button "Restart the app's engine" (and `POST /api/restart`, see `docs/API.md`) asks the launcher to restart the backend, so the new backend is the launcher's own and the tray keeps working. By default the ComfyUI copies the app started keep running and the new backend takes them over; ticking "Also restart the graphics engines" stops them with the backend and the new backend starts them again. It is refused while steps are running or waiting unless you choose "Restart anyway". It needs a `VGAC.exe` built after this was added (`starter\build.cmd`); with an older one the page says so. **Replacing VGAC.exe with nobody at the screen.** (1) `POST /api/quit` with `{}` (add `"force": true` to close even with steps running or waiting; without it a busy app answers 409 and nothing happens). (2) Wait until the `VGAC.exe` process has exited; the app does not answer any more, so the process ending is the confirmation (it takes up to a minute). That also stops the backend and the engines the app started. (3) Replace `VGAC.exe` (for example by rebuilding it with `starter\build.cmd`). (4) Start the new one with `VGAC.exe --start`; the backend comes up by itself when the only thing pending is building the screens, and the launcher waits at its Welcome page when anything else is pending (the log says so). (5) The new backend starts the engines of the cards that are on. The launcher does not start itself again.

The launcher reads the request from `local/restart-request.json`, ignores one that is over a minute old or was there before it started, and acts on each request once.

---

## Settings files

Two layers. The tracked files hold defaults that are true on any PC. Your PC's own values live in
`local/machine.json`, which git ignores; it is laid over the defaults key by key (a `null` removes a key, so the
default applies again). Write it by hand or with `python -m vgac.machine_migrate` (from `backend/`), which moved the
values out of the older tracked files. The previous copy is kept as `machine.json.bak`.

### `local/machine.json`

```json
{
  "schema": 1,
  "backend": { "blender_exe": "D:/Tools/blender/blender.exe", "instances": { "b": { "engine": { "comfy_dir": "D:/ComfyUI", "cuda_device": 0 } } } }
}
```

`backend` has the same keys as `backend/config.yaml`. The setup box in the app writes this file for you. `VGAC.exe` also
reads `desktop.comfyA.url` and `desktop.comfyB.url`, if you moved an engine to another address.

### `backend/config.yaml` keys

| Key | Meaning |
|---|---|
| `instances.a`, `instances.b` | Each ComfyUI: `url`, `gpu` label, `role`, `discover` (find it by its card on other ports), `process_match`, and `engine`, how the backend starts it (below) |
| `instances.<name>.engine` | `comfy_dir` (the ComfyUI install folder), `python` (relative to it; default `ComfyUI/.venv/Scripts/python.exe`), `main`, `cuda_device` (numbered as `nvidia-smi` numbers the cards), `extra_model_paths`, `user_dir`, `output_dir`, `input_dir`, `extra_args`, `port` (default: the port in `url`), `listen` (default `127.0.0.1`), `temp_dir` (default `runtime/comfy-<name>-temp`). The backend sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `SKINTOKEN_BLENDER_BIN` (from `blender_exe`, how the rigging node finds Blender) on every engine it starts |
| `instances.b.output_dir` | Engine B's output folder. SkinToken writes its rigged model there |
| `library_path` | Where projects, assets, every version and the SQLite file `vgac.sqlite` are stored. Default `library` |
| `blender_exe` | Blender 5.0 or newer (tested with 5.2.3) |
| `unity_exe`, `unity_project` | The Unity Editor and the sandbox project used to build prefabs (default `unity-sandbox`) |
| `export_path` | Where finished assets are copied. Default: `exports/` beside the library folder |
| `comfy_input_dir` | ComfyUI's shared input folder (both engines read pictures from it) |
| `lora_folders` | The LoRA folders you linked on the setup page. ComfyUI reads them where they are; nothing is copied |
| `clips_libraries` | Paths to the animation packs (`ual1`, `ual2`) |
| `min_free_ram_gb` | Hold jobs while free RAM is below this. Default 24; lower it on a PC with less than 64 GB |
| `job_timeout_seconds` | How long one ComfyUI job may run before it fails |
| `blender_timeout_seconds` | How long a routine Blender step may run. Default 1800 |
| `host_cleanup_workers` | How many clean-ups run at once on this PC, 1 to 3. Default 1 |
| `creature_clips_dir` | The creature animation clips (Mesh2Motion) |
| `finder_python`, `finder_models` | The item finder's own Python and model cache. Default: under `local/finder` |
| `stage_instances` | Optional. Which engine runs each step. Default `{concept: b, turnaround: b, mesh: a, prep: host, rig: b, export: host}` |
| `material_stage_instances` | The same, for the `material` category |
| `judge_instance` | Which engine runs the local picture judge (Gemma 3, optional) |
| `instance_capabilities` | Which steps each card can take over when the other is switched off. Rigging prefers `b`; by default `a` also takes a rig when `b` is off |

Relative paths are relative to the project folder. Restart the backend after editing either file. From the launcher:
**Services > Restart backend** (or the System page, "Restart the app's engine"). Closing the app window is not enough if the backend was started outside the launcher.

### `desktop/config.json`

Only the older Electron launcher reads this file; `VGAC.exe` does not. It holds that launcher's defaults: the ports, logs, process matches and window size; `projectRoot` is `..` (the launcher also
looks upward for the project folder). Your PC's values (such as card names) go in `local/machine.json` under `desktop`. Edit, then restart that launcher.

---

## One graphics card

The app is set up for two cards, but one card of 10 GB or more is expected to work. Not every step has been measured on one card, so treat this as untested.

1. Run **one ComfyUI only**: engine B (port 8189, with its `engine` settings). Rigging prefers B; card A takes a rig only when B is off. Set `"a": null` under `instances` in `local/machine.json` to leave engine A out.
2. On the **System** page, switch off the card you do not have. Pictures and 3D models then run on the one card, one step at a time.
3. The app can do this for you: **Look at my graphics cards**, then **Use this plan**, on the System page. By hand, set `stage_instances`, `material_stage_instances` and `judge_instance` all set to `b`.
4. Do not run two ComfyUIs on one card; it is likely to run out of graphics memory.

---

## Styles, models and add-ons

Data files in `backend/vgac/data/` drive these; editing them needs a backend restart.

| File | What it holds |
|---|---|
| `styles.yaml` | The looks offered in **New project** (Painted fantasy, Clean cartoon, Retro 64, Low-poly flat, Realistic, Clay toy): picture model, prompt block, and the recipe that carries the look through the later steps |
| `models.yaml` | Every model file the app knows, with its exact file name, engine, licence line and whether it is required |
| `addons.yaml` | LoRA add-ons (the clay, low-poly and stylised 3D finishes, and the ones the side views need) |
| `platforms.yaml` | Triangle and texture budgets per platform (Phone, PC and console, and so on) |
| `categories/` | Per-category rules: height, whether it gets a skeleton, whether Make it move starts on (`moves_by_default`), which steps it skips, the 3D builder it prefers |
| `items.yaml` | Item kinds for **Add an item** and where they attach |
| `hairlib/` | The hair library (26 CC0 styles); credits in its `CREDITS.txt` |
| `credits.yaml` | Source of truth for the Credits page and `CREDITS.md` |

A project's **style lock** (its look) fixes the picture model, prompt block, palette and add-ons for every asset in it. Under **Advanced** in the New asset form you can override the model for one asset.

Picture models available: Z-Image Turbo (default, fast painted), Z-Image Base, FLUX.2 Klein 4B, Anima Turbo, Chroma1-HD. Licences differ; see [FIRST-TIME-SETUP.md](FIRST-TIME-SETUP.md#model-files).

---

## What each step does under the hood

| Step | Technical name | Engine | What runs |
|---|---|---|---|
| 1. Describe | `concept` | B | Z-Image Turbo (or the project's model) plus a BiRefNet cutout. **Change something** is a Qwen-Image-Edit-2511 instruction edit. In the Painted look, a vehicle can be drawn from the person's own drawing, and a solid object or building from a photo of part of it, also with Qwen-Image-Edit; the automatic build pauses after that drawing |
| 2. Check all sides | `turnaround` | B | Qwen-Image-Edit-2511 with the multiple-angles LoRA: five views (six for humanoids, which get the second three-quarter view; animals get one extra sentence asking for a straight-on front, so the front is not a copy of an angled step 1 picture) with cutouts and consistency checks (height ratio, colour histogram, left/right mirror overlap, drawn from the right side, pose held). Redraws a failing view once by itself; for anything but a person, a view that fails only the colour check, and by a wide margin, keeps its first drawing and is marked. The two sides can be drawn at once on two cards |
| 3. Build the 3D model | `mesh` | A | TRELLIS.2 shape and texture from one picture, then ComfyUI's remesh, decimate, unwrap and bake to the platform budget. People are built from the front, left, back and right views with the Pixal3D four-view builder when its three model files are in ComfyUI's model folders (part of the Starter set); otherwise, or when a side view failed its check, from one picture, and the step says why. Hunyuan3D-2mv from four views is a choice in the step's settings. A Blender silhouette audit every 15 degrees |
| 4. Clean up for the game | `prep` | host | Blender: face forward, scale to the category size, base pivot, weld, decimate to the budget, smooth or flat shading, manifold report. Then the picture itself is painted onto the texture, followed by the face detail pass, hair detail and hair fitting. For characters the light is then evened out in the finished colours (Marigold V2, then FLUX.2 Klein; a setting for other kinds). Buildings, vehicles and objects get a glow map; for a building a free card also tests which parts of the picture give off light, and with or without it the item finder's light prompts are not used, so pale paint is not taken for a lamp. **Lighter or darker colours** is applied last; changing only it needs no card |
| 5. Make it move | `rig` | B (A when B is off), then host | SkinToken (Mixamo template for humanoids), bend tests at 35 and 90 degrees, hit boxes, spring bones for hanging parts, and moves (hand-made ones from the animation packs for humanoids, made-by-rule ones otherwise) with a rendered strip. SkinToken's skeleton varies from run to run, so for a body with a known plan (people and creatures) a second run is made when the first misses a body part, and the run missing fewer parts is kept. A body part left with no hit box is named in the check ("No hit box for ..."), and its fix fits every part again. Categories without a SkinToken skeleton (plants, objects with moving parts, vehicles) run this step on the host with no card. Solid objects and buildings skip it unless **Make it move** is on for the asset (category setting `moves_by_default: false`); Hand off then builds on the kept clean-up |
| 6. Hand off to the game | `export` | host | Blender pack (LODs, collision shapes, sockets, FBX with clips, GLB), Unity sandbox import, the import into the project's own Unity project when it has one, optional sprite sheets, `manifest.json`, `provenance.json` (every model the steps used, with licence and source), quality checks |

The `material` category (tileable surfaces) runs Describe, a seamless blend with derived maps in place of the 3D step, and an export of the texture set; clean-up and rigging are skipped.

**Autopilot** runs the steps in order. Where a step makes two candidates, it picks by the step's measured checks, and it stops only when a check fails in a way it cannot fix itself.

Every result is a **version** in `library/projects/<project>/assets/<asset>/<stage>/<version>/`, with its files and metrics, and the start and finish of the job that made it. Changing an early step makes a new version there; the finished files stay until you rebuild the later steps. A rejected version that finished can be brought back; a stopped or failed one cannot.

More detail: [ARCHITECTURE.md](../ARCHITECTURE.md) (how the application is built) and [BACKEND.md](BACKEND.md).

---

## Sending assets straight into Unity

Every export is copied to `exports/<project>/<asset>/`. A project can also be tied to a Unity project: open the project in the app and press **Associate with Unity project**, then give the folder that holds `Assets` and `ProjectSettings` (the VGAC window has a **Choose folder...** button). From then on each Hand off also imports the asset into that project, with the same importer the app's own test import uses. An asset finished earlier has **Export to Unity** in its card's menu, which runs the same import; **Show in folder** there opens the asset's own folder in the library at any step. Once a project is associated, the button shows the Unity project's name; open it to change the settings below (**Save settings**) or to **Remove association**, which deletes nothing in the Unity project.

The same panel sets where assets land:

| Setting | Default | What it does |
|---|---|---|
| Folder under Assets | `VGAC` | The asset lands in `Assets/<folder>/<asset name>/` with its prefab, material and textures. Names Unity treats specially, such as `Editor` or `Resources`, are refused. |
| A subfolder for each of this project's folders | off | `Assets/<folder>/<your folder>/`. An asset in no folder goes straight into `Assets/<folder>/`. With the asset type setting on too, the order is your folder, then type. |
| A subfolder for each asset type | off | `Assets/<folder>/Characters/`, `Creatures/`, `Props/`, `Vehicles/` or `Environment/`. |
| Add the preview scene | on | A lit scene in `Assets/VGAC/_Showcase/` showing the last imported asset. |

Changing a setting affects the next import; nothing already imported is moved. Changing the Unity folder (or moving an asset to another project folder, or renaming that folder, while that setting is on) imports a second copy and leaves the old one. The render pipeline needs no setting: the importer uses the URP or HDRP Lit shader when the project renders with one, else Standard. Colliders, levels of detail and moves are choices of the Hand off step, per asset.

If the Unity project is open at the time, the files wait in `Assets/VGAC/<Name>/_incoming/` (this inbox stays there whatever folder you chose) and import themselves the next time you switch to Unity (or use **Tools > VGAC > Import pending assets**).

The files copied into your Unity project (the importer, the spring-bone and drive scripts and the hair shaders) are MIT-licensed, so they never put your game under the GPL.

---

## Running from source

### Setting up

`VGAC.exe` makes `backend/.venv` (the app's private Python and packages) and builds the screens, so after one start the
backend can be run from source. To set up with scripts instead, see
[Advanced or manual setup](FIRST-TIME-SETUP.md#advanced-or-manual-setup); to work on the code, see
[CONTRIBUTING.md](../CONTRIBUTING.md). Both use that same `backend/.venv`. The frontend dev server needs your own
Node.js 22.12 or newer and `npm ci` in `frontend/`. For the sample 3D file that mock mode shows, run from `backend/`:

```bash
.venv\Scripts\python scripts\make_sample_glb.py
```

### Run each part yourself

Backend on port 8765 with auto-reload (from `backend/`):

```bash
.\run.ps1
```

Frontend dev server on port 5173, which forwards `/api` and the event WebSocket to the backend (from `frontend/`):

```bash
npm run dev
```

Then open http://localhost:5173. For a single-origin build, run `npm run build` in `frontend/`; the backend serves `frontend/dist` at http://127.0.0.1:8765/ (restart the backend after the first build).

When `VGAC.exe` started the app, restart from the **System** page (**Restart the app's engine**). For a backend you
started by hand, `backend/restart.ps1` starts a fresh one; it first stops every VGAC backend process on the PC.

### Mock mode (screens only, no backend or graphics card)

An in-browser mock of the whole API, with simulated jobs and placeholder pictures:

```bash
npm run dev:mock
```

The mock store lives in memory and resets on reload. `window.vgacMock.setSpeed(4)` makes simulated jobs run faster. See [frontend/README.md](../frontend/README.md).

### The starter

Build `VGAC.exe` from `starter/` with `starter\build.cmd` (quit VGAC first). The older Electron launcher in `desktop/`
is optional. Both are covered in [BUILD-THE-EXE.md](BUILD-THE-EXE.md).

### Tests

From `backend/`:

```bash
.venv\Scripts\python -m pytest -q tests
```

Regenerate the reference ComfyUI graphs in `workflows/`:

```bash
.venv\Scripts\python -m vgac.workflows
```

---

## The API

The full contract is [API.md](API.md). In short:

| Area | Endpoints |
|---|---|
| Reference data | `GET /api/health`, `/api/categories`, `/api/styles`, `/api/platforms`, `/api/stages` (the Fine-tune schemas) |
| Projects | `GET\|POST /api/projects`, `GET\|PUT\|DELETE /api/projects/{id}`, `GET\|POST /api/projects/{pid}/folders`, `PUT\|DELETE /api/folders/{id}` |
| Assets | `GET\|POST /api/projects/{pid}/assets`, `GET\|PUT\|DELETE /api/assets/{id}` |
| Steps | `POST /api/assets/{id}/stages/{stage}/run`, `POST /api/versions/{vid}/refine\|adjust\|select\|reject\|restore\|judge`, `GET\|DELETE /api/versions/{vid}` |
| Jobs | `GET /api/jobs?asset_id=&status=`, `GET /api/jobs/{id}`, `POST /api/jobs/{id}/cancel`, `POST /api/queue/{instance}/pause?paused=`, `POST /api/assets/{id}/stop` and `/resume`, `WS /api/ws/events` |
| Graphics cards | `GET /api/gpus`, `PUT /api/gpus` (default card, share when busy), `PUT /api/gpus/{instance}`, `POST /api/gpus/{instance}/start` and `/stop` |
| Autopilot | `POST\|GET /api/assets/{id}/autopilot`, `POST .../autopilot/stop` |
| Files | `GET /api/library/{path}` serves files from the library folder; `POST /api/assets/{id}/open-folder` and `/api/versions/{vid}/open-folder` open a folder; `POST /api/versions/{vid}/send-to-unity` imports a finished asset into the project's Unity project |

---

## Project layout

| Folder | What is in it |
|---|---|
| `backend/` | Python 3.13 package `vgac`: FastAPI, SQLAlchemy, the ComfyUI client, the job queue, the step modules, Blender scripts and data files. Own venv in `backend/.venv` |
| `frontend/` | Vite, React 19, TypeScript, Three.js viewer |
| `VGAC.exe`, `starter/` | The Windows starter you double-click, and its source |
| `desktop/` | The older, optional Electron launcher |
| `setup/` | `Check-Setup.ps1`, `Setup-Extras.ps1` and `downloads.json` (links, sizes, checksums) |
| `comfy-nodes/` | The project's own ComfyUI node pack, `vgac-nodes` |
| `workflows/` | ComfyUI graphs per engine, generated from the graph builders |
| `unity-sandbox/` | The Unity project used to build prefabs |
| `data/animations/` | The CC0 animation packs |
| `library/` | Your projects, assets and versions, plus `vgac.sqlite` (not in Git) |
| `exports/` | Finished deliverables, one folder per project and asset |
| `local/` | This PC's settings (`machine.json`) and what the starter installed (not in Git) |
| `runtime/` | ComfyUI start scripts, engine B's folders and logs |
