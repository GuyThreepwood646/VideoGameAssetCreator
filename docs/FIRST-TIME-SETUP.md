# First-time setup (a fresh Windows PC)

This is the full version of the [README's Install section](../README.md#install). The project folder can be anywhere
with room and a short path. The app was built and tested on one PC (two NVIDIA cards, 96 GB of RAM), so where a figure
below comes from that PC and not from a test, the text says so.

The normal route is: install two things, clone the project, double-click `VGAC.exe`, and let the app fetch the rest.
The scripts in `setup/` are only for people who prefer to do it by hand; see [Advanced or manual setup](#advanced-or-manual-setup).

## The smallest PC that can run it

There is no tested minimum. Treat the figures as a starting point, and the "this PC" ones as experience, not a promise.

| Part | Figure | Where it comes from |
|------|--------|---------------------|
| Operating system | Windows 10 (2004) or 11, 64-bit | Not tested on older versions |
| Graphics card | NVIDIA only. 10 GB of graphics memory or more is the realistic floor; the app's own ComfyUI install refuses under 8 GB | This PC's experience: a 10 GB card ran the picture and rigging steps and a 12 GB card ran the 3D model step. One card running everything has not been tested |
| RAM | 32 GB or more | The job queue waits while free RAM is below a set figure (24 GB until you save a graphics plan, which proposes one for your PC) |
| Disk | 150 GB or more is comfortable | An estimate: models are most of it, plus ComfyUI and every asset you make |
| Internet | Needed for the downloads, and once for the Unity sign-in | After setup the app works offline |

## 1. Install first

| What | Why | Where from |
|------|-----|------------|
| NVIDIA graphics driver (a current one) | Lets the AI models use the card | nvidia.com/drivers |
| Git for Windows | Downloads the project and its updates | git-scm.com |

Python and Node.js are not needed: `VGAC.exe` fetches its own copies. Microsoft's WebView2 runtime (part of Windows 11
and most Windows 10 PCs) gives the app its own window; without it the app opens in your web browser.

## 2. Get the project

Get it from the `release` branch, which is where updates come from (`master` is for development):

    git clone --branch release https://github.com/GuyThreepwood646/VideoGameAssetCreator.git

Use Git rather than a ZIP download: the built-in updater only works on a Git clone.

## 3. Double-click VGAC.exe

It stays in the project folder. The first time it shows what it will do, the room it needs and the websites it will
contact, and waits for **Start**. It then:

| Step | Size or time |
|------|--------------|
| Gets `uv` (a small package tool) | about 20 MB |
| Makes the app's private Python 3.13 (not added to Windows) | about 100 MB |
| Installs the app's Python packages | about 1 GB |
| Gets Node.js, only if it finds no version 20 or newer | about 35 MB |
| Builds the screens | about a minute |
| Starts the app and opens its window | |

It asks for about 3 GB of room. The big files go to `local/data` inside the project unless you press **Choose another
folder**. It needs no administrator rights. Later starts skip straight to the app. What else it does (tray icon, update,
repair, remove) is in [starter/README.md](../starter/README.md).

## 4. Follow "Is everything ready?"

Open **System** in the top bar. Work in this order.

| Order | What | In the box | What happens | Size |
|-------|------|------------|--------------|------|
| 1 | Blender 5.0 or newer (tested with 5.2.3) | **Find or get Blender** or **Look at my Blender** | Uses a copy you have; if there is none, downloads 5.2.3 portable into the project | about 400 MB |
| 2 | ComfyUI (the engine that runs the AI models) | **Find or use my ComfyUI**, under **Your own ComfyUI** below **Models** | Installs the app's own copy (alone, or sharing your models) with the two node packs it needs (add-ons to ComfyUI), or links yours (0.36.0 or newer) and adds the node packs after you agree | own copy: about 2.7 GB to download, about 8.4 GB free needed, 10 to 20 minutes |
| 3 | Restart | **Restart now**, under the **Restart the app's engine** heading | With your own ComfyUI, first press **Look at my graphics cards**, then **Use this plan** | |
| 4 | Models | **Get or check the models**, then **Download this set** | The **Starter set** is the one you need. The first download asks you to type a sentence accepting Meta's DINOv3 licence | 29 files, about 77.4 GB; about 107 GB free needed |
| 5 | Check it works | **Make one test character** | Setup is proven when it reaches the end | |

Other model sets are optional. The Starter set (for the DINOv3 image encoders), Hunyuan3D-2mv, Anima and the Gemma
picture judge ask you to type a sentence before they download; the app never accepts terms for you. **I already have
these** and **Set model location** reuse files you already have.

The rigging node finds Blender by itself on every ComfyUI the app starts. A ComfyUI you start yourself needs the
Windows user setting `SKINTOKEN_BLENDER_BIN` set to your `blender.exe`.

### Unity (optional)

Install Unity Hub and an Editor 6000.0 or newer (tested with 6000.4.3f1) yourself from unity.com/download, sign in and
activate a licence. Then press **Find or get Unity** (it reads **Find or set up Unity** once Unity is found). Without Unity you still get FBX and GLB files, but no ready-made
prefab and no test import.

### Hair library (optional)

A copy of the 26 hairstyles comes with the project and works straight away. Press **Get the hair library** to download the
packs and build your own copy, which the app then uses instead. Details in [Optional content packs](#optional-content-packs-hair-and-animation).

### Animation packs

Optional. Under "Is everything ready?", **Extra downloads** has a row for each of the two free packs. itch.io only hands
a file over after a click, so press **Open the download page**, download the Standard zip, and drop it onto the row. The
app takes out the files it reads only if they match the size and SHA-256 in `setup/downloads.json`; a newer pack from the
publisher is refused until the list is updated.

By hand instead: download both packs from quaternius.itch.io (`universal-animation-library` and
`universal-animation-library-2`) and unzip them so that these two files exist:

    data/animations/ual1/Universal Animation Library[Standard]/Unity/UAL1_Standard.fbx
    data/animations/ual2/Universal Animation Library 2[Standard]/Unity/UAL2_Standard.fbx

Without them, human characters are handed off without the shared walk, run and idle moves.

## Model files

These are the main files the app looks for, by exact name; text encoders, image decoders and other companion files are listed in `setup/downloads.json`. The model panel in the app fetches them. The three Pixal3D files (7.5 GB) and the files that even out the light in the colours of people and buildings (FLUX.2 Klein, its image decoder and the three Marigold files) are part of the Starter set; if you got the set before they were added, **Download this set** fetches only what is missing.

| File | Used for | Engine | Licence | Required |
|------|----------|--------|---------|----------|
| `z_image_turbo_int8_convrot.safetensors` | Z-Image Turbo, the default picture model | B | Apache-2.0 | Yes |
| `z_image_base_int8_convrot.safetensors` | Z-Image Base | B | Apache-2.0 | Optional |
| `flux-2-klein-4b-fp8.safetensors` | FLUX.2 Klein 4B; also evens out the light a second time; in the Starter set | B | Apache-2.0 | Optional |
| `anima-turbo-v1.1.safetensors` | Anima Turbo | B | Non-commercial model; its outputs are usable commercially | Optional |
| `Chroma1-HD-fp8mixed.safetensors` | Chroma1-HD | B | Apache-2.0 | Optional |
| `qwen_image_edit_2511_fp8mixed.safetensors` | Side views and picture edits | B | Apache-2.0 | Yes |
| `qwen-image-edit-2511-multiple-angles-lora.safetensors` | Side views | B | Apache-2.0 | Yes |
| `Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors` | Fast side views | B | Apache-2.0 | Yes |
| `marigold_v2_albedo.safetensors` (in `loras\Qwen`) | Evens out the light in the model's colours (Even out the light, step 4); in the Starter set | B | Apache-2.0 | For even light, on for people and buildings |
| `marigold_v2_albedo_vae.safetensors` (in `vae\Qwen`) | With the file above; not the Qwen image VAE | B | Apache-2.0 | With the file above |
| `marigold_v2_albedo_conditioning.safetensors` (in `embeddings`) | With the file above | B | Apache-2.0 | With the file above |
| `zit_ps1_redmond.safetensors` (in `loras\VGAC`) | The Retro 64 look's pictures (late-90s add-on); a warning when missing, since only that look needs it | B | Apache-2.0 | Yes, for Retro 64 |
| `zit_stylized_illustration.safetensors` (in `loras\VGAC`) | The Clean cartoon look's pictures (cel-shading add-on, from civitai.com); a warning when missing, since only that look needs it | B | Apache-2.0 | Yes, for Clean cartoon |
| `birefnet.safetensors` | Cutting the picture out | B | MIT | Yes |
| `trellis_2_int8_convrot.safetensors` | TRELLIS.2, builds the 3D model | A | MIT | Yes |
| `dino_v3_vit_l.safetensors` (in `clip_vision`) | TRELLIS.2's picture encoder | A | DINOv3 License (Meta) | With TRELLIS.2 |
| `Hunyuan3D-2mv.fp16.safetensors` | Hunyuan3D, the other 3D route | A | Tencent Hunyuan Community Licence | Optional |
| `pixal3d_multiview_int8_convrot.safetensors` (in `diffusion_models`) | Pixal3D, the four-view 3D builder people use by default | A | MIT | Yes, for people |
| `dino_v3_L_naf_fp32.safetensors` (in `clip_vision`) | Pixal3D's picture encoder | A | DINOv3 License (Meta); NAF code Apache-2.0 | With Pixal3D |
| `moge_2_vitl_normal_fp16.safetensors` (in `geometry_estimation`) | MoGe-2, the camera angle for Pixal3D | A | MIT | With Pixal3D |
| `grpo_1400.ckpt` | SkinToken rigging weights | B | MIT | Yes |

Engine A is the one that builds 3D models; engine B does pictures and rigging.

People are built from four sides (Pixal3D) only when all three Pixal3D files are in a folder the linked ComfyUI reads; otherwise step 3 builds them from one picture with TRELLIS.2 and says why.

## One graphics card

The app is set up for two NVIDIA cards: engine A (3D models) and engine B (pictures and rigging). One card of 10 GB or
more is expected to work, but has not been tested.

In the app, press **Look at my graphics cards** in "Is everything ready?" and then **Use this plan**: on a one-card PC it
proposes one engine that runs every step in turn. Then press **Restart now**, under the **Restart the app's engine** heading. The app's own ComfyUI install saves
this plan by itself. Settings by hand are in [ADVANCED.md](ADVANCED.md#one-graphics-card).

1. Memory: a 10 GB card ran the pictures and rigging on the author's PC; a 12 GB card ran the 3D model. The 3D build is
   sized for a 10 GB card: a decoded mesh above 16 million vertices is thinned before the texture bake, and the bake
   reference is clustered to at most 16 million vertices (`backend/vgac/graphs/trellis.py:28,32`). The 3D step has been
   run on a 10 GB card for large subjects, with little headroom (peak memory 8.4 GB and 9.4 GB on 2026-11-24); a 12 GB card is more comfortable.
2. Do not run two ComfyUIs on one card; it is likely to run out of graphics memory.

## Licences

`backend/vgac/data/credits.yaml` and [CREDITS.md](../CREDITS.md) are the source of truth. The app itself is
GPL-3.0-or-later.

1. Model files are never bundled. Each is downloaded from its original source under its own licence.
2. DINOv3 image encoders (both default 3D builders): Meta's DINOv3 License; you accept it yourself.
3. Hunyuan3D-2mv: its licence excludes some regions, and a request to Tencent is needed above 1 million monthly users of
   your products. Read it before use; you accept it yourself.
4. Anima: the model is non-commercial; what it makes is usable commercially.
5. Gemma 3: Google's Gemma Terms of Use and Prohibited Use Policy apply; you accept them yourself.
6. Unity is not included. Check Unity's own page (unity.com/products/unity-personal) for who may use Unity Personal.
7. Node packs: `ComfyUI-SkinToken` (github.com/Rizzlord/ComfyUI-SkinToken; licence not confirmed, it defers to the MIT
   SkinTokens project) and `vgac-nodes` (this project, GPL-3.0-or-later, in `comfy-nodes/vgac-nodes/`).

## Optional content packs: hair and animation

You pick the packs, so the credits follow what you took. All are CC0.

Animation packs (both by Quaternius, from quaternius.com):

| Pack | What it gives | Size here |
|------|---------------|-----------|
| Universal Animation Library (Standard) | The ready-made moves (walk, run, idle and more) for rigged humanoid characters | about 53 MB |
| Universal Animation Library 2 (Standard) | More ready-made moves; uses Unreal-style bone names, which the app maps itself | about 38 MB |

Hair packs (26 styles in the library when all packs are used, all CC0; each style in the app has a plain name and a thumbnail):

| Pack | Styles | What it gives |
|------|--------|---------------|
| Quaternius Universal Base Characters (Standard), hair part | 5 | Simple game-ready styles: two buns, buzz cut, rounded buzz cut, shoulder-length layered, short side-parted |
| MakeHuman system assets (MakeHuman team) | 7 | Afro, bob with a fringe, single braid, long straight waist-length, mid ponytail, two short styles |
| MakeHuman community hair pack hair01: Cortu | 4 | Shaggy and curly shoulder-length, short and messy, straight with a full fringe |
| MakeHuman community hair pack hair01: Faydaen | 1 | Short and spiky |
| MakeHuman community hair pack hair01: MargaretToigo | 6 | Bob family: blunt, curled under, inverted, each with and without a fringe |
| VGAC rule-built styles (made by the app, no download) | 3 | Top bun, long straight with a centre parting, high ponytail |

Left out on purpose, so the list stays CC0-only: the hair01 styles under AGPL-3.0 or CC BY, beards, and styles too
heavy for a game character (see `CREDITS.txt` in the library folder, "Left out").

### Hair packs

The project includes a built copy of the library (`backend/vgac/data/hairlib`), so the hairstyles work on a new install
with nothing to download. "Get the hair library" builds your own copy on your PC from the packs you keep, in
`library/hairlib`, outside the project's files; the app then uses that one.

In the app (the way for most people): open the System page and, under "Is everything ready?", press "Get the hair library"
(the hair panel of a character offers the same link while the library is missing). A short panel says what it is, what is
downloaded and from whom (about 640 MB; about 1 GB of space while it builds; 16 MB kept), lets you choose the packs, downloads
them with a progress bar (you can stop and carry on later), asks you for the itch.io zip (it opens the page, you click through,
then choose or drop the zip), builds the library, and the hairstyles appear without a restart. It can then remove the downloaded
packs to free the space. The code is `backend/vgac/packs.py` (routes under `/api/packs`) and `backend/vgac/hairlib_builder.py`.

Where the app reads it: `library/hairlib` when you have built it, else the copy that came with the project. `library/` is
not part of the project's files, so an update leaves it alone. Your own hairstyles (`library/my_hair`) work with or
without it.

Not guaranteed: the MakeHuman links belong to a community site that announced services shutting down in October 2026. If
a link stops working, the zips can be given to the manual script (see below).

## Advanced or manual setup

You do not need any of this if you used `VGAC.exe` and the app's setup box. It is for people who prefer scripts, or want
the extras only a script provides. The scripts need Python 3.13 or newer and Node.js 22.12 or newer installed yourself.
Run them in PowerShell from the project folder.

| Script | What it does |
|--------|--------------|
| `setup\Check-Setup.ps1` | Looks at the PC and prints Ready, Missing or Needs you. Changes nothing. With `-Install` it sets up the project's own Python and Node packages and builds the screens, asking before each step (`-Yes` answers yes) |
| `setup\Setup-Extras.ps1` | Models, node packs, Blender, animation and hair packs, and suggested settings. Look-only unless you add `-Install`; `-DryRun` shows what it would do. Name parts with `-Models -Nodes -Blender -Packs -Settings`. `-ComfyRoot` is the ComfyUI folder that holds `models` and `custom_nodes`. It never accepts a licence for you |
| `setup\Setup-ItemFinder.ps1` | The item finder (suggests worn items), with `-Install`. The app does the same from **Extra downloads** |

    powershell -ExecutionPolicy Bypass -File setup\Check-Setup.ps1
    powershell -ExecutionPolicy Bypass -File setup\Check-Setup.ps1 -Install
    powershell -ExecutionPolicy Bypass -File setup\Setup-Extras.ps1 -Install -ComfyRoot D:\ComfyUI

For the DINOv3 encoders, Hunyuan3D-2mv, Anima and Gemma the script shows the licence and downloads only when you type
its sentence exactly.

The Mesh2Motion animal clips are under **Extra downloads** in the app; `Setup-Extras.ps1 -Packs -Install` fetches them too.

**Settings.** `Setup-Extras.ps1 -Settings` writes suggested copies (`*.proposed.*`) and never edits a real file. Put the
values you want in `local/machine.json` (see [ADVANCED.md](ADVANCED.md#settings-files)), which Git ignores. Copying a
suggestion over `backend/config.yaml` or `desktop/config.json` also works, but those files are part of the project, so
a changed one can stop a later update.

**Starting.** `VGAC.exe` works after a manual setup too (it manages the same `backend/.venv`). To run from source use `backend\run.ps1`
(see [ADVANCED.md](ADVANCED.md#running-from-source)). To build `VGAC.exe` yourself see
[BUILD-THE-EXE.md](BUILD-THE-EXE.md).

**Hair packs by script.** `Setup-Extras.ps1 -Packs -Install` asks which hair packs to keep, downloads the MakeHuman zips,
asks for the Quaternius zip (`-QuaterniusZip`; `-MakeHumanZip` and `-Hair01Zip` give your own copies), builds the library
and checks it. Restart the backend afterwards. It also unpacks the animation zips you give it (`-Ual1Zip`, `-Ual2Zip`).

## Minimum versions

For each program, the app asks for a minimum version and accepts anything newer. The numbers live in one file, `backend/vgac/data/minimum_versions.json`, which both `setup\Check-Setup.ps1` and the app's own check read. "Tested with" is the version the app was built and run with. A version newer than that is accepted; if it later breaks something, that is handled then.

| Program | Minimum | Tested with | Why this number |
|---|---|---|---|
| Python | 3.13 | 3.13.7 | Oldest we have run (the pinned packages would allow 3.12) |
| Node.js (npm comes with it) | 22.12.0 | 22.18.0 | Required by the Electron and Vite packages |
| Blender | 5.0 | 5.2.3 | Oldest evidence: never run below 5.2.3 |
| Unity Editor | 6000.0 (Unity 6) | 6000.4.3f1 | Oldest evidence: never run below 6000.4.3f1 |
| ComfyUI | 0.36.0 | 0.45.3 | Required by: the Marigold V2 nodes that even out the light first appear in 0.36.0, the TRELLIS.2 nodes in 0.34.0 (never run below 0.45.3) |

The Python and Node.js numbers apply to the manual route; `VGAC.exe` fetches its own Python 3.13 and, when it finds no Node.js 20 or newer, a pinned Node.js. Git needs no particular version. PyTorch and the NVIDIA driver are not checked. The exact pins in `backend/requirements.txt` (installed into the app's own private Python environment) and the SHA-256 pins in `setup/downloads.json` are not minimums and stay exact. A version the check cannot read is shown as a warning, never a block.
