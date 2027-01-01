"""Setup check: is everything the app needs in place? (GET /api/setup, the "Is everything ready?" card).

run_checks(settings, clients) returns one item per check:

    {id, group, label, state, detail, fix, needed_for, technical}

group is tools | engines | models | storage; state is ok | warn | fail | unknown (unknown: could not be checked now,
for example the card is off or its graphics engine is not running yet; never counted as a problem). label, detail and
fix are plain sentences for people who are not programmers; technical names the config key, file or node for people
who want to look it up. needed_for lists the stage ids (reference.STAGE_ORDER plus "judge" and "material") that a
problem holds up. summarize(items) gives {ok, fails, warns, unknown, affected}.

What is checked:

- tools: Blender exists and is at or above the minimum of data/minimum_versions.json (`blender --version` once, 15 s limit, remembered per file), the Unity
  editor and the sandbox project (optional, so a warning), each shared animation library file (a warning).
- storage: free disk space on the drives of library_path and export_path (under 5 GB fails, under 20 GB warns), free
  memory against min_free_ram_gb (a warning: steps wait for memory).
- engines: each ComfyUI instance that is switched on answers from its own card (instances.search_ports finds one that
  moved port; one whose port answers from the other card fails with the fix). A card that is off, or an engine that
  is not running, is "unknown", not a failure.
- engines: every ComfyUI node class the graphs use (read from the graph sources, so a new node is picked up without an
  edit here), asked one at a time through /object_info/<NodeName>, grouped by the stage that needs it, on the
  instance that runs that stage.
- models: every model file of data/models.yaml (`models:` and `companions:`) the instance should have, found by asking the loader node's
  /object_info for its file choices and testing whether the one expected file name is among them. The list of
  choices is never returned, logged or kept: only found or missing is reported.
- models: the add-ons a look's recipe loads (reference.look_addons; Retro 64's late-90s add-on), asked of the picture engine
  the same way through LoraLoaderModelOnly; a missing one is a warning, since only that look's pictures need it.
- tools: rigging needs Blender visible to the SkinToken node through SKINTOKEN_BLENDER_BIN: an instance the backend
  starts from its `engine` settings gets blender_exe (which must exist); an older start script must set it itself.

Every request is a read-only GET.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

import yaml

from . import minimums
from .config import DATA_DIR, PACKAGE_DIR, PROJECT_DIR, Settings
from .instances import card_matches, conflict_message, device_names, probe_url, search_ports

log = logging.getLogger("vgac.preflight")

GB = 1024**3
DISK_FAIL_GB = 5.0
DISK_WARN_GB = 20.0
BLENDER_MIN = minimums.floor("blender")[:2]  # from data/minimum_versions.json, the one place the minimums live
BLENDER_VERSION_TIMEOUT = 15.0
GRAPHS_DIR = PACKAGE_DIR / "graphs"

GROUPS = ("tools", "engines", "models", "storage")
GROUP_LABEL = {"tools": "Tools", "engines": "ComfyUI instances (graphics engines)", "models": "Models", "storage": "Storage"}
STAGE_PLAIN = {"concept": "making the picture", "turnaround": "drawing all sides", "mesh": "building the 3D model",
               "prep": "cleaning up", "rig": "rigging", "export": "handing off", "judge": "reviewing",
               "material": "making materials"}
HOST_BLENDER_STAGES = ["mesh", "prep", "rig", "export"]

# Which graph builder serves which stage. required False: an optional route (one of several concept models, the
# Hunyuan mesh engine, the review), so something missing there is a warning, not a failure.
# file stem -> function -> (stage, required, plain name of what it makes)
GRAPH_USES: dict[str, dict[str, tuple[str, bool, str]]] = {
    "birefnet": {"cutout_graph": ("concept", True, "cutting the picture out")},
    "concept": {
        "zimage_graph": ("concept", True, "the Z-Image Turbo image model"),
        "zbase_graph": ("concept", False, "the Z-Image Base image model"),
        "klein_graph": ("concept", False, "the FLUX.2 Klein image model"),
        "anima_graph": ("concept", False, "the Anima image model"),
        "chroma_graph": ("concept", False, "the Chroma image model"),
    },
    "qwen_edit": {"angle_graph": ("turnaround", True, "drawing all sides"),
                  "edit_graph": ("concept", True, "changing a picture with words")},
    "trellis": {"convert_graph": ("mesh", True, "building and baking the 3D model (TRELLIS.2)")},
    "hy3d": {"hy3d_graph": ("mesh", False, "the Hunyuan3D model builder")},
    "pixal3d": {"pixal3d_graph": ("mesh", False, "the Pixal3D four-view model builder")},
    # Ultra Detail (vgac/ultra_detail.py): the clean-up's optional sculpt pass, run on a 3D card; the node is vgac-nodes' own.
    "ultra_detail": {"ultra_detail_graph": ("mesh", False, "the Ultra Detail sculpt pass of the clean-up")},
    # Direct3D-V3 base colour (vgac/d3d_albedo.py): the clean-up's optional albedo pass, run on a 3D card; vgac-nodes' own node.
    "d3d_albedo": {"d3d_albedo_graph": ("mesh", False, "the Direct3D-V3 base colour pass of the clean-up")},
    "skintoken": {"rig_graph": ("rig", True, "rigging (SkinToken)")},
    "judge": {"judge_graph": ("judge", False, "the picture review")},
    # Evening out the light (vgac/evenlight.py, vgac/evenfinish.py): a card call of the clean-up too, but Setup asks the
    # engine that draws pictures, so its stage is "turnaround". Optional: a missing part only means the light stays as drawn.
    "evenlight": {"albedo_graph": ("turnaround", False, "evening out the light"),
                  "flat_graph": ("turnaround", False, "evening out the light a second time")},
    "material": {"t2i_graph": ("material", True, "making materials")},
}

# models.yaml id -> (loader node class, its file input, stage, required)
MODEL_LOADERS: dict[str, tuple[str, str, str, bool]] = {
    "zturbo": ("UNETLoader", "unet_name", "concept", True),
    "zbase": ("UNETLoader", "unet_name", "concept", False),
    "klein": ("UNETLoader", "unet_name", "concept", False),
    "anima": ("UNETLoader", "unet_name", "concept", False),
    "chroma": ("UNETLoader", "unet_name", "concept", False),
    "pose_control": ("ModelPatchLoader", "name", "concept", True),
    "qwen_edit": ("UNETLoader", "unet_name", "turnaround", True),
    "qwen_angles_lora": ("LoraLoaderModelOnly", "lora_name", "turnaround", True),
    "qwen_lightning_lora": ("LoraLoaderModelOnly", "lora_name", "turnaround", True),
    "qwen_sheet_lora": ("LoraLoaderModelOnly", "lora_name", "turnaround", False),
    "qwen_camera_lora": ("LoraLoaderModelOnly", "lora_name", "turnaround", False),
    "birefnet": ("LoadBackgroundRemovalModel", "bg_removal_name", "concept", True),
    "trellis2": ("UNETLoader", "unet_name", "mesh", True),
    "hy3d_mv": ("ImageOnlyCheckpointLoader", "ckpt_name", "mesh", False),
    "pixal3d_mv": ("UNETLoader", "unet_name", "mesh", False),
    "skintoken": ("SkinTokenRigTrimesh", "ckpt_name", "rig", True),
    "upscale_photo": ("UpscaleModelLoader", "model_name", "concept", False),
    "upscale_art": ("UpscaleModelLoader", "model_name", "concept", False),
    "upscale_wood": ("UpscaleModelLoader", "model_name", "material", False),
    # companions (models.yaml `companions:`): the other files a graph loads next to its main model
    "qwen_te": ("CLIPLoader", "clip_name", "turnaround", True),
    "qwen_vae": ("VAELoader", "vae_name", "turnaround", True),
    "trellis2_dino": ("CLIPVisionLoader", "clip_name", "mesh", True),
    "pixal3d_dino": ("CLIPVisionLoader", "clip_name", "mesh", False),
    "moge2": ("LoadMoGeModel", "model_name", "mesh", False),
    "trellis2_shape_vae": ("VAELoader", "vae_name", "mesh", True),
    "trellis2_texture_vae": ("VAELoader", "vae_name", "mesh", True),
    "zimage_te": ("CLIPLoader", "clip_name", "concept", True),  # the default picture route (Z-Image Turbo) loads both
    "flux_ae": ("VAELoader", "vae_name", "concept", True),
    "flux2_vae": ("VAELoader", "vae_name", "concept", False),
    "chroma_te": ("CLIPLoader", "clip_name", "concept", False),
    "anima_te": ("CLIPLoader", "clip_name", "concept", False),
    "gemma3_12b": ("CLIPLoader", "clip_name", "judge", False),
    "marigold_albedo": ("LoraLoaderModelOnly", "lora_name", "turnaround", False),
    "marigold_albedo_vae": ("VAELoader", "vae_name", "turnaround", False),
    "marigold_albedo_conditioning": ("ConditioningLoader", "conditioning_name", "turnaround", False),
    # Not asked of an engine: skintoken_vae (models.yaml companions) is fetched and listed by the SkinToken node pack
    # itself, which offers no list of it; face_model is an optional route that falls back to the mediapipe package.
}

_CLASS_RE = re.compile(r'"class_type"\s*:\s*"([^"]+)"')
_DEF_RE = re.compile(r"^def\s+(\w+)\s*\(", re.MULTILINE)
_BLENDER_RE = re.compile(r"Blender\s+(\d+)\.(\d+)(?:\.(\d+))?")
_SKINTOKEN_RE = re.compile(r"""SKINTOKEN_BLENDER_BIN\s*=\s*["']([^"']+)["']""", re.IGNORECASE)


def item(id: str, group: str, label: str, state: str, detail: str, fix: str = "", needed_for: list[str] | None = None,
         technical: str = "", setting: str = "") -> dict[str, Any]:
    """`setting`: the key POST /api/setup/settings takes to fix this item ("" when the person cannot fix it there)."""
    return {"id": id, "group": group, "label": label, "state": state, "detail": detail, "fix": fix,
            "needed_for": list(needed_for or []), "technical": technical, "setting": setting}


# --- what the graphs need ------------------------------------------------------------------------------------------


def graph_nodes(graphs_dir: Path = GRAPHS_DIR) -> list[dict[str, Any]]:
    """[{stage, required, what, classes}] from the graph sources: every "class_type" inside each builder function of
    GRAPH_USES. Order: as in GRAPH_USES."""
    out = []
    for stem, funcs in GRAPH_USES.items():
        path = graphs_dir / f"{stem}.py"
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        starts = [(m.group(1), m.start()) for m in _DEF_RE.finditer(text)]
        bodies = {name: text[pos:(starts[i + 1][1] if i + 1 < len(starts) else len(text))] for i, (name, pos) in enumerate(starts)}
        for func, (stage, required, what) in funcs.items():
            body = bodies.get(func)
            if body is None:
                continue
            classes = list(dict.fromkeys(_CLASS_RE.findall(body)))
            if classes:
                out.append({"stage": stage, "required": required, "what": what, "classes": classes})
    return out


def stage_instance(settings: Settings, stage: str, disabled: Any = ()) -> str | None:
    """The instance that will run a stage ("judge": the judge instance; "material": the material category's picture
    step). With cards switched off it follows the job router, so the check looks where the work will really run
    (pictures on the other card while one is off); a step nothing else can take stays with its own card."""
    if stage == "judge":
        preferred = settings.judge_instance
    elif stage == "material":
        preferred = settings.material_stage_instances.get("concept")
    else:
        preferred = settings.stage_instances.get(stage)
    if not disabled:
        return preferred
    from .jobs import route  # late import: jobs is the heavier module

    routed = route("concept" if stage == "material" else stage, "material" if stage == "material" else "", settings, disabled)
    return routed or preferred


_models_kept: tuple[str, dict[str, dict[str, Any]]] | None = None  # (the text of models.yaml, what it says)


def load_models() -> dict[str, dict[str, Any]]:
    """models.yaml `models:` plus its `companions:` (the files a graph loads next to a model), by id. It is parsed again
    only when its text is another, because one look at the models asks about 40 times: read what you get, never change it."""
    global _models_kept
    try:
        text = (DATA_DIR / "models.yaml").read_text(encoding="utf-8")
        kept = _models_kept
        if kept is not None and kept[0] == text:
            return kept[1]
        data = yaml.safe_load(text) or {}
    except (OSError, yaml.YAMLError):
        return {}
    found = {**(data.get("companions") or {}), **(data.get("models") or {})}
    _models_kept = (text, found)
    return found


def combo_choices(info: dict[str, Any] | None, input_name: str) -> list[Any] | None:
    """The choices of a combo input in an /object_info node description (old [[...], {...}] and new
    ["COMBO", {"options": [...]}] forms), or None when the input is not a list of choices."""
    if not isinstance(info, dict):
        return None
    inputs = info.get("input") or {}
    for section in ("required", "optional"):
        spec = (inputs.get(section) or {}).get(input_name)
        if not isinstance(spec, (list, tuple)) or not spec:
            continue
        first = spec[0]
        if isinstance(first, list):
            return first
        if first == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict) and isinstance(spec[1].get("options"), list):
            return spec[1]["options"]
        return None
    return None


def has_file(choices: list[Any], expected: str) -> bool:
    """Whether the one expected file name is among a loader's choices, in any subfolder, ignoring case."""
    want = expected.replace("\\", "/").rsplit("/", 1)[-1].casefold()
    for c in choices:
        if isinstance(c, str) and c.replace("\\", "/").rsplit("/", 1)[-1].casefold() == want:
            return True
    return False


# --- tools ---------------------------------------------------------------------------------------------------------

_blender_versions: dict[tuple[str, float, int], tuple[int, int, int] | None] = {}


def _run_version(exe: Path) -> str:
    proc = subprocess.run([str(exe), "--version"], capture_output=True, timeout=BLENDER_VERSION_TIMEOUT,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=False)
    return (proc.stdout or b"").decode("utf-8", errors="replace")


def blender_version(exe: Path, runner: Callable[[Path], str] = _run_version) -> tuple[int, int, int] | None:
    """Blender's version from `blender --version` (run once per file and kept), or None when it cannot be read."""
    try:
        st = exe.stat()
    except OSError:
        return None
    key = (str(exe), st.st_mtime, st.st_size)
    if key in _blender_versions:
        return _blender_versions[key]
    try:
        m = _BLENDER_RE.search(runner(exe))
        ver = (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)) if m else None
    except (OSError, subprocess.SubprocessError) as e:
        log.info("could not read the Blender version of %s: %s", exe, e)
        ver = None
    _blender_versions[key] = ver
    return ver


def _blender_note(exe: Any, runner: Callable[[Path], str] | None) -> str:
    """What changed under the saved Blender since it was chosen (blender_watch), in plain words; "" when nothing did."""
    from . import blender_watch

    n = blender_watch.check(exe, runner)
    return n["message"] if n else ""


def check_blender(settings: Settings, runner: Callable[[Path], str] = _run_version) -> dict[str, Any]:
    exe = settings.blender_exe
    tech = f"blender_exe in the settings: {exe}"
    from .firstrun import blender_problem

    problem = blender_problem(settings)
    if problem is not None:
        note = _blender_note(exe, None)
        return item("blender", "tools", "Blender", "fail", (note + " " if note else "") + problem[0], problem[1], HOST_BLENDER_STAGES, tech, "blender_exe")
    exe = Path(exe)
    ver = blender_version(exe, runner)
    note = _blender_note(exe, runner)
    if ver is None:
        return item("blender", "tools", "Blender", "warn", (note + " " if note else "") + "Blender is there, but it did not say which version it is.",
                    f"Open Blender once to check it starts. The app needs {minimums.phrase('blender')}; you can choose another "
                    "copy with Find or get Blender.", HOST_BLENDER_STAGES, tech, "blender_exe")
    v = ".".join(str(x) for x in ver)
    if minimums.check("blender", v) == "old":
        return item("blender", "tools", "Blender", "fail", (note + " " if note else "") + f"Blender {v} is too old: the app needs {minimums.phrase('blender')}.",
                    f"In the setup card, press Find or get Blender to choose a copy at version {minimums.entry('blender')['min']} or newer, or let the app download one.",
                    HOST_BLENDER_STAGES, f"{tech} (version {v}; action slots need 5.0)", "blender_exe")
    return item("blender", "tools", "Blender", "ok", f"Blender {v} is ready ({minimums.phrase('blender')})." + (" " + note if note else ""), "", HOST_BLENDER_STAGES, f"{tech} (version {v})",
                "blender_exe")


def unity_version_of(exe: Any) -> str:
    """The Unity version from the editor's folder name (<version>/Editor/Unity.exe in the Unity Hub folder), or ""."""
    for part in reversed(Path(str(exe)).parts):
        if re.fullmatch(r"\d{4,}\.\d+\.\d+[a-z]\d+", part):
            return part
    return ""


def check_unity(settings: Settings) -> list[dict[str, Any]]:
    out = []
    exe = settings.unity_exe
    tech = f"unity_exe in the settings: {exe}"
    if not exe or not Path(exe).is_file():
        out.append(item("unity", "tools", "Unity editor", "warn",
                        "The Unity editor was not found, so the app cannot try the asset in Unity for you. Everything "
                        "else works; the hand-off still makes the files.",
                        "Install the Unity editor, then press Find or get Unity: it looks again, and you choose the copy it "
                        "finds. If it is installed somewhere unusual, give the path to its Unity.exe there.",
                        ["export"], tech, "unity_exe"))
    else:
        uv = unity_version_of(exe)
        state = minimums.check("unity", uv)
        if state == "old":
            out.append(item("unity", "tools", "Unity editor", "warn",
                            f"This Unity editor ({uv}) is older than the app needs: {minimums.phrase('unity')}, so the test import may fail.",
                            f"Install Unity {minimums.entry('unity')['min']} or newer (Unity 6) from Unity Hub, then press Find or get Unity and choose it.",
                            ["export"], f"{tech} (version {uv})", "unity_exe"))
        elif state == "unknown":
            out.append(item("unity", "tools", "Unity editor", "warn",
                            f"The Unity editor is there, but its version could not be read from its folder name. The app needs {minimums.phrase('unity')}.",
                            "If the test import fails, install a Unity 6 editor from Unity Hub, then press Find or get Unity and choose it.",
                            ["export"], tech, "unity_exe"))
        else:
            out.append(item("unity", "tools", "Unity editor", "ok", f"The Unity editor is ready for the test import ({minimums.phrase('unity')}).", "",
                            ["export"], f"{tech} (version {uv})"))
    proj = settings.unity_project
    tech = f"unity_project in the settings: {proj}"
    if not proj or not Path(proj).is_dir():
        out.append(item("unity_project", "tools", "Unity test project", "warn",
                        "The Unity project the app imports into for a test was not found.",
                        "Give a Unity project folder in the setup card (the app's own is unity-sandbox).",
                        ["export"], tech, "unity_project"))
    else:
        out.append(item("unity_project", "tools", "Unity test project", "ok", "The Unity test project is there.", "",
                        ["export"], tech))
    return out


def check_clips(settings: Settings) -> list[dict[str, Any]]:
    out = []
    for lib_id, path in settings.clips_libraries.items():
        tech = f"clips_libraries.{lib_id} in the settings: {path}"
        pack = re.search(r"(\d+)$", lib_id)  # two packs ship (ual1, ual2): name each, so the two rows are not read as one twice
        label = f"Shared animation library, pack {pack.group(1)}" if pack and len(settings.clips_libraries) > 1 else "Shared animation library"
        if Path(path).is_file():
            out.append(item(f"clips.{lib_id}", "tools", label, "ok",
                            "The shared animations (walk, run, idle and more) are there.", "", ["export"], tech))
        else:
            out.append(item(f"clips.{lib_id}", "tools", label, "warn",
                            "The shared animation file was not found, so characters are handed off without the shared "
                            "walk, run and idle moves.",
                            "Get the animation library from the Is everything ready? box on the System page.",
                            ["export"], tech))
    return out


def optional_item(id: str, group: str, label: str, installed: bool, ok_detail: str, offer_detail: str, kit: str, button: str,
                  technical: str = "") -> dict[str, Any]:
    """An extra the app works without: "ok" when it is there, else "optional" (never a fault) with an offer the page shows
    as a button that opens the guided panel for `kit` (vgac/packs.py)."""
    it = item(id, group, label, "ok" if installed else "optional", ok_detail if installed else offer_detail,
              "" if installed else button, [], technical)
    it["kit"] = kit
    if not installed:
        it["offer"] = {"kit": kit, "button": button}
    return it


def check_hair_library(settings: Settings) -> dict[str, Any]:
    """The ready-made hairstyles (vgac/hairstyles.py). Optional: without them the hair is built with the 3D model. A copy
    inside the app's own folder works, but is offered as "get your own": the built one in <library>/hairlib is what lasts."""
    from . import hairstyles

    try:
        installed = hairstyles.installed()
        n = len(hairstyles.catalogue().get("styles") or {}) if installed else 0
        built = hairstyles.built_dir() is not None
    except Exception:  # noqa: BLE001
        installed, n, built = False, 0, False
    if installed and not built:
        detail = (f"{n} ready-made hairstyles work from the copy inside the app's folder. You can get your own copy, kept outside the "
                  "app's files, which the app then uses instead.")
    else:
        detail = ("Not installed. It is optional: without it the hair is built with the 3D model. The library has 26 free "
                  "ready-made hairstyles you can fit to a character.")
    return optional_item("hair_library", "tools", "Hair library (ready-made hairstyles)", installed and built,
                         f"{n} ready-made hairstyles are installed.", detail, "hair", "Get the hair library",
                         "library/hairlib, built by vgac/packs.py")


def check_face_landmarker() -> dict[str, Any]:
    """The MediaPipe face landmarker file (runtime/models/face_landmarker.task, setup/downloads.json project_files) and the
    mediapipe package that reads it. The picture projection finds the eyes and mouth with them (vgac/lipmarks.py); without
    either, humanoid faces are painted by the older darkest-spot finder, which is worse, so this is a problem (warn: the
    pipeline still runs) and not an optional extra."""
    import importlib.util

    from . import lipmarks

    path = lipmarks.model_path()
    has_pkg = importlib.util.find_spec("mediapipe") is not None
    tech = f"{path} (setup/downloads.json project_files.face_landmarker); mediapipe package {'found' if has_pkg else 'not found'}"
    label = "Face finder (MediaPipe face landmarker)"
    if path.is_file() and has_pkg:
        return item("face_landmarker", "models", label, "ok", "Installed. Faces on humanoid characters are placed by their eyes and mouth.",
                    "", ["material"], tech)
    if not path.is_file():
        return item("face_landmarker", "models", label, "warn",
                    "The face finder's model file is missing, so the eyes and mouth are not found properly and faces on humanoid "
                    "characters are painted the older, worse way.",
                    "It is part of the Starter set: on the System page press Get or check the models and download that set "
                    "(files you have are skipped). A ComfyUI has to be linked first.", ["material"], tech)
    return item("face_landmarker", "models", label, "warn",
                "The mediapipe package that reads the face finder's model is not installed, so faces on humanoid characters are "
                "painted the older, worse way.",
                "Install the backend's requirements (backend/requirements.txt pins mediapipe), then restart the app.", ["material"], tech)


def check_skintoken_blender(settings: Settings, project_dir: Path = PROJECT_DIR) -> dict[str, Any] | None:
    rigger = settings.stage_instances.get("rig")
    inst = settings.instances.get(rigger or "")
    if inst is None:
        return None
    gpu = inst.gpu or f"card {rigger}"
    label = "Blender for rigging"
    if inst.engine is not None:
        # The backend sets SKINTOKEN_BLENDER_BIN to blender_exe on every engine it starts (instances.engine_command).
        exe = settings.blender_exe
        tech = f"instances.{rigger}.engine: SKINTOKEN_BLENDER_BIN = blender_exe"
        if exe is None:
            return item("skintoken_blender", "tools", label, "fail", "The rigging engine is not told where Blender is, "
                        "so rigging fails.", "On the System page, press Find or get Blender and choose it, then restart that "
                        "graphics engine.", ["rig"], f"{tech} (not set)", "blender_exe")
        if not Path(exe).is_file():
            return item("skintoken_blender", "tools", label, "fail", "The rigging engine is told to use a Blender that "
                        "is not there, so rigging fails.", "On the System page, press Find or get Blender and choose it, "
                        "then restart that graphics engine.", ["rig"], f"{tech}: {exe}", "blender_exe")
        return item("skintoken_blender", "tools", label, "ok", "The rigging engine knows where Blender is.", "", ["rig"],
                    f"{tech}: {exe} (when the app starts it; a copy started outside the app keeps its own setting)")
    if inst.start_script is None:
        return item("skintoken_blender", "tools", label, "warn",
                    f"The app cannot tell whether the rigging engine on the {gpu} can find Blender.",
                    "On the System page, open Find or use my ComfyUI and press Use this one, so the app starts that "
                    "ComfyUI itself and tells it where Blender is.", ["rig"],
                    f"instance {rigger} has no engine and no start_script; SKINTOKEN_BLENDER_BIN unknown")
    script = Path(inst.start_script)
    script = script if script.is_absolute() else project_dir / script
    tech = f"SKINTOKEN_BLENDER_BIN in {script}"
    try:
        text = script.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return item("skintoken_blender", "tools", label, "fail", f"The start script of the rigging engine on the {gpu} "
                    "was not found.", "Put the start script back, or on the System page open Find or use my ComfyUI "
                    "and press Use this one.", ["rig"], tech)
    m = _SKINTOKEN_RE.search(text)
    if not m:
        return item("skintoken_blender", "tools", label, "fail", "The rigging engine is not told where Blender is, so "
                    "rigging fails.", f'Add $env:SKINTOKEN_BLENDER_BIN = "<path to blender.exe>" to {script.name}, '
                    "then restart that graphics engine.", ["rig"], tech)
    target = Path(m.group(1))
    if not target.is_file():
        return item("skintoken_blender", "tools", label, "fail", "The rigging engine is told to use a Blender that is "
                    "not there, so rigging fails.", f"Correct SKINTOKEN_BLENDER_BIN in {script.name} to the path of "
                    "blender.exe, then restart that graphics engine.", ["rig"], f"{tech}: {target}")
    return item("skintoken_blender", "tools", label, "ok", "The rigging engine knows where Blender is.", "", ["rig"],
                f"{tech}: {target}")


# --- storage -------------------------------------------------------------------------------------------------------


def comfy_apps(settings: Any) -> list[tuple[str, Path]]:
    """Every ComfyUI the app uses, as (name, app folder): VGAC's own install, then each instance's linked engine (the
    one the setup card's "Use this one" writes, comfy_dir plus main). Each folder is listed once."""
    from . import comfy_install

    out: list[tuple[str, Path]] = []
    seen: set[str] = set()

    def add(name: str, app: Path) -> None:
        key = os.path.normcase(str(app))
        if key not in seen:
            seen.add(key)
            out.append((name, app))

    add("VGAC's own ComfyUI", comfy_install.install_root() / "ComfyUI")
    for name, inst in (getattr(settings, "instances", None) or {}).items():
        e = getattr(inst, "engine", None)
        if e is not None:
            add(f"linked ComfyUI ({name})", (Path(e.comfy_dir) / e.main).parent)
    return out


def check_node_pack(settings: Any, project_dir: Path = PROJECT_DIR) -> list[dict[str, Any]]:
    """vgac-nodes in every ComfyUI the app uses. A copy that is an older version is a warning: the rig step's
    VGACLoadTrimesh node (graphs/skintoken.py) comes from the pack, and setup or the Add the node packs step replaces the
    old files (pack_update). A ComfyUI without vgac-nodes is not reported here (the packs step adds it)."""
    from . import guidance, pack_update

    out: list[dict[str, Any]] = []
    src = project_dir / "comfy-nodes" / "vgac-nodes"
    for name, app in comfy_apps(settings):
        try:
            target = app / "custom_nodes" / "vgac-nodes"
            if not target.is_dir():
                continue
            outdated = pack_update.state(target, src) == pack_update.OUTDATED
        except Exception:  # noqa: BLE001
            continue
        tech = f"{target}: {name}; manifest {pack_update.MANIFEST} missing or another version"
        if outdated:
            out.append(item("node_pack." + str(len(out)), "tools", guidance.NODE_PACK["label"], "warn", guidance.NODE_PACK["detail"],
                            guidance.NODE_PACK["fix"], ["mesh", "rig"], tech))
        else:
            out.append(item("node_pack." + str(len(out)), "tools", "Node pack up to date", "ok", guidance.NODE_PACK["current"], "",
                            [], str(target)))
    return out


def _existing(p: Path) -> Path | None:
    p = Path(p)
    for q in [p, *p.parents]:
        if q.exists():
            return q
    return None


def check_disks(settings: Settings, usage: Callable[[Path], Any] = shutil.disk_usage) -> list[dict[str, Any]]:
    paths = [("library_path", settings.library_path, "the library (every picture and model)")]
    if settings.export_path:
        paths.append(("export_path", settings.export_path, "the hand-off folder"))
    by_drive: dict[str, list[tuple[str, Path, str]]] = {}
    for key, p, what in paths:
        base = _existing(Path(p))
        if base is None:
            continue
        by_drive.setdefault(base.anchor or str(base), []).append((key, base, what))
    out = []
    for drive, entries in by_drive.items():
        keys = ", ".join(k for k, _, _ in entries)
        whats = " and ".join(w for _, _, w in entries)
        name = drive.rstrip("\\/") or drive
        try:
            free_gb = usage(entries[0][1]).free / GB
        except OSError as e:
            out.append(item(f"disk.{name}", "storage", f"Free space on {name}", "unknown",
                            f"The free space on {name} could not be read.", "", [], f"{keys}: {e}"))
            continue
        tech = f"{keys} on {drive}: {free_gb:.1f} GB free"
        label = f"Free space on {name}"
        if free_gb < DISK_FAIL_GB:
            out.append(item(f"disk.{name}", "storage", label, "fail",
                            f"Only {free_gb:.1f} GB is free on {name}, where {whats} is kept. New steps may fail to save.",
                            f"Free up space on {name} (at least {DISK_WARN_GB:g} GB is comfortable), for example by "
                            "deleting assets you no longer need.", ["concept", "turnaround", "mesh", "prep", "rig", "export"], tech))
        elif free_gb < DISK_WARN_GB:
            out.append(item(f"disk.{name}", "storage", label, "warn",
                            f"{free_gb:.1f} GB is free on {name}, where {whats} is kept. That runs out after a few dozen "
                            "3D models.", f"Free up some space on {name} soon.", ["mesh", "prep", "rig", "export"], tech))
        else:
            out.append(item(f"disk.{name}", "storage", label, "ok", f"{free_gb:.0f} GB is free on {name}.", "", [], tech))
    return out


def check_memory(settings: Settings, free_gb: Callable[[], float] | None = None) -> dict[str, Any]:
    if free_gb is None:
        import psutil

        def free_gb() -> float:
            return psutil.virtual_memory().available / GB
    free = free_gb()
    need = settings.min_free_ram_gb
    tech = f"min_free_ram_gb in the settings: {need:g}; {free:.1f} GB free now"
    gpu_stages = ["concept", "turnaround", "mesh", "rig", "material", "judge"]
    if free < need:
        return item("memory", "storage", "Free memory", "warn",
                    f"{free:.1f} GB of memory is free; steps wait until {need:g} GB is free.",
                    "Close programs you do not need (games, browsers with many tabs), or on the System page press Look "
                    "at my graphics cards, lower the memory kept free and press Use this plan.", gpu_stages, tech)
    return item("memory", "storage", "Free memory", "ok", f"{free:.0f} GB of memory is free.", "", [], tech)


# --- graphics engines ----------------------------------------------------------------------------------------------


async def _engine_answer(settings: Settings, name: str, client: Any, supervisor: Any,
                         probe: Callable[[str], Awaitable[dict[str, Any] | None]]) -> tuple[bool, str, str, str]:
    """(answers from its own card, url in use, device names, setup problem). Read-only."""
    inst = settings.instances[name]
    if supervisor is not None:
        ok = await supervisor.answers(name)
        url = supervisor.current_url(name)
        summary = client.last_vram_summary() if client is not None and hasattr(client, "last_vram_summary") else None
        return ok, url, device_names(summary), supervisor.conflict(name)
    url = str(getattr(client, "base_url", inst.url)).rstrip("/")
    try:
        summary = await client.cached_vram_summary(5.0) if client is not None else None
    except Exception:  # noqa: BLE001
        summary = None
    reachable = bool(summary and summary.get("reachable"))
    d = inst.discover
    if d is None:
        return reachable, url, device_names(summary), ""
    if reachable and card_matches(summary, d.gpu_match):
        return True, url, device_names(summary), ""
    found = await search_ports(settings, name, url, probe)
    if found is not None:
        if client is not None and hasattr(client, "set_base_url"):
            client.set_base_url(found)
        ans = await probe(found)
        return True, found, device_names(ans), ""
    if reachable:
        return False, url, device_names(summary), conflict_message(settings, name, url, device_names(summary))
    return False, url, "", ""


def _comfy_version_item(settings: Settings, name: str, client: Any, supervisor: Any, stages: list[str], gpu: str) -> dict[str, Any]:
    """The running ComfyUI's version (from its last /system_stats answer) against the minimum. An answer without a version is a
    warning; no answer yet is "unknown"."""
    summary = None
    try:
        if client is not None and hasattr(client, "last_vram_summary"):
            summary = client.last_vram_summary()
    except Exception:  # noqa: BLE001
        summary = None
    ver = str((summary or {}).get("comfyui_version") or "")
    state = minimums.check("comfyui", ver)
    iid, label, tech = f"engine_version.{name}", f"ComfyUI version on the {gpu}", f"instance {name}: comfyui_version {ver or 'not given'}"
    if summary is None:  # nothing has asked this engine for its stats yet: not a fault, just not known
        return item(iid, "engines", label, "unknown", "Not checked yet: the engine has not been asked for its version.", "", stages, tech)
    need = minimums.phrase("comfyui")
    if state == "old":
        return item(iid, "engines", label, "fail", f"This ComfyUI is version {ver}, older than the app needs ({need}).",
                    f"Update ComfyUI to {minimums.entry('comfyui')['min']} or newer (ComfyUI Desktop updates itself; restart it).", stages, tech)
    if state == "unknown":
        return item(iid, "engines", label, "warn", f"ComfyUI did not say which version it is. The app needs {need}.",
                    "If steps fail with missing parts, update ComfyUI and restart it.", stages, tech)
    return item(iid, "engines", label, "ok", f"ComfyUI {ver} ({need}).", "", stages, tech)


async def _node_info(client: Any, cls: str, cache: dict[str, Any]) -> Any:
    """/object_info/<cls> for one node, kept for this run. Returns the description, None (no such node) or an
    Exception (could not ask)."""
    if cls not in cache:
        try:
            cache[cls] = await client.object_info(cls)
        except Exception as e:  # noqa: BLE001
            cache[cls] = e
    return cache[cls]


def _attach_list_entries(out: list[dict[str, Any]], models: dict[str, dict[str, Any]], name: str) -> None:
    """Each model row says which entry of the download list it is and which file is in use (the same as the models panel
    shows), so the System page can offer "Set model location" on it. Reads files and folders: run it in a thread."""
    from . import downloader, models_setup

    rows = [it for it in out if it["id"].startswith(f"model.{name}.")]
    if not rows:
        return
    try:
        roots = models_setup.read_roots(downloader.models_root())  # once for all the rows
    except Exception as e:  # noqa: BLE001
        log.debug("model folders for %s: %s", name, e)
        roots = None
    for it in rows:
        try:
            it.update(models_setup.row_info(str(models.get(it["id"].split(".", 2)[2], {}).get("file") or ""), roots))
        except Exception as e:  # noqa: BLE001  (a row without the button is better than no checks)
            log.debug("row info for %s: %s", it["id"], e)


async def check_instance(settings: Settings, name: str, client: Any, disabled: set[str], supervisor: Any = None,
                         can_start: bool | None = None,
                         probe: Callable[[str], Awaitable[dict[str, Any] | None]] = probe_url) -> list[dict[str, Any]]:
    inst = settings.instances[name]
    gpu = inst.gpu or f"card {name}"
    stages_here = [s for s in ("concept", "turnaround", "mesh", "rig", "material", "judge") if stage_instance(settings, s, disabled) == name]
    uses = [g for g in graph_nodes() if g["stage"] in stages_here]
    models = load_models()
    model_checks = [(mid, spec) for mid, spec in MODEL_LOADERS.items() if spec[2] in stages_here and models.get(mid, {}).get("file")]
    out: list[dict[str, Any]] = []
    eng_id, eng_label = f"engine.{name}", f"ComfyUI instance on the {gpu}"
    starts = can_start if can_start is not None else (inst.engine is not None or inst.start_script is not None)

    def not_checked(reason: str) -> list[dict[str, Any]]:
        rest = []
        for g in uses:
            rest.append(item(f"nodes.{name}.{g['stage']}.{len(rest)}", "engines", f"Parts for {g['what']}", "unknown",
                             f"Not checked: {reason}", "", [g["stage"]], f"instance {name}: " + ", ".join(g["classes"])))
        for mid, (cls, inp, stage, _req) in model_checks:
            rest.append(item(f"model.{name}.{mid}", "models", models[mid].get("name", mid), "unknown",
                             f"Not checked: {reason}", "", [stage], f"instance {name}: {models[mid]['file']} ({cls}.{inp})"))
        return rest

    if name in disabled:
        reason = "the card is off."
        return [item(eng_id, "engines", eng_label, "unknown", "Not checked: the card is off.", "", stages_here,
                     f"instance {name} at {inst.url} (turned off in the app)")] + not_checked(reason)
    ok, url, devices, problem = await _engine_answer(settings, name, client, supervisor, probe)
    tech = f"instance {name} at {url}" + (f" (configured {inst.url}, found by its card)" if url != inst.url.rstrip("/") else "")
    if devices:
        tech += f"; device {devices}"
    if problem:
        # conflict_message: "<who> is using port N on the <other card>; close it or change its port so ..."
        what, _, fix = problem.partition("; ")
        fix = (fix[:1].upper() + fix[1:]) if fix else "Close the other ComfyUI or change its port."
        return [item(eng_id, "engines", eng_label, "fail", f"{what}, so the app will not send the {gpu}'s work to it.",
                     fix, stages_here, tech)] + not_checked("the engine on its port runs on the other card.")
    if not ok:
        from .firstrun import card_problem

        cp = await asyncio.to_thread(card_problem, settings, name, supervisor)  # it may wait for a port that does not answer
        if cp is not None:
            return [item(eng_id, "engines", eng_label, "fail", cp[0], cp[1], stages_here, tech,
                         f"instances.{name}.engine.comfy_dir")] + not_checked("the app has no ComfyUI to ask.")
        if starts:
            return [item(eng_id, "engines", eng_label, "unknown", "Not running now; it starts with the app, or when a step needs it.", "",
                         stages_here, tech)] + not_checked("the engine is not running; it starts with the app, or when a step needs it.")
        return [item(eng_id, "engines", eng_label, "unknown", "Not running now, and the app cannot start it.",
                     "On the System page, press Find or use my ComfyUI and press Use this one, so the app can start it.", stages_here,
                     tech)] + not_checked("the engine is not running.")
    where = " (found on another port, by its card)" if url != inst.url.rstrip("/") else ""
    out.append(item(eng_id, "engines", eng_label, "ok", f"Running{where}.", "", stages_here, tech))
    out.append(_comfy_version_item(settings, name, client, supervisor, stages_here, gpu))

    cache: dict[str, Any] = {}
    for i, g in enumerate(uses):
        missing, unasked = [], []
        for cls in g["classes"]:
            info = await _node_info(client, cls, cache)
            if isinstance(info, Exception):
                unasked.append(cls)
            elif info is None:
                missing.append(cls)
        label = f"Parts for {g['what']}"
        ntech = f"instance {name}: node classes " + ", ".join(g["classes"])
        if missing:
            state = "fail" if g["required"] else "warn"
            n = len(missing)
            parts = f"{n} part{'s' if n != 1 else ''}"
            plain = STAGE_PLAIN.get(g["stage"], g["stage"])
            if g["required"]:
                detail = f"The engine on the {gpu} is missing {parts} needed for {g['what']}, so {plain} cannot run."
            else:
                detail = (f"The engine on the {gpu} is missing {parts} needed for {g['what']}; {plain} still works with "
                          "the other choices.")
            out.append(item(f"nodes.{name}.{g['stage']}.{i}", "engines", label, state, detail,
                            "Install the missing custom nodes in that ComfyUI (ComfyUI Manager can do it), or update "
                            "ComfyUI, then restart it.", [g["stage"]], ntech + "; missing: " + ", ".join(missing)))
        elif unasked:
            out.append(item(f"nodes.{name}.{g['stage']}.{i}", "engines", label, "unknown",
                            "Not checked: the engine stopped answering.", "", [g["stage"]], ntech))
        else:
            out.append(item(f"nodes.{name}.{g['stage']}.{i}", "engines", label, "ok", "All parts are installed.", "",
                            [g["stage"]], ntech))

    aliases: dict[str, Any] | None = None  # the files that may stand in for a missing one, read when the first is missing
    for mid, (cls, inp, stage, required) in model_checks:
        m = models[mid]
        expected = str(m["file"])
        label = str(m.get("name") or mid)
        mtech = f"instance {name}: {expected} ({cls}.{inp}; models.yaml {mid})"
        info = await _node_info(client, cls, cache)
        if isinstance(info, Exception):
            out.append(item(f"model.{name}.{mid}", "models", label, "unknown", "Not checked: the engine stopped "
                            "answering.", "", [stage], mtech))
            continue
        if info is None:
            out.append(item(f"model.{name}.{mid}", "models", label, "unknown", "Not checked: the part that loads it is "
                            "missing (see the parts above).", "", [stage], mtech))
            continue
        choices = combo_choices(info, inp)
        if choices is None:
            out.append(item(f"model.{name}.{mid}", "models", label, "unknown", "Not checked: this engine does not list "
                            "its files.", "", [stage], mtech))
            continue
        found = has_file(choices, expected)
        earlier = ""
        if not found:
            # A file the person pointed the app at, or an earlier copy the same loader can load, stands in (model_choices).
            from . import models_setup
            from . import zimage_fallback as zf

            try:
                if aliases is None:
                    aliases = await asyncio.to_thread(models_setup.current_alias_table)
                alts = aliases.get(expected.casefold(), [])
            except Exception:  # noqa: BLE001  (asked again for the next missing file)
                alts = []
            earlier = next((c for a in alts if a[0] == cls and (c := zf.listed(choices, a[2]))), "")
            if not earlier and mid == "zturbo":  # the earlier all-in-one checkpoint (zimage_fallback)
                cinfo = await _node_info(client, "CheckpointLoaderSimple", cache)
                cchoices = combo_choices(cinfo, "ckpt_name") if not isinstance(cinfo, Exception) else None
                earlier = next((c for w in zf.OLD_TURBO_CHECKPOINTS if (c := zf.listed(cchoices, w))), "")
        del choices  # only found or missing leaves this function
        if found:
            out.append(item(f"model.{name}.{mid}", "models", label, "ok", "Installed.", "", [stage], mtech))
        elif earlier:
            out.append(item(f"model.{name}.{mid}", "models", label, "ok",
                            "The app's own file is not installed; a file you chose or an earlier copy is used instead.", "", [stage],
                            mtech + f"; using {earlier}"))
        else:
            state = "fail" if required else "warn"
            what = STAGE_PLAIN.get(stage, stage)
            detail = (f"The model file is not installed on the {gpu}, so {what} cannot run." if required else
                      f"The model file is not installed on the {gpu}; {what} works with the others, but not this one.")
            out.append(item(f"model.{name}.{mid}", "models", label, state, detail,
                            f"On the System page press Get or check the models and download the set that has {expected} (files "
                            "you have are skipped). Then restart ComfyUI.", [stage], mtech))
    # The add-ons a look's recipe loads (reference.look_addons; Retro 64's late-90s add-on): a warning, because only that
    # look's pictures need them. Step 1 on that look stops with the same plain sentence (stages/concept.py).
    if "concept" in stages_here:
        from .reference import look_addons

        for a in await asyncio.to_thread(look_addons, "concept"):  # the first look reads every style and category
            looks = " and ".join(a["looks"])
            atech = f"instance {name}: {a['file']} (LoraLoaderModelOnly.lora_name; addons.yaml {a['id']})"
            info = await _node_info(client, "LoraLoaderModelOnly", cache)
            choices = None if isinstance(info, Exception) or info is None else combo_choices(info, "lora_name")
            if choices is None:
                out.append(item(f"addon.{name}.{a['id']}", "models", f"Add-on: {a['label']}", "unknown",
                                "Not checked: this engine does not list its add-on files.", "", ["concept"], atech))
            elif has_file(choices, str(a["file"])):
                out.append(item(f"addon.{name}.{a['id']}", "models", f"Add-on: {a['label']}", "ok", "Installed.", "",
                                ["concept"], atech))
            else:
                leaf = str(a["file"]).replace("\\", "/").rsplit("/", 1)[-1]
                out.append(item(f"addon.{name}.{a['id']}", "models", f"Add-on: {a['label']}", "warn",
                                f"The add-on file is not installed on the {gpu}, so pictures in the {looks} look cannot be "
                                "made. Every other look works.",
                                "It is part of the Starter set: on the System page choose 'Get or check the models' and get "
                                f"the Starter set again (files you have are skipped; {leaf} goes in ComfyUI's "
                                "models\\loras\\VGAC folder). Then restart ComfyUI.",
                                ["concept"], atech))
            del choices
    await asyncio.to_thread(_attach_list_entries, out, models, name)
    return out


# --- all of it -----------------------------------------------------------------------------------------------------


def _check_files(settings: Settings) -> list[dict[str, Any]]:
    """The checks that look at files and folders, which may be on a drive that is asleep or gone: run them in a thread."""
    items = [*check_unity(settings), *check_clips(settings), check_hair_library(settings), check_face_landmarker()]
    sk = check_skintoken_blender(settings)
    if sk is not None:
        items.append(sk)
    return items + check_node_pack(settings)


async def run_checks(settings: Settings, clients: dict[str, Any], disabled: set[str] | None = None,
                     supervisor: Any = None, blender_runner: Callable[[Path], str] = _run_version,
                     probe: Callable[[str], Awaitable[dict[str, Any] | None]] = probe_url) -> list[dict[str, Any]]:
    """Every check, in group order (tools, engines, models, storage). Read-only."""
    disabled = set(disabled or ())
    items: list[dict[str, Any]] = []
    items.append(await asyncio.to_thread(check_blender, settings, blender_runner))
    items.extend(await asyncio.to_thread(_check_files, settings))
    for name in settings.instances:
        client = clients.get(name)
        can_start = supervisor.can_start(name) if supervisor is not None else None
        if client is None:
            items.append(item(f"engine.{name}", "engines", f"ComfyUI instance on the {settings.instances[name].gpu}",
                              "unknown", "Not checked yet.", "", [], f"instance {name}"))
            continue
        try:
            items.extend(await check_instance(settings, name, client, disabled, supervisor, can_start, probe))
        except Exception as e:  # noqa: BLE001
            log.exception("setup check of instance %s failed", name)
            items.append(item(f"engine.{name}", "engines", f"ComfyUI instance on the {settings.instances[name].gpu}",
                              "unknown", "Not checked: the check itself failed.", "", [], f"{type(e).__name__}: {e}"))
    items.extend(await asyncio.to_thread(check_disks, settings))
    items.append(check_memory(settings))
    order = {g: i for i, g in enumerate(GROUPS)}
    items.sort(key=lambda it: order.get(it["group"], 99))
    return items


def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
    fails = sum(1 for i in items if i["state"] == "fail")
    warns = sum(1 for i in items if i["state"] == "warn")
    unknown = sum(1 for i in items if i["state"] == "unknown")
    stages: list[str] = []
    for i in items:
        if i["state"] in ("fail", "warn"):
            for s in i["needed_for"]:
                if s not in stages:
                    stages.append(s)
    order = ["concept", "turnaround", "mesh", "prep", "rig", "export", "material", "judge"]
    stages.sort(key=lambda s: order.index(s) if s in order else 99)
    return {"ok": fails == 0, "fails": fails, "warns": warns, "unknown": unknown, "affected": stages}


def report(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {"summary": summarize(items), "items": items, "groups": [{"id": g, "label": GROUP_LABEL[g]} for g in GROUPS],
            "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
