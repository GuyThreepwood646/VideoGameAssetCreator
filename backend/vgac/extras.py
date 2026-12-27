"""The extra downloads the "Is everything ready?" box offers, each behind its own button.

    pixal3d            "add the four-view builder": its three files of the Starter set alone, for someone who has the
                       rest of it (models_setup.start_set on that set, limited to them)
    animation_<id>     an animation pack (`animation_packs`): itch.io hands the file over only after a click, so the person
                       downloads the zip and gives it to the app, which takes out the pinned files only
    pixal3d_native     the native Pixal3D builder: pixal3d.cpp's Windows CUDA program (out of its release zip by pin)
                       and its GGUF weights, into local/pixal3d-native (setup/pixal3d-native-lock.json)
    item_finder        the item finder: its Python packages (setup/finder-lock.json) and model files (finder_setup.py)
    creature_clips     the animal clips (`creature_clip_packs`), by direct link
    ultra_detail       the clean-up's Ultra Detail sculpt pass (vgac/ultra_detail.py): the Direct3D-V3 1.1 refine weights
                       by direct link into local/models/ultra-detail; its DINOv3 encoder is gated on Hugging Face, so the
                       person accepts Meta's licence there and places those files themselves

Routes:

    GET  /api/extras                 one row per item: size, licence, whether it is installed, progress, the last failure
    POST /api/extras/{id}/start      start (or try again); nothing is downloaded without this
    POST /api/extras/{id}/stop       stop; half-finished downloads are kept
    POST /api/extras/{id}/zip        the animation zip itself as the body

Every file fetched or taken out of a zip has a pinned size and SHA-256. The manual routes stay: setup/Setup-Extras.ps1
and setup/Setup-ItemFinder.ps1.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import platform
import shutil
import sys
import threading
import zipfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, HTTPException, Request

from . import comfy_install, downloader, finder_setup, item_suggest, models_setup, pixal3d, pixal3d_native, safepath, ultra_detail
from .config import get_settings
from .downloader import DownloadError, Spec

log = logging.getLogger("vgac.extras")
router = APIRouter()

MB = 1024**2
PIXAL3D_SET = "starter"  # the set that holds the four-view builder's files
PIXAL3D_ITEMS = ["model:pixal3d_mv", "model:pixal3d_dino", "model:moge2"]
PIXAL3D_LICENCE = "MIT (Pixal3D and MoGe-2). The image encoder is under Meta's DINOv3 License; its NAF code is Apache-2.0."
# Where the licence sentence is typed: this box has none, the Starter set under Models has.
PIXAL3D_SENTENCE = ("Its picture encoder comes under Meta's DINOv3 licence, which you accept by typing a sentence. Under Models "
                    "in this box, press Get or check the models, then Download this set on the Starter set: the sentence box is "
                    "there, and only what is missing is fetched.")
FINDER_LOCK = "setup/finder-lock.json"
FINDER_PYTHON = (3, 13)  # the wheels in the lock are built for this one
MAKING_MARK = ".vgac-making"  # in local/finder while the app builds the environment: a half-made one is not "installed"


def _job_fields(job_id: str) -> dict[str, Any]:
    job = downloader.job_status(job_id)
    if job is None:
        return {"state": "idle", "text": "", "fraction": 0.0, "error": None}
    return {"state": job["state"], "text": job["text"], "fraction": job["fraction"], "error": job["error"]}


def _row(id: str, name: str, what: str, licence: str, page: str, size: int, installed: bool, job_id: str,
         how: str = "download", blocked: str = "", note: str = "", size_about: bool = False) -> dict[str, Any]:
    row = {"id": id, "name": name, "what": what, "licence": licence, "page": page, "size": size, "size_about": size_about,
           "installed": installed, "how": how, "blocked": "" if installed else blocked, "note": note}
    row.update(_job_fields(job_id))
    return row


# --- the four-view 3D builder ----------------------------------------------------------------------------------------


def pixal3d_row() -> dict[str, Any]:
    job_id = "set-" + PIXAL3D_SET  # the Starter set's own job, so the two never write the same file at once
    job = downloader.job_status(job_id)
    installed = pixal3d.available(fresh=bool(job and job["state"] == "done"))
    root = downloader.models_root()
    catalogue = downloader.catalogue().get("models") or {}
    size = sum(int((catalogue.get(i.partition(":")[2]) or {}).get("size") or 0) for i in PIXAL3D_ITEMS)
    blocked = ""
    if root is None:
        blocked = "No ComfyUI is linked yet, so there is nowhere to put the files. Use Find or use my ComfyUI first."
    elif not installed:
        by_id = models_setup.all_specs_by_id(root)
        roots = models_setup.read_roots(root)
        missing = [i for i in PIXAL3D_ITEMS if i in by_id and models_setup.item_state(by_id[i], root, roots)["state"] == "missing"]
        size = sum(by_id[i].size for i in missing)
        if any(models_setup.gate_of(i) for i in missing) and not (job and job["state"] == "working"):
            blocked = PIXAL3D_SENTENCE
    what = ("Installed: people are built from all four side pictures." if installed else
            "Not installed, so people are built from one picture (TRELLIS.2) instead of from all four side pictures. "
            "It is part of the Starter set; this gets only its files.")
    return _row("pixal3d", "Add the four-view builder (Pixal3D)", what, PIXAL3D_LICENCE,
                "https://huggingface.co/Comfy-Org/Pixal3D", size, installed, job_id, blocked=blocked)


# --- the animal clips ------------------------------------------------------------------------------------------------


def clip_packs() -> dict[str, dict[str, Any]]:
    return {k: v for k, v in (downloader.catalogue().get("creature_clip_packs") or {}).items() if isinstance(v, dict)}


def clips_root(pack: dict[str, Any]) -> Path:
    configured = getattr(get_settings(), "creature_clips_dir", None)
    return Path(configured) if configured else downloader.project_dir() / str(pack.get("dest", ""))


def clip_specs() -> list[Spec]:
    out = []
    for key, pack in clip_packs().items():
        root = clips_root(pack)
        for f in pack.get("files") or []:
            rel = str(f.get("path", ""))
            try:
                dest = safepath.inside(root, rel)
            except safepath.UnsafePath:
                log.warning("download list: clip %s would land outside its folder; left out", rel)
                continue
            out.append(Spec(id=f"clip:{key}/{rel}", name=f"Animal clip {rel}", urls=[str(pack.get("base_url", "")) + rel], dest=dest,
                            size=int(f.get("size") or 0), sha256=str(f.get("sha256") or ""), page=str(pack.get("page", "")),
                            licence=str(pack.get("licence", "")), kind="project_file"))
    return out


def clips_row() -> dict[str, Any]:
    pack = next(iter(clip_packs().values()), {})
    specs = clip_specs()
    missing = [s for s in specs if not s.present()]
    return _row("creature_clips", str(pack.get("name", "Animal clips")), str(pack.get("what", "")),
                f"{pack.get('licence', '')}, by {pack.get('author', '')}", str(pack.get("page", "")),
                sum(s.size for s in (missing or specs)), bool(specs) and not missing, "extra-creature_clips",
                blocked="" if specs else "The download list has no animal clips.")


# --- the Ultra Detail sculpt pass -----------------------------------------------------------------------------------

ULTRA_DETAIL_LICENCE = ("MIT (Direct3D-V3 1.1, refine stage only). The image encoder is under Meta's DINOv3 License, "
                        "gated on Hugging Face.")
ULTRA_DETAIL_DINO_SENTENCE = (
    "Its picture encoder (DINOv3 ViT-H/16+) comes under Meta's DINOv3 License and is gated: sign in on Hugging Face, accept "
    f"the licence at {ultra_detail.DINO_PAGE}, download LICENSE.md, config.json, preprocessor_config.json and "
    "model.safetensors from there, and put them in {folder}. The app then finds them by itself.")


def ultra_detail_specs() -> list[Spec]:
    """The refine weights of the mode the clean-up uses, each with its pinned size and SHA-256."""
    root = ultra_detail.weights_dir()
    out = []
    for rel, (size, sha, need) in ultra_detail.D3D_FILES.items():
        if need != ultra_detail.MODE:
            continue
        out.append(Spec(id=f"ultra_detail:{rel}", name=f"Ultra Detail {rel}", urls=[ultra_detail.d3d_url(rel)],
                        dest=safepath.inside(root, rel), size=size, sha256=sha, page=ultra_detail.D3D_PAGE,
                        licence=ultra_detail.D3D_LICENCE, kind="project_file"))
    return out


def ultra_detail_row() -> dict[str, Any]:
    specs = ultra_detail_specs()
    missing = [s for s in specs if s.id.partition(":")[2] in ultra_detail.missing_d3d()]
    dino = ultra_detail.dino_variant()
    installed = not missing and dino is not None
    folder = ultra_detail.weights_dir() / ultra_detail.DINO_DIR
    dino_sentence = ULTRA_DETAIL_DINO_SENTENCE.format(folder=folder)
    # What the button fetches; with only the encoder left, the size of the files the person gets by hand
    size = sum(s.size for s in missing) if missing else (ultra_detail.DINO_VARIANTS["official"]["model.safetensors"][0] if dino is None else 0)
    what = ("Installed: the clean-up can bake a dense sculpt's fine detail into the normal map (the Ultra Detail switch)."
            if installed else
            "Not installed. An optional clean-up pass: a dense sculpt of the model (Direct3D-V3 1.1) whose fine detail is "
            "baked into the normal map. The shape and colours stay as built.")
    blocked = dino_sentence if (not missing and dino is None) else ""
    note = dino_sentence if (missing and dino is None) else ""
    return _row("ultra_detail", "Add Ultra Detail (sculpt detail in the normal map)", what, ULTRA_DETAIL_LICENCE,
                ultra_detail.D3D_PAGE, size, installed, "extra-ultra_detail", blocked=blocked, note=note)


# --- the animation packs ---------------------------------------------------------------------------------------------


def animation_packs() -> dict[str, dict[str, Any]]:
    return {k: v for k, v in (downloader.catalogue().get("animation_packs") or {}).items() if isinstance(v, dict) and v.get("files")}


def pack_folder(pack_id: str, pack: dict[str, Any]) -> Path:
    """Where the pack's files go: the folder backend/config.yaml names in clips_libraries."""
    return downloader.project_dir() / "data" / "animations" / pack_id / str(pack.get("folder", ""))


def animation_installed(pack_id: str, pack: dict[str, Any]) -> bool:
    check = str(pack.get("check_file", ""))
    configured = (get_settings().clips_libraries or {}).get(pack_id)
    if configured and Path(configured).is_file():
        return True
    folder = pack_folder(pack_id, pack)
    return any(Path(f["path"]).name == check and (folder / f["path"]).is_file() for f in pack["files"])


def animation_row(pack_id: str, pack: dict[str, Any]) -> dict[str, Any]:
    return _row(f"animation_{pack_id}", str(pack.get("name", pack_id)), str(pack.get("what", "")),
                f"{pack.get('licence', '')}, by {pack.get('author', '')}", str(pack.get("page", "")),
                int(pack.get("size_mb") or 0) * 1_000_000, animation_installed(pack_id, pack), f"extra-animation_{pack_id}", how="zip",
                note=("itch.io only hands the file over after a click, so you download it yourself and give it to the app here. "
                      + str(pack.get("click_text", ""))), size_about=True)


def _matching_entry(z: zipfile.ZipFile, rel: str, size: int, sha256: str) -> zipfile.ZipInfo | None:
    """The zip entry that is the pinned file `rel`, whatever folder the zip wraps it in. Only entries of the pinned size
    are read, so a zip cannot make the app unpack more than the list says."""
    for info in z.infolist():
        name = info.filename.replace("\\", "/")
        if info.is_dir() or info.file_size != size or not (name == rel or name.endswith("/" + rel)):
            continue
        h = hashlib.sha256()
        with z.open(info) as f:
            for chunk in iter(lambda: f.read(MB), b""):
                h.update(chunk)
        if h.hexdigest() == sha256.lower():
            return info
    return None


def unpack_animation(zip_path: Path, pack_id: str) -> list[Path]:
    """Check the zip against the pack's pins and write the pinned files into the pack folder. Nothing is written unless
    every pinned file is in the zip, and a file already there with other contents is left as it is."""
    pack = animation_packs().get(pack_id)
    if pack is None:
        raise DownloadError("no_pack", "There is no such pack.", "Press Check again.")
    name = str(pack.get("name", pack_id))
    folder = pack_folder(pack_id, pack)
    manual = "You can also unpack it with setup\\Setup-Extras.ps1 -Packs -Install, which does not compare the files."
    if not zipfile.is_zipfile(zip_path):
        raise DownloadError("not_zip", f"This is not a zip file. {name} comes as a .zip.", "If your browser unpacked it, choose the zip itself.")
    try:
        with zipfile.ZipFile(zip_path) as z:
            plan = []
            for f in pack["files"]:
                target = safepath.inside(folder, str(f["path"]))
                info = _matching_entry(z, str(f["path"]), int(f["size"]), str(f["sha256"]))
                if info is None:
                    raise DownloadError("bad_checksum", f"This zip is not the {name} this app was checked with: {f['path']} is missing or differs.",
                                        f"Download the free Standard zip from {pack.get('page', '')}. {manual}")
                if target.is_file():
                    if downloader.sha256_of(target).lower() == str(f["sha256"]).lower():
                        continue
                    raise DownloadError("in_the_way", f"Another file is already at {target}.", "Move it aside yourself, then give the app the zip again.")
                plan.append((info, target))
            written = []
            for info, target in plan:
                target.parent.mkdir(parents=True, exist_ok=True)
                part = target.with_name(target.name + ".part")
                with z.open(info) as r, part.open("wb") as w:
                    shutil.copyfileobj(r, w, MB)
                os.replace(part, target)
                downloader.record(f"{name}: {target.name}", target)
                written.append(target)
    except (zipfile.BadZipFile, safepath.UnsafePath) as e:
        raise DownloadError("damaged", "This zip file is damaged or unfinished.", "Download it again.") from e
    except OSError as e:
        raise downloader.classify(e, name, str(pack.get("page", "")), where=folder) from e
    return written


# --- the item finder -------------------------------------------------------------------------------------------------


def finder_dir() -> Path:
    return downloader.project_dir() / "local" / "finder"


def finder_lock() -> list[dict[str, Any]]:
    try:
        d = json.loads((downloader.project_dir() / FINDER_LOCK).read_text(encoding="utf-8"))
        return list(d.get("wheels") or [])
    except (OSError, ValueError):
        return []


def wheel_specs() -> list[Spec]:
    folder = finder_dir() / "wheels"
    return [Spec(id=f"finder-wheel:{w['name']}", name=f"{w['name']} {w['version']}", urls=[w["url"]], dest=folder / Path(w["file"]).name,
                 size=int(w["size"]), sha256=w["sha256"], licence=w.get("licence", ""), kind="project_file") for w in finder_lock()]


def environment_made() -> bool:
    return finder_setup.venv_python().is_file() and not (finder_dir() / MAKING_MARK).exists()


def finder_installed() -> bool:
    settings = get_settings()
    if getattr(settings, "finder_python", None) or getattr(settings, "finder_models", None):
        return item_suggest.installed(settings)  # the person keeps their own; the app only looks
    models = finder_setup.finder_specs()
    return environment_made() and bool(models) and all(s.present() for s in models)


def finder_blocked() -> str:
    by_hand = "Run setup\\Setup-ItemFinder.ps1 -Install instead."
    settings = get_settings()
    if getattr(settings, "finder_python", None) or getattr(settings, "finder_models", None):
        return "This computer's settings point the item finder somewhere else, so the app leaves it alone."
    if sys.platform != "win32" or platform.machine().upper() not in ("AMD64", "X86_64") or sys.version_info[:2] != FINDER_PYTHON:
        return f"The app can set this up only with its own Python {FINDER_PYTHON[0]}.{FINDER_PYTHON[1]} on 64-bit Windows. {by_hand}"
    if not finder_lock():
        return f"The package list {FINDER_LOCK} is missing. {by_hand}"
    return ""


def finder_row() -> dict[str, Any]:
    models = finder_setup.finder_specs()
    size = sum(s.size for s in models if not s.present())
    if not environment_made():
        size += sum(s.size for s in wheel_specs() if not s.present())
    return _row("item_finder", "Item finder",
                "Suggests which worn item to keep stiff, and finds items in pictures. Runs on the processor, in its own Python environment.",
                "Models Grounding DINO tiny and SAM 2.1 small: Apache-2.0. Python packages (PyTorch CPU and others): "
                "their own open source licences, listed in setup/finder-lock.json.",
                "https://huggingface.co/IDEA-Research/grounding-dino-tiny", size, finder_installed(), "extra-item_finder",
                blocked=finder_blocked())


def _finder_env() -> dict[str, str]:
    """The app's environment without anything that steers pip or Python elsewhere; temporary files stay by the finder."""
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(comfy_install.DROP_ENV)}
    tmp = finder_dir() / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    env.update({"TEMP": str(tmp), "TMP": str(tmp), "PIP_NO_CACHE_DIR": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1",
                "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
    return env


def _finder_log() -> Path:
    return downloader.project_dir() / "runtime" / "logs" / "item-finder-setup.log"


_LOAD_TEST = (
    "from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, Sam2Processor, Sam2Model\n"
    "AutoProcessor.from_pretrained('IDEA-Research/grounding-dino-tiny', local_files_only=True)\n"
    "AutoModelForZeroShotObjectDetection.from_pretrained('IDEA-Research/grounding-dino-tiny', local_files_only=True)\n"
    "Sam2Processor.from_pretrained('facebook/sam2.1-hiera-small', local_files_only=True)\n"
    "Sam2Model.from_pretrained('facebook/sam2.1-hiera-small', local_files_only=True)\n"
)


def _run_step(job: downloader.Job, what: str, argv: list[str], env: dict[str, str], run: Any) -> None:
    job.text = what
    if run(argv, finder_dir(), env, _finder_log(), job.cancel, 3600) != 0:
        raise DownloadError("setup_failed", f"{what} did not work.", f"The log is {_finder_log()}. Press Try again.")


def finish_finder(job: downloader.Job, make_env: bool, run: Any = None) -> None:
    """After the files are in place: check the model files, build the environment from the wheels (offline, every wheel
    checked against its SHA-256 again), and load the models once."""
    run = run or comfy_install._run
    models = finder_setup.finder_specs()
    for s in models:
        if downloader.sha256_of(s.dest, job.cancel).lower() != s.sha256.lower():
            raise DownloadError("bad_checksum", f"{s.dest} is not the pinned file.", "Move it aside yourself, then press Try again.")
        finder_setup.write_refs(s)
    base = finder_dir()
    base.mkdir(parents=True, exist_ok=True)
    env = _finder_env()
    venv = base / "venv"
    py = str(finder_setup.venv_python())
    if make_env:
        (base / MAKING_MARK).write_text("being made", encoding="utf-8")
        shutil.rmtree(venv, ignore_errors=True)  # only ever one the app left half made (see prepare_finder)
        _run_step(job, "Making its Python environment", [sys.executable, "-m", "venv", str(venv)], env, run)
        req = base / "requirements.lock.txt"
        req.write_text("".join(f"{w['name']}=={w['version']} --hash=sha256:{w['sha256']}\n" for w in finder_lock()), encoding="utf-8")
        _run_step(job, "Installing its Python packages (this takes a few minutes)",
                  [py, "-m", "pip", "install", "--no-index", "--find-links", str(base / "wheels"), "--require-hashes", "--no-deps",
                   "--only-binary", ":all:", "-r", str(req)], env, run)
    _run_step(job, "Trying the models once", [py, "-c", _LOAD_TEST], {**env, "HF_HOME": str(base / "hf"), "HF_HUB_OFFLINE": "1"}, run)
    (base / MAKING_MARK).unlink(missing_ok=True)
    if make_env:
        downloader.record("item finder Python environment", venv, "added", 0)
    for d in ("wheels", "tmp"):
        shutil.rmtree(base / d, ignore_errors=True)


def prepare_finder() -> tuple[list[Spec], bool]:
    """(files to fetch, whether the environment must be made). An environment the app did not leave half made is never
    removed: one with other package versions is reported for the person to move aside."""
    make_env = True
    if environment_made():
        have = finder_setup.installed_versions(finder_setup.venv_python())
        pins = {finder_setup._canon(w["name"]): w["version"] for w in finder_lock()}
        if have is None or finder_setup.pin_drift(pins, have):
            raise DownloadError("env_differs", "There is already an item finder environment with other packages.",
                                f"Move {finder_dir() / 'venv'} aside yourself, then press Try again.")
        make_env = False
    return (wheel_specs() if make_env else []) + finder_setup.finder_specs(), make_env


def start_finder(opener: Any = None, run: Any = None, wait: bool = False) -> downloader.Job:
    why = finder_blocked()
    if why:
        raise DownloadError("blocked", why)
    make: dict[str, bool] = {}

    def prepare(job: downloader.Job) -> list[Spec]:
        specs, make["env"] = prepare_finder()
        return specs

    return downloader.start_job("extra-item_finder", [], opener=opener, wait=wait, prepare=prepare,
                                after=lambda job: finish_finder(job, make["env"], run))


# --- native Pixal3D (pixal3d.cpp) ------------------------------------------------------------------------------------
# The step 3 builder "pixal3d_native" (pixal3d_native.py): pixal3d.cpp's Windows CUDA 12 build (trellis-cli, post-replay
# and their DLLs, taken out of the release zip by pin) and its single-view and multi-view GGUF weights, all under
# local/pixal3d-native. Every file is pinned in setup/pixal3d-native-lock.json. The multi-view set's encoder and decoders
# are the single-view set's files, linked rather than fetched twice.

NATIVE_ID = "pixal3d_native"
NATIVE_JOB = "extra-" + NATIVE_ID
NATIVE_LOCK = "setup/pixal3d-native-lock.json"
NATIVE_SENTENCE = ("Its picture encoder (dinov3.gguf) comes under Meta's DINOv3 licence, which you accept by typing the "
                   "sentence \"I accept the DINOv3 terms myself\". This box has no sentence box for it yet.")


def native_lock() -> dict[str, Any]:
    try:
        d = json.loads((downloader.project_dir() / NATIVE_LOCK).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def native_zip_spec(lock: dict[str, Any]) -> Spec:
    z = lock["program"]["zip"]
    root = pixal3d_native.install_root()
    return Spec(id=f"{NATIVE_ID}:zip", name=str(z["file"]), urls=[str(z["url"])], dest=safepath.inside(root / "download", str(z["file"])),
                size=int(z["size"]), sha256=str(z["sha256"]), page=str(lock["program"].get("page", "")),
                licence=str(lock.get("licence", "")), kind="project_file")


def native_model_specs(lock: dict[str, Any]) -> list[Spec]:
    """The weight files to fetch: the whole single-view set and the multi-view set's own files."""
    out = []
    for mode, ms in (lock.get("models") or {}).items():
        folder = pixal3d_native.models_dir(mode)
        for f in ms.get("files") or []:
            out.append(Spec(id=f"{NATIVE_ID}:{mode}/{f['path']}", name=f"Pixal3D native {mode} {f['path']}", urls=[str(f["url"])],
                            dest=safepath.inside(folder, str(f["path"])), size=int(f["size"]), sha256=str(f["sha256"]),
                            page=str(ms.get("page", "")), licence=str(lock.get("licence", "")),
                            licence_page=str(lock.get("licence_page", "")), optin=bool(f.get("optin")), kind="project_file"))
    return out


def native_program_targets(lock: dict[str, Any]) -> list[tuple[Path, dict[str, Any]]]:
    folder = pixal3d_native.bin_dir()
    return [(safepath.inside(folder, str(f["path"])), f) for f in lock["program"]["files"]]


def native_shared_targets(lock: dict[str, Any]) -> list[tuple[Path, Path, int]]:
    """(single-view file, multi-view place, pinned size) for each file the two sets share."""
    sizes = {f["path"]: int(f["size"]) for f in lock["models"]["sv"]["files"]}
    sv, mv = pixal3d_native.models_dir("sv"), pixal3d_native.models_dir("mv")
    return [(sv / n, mv / n, sizes[n]) for n in lock["models"]["mv"].get("shared_with_sv") or []]


def _has(path: Path, size: int) -> bool:
    try:
        return path.is_file() and path.stat().st_size == size
    except OSError:
        return False


def native_program_installed(lock: dict[str, Any]) -> bool:
    return all(_has(p, int(f["size"])) for p, f in native_program_targets(lock))


def native_installed(lock: dict[str, Any] | None = None) -> bool:
    """Every pinned file at its pinned size (sizes only, so the box stays quick; the install checked the hashes)."""
    lock = lock if lock is not None else native_lock()
    if not lock:
        return False
    return (native_program_installed(lock) and all(_has(s.dest, s.size) for s in native_model_specs(lock))
            and all(_has(m, n) for _s, m, n in native_shared_targets(lock)))


def native_blocked(lock: dict[str, Any]) -> str:
    if not lock:
        return f"The pin list {NATIVE_LOCK} is missing."
    if os.environ.get("VGAC_PIXAL3D_CLI") or os.environ.get("VGAC_PIXAL3D_MODELS"):
        return "This computer's settings point native Pixal3D somewhere else, so the app leaves it alone."
    if sys.platform != "win32" or platform.machine().upper() not in ("AMD64", "X86_64"):
        return "The app installs native Pixal3D only on 64-bit Windows with an NVIDIA card."
    return ""


def native_row() -> dict[str, Any]:
    lock = native_lock()
    installed = native_installed(lock)
    size, blocked = 0, native_blocked(lock)
    if lock:
        todo = [s for s in native_model_specs(lock) if not s.present()]
        size = sum(s.size for s in todo) + (0 if native_program_installed(lock) else int(lock["program"]["zip"]["size"]))
        job = downloader.job_status(NATIVE_JOB)
        if not blocked and any(s.optin for s in todo) and not (job and job["state"] == "working"):
            blocked = NATIVE_SENTENCE
    what = ("Installed: the Pixal3D native 3D builder can be chosen in the 3D step." if installed else
            "A 3D builder that runs Pixal3D directly on the graphics card, without ComfyUI, from one picture, the front and "
            "back, or all four sides. Needs an NVIDIA card with driver 575 or newer (CUDA 12.9). The program comes from "
            f"release {lock.get('program', {}).get('release', '')}; the weights are the Q8_0 single-view and multi-view sets.")
    return _row(NATIVE_ID, "Pixal3D native 3D builder", what, str(lock.get("licence", "")), str(lock.get("page", "")),
                size, installed, NATIVE_JOB, blocked=blocked)


def unpack_native(zip_path: Path, lock: dict[str, Any], cancel: threading.Event | None = None) -> list[Path]:
    """Write the pinned program files out of the release zip into bin/. Nothing is written unless every pinned file is in
    the zip; a file already there with other contents is left as it is."""
    targets = native_program_targets(lock)
    try:
        with zipfile.ZipFile(zip_path) as z:
            plan = []
            for target, f in targets:
                if cancel is not None and cancel.is_set():
                    raise downloader.Stopped()
                info = _matching_entry(z, str(f["path"]), int(f["size"]), str(f["sha256"]))
                if info is None:
                    raise DownloadError("bad_checksum", f"The Pixal3D native zip has no {f['path']} matching its pin.",
                                        "Press Try again. If it happens again, the release has changed.")
                if target.is_file():
                    if downloader.sha256_of(target, cancel).lower() == str(f["sha256"]).lower():
                        continue
                    raise DownloadError("in_the_way", f"Another file is already at {target}.", "Move it aside yourself, then press Try again.")
                plan.append((info, target))
            written = []
            for info, target in plan:
                target.parent.mkdir(parents=True, exist_ok=True)
                part = target.with_name(target.name + ".part")
                with z.open(info) as r, part.open("wb") as w:
                    shutil.copyfileobj(r, w, MB)
                os.replace(part, target)
                written.append(target)
    except zipfile.BadZipFile as e:
        raise DownloadError("damaged", "The Pixal3D native zip is damaged or unfinished.", "Press Try again.") from e
    return written


def link_native_shared(lock: dict[str, Any]) -> None:
    """Hard-link the shared encoder and decoders from the single-view set into the multi-view set (a copy where links
    cannot be made). A different file already in the multi-view folder is left alone and reported."""
    for src, dest, size in native_shared_targets(lock):
        if _has(dest, size):
            continue
        if dest.exists():
            raise DownloadError("in_the_way", f"Another file is already at {dest}.", "Move it aside yourself, then press Try again.")
        if not _has(src, size):
            raise DownloadError("missing", f"{src} is missing.", "Press Try again.")
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dest)
        except OSError:
            shutil.copyfile(src, dest)


def finish_native(job: downloader.Job, lock: dict[str, Any]) -> None:
    zspec = native_zip_spec(lock)
    if zspec.dest.is_file():
        job.text = "Taking the program out of its zip"
        unpack_native(zspec.dest, lock, job.cancel)
        zspec.dest.unlink(missing_ok=True)
        shutil.rmtree(zspec.dest.parent, ignore_errors=True)
    link_native_shared(lock)
    if not native_installed(lock):
        raise DownloadError("incomplete", "Some Pixal3D native files are still missing.", "Press Try again.")
    downloader.record("Pixal3D native (pixal3d.cpp)", pixal3d_native.install_root())


def start_native(typed: dict[str, str] | None = None, opener: Any = None, wait: bool = False) -> downloader.Job:
    lock = native_lock()
    why = native_blocked(lock)
    if why:
        raise DownloadError("blocked", why)
    accepted_gates = models_setup.accepted_for(typed or {})

    def prepare(job: downloader.Job) -> list[Spec]:
        models = native_model_specs(lock)
        for s in models:
            if s.optin and not s.present() and str(lock.get("gate", "")) not in accepted_gates:
                raise DownloadError("licence", f"{s.name} comes with a licence that has to be accepted first.", NATIVE_SENTENCE)
        job.accepted = {s.id for s in models if s.optin}
        return ([] if native_program_installed(lock) else [native_zip_spec(lock)]) + models

    return downloader.start_job(NATIVE_JOB, [], opener=opener, wait=wait, prepare=prepare, after=lambda job: finish_native(job, lock))


# Registered before the shared start route so this item can take the typed licence sentence ({"typed": {"dinov3": ...}}).
@router.post("/api/extras/" + NATIVE_ID + "/start")
def post_start_native(body: dict[str, Any] | None = Body(None)) -> dict[str, Any]:
    typed = (body or {}).get("typed") if isinstance(body, dict) else None
    try:
        start_native(typed if isinstance(typed, dict) else None)
    except DownloadError as e:
        raise HTTPException(400, f"{e.message} {e.fix}".strip()) from None
    return {"items": rows()}


# --- routes ----------------------------------------------------------------------------------------------------------


def rows() -> list[dict[str, Any]]:
    out = []
    makers = [pixal3d_row, native_row, *[lambda k=k, v=v: animation_row(k, v) for k, v in animation_packs().items()], finder_row,
              clips_row, ultra_detail_row]
    for make in makers:
        try:
            out.append(make())
        except Exception:  # noqa: BLE001  (one row that cannot be read must not take the others away)
            log.exception("an extra download could not be looked at")
    return out


@router.get("/api/extras")
def get_extras() -> dict[str, Any]:
    return {"items": rows()}


@router.post("/api/extras/{item_id}/start")
def post_start(item_id: str) -> dict[str, Any]:
    try:
        if item_id == "pixal3d":
            models_setup.start_set(PIXAL3D_SET, {}, only=PIXAL3D_ITEMS)
        elif item_id == "item_finder":
            start_finder()
        elif item_id == "creature_clips":
            downloader.start_job("extra-creature_clips", clip_specs())
        elif item_id == "ultra_detail":
            downloader.start_job("extra-ultra_detail", ultra_detail_specs())
        else:
            raise HTTPException(404, "There is no such download.")
    except DownloadError as e:
        if item_id == "pixal3d" and e.code == "licence":
            raise HTTPException(400, PIXAL3D_SENTENCE) from None
        raise HTTPException(400, f"{e.message} {e.fix}".strip()) from None
    return {"items": rows()}


@router.post("/api/extras/{item_id}/stop")
def post_stop(item_id: str) -> dict[str, Any]:
    downloader.stop_job("set-" + PIXAL3D_SET if item_id == "pixal3d" else "extra-" + item_id)
    return {"items": rows()}


_zip_lock = threading.Lock()


@router.post("/api/extras/{item_id}/zip")
async def post_zip(item_id: str, request: Request) -> dict[str, Any]:
    """The zip the person downloaded, streamed to disk, checked against the pins, unpacked, then removed. The person's
    own copy is not touched."""
    pack_id = item_id.removeprefix("animation_")
    pack = animation_packs().get(pack_id)
    if pack is None or pack_id == item_id:
        raise HTTPException(404, "There is no such pack.")
    limit = max(4 * int(pack.get("size_mb") or 0), 200) * MB
    too_big = f"This file is much bigger than \"{pack.get('name', pack_id)}\" should be. It is probably not the right one."
    if not _zip_lock.acquire(blocking=False):
        raise HTTPException(409, "A zip is already being checked. Wait for it to finish.")
    store = downloader.project_dir() / "data" / "animations" / pack_id
    upload = store / ".upload.zip"
    try:
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > limit:
            raise HTTPException(413, too_big)
        store.mkdir(parents=True, exist_ok=True)
        total = 0
        with upload.open("wb") as f:
            async for chunk in request.stream():
                total += len(chunk)
                if total > limit:
                    raise HTTPException(413, too_big)
                await asyncio.to_thread(f.write, chunk)
        await asyncio.to_thread(unpack_animation, upload, pack_id)
    except DownloadError as e:
        raise HTTPException(400, f"{e.message} {e.fix}".strip()) from None
    except OSError as e:
        pe = downloader.classify(e, str(pack.get("name", pack_id)), str(pack.get("page", "")), where=store)
        raise HTTPException(507 if pe.code == "no_space" else 500, f"{pe.message} {pe.fix}".strip()) from None
    finally:
        try:
            upload.unlink(missing_ok=True)
        except OSError:
            pass
        _zip_lock.release()
    return {"items": rows()}
