"""FastAPI application for Video Game Asset Creator: every endpoint in docs/API.md.

Run with: python -m uvicorn vgac.main:app --port 8765 --reload (from the backend folder).
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
from contextlib import asynccontextmanager
from email.utils import formatdate
from pathlib import Path
from typing import Any, Callable, Literal

import psutil
from PIL import Image
from fastapi import Depends, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from . import restart as restart_mod
from . import phone, serverlog
from . import report as bug_report_mod
from . import __version__, asset_size, assetdelete, autopilot, cardmem, change_resolve, change_words, compose, declared_parts, describe, estimates, fixes, guidance, handwork, library, lora_defaults, move_gate, own_images, paintsave, partial, people, pipeline, read_change, redo, reference, reshape, shape, safepath, tint
from .comfy import ComfyClient
from .config import BACKEND_DIR, get_settings
from .db import (JOB_STATUSES, STAGES, VERSION_STATUSES, Asset, Job, Project, ProjectFolder, Version, asset_to_dict, get_session, init_db, utcnow,
                 job_to_dict, project_to_dict, session_factory, version_to_dict, _iso, is_stopped)
from .events import bus
from .jobs import HOST, JUDGE, JobQueue, active_queue, free_ram_gb, job_kind
from . import item_suggest as _item_suggest  # noqa: E402
from .jobs import FINISHED_HOOKS as _FINISHED_HOOKS  # noqa: E402

if _item_suggest.after_rig not in _FINISHED_HOOKS:
    _FINISHED_HOOKS.append(_item_suggest.after_rig)  # WP-69: a finished rig queues the suggested worn item once
if compose.after_drawing not in _FINISHED_HOOKS:
    _FINISHED_HOOKS.append(compose.after_drawing)  # a drawing from the person's picture takes over when it succeeds
from .pipeline import PipelineError
from . import credits as credits_mod, step_defaults, hairlib, items, my_hair, comfy_find, comfy_install, hardware_setup, models_setup, setup_settings, tools_setup, user_addons, lora_folders

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("uvicorn.access").setLevel(logging.WARNING)  # vgac.access writes each request with its time
serverlog.quiet_client_logs()
log = logging.getLogger("vgac")

FRONTEND_DIST = BACKEND_DIR.parent / "frontend" / "dist"
HEALTH_STATS_MAX_AGE = 5.0  # seconds an instance's /system_stats answer is reused by /api/health (polled every 2 s)
HEALTH_WAIT_SECONDS = 1.0  # the most /api/health waits for a busy engine or card read; past it, the last answer is sent


@asynccontextmanager
async def lifespan(app: FastAPI):
    blocked = move_gate.blocking_reason()
    if blocked:  # a move of the big files is unfinished or unreadable: serve nothing (vgac/move_gate.py)
        raise RuntimeError(blocked)
    settings = get_settings()
    init_db()
    q = JobQueue(settings)  # registers itself as jobs.active_queue() for the API and the autopilot
    await q.start()
    autopilot.resume_all()
    for name in restart_mod.engines_to_start_again():  # after a restart with engines "restart": bring back what was running
        try:
            q.start_engine(name)
        except (KeyError, ValueError) as e:
            log.warning("could not start the graphics engine %s again after the restart: %s", name, e)
    log.info("library at %s, db at %s", settings.library_path, settings.db_path)
    loop_watch = asyncio.create_task(serverlog.watch_loop())  # writes a vgac.loop line when the loop is held
    await phone.listener.start(app)  # also listen on the Meshnet address for the owner's phone, when turned on (phone.py)
    try:
        yield
    finally:
        await phone.listener.stop()
        try:
            loop_watch.cancel()
            await loop_watch
        except asyncio.CancelledError:
            pass
        except Exception:  # the watcher is not meant to fail; its failure must not block the shutdown below
            log.warning("the event-loop watcher had failed", exc_info=True)
        finally:
            await q.stop()


app = FastAPI(title="Video Game Asset Creator", version=__version__, lifespan=lifespan)
app.include_router(own_images.router)  # start from your own images (own_images.py)
app.include_router(people.router)  # the people in a feature photo, for the suggested box (people.py)
app.include_router(__import__("vgac.bodymarks_api", fromlist=["router"]).router)  # Mark the body on step 2 (bodymarks_api.py)
app.include_router(__import__("vgac.parts_api", fromlist=["router"]).router)
app.include_router(__import__("vgac.pose_preview", fromlist=["router"]).router)  # the resting pose preview (WP-76, pose_preview.py)  # declared parts and where they are on a rig (parts_api.py)
app.include_router(user_addons.router)  # your own add-ons (user_addons.py)
app.include_router(lora_folders.router)  # the person's LoRA folders (lora_folders.py)
app.include_router(__import__("vgac.moves", fromlist=["router"]).router)  # "Add a move" and your own animation files (moves.py)
app.include_router(items.router)  # items: empty-handed characters and "Add an item" (items.py)
app.include_router(__import__("vgac.model_import", fromlist=["router"]).router)  # your own 3D model on step 3 (model_import.py)
app.include_router(my_hair.router)  # your own hairstyles: add, rename, remove (my_hair.py)
app.include_router(hairlib.router)  # hair from the library: the choice, the pick, the library's pictures (hairlib.py)
app.include_router(models_setup.router)  # the model sets: what is there, get a set, licence gates (models_setup.py)
app.include_router(__import__("vgac.extras", fromlist=["router"]).router)  # the extra downloads of the setup box (extras.py)
app.include_router(comfy_find.router)  # find and link the person's own ComfyUI; its node packs (comfy_find.py)
app.include_router(comfy_install.router)  # VGAC's own ComfyUI: install, stop, continue, remove, start its engines (comfy_install.py)
app.include_router(hardware_setup.router)  # read the cards and memory, propose and save the engines and step layout (hardware_setup.py)
app.include_router(tools_setup.router)  # find, link or get Blender; find or guide Unity (tools_setup.py)
app.include_router(phone.router)  # the app on the owner's phone over Meshnet (phone.py)
app.include_router(setup_settings.router)  # write this machine's settings from the setup card (setup_settings.py)
app.include_router(__import__("vgac.packs", fromlist=["router"]).router)  # get the hair library (and later the animation packs) from inside the app (packs.py)

# Exact origins the app is served from: the backend itself (the launcher and the built UI) and the Vite dev server
# (frontend/vite.config.ts, port 5173, proxying /api to this backend). Any other local port is a foreign page.
BACKEND_PORT = 8765
DEV_UI_PORT = 5173
ALLOWED_ORIGINS = frozenset(
    f"http://{host}:{port}" for host in ("127.0.0.1", "localhost", "[::1]") for port in (BACKEND_PORT, DEV_UI_PORT)
)


def is_allowed_origin(origin: str) -> bool:
    origin = origin.lower()
    return origin in ALLOWED_ORIGINS or origin in phone.allowed_origins()  # the phone's page, while it is served


app.add_middleware(
    CORSMiddleware,
    allow_origins=sorted(ALLOWED_ORIGINS),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# The server listens on loopback, and on this PC's Meshnet address for the owner's phone only when that is turned on
# (phone.py). The gate keeps loopback calls to loopback host names (DNS rebinding) and lets only the saved phone use the
# Meshnet address; the origin check below closes cross-site requests from a page in the user's browser.
app.add_middleware(phone.Gate)
app.add_middleware(serverlog.AccessLog)  # outermost: every HTTP request gets a timed vgac.access line


@app.exception_handler(PipelineError)
async def _pipeline_error(request: Request, exc: PipelineError) -> JSONResponse:
    return JSONResponse({"detail": exc.detail}, status_code=exc.status)


@app.middleware("http")
async def _block_foreign_origins(request: Request, call_next):
    origin = request.headers.get("origin")
    if origin and request.method not in ("GET", "HEAD", "OPTIONS") and not is_allowed_origin(origin):
        return JSONResponse({"detail": "cross-site requests are not allowed"}, status_code=403)
    return await call_next(request)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class StyleRule(BaseModel):
    """A project rule: `scope` is "all" or one asset category; `add` joins the picture prompt, `avoid` the negative prompt
    (only for picture models that take one)."""
    scope: str = Field(default="all", max_length=60)
    add: str = Field(default="", max_length=200)
    avoid: str = Field(default="", max_length=200)


class StyleLock(BaseModel):
    preset: str | None = None
    based_on: str | None = None  # a custom look (no preset) takes its pipeline settings from this look
    prompt_block: str = ""
    model: str | None = None
    loras: list[str] = Field(default_factory=list)
    palette: list[str] = Field(default_factory=list)
    negative: str = ""
    rules: list[StyleRule] = Field(default_factory=list, max_length=30)


class UnitySettingsIn(BaseModel):
    """Where and how assets land in the project's Unity project. `folder` is the folder under Assets."""
    folder: str = Field(default="VGAC", max_length=200)
    by_type: bool = False
    by_folder: bool = False
    preview_scene: bool = True
    import_format: str = Field(default="fbx", max_length=20)


class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    style_lock: StyleLock | None = None
    platform_target: str = "pc_mid"
    unity_project_path: str | None = None
    unity_settings: UnitySettingsIn | None = None


class FolderIn(BaseModel):
    name: str = Field(min_length=1, max_length=60)


class ProjectPatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    style_lock: StyleLock | None = None
    platform_target: str | None = None
    unity_project_path: str | None = None
    unity_settings: UnitySettingsIn | None = None


class DeclaredPartIn(BaseModel):
    """A part the character has (declared_parts.py): a name and what it is for."""
    name: str = Field(max_length=200)
    kind: str | None = Field(default=None, max_length=20)  # none: from the name (declared_parts.kind_from_name)


class HoverIn(BaseModel):
    """The Hover settings (declared_parts.HOVER_OFF): each slider 0 (off) to 1 (a lot), the circle tick and the speed."""
    bob_x: float = Field(default=0.0, ge=0.0, le=1.0)  # side to side
    bob_y: float = Field(default=0.0, ge=0.0, le=1.0)  # forward and back
    bob_z: float = Field(default=0.0, ge=0.0, le=1.0)  # up and down (z is always up)
    tilt: float = Field(default=0.0, ge=0.0, le=1.0)
    circle: bool = False  # bob_x and bob_y take turns, so the object goes round
    speed: float = Field(default=0.5, ge=0.0, le=1.0)  # 0 half speed, 0.5 the 2 second loop, 1 double speed


def _movement(value: list[str] | None, category: str) -> list[str] | None:
    from . import declared_parts

    try:
        return declared_parts.clean_movement(value, category)
    except declared_parts.PartError as e:
        raise HTTPException(400, str(e))


def _hover_values(body: HoverIn) -> dict[str, float] | None:
    """The stored Hover values: None when every slider is at 0 (no hover, no clip)."""
    from . import declared_parts

    values = declared_parts.clean_hover(body.model_dump())
    return values if declared_parts.hover_on(values) else None


class AssetIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    category: str
    style_preset: str
    platform_target: str | None = None
    prompt: str = ""
    parts: list[DeclaredPartIn] | None = Field(default=None, max_length=32)
    concept_model: str | None = None
    # Start from a picture: the person's own concept picture (base64 or a data: URL); the description may stay empty.
    image: str | None = Field(default=None, max_length=own_images.IMAGE_FIELD_MAX)
    # Carried items found in the description (items.detect): "separate" (the default) makes the character
    # empty-handed and each item its own linked asset; "keep" leaves them part of the body.
    items: Literal["separate", "keep"] | None = None
    # Hair from the library (hairlib.py): "library" builds the model bald and fits a ready-made hairstyle; "model" or
    # nothing is today's hair.
    hair: Literal["model", "library"] | None = None
    # "The face matters": False skips the face detail pass in step 4 (db.Asset.face_matters).
    face_matters: bool | None = None
    # "Make it move" on or off (db.Asset.make_it_move); None = the category's default (off for a solid object or building).
    make_it_move: bool | None = None
    # "Build views" (reference.BUILD_VIEWS_OPTIONS): "all_sides" (default), "front_back", or "single".
    build_views: str | None = None
    # Hover (db.Asset.hover): the sliders (bob_x, bob_y, bob_z, tilt), each 0 to 1, circle and speed; None = the description
    # decides (declared_parts.default_hover).
    hover: HoverIn | None = None
    # "How does it move?" for a vehicle (declared_parts.MOVEMENTS); None or empty = the description decides.
    movement: list[str] | None = Field(default=None, max_length=16)
    # What the character is made of (db.Asset.wears_armour / body_is_metal): the person's own answer; None = not stated.
    wears_armour: bool | None = None
    body_is_metal: bool | None = None
    # "How big is it?" (asset_size.py): only the person's own answer; None = the description decides.
    size: dict[str, Any] | None = None
    # The project folder the asset goes in (PL-195); None = no folder. The asset's variants follow it.
    folder_id: str | None = None
    # The person chose a look other than the project's on purpose ("Use a different look for this asset"). Without it
    # a look that differs from the project's is refused (_check_project_look).
    different_look: bool | None = None
    # Feature photos (compose.py): the person's own pictures of a face, a body, an outfit or anything else. Step 1 is
    # then ONE picture combined from them (with `image` first when given); a human's first face picture is also kept
    # as the asset's own face close-up for the step 4 face pass.
    features: list[compose.FeatureIn] | None = Field(default=None, max_length=compose.PICTURES_MAX)
    # The person's own LoRAs for combining the feature photos (compose.py): {id: off | subtle | normal | strong}.
    edit_addons: dict[str, str] | None = None
    # What step 1 draws from `image` (partial.py): {shows: part | whole, drawing, what, details}. None, or the whole
    # thing with nothing asked, is today's route.
    build: dict[str, Any] | None = None


class AssetPatch(BaseModel):
    # "How big is it?" (asset_size.py). Sent as {} to take the answer back; left out, it does not change.
    size: dict[str, Any] | None = None
    name: str | None = Field(default=None, min_length=1, max_length=200)
    prompt: str | None = None
    category: str | None = None
    parts: list[DeclaredPartIn] | None = Field(default=None, max_length=32)
    platform_target: str | None = None
    style_preset: str | None = None
    face_matters: bool | None = None
    make_it_move: bool | None = None
    build_views: str | None = None
    hover: HoverIn | None = None  # the Hover settings; every slider at 0 turns it off
    movement: list[str] | None = Field(default=None, max_length=16)  # empty = not answered; sets parts and hover
    wears_armour: bool | None = None
    body_is_metal: bool | None = None
    show_on_project: bool | None = None
    # Sent as null to take the asset out of its folder; left out, the folder does not change (PL-195).
    folder_id: str | None = None


class RunIn(BaseModel):
    parent_version_id: str | None = None
    # Try again: start from the settings the person chose on this version of the same step (redo.py), under `params`.
    again_of: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    count: int = Field(default=1, ge=1, le=4)


class RefineIn(BaseModel):
    instruction: str = Field(min_length=1, max_length=4000)
    view: str | None = None
    # Check all sides: several views redrawn together in one new version (instead of `view`).
    views: list[str] | None = Field(default=None, max_length=len(reference.TURNAROUND_VIEWS))
    mask_png: str | None = Field(default=None, max_length=6_000_000)
    # Experimental: a second picture the concept refine passes to the edit model (own_images.write_reference).
    reference_image: str | None = Field(default=None, max_length=own_images.IMAGE_FIELD_MAX)
    params: dict[str, Any] = Field(default_factory=dict)
    # The failed checks this redraw is meant to fix (fixes.compose made the instruction); stored as params.fix_for.
    fix_for: list[str] | None = Field(default=None, max_length=12)
    # The person's own LoRAs for this refine only (picture_loras.py): {id: off | subtle | normal | strong}. Never inherited.
    edit_addons: dict[str, str] | None = None


def _edit_choices(value: Any) -> dict[str, str] | None:
    """The person's LoRA choices for a picture-edit use, checked (reference.clean_edit_choices); 400 with the plain message."""
    if value is None:
        return None
    try:
        return reference.clean_edit_choices(value, "edit_addons")
    except ValueError as e:
        raise HTTPException(400, str(e))


class FixPlanIn(BaseModel):
    checks: list[str] = Field(default_factory=list, max_length=12)


class AdjustIn(BaseModel):
    params: dict[str, Any] = Field(default_factory=dict)


class PaintIn(BaseModel):
    # The colour picture as the panel drew it (PNG, glTF row order) and its edit mask (white where painted). Optional:
    # a save may paint only the shine or the metal picture (WP-32). shine_* and metal_* are the same for those two.
    picture_png: str | None = Field(default=None, min_length=1, max_length=paintsave.MAX_PICTURE_B64)
    mask_png: str | None = Field(default=None, min_length=1, max_length=paintsave.MAX_PICTURE_B64)
    shine_png: str | None = Field(default=None, min_length=1, max_length=paintsave.MAX_PICTURE_B64)
    shine_mask_png: str | None = Field(default=None, min_length=1, max_length=paintsave.MAX_PICTURE_B64)
    metal_png: str | None = Field(default=None, min_length=1, max_length=paintsave.MAX_PICTURE_B64)
    metal_mask_png: str | None = Field(default=None, min_length=1, max_length=paintsave.MAX_PICTURE_B64)
    glow_png: str | None = Field(default=None, min_length=1, max_length=paintsave.MAX_PICTURE_B64)
    glow_mask_png: str | None = Field(default=None, min_length=1, max_length=paintsave.MAX_PICTURE_B64)
    strokes: list[dict[str, Any]] = Field(default_factory=list)


class SmoothIn(BaseModel):
    # Smooth the paint (WP-24): "light" or "strong" (paintsave.SMOOTH_STRENGTHS).
    strength: Literal["light", "strong"]


class ShapeIn(BaseModel):
    # Separate a fused arm (WP-26, shape.py). Parameters only; the server checks them again (separate.check_params).
    operation: Literal["separate"] = "separate"
    side: Literal["L", "R", "both"] = "both"
    gap: float = Field(default=0.006, ge=0.002, le=0.02)  # metres
    start: float = Field(default=0.3, ge=0.15, le=0.6)  # share of the upper arm from the shoulder joint


class ReshapeIn(BaseModel):
    # The Touch up shape brushes (reshape.py). One entry per mesh part: vertex_count, the ids moved with their
    # positions before ("from") and after ("to"), and the ids of removed loose pieces.
    meshes: list[dict[str, Any]] = Field(min_length=1, max_length=64)


class DescribeIn(BaseModel):
    # Touch up "Describe a change" (describe.py). mask_png: a PNG the size of the colour picture (glTF row order), white
    # on the marked texels. view: the direction the person was looking, from the eye into the model, in the model's axes.
    instruction: str = Field(min_length=1, max_length=describe.MAX_INSTRUCTION)
    mask_png: str = Field(min_length=1)
    view: list[float] = Field(min_length=3, max_length=3)
    relief: bool = False
    seed: int | None = None


class JudgeIn(BaseModel):
    mode: str = "metrics"


class FeedbackIn(BaseModel):
    thumbs: Literal["up", "down"] | None = None
    note: str | None = Field(default=None, max_length=1000)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_queue = pipeline.queue
_params = pipeline.validate_params
_version = pipeline.get_version


def _size(category: str, value: dict[str, Any] | None) -> dict[str, Any] | None:
    try:
        return asset_size.clean(category, value)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None


def _remember_size(db: Session, a: Asset, stage: str, request: dict[str, Any] | None) -> None:
    """A size set at step 4 (its knob or a Fix) is the person's answer about the asset."""
    if stage != "prep":
        return
    answer = asset_size.from_request(a.category, request, a.size)
    if answer is not None:
        a.size = answer
        db.commit()


@app.get("/api/size-reading")
def size_reading(category: str, prompt: str = "") -> dict[str, Any]:
    """What the app takes the size to be from a description, and why: shown in the "How big is it?" field."""
    _validate_category(category)
    return asset_size.reading(category, prompt)


def _check_concept_model(field: str, mid: str | None) -> None:
    """A concept model id must be one of the concept models in data/models.yaml."""
    if mid and mid not in reference.concept_models():
        raise HTTPException(400, f"{field} must be one of {reference.concept_models()}")


def _check_mask(mask_b64: str | None) -> None:
    if mask_b64:
        from .stages import decode_mask

        try:
            decode_mask(mask_b64)
        except ValueError as e:
            raise HTTPException(400, str(e))


def _check_unity_project(path: str | None) -> str | None:
    """A Unity project the export may write into: an existing folder with Assets and ProjectSettings inside."""
    path = (path or "").strip()
    if not path:
        return None
    p = Path(path)
    if not p.is_absolute():
        raise HTTPException(400, "unity_project_path must be an absolute folder path")
    if not (p / "Assets").is_dir() or not (p / "ProjectSettings").is_dir():
        raise HTTPException(400, "unity_project_path is not a Unity project (no Assets and ProjectSettings folders)")
    return str(p.resolve())


def _unity_settings(body: UnitySettingsIn) -> dict[str, Any]:
    from .stages import export as export_stage

    try:
        folder = export_stage.unity_folder(body.folder)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if body.import_format not in ("fbx", "glb_gltfast"):
        raise HTTPException(400, f"unknown import_format {body.import_format!r}; choose 'fbx' or 'glb_gltfast'")
    return {"folder": folder, "by_type": body.by_type, "by_folder": body.by_folder,
            "preview_scene": body.preview_scene, "import_format": body.import_format}


def _project(db: Session, pid: str) -> Project:
    p = db.get(Project, pid)
    if p is None:
        raise HTTPException(404, "project not found")
    return p


def _asset(db: Session, aid: str) -> Asset:
    a = db.get(Asset, aid)
    if a is None:
        raise HTTPException(404, "asset not found")
    return a


def _validate_platform(pid: str) -> None:
    try:
        reference.platform(pid)
    except KeyError as e:
        raise HTTPException(400, str(e))


def _check_style_rules(lock: dict[str, Any]) -> None:
    """The project rules in a style lock: each scope is "all" or a known asset category, and the add and avoid text is
    cleaned (spaces collapsed); a rule with neither line is dropped. Stored back into the lock."""
    known = {c["id"] for c in reference.categories()}
    out = []
    for r in lock.get("rules") or []:
        scope = str(r.get("scope") or "all").strip()
        if scope != "all" and scope not in known:
            raise HTTPException(400, f"A project rule is for an asset type this app does not have: {scope}.")
        add = " ".join(str(r.get("add") or "").split())
        avoid = " ".join(str(r.get("avoid") or "").split())
        if add or avoid:
            out.append({"scope": scope, "add": add, "avoid": avoid})
    lock["rules"] = out


def _validate_style(sid: str) -> None:
    if sid not in {s["id"] for s in reference.styles()}:
        raise HTTPException(400, f"unknown style_preset {sid!r}; see GET /api/styles")


def _folder_name(db: Session, pid: str, name: str, own_id: str | None = None) -> str:
    """A folder name: trimmed, not empty, and not the same as another folder's in this project (any letter case)."""
    clean = name.strip()
    if not clean:
        raise HTTPException(400, "folder name must not be empty")
    for f in db.scalars(select(ProjectFolder).where(ProjectFolder.project_id == pid)).all():
        if f.id != own_id and f.name.casefold() == clean.casefold():
            raise HTTPException(409, f"this project already has a folder named {f.name}")
    return clean


def _folder_of(db: Session, pid: str, fid: str | None) -> str | None:
    """The folder id checked against the project: None stays None, a folder of another project is refused."""
    if fid is None:
        return None
    f = db.get(ProjectFolder, fid)
    if f is None or f.project_id != pid:
        raise HTTPException(404, "folder not found in this project")
    return f.id


def _check_project_look(p: Project, body: "AssetIn") -> None:
    """An asset follows its project's look unless the request says the person chose another one on purpose. A project
    with no look set (no preset in its style lock) accepts any look, as before."""
    want = (p.style_lock or {}).get("preset")
    if not want or body.style_preset == want or body.different_look is True:
        return

    def label(sid: str) -> str:
        return next((str(s.get("label") or sid) for s in reference.styles() if s["id"] == sid), sid)

    raise HTTPException(
        400,
        f"This project's look is {label(want)}, but this asset was sent with the look {label(body.style_preset)}. "
        f"Use {label(want)} for the asset, or choose \"Use a different look for this asset\" to make it on purpose.",
    )


def _validate_category(cid: str) -> None:
    try:
        reference.category(cid)
    except KeyError as e:
        raise HTTPException(400, str(e))


def _declared(items: list[DeclaredPartIn] | None, category: str | None) -> list[dict[str, str]]:
    from . import declared_parts

    try:
        return declared_parts.normalize([p.model_dump() for p in items or []], category)
    except declared_parts.PartError as e:
        raise HTTPException(400, str(e))


# ---------------------------------------------------------------------------
# Health and reference data
# ---------------------------------------------------------------------------


_cards_read: asyncio.Future[Any] | None = None


async def _health_cards() -> list[Any] | None:
    """The driver's card memory for /api/health: one read at a time in a thread, waited on for HEALTH_WAIT_SECONDS.
    Past that the last read is used, so a slow nvidia-smi cannot hold the health answer up."""
    global _cards_read
    if _cards_read is None or _cards_read.done() or _cards_read.get_loop() is not asyncio.get_running_loop():
        _cards_read = asyncio.ensure_future(asyncio.to_thread(cardmem.read))
    done, _ = await asyncio.wait({_cards_read}, timeout=HEALTH_WAIT_SECONDS)
    if _cards_read in done:
        try:
            return _cards_read.result()
        except Exception:  # noqa: BLE001
            return None
    return cardmem.last()


@app.get("/api/health")
async def health() -> dict[str, Any]:
    """Polled every 2 s by the desktop launcher: it reuses the queue's ComfyUI clients and their cached /system_stats."""
    settings = get_settings()
    queue = active_queue()
    clients = {name: (queue.clients.get(name) if queue else None) or _health_client(name, inst.url) for name, inst in settings.instances.items()}
    summaries, cards = await asyncio.gather(asyncio.gather(*(c.health_vram_summary(HEALTH_STATS_MAX_AGE) for c in clients.values())),
                                            _health_cards())
    await asyncio.to_thread(hardware_setup.see_cards, cards)
    st = queue.status() if queue else {}
    instances = {}
    for (name, inst), summary in zip(settings.instances.items(), summaries):
        # `memory`: the card's own figures from the driver (every program on it), else the engine's own view,
        # labelled by `source`. `working`: the app has a job on the card or lent it. `busy_outside`: something
        # else is using it while the app is not.
        card = cardmem.card_of(settings, name, summary, cards)
        s = st.get(name, {})
        working = bool(s.get("in_use") or s.get("current_job_id") or s.get("lent_to"))
        instances[name] = {"url": clients[name].base_url, "gpu": inst.gpu, "role": inst.role, **summary,
                           "enabled": queue.is_enabled(name) if queue else True,
                           "memory": cardmem.describe(card, summary), "working": working,
                           "activity": estimates.activity(s) if working else None,
                           "busy_outside": cardmem.outside_use(summary, card, working),
                           "no_card": not summary.get("reachable") and hardware_setup.card_missing()}
    # blender and unity: the program's path when the file is there, else None (not set up).
    instances[HOST] = {"role": "blender, unity", "reachable": True,
                       **{k: str(p) if p and Path(p).is_file() else None
                          for k, p in (("blender", settings.blender_exe), ("unity", settings.unity_exe))}}
    vm = psutil.virtual_memory()
    return {
        "ok": True,
        "version": __version__,
        "backend": restart_mod.identity(),
        "instances": instances,
        "host": {
            "ram_total_bytes": vm.total,
            "ram_free_bytes": vm.available,
            "ram_free_gb": round(free_ram_gb(), 1),
            "min_free_ram_gb": settings.min_free_ram_gb,
            "cpu_percent": psutil.cpu_percent(interval=None),
        },
        "queue": queue.status() if queue else {},
        "ws_subscribers": bus.subscribers,
        "stages": list(STAGES),
        "job_statuses": list(JOB_STATUSES),
        "version_statuses": list(VERSION_STATUSES),
    }


SETUP_CACHE_SECONDS = 60.0
SETUP_JOIN_SECONDS = 15.0  # a running check older than this may be waiting for an engine that hangs: nobody else waits for it
# report and at: the last report and when it was made. run: which of the `runs` checks started so far it came from. change: a mark
# that is new after every settings change. made_under: what the report holds for, the change mark and the cards that were off.
_setup_cache: dict[str, Any] = {"at": 0.0, "report": None}
_setup_running: dict[str, Any] = {}  # the check started last: task, at, and under (what its report will hold for)
setup_settings.after_change.append(lambda: _setup_cache.update(at=0.0, report=None, change=object()))


@app.get("/api/setup")
async def setup_check(refresh: bool = False) -> dict[str, Any]:
    """Is everything the app needs in place? (preflight.py): {summary: {ok, fails, warns, unknown, affected}, items,
    groups, checked_at}. Kept for 60 s, or until a setting changes or a card is turned on or off; ?refresh=1 checks again
    now. Read-only: it asks each graphics engine about one node at a time and reports only found or missing for each
    expected model file. A request that comes while a check runs takes that check's answer when it is still the right one;
    ?refresh=1 always starts its own."""
    import time as _time

    now, c = _time.monotonic(), _setup_cache
    queue = active_queue()
    under = (c.get("change"), frozenset(queue.disabled) if queue else frozenset())
    if not refresh and c["report"] is not None and c.get("made_under") == under and now - c["at"] < SETUP_CACHE_SECONDS:
        return c["report"]
    task = _setup_running.get("task")
    if (refresh or task is None or task.done() or task.get_loop() is not asyncio.get_running_loop()
            or _setup_running["under"] != under or now - _setup_running["at"] >= SETUP_JOIN_SECONDS):
        task = asyncio.ensure_future(_run_setup_check(under))
        _setup_running.update(task=task, at=now, under=under)
    return await asyncio.shield(task)  # a request that is given up on does not end the check for the others


async def _run_setup_check(under: tuple[Any, frozenset[str]]) -> dict[str, Any]:
    import time as _time

    from . import firstrun, preflight

    run = _setup_cache["runs"] = _setup_cache.get("runs", 0) + 1
    settings = get_settings()
    queue = active_queue()
    clients = {name: (queue.clients.get(name) if queue else None) or _health_client(name, inst.url)
               for name, inst in settings.instances.items()}
    items = await preflight.run_checks(settings, clients, disabled=set(under[1]),
                                       supervisor=queue.supervisor if queue else None)
    rep = preflight.report(items)
    rep["first_run"] = await asyncio.to_thread(lambda: firstrun.first_run(
        settings, items, queue.supervisor if queue else None, restart=setup_settings.restart_needed()))
    rep["no_card"] = await asyncio.to_thread(hardware_setup.no_card_note)  # "" when an NVIDIA card answers
    if run > _setup_cache.get("run", 0):  # a check that started later and was quicker has the newer report
        _setup_cache.update(at=_time.monotonic(), report=rep, run=run, made_under=under)
    return rep


_health_clients: dict[str, ComfyClient] = {}


def _health_client(name: str, url: str) -> ComfyClient:
    """A client for health checks while no queue runs (kept, so its cache holds between polls)."""
    c = _health_clients.get(name)
    if c is None or c.base_url != url.rstrip("/"):
        c = _health_clients[name] = ComfyClient(url, name=name)
    return c


@app.get("/api/declared-parts/moving")
def declared_part_moves(category: str, name: list[str] = Query(default=[])) -> dict[str, bool]:
    """Whether any of the named parts is a moving one for this category (declared_parts.kind_from_name): the setup form
    ticks Make it move when the person names one. Names only; nothing is saved."""
    from . import declared_parts

    if category not in {c["id"] for c in reference.categories()}:
        raise HTTPException(400, f"unknown category {category!r}")
    return {"moving": any(declared_parts.kind_from_name(n, category) in declared_parts.MOVING_KINDS for n in name)}


@app.get("/api/categories")
def categories() -> list[dict[str, Any]]:
    return [{"id": c["id"], "label": c["label"], "rig_engine": c["rig_engine"], "symmetric": bool(c["symmetric"]), "pose_block": c["pose_block"],
             "size_m": c["size_m"], "size_axis": c.get("size_axis"), "size_word": c.get("size_word"),
             "size_label": c.get("size_label"), "size_hint": c.get("size_hint"), "parts_default": c.get("parts_default", []), "budgets": c.get("budgets", {}),
             "views": c.get("views"), "lod_ratios": c.get("lod_ratios"), "topology": c.get("topology"), "input_view_default": c.get("input_view_default"),
             "skips": list(c.get("skips") or []), "moves_by_default": bool(c.get("moves_by_default", True)), "noun": reference.CATEGORY_NOUNS.get(c["id"]) or str(c["label"]).lower(),
             "group": reference.category_group(c["id"]), "even_finish": bool(c.get("even_finish")),
             "complete": partial.public(c)}
            for c in sorted(reference.categories(), key=lambda c: reference.category_order(c["id"]))]


@app.get("/api/models")
def models_() -> list[dict[str, Any]]:
    """The concept painters from data/models.yaml: id, label, description, name, licence, version, default_steps, negative."""
    return reference.models_public()


@app.get("/api/credits")
def credits_() -> dict[str, Any]:
    """The Credits page: who made what the app builds on, with licences, in groups (vgac/credits.py)."""
    return credits_mod.credits()


@app.get("/api/styles")
def styles() -> list[dict[str, Any]]:
    return [{"id": s["id"], "label": s["label"], "model": s["model"], "prompt_block": s["prompt_block"]} for s in reference.styles()]


@app.get("/api/platforms")
def platforms() -> list[dict[str, Any]]:
    return reference.platforms()


@app.get("/api/stages")
def stages_(category: str | None = None, db: Session = Depends(get_session)) -> list[dict[str, Any]]:
    # estimate_seconds: from the last runs on this machine when there are some (of this category when it is given), else
    # the default in guidance.
    return estimates.with_history(db, reference.stages(), category)


@app.get("/api/check-tiers")
def check_tiers_() -> dict[str, Any]:
    """The one table of how much each check matters (check_tiers.py): tier labels, ids and patterns."""
    from . import check_tiers
    return check_tiers.served()


@app.get("/api/style-presets")
def style_presets_() -> list[dict[str, Any]]:
    return reference.style_presets()


@app.get("/api/recipe")
def recipe_(style: str = "painted", category: str = "humanoid", platform: str = "pc_mid") -> dict[str, Any]:
    """The resolved recipe for a style, category and platform, plus addon_entries: every add-on that works with the
    recipe's painter or the turnaround, with label, help, strengths, required, on and strength."""
    try:
        return reference.recipe_public(style, category, platform)
    except KeyError as e:
        raise HTTPException(400, str(e.args[0]))


@app.get("/api/suggest")
def suggest_(category: str = "humanoid", style: str = "painted", platform: str = "pc_mid", project_id: str | None = None,
             db: Session = Depends(get_session)) -> dict[str, Any]:
    from . import guidance
    lock = _project(db, project_id).style_lock if project_id else None
    res = guidance.suggest(category, style, platform, reference.categories(), reference.styles(), reference.platforms(), lock)
    return estimates.suggest_with_history(db, res, category, platform)


# ---------------------------------------------------------------------------
# Projects
# ---------------------------------------------------------------------------


@app.get("/api/projects")
def list_projects(db: Session = Depends(get_session)) -> list[dict[str, Any]]:
    """Every project, newest first, with a summary for the Projects page: asset_count, up to four cover
    pictures (the kept concept of the newest assets whose "Show on the project tile" is on) and last_activity (newest
    asset or version)."""
    projects = db.scalars(select(Project).order_by(Project.created_at.desc())).all()
    assets = db.execute(select(Asset.id, Asset.project_id, Asset.created_at, Asset.show_on_project).order_by(Asset.created_at.desc())).all()
    covers: dict[str, str] = {}
    for v in db.scalars(select(Version).where(Version.stage == "concept", Version.selected == True)).all():  # noqa: E712
        pic = v.files.get("cutout") or v.files.get("image")
        if pic:
            covers[v.asset_id] = pic
    latest = dict(db.execute(select(Version.asset_id, func.max(Version.created_at)).group_by(Version.asset_id)).all())
    by_project: dict[str, list[Any]] = {}
    for row in assets:
        by_project.setdefault(row.project_id, []).append(row)
    out: list[dict[str, Any]] = []
    for p in projects:
        rows = by_project.get(p.id, [])
        times = [t for r in rows for t in (r.created_at, latest.get(r.id)) if t is not None]
        d = project_to_dict(p)
        d["asset_count"] = len(rows)
        d["covers"] = [covers[r.id] for r in rows if r.id in covers and r.show_on_project is not False][:4]
        d["last_activity"] = _iso(max(times)) if times else d["created_at"]
        out.append(d)
    return out


@app.post("/api/projects", status_code=201)
def create_project(body: ProjectIn, db: Session = Depends(get_session)) -> dict[str, Any]:
    _validate_platform(body.platform_target)
    lock = (body.style_lock or StyleLock()).model_dump()
    _check_concept_model("style_lock.model", lock.get("model"))
    _check_style_rules(lock)
    p = Project(name=body.name, platform_target=body.platform_target)
    p.unity_project_path = _check_unity_project(body.unity_project_path)
    if body.unity_settings is not None:
        p.unity_settings = _unity_settings(body.unity_settings)
    p.style_lock = lock
    db.add(p)
    db.commit()
    db.refresh(p)
    return project_to_dict(p)


@app.get("/api/projects/{pid}")
def get_project(pid: str, db: Session = Depends(get_session)) -> dict[str, Any]:
    return project_to_dict(_project(db, pid))


@app.put("/api/projects/{pid}")
def update_project(pid: str, body: ProjectPatch, db: Session = Depends(get_session)) -> dict[str, Any]:
    p = _project(db, pid)
    if body.unity_project_path is not None:
        p.unity_project_path = _check_unity_project(body.unity_project_path)
    if body.unity_settings is not None:
        p.unity_settings = _unity_settings(body.unity_settings)
    if body.name is not None:
        p.name = body.name
    if body.platform_target is not None:
        _validate_platform(body.platform_target)
        p.platform_target = body.platform_target
    if body.style_lock is not None:
        lock = body.style_lock.model_dump()
        _check_concept_model("style_lock.model", lock.get("model"))
        _check_style_rules(lock)
        p.style_lock = lock
    db.commit()
    db.refresh(p)
    return project_to_dict(p)


@app.get("/api/projects/{pid}/folders")
def list_folders(pid: str, db: Session = Depends(get_session)) -> list[dict[str, Any]]:
    """The project's folders in the order they were made, each with its asset_count (PL-195)."""
    _project(db, pid)
    counts = dict(db.execute(select(Asset.folder_id, func.count(Asset.id)).where(Asset.project_id == pid)
                             .group_by(Asset.folder_id)).all())
    rows = db.scalars(select(ProjectFolder).where(ProjectFolder.project_id == pid).order_by(ProjectFolder.created_at)).all()
    return [{"id": f.id, "project_id": pid, "name": f.name, "asset_count": int(counts.get(f.id, 0))} for f in rows]


@app.post("/api/projects/{pid}/folders", status_code=201)
def create_folder(pid: str, body: FolderIn, db: Session = Depends(get_session)) -> dict[str, Any]:
    _project(db, pid)
    f = ProjectFolder(project_id=pid, name=_folder_name(db, pid, body.name))
    db.add(f)
    db.commit()
    db.refresh(f)
    return {"id": f.id, "project_id": pid, "name": f.name, "asset_count": 0}


@app.put("/api/folders/{fid}")
def rename_folder(fid: str, body: FolderIn, db: Session = Depends(get_session)) -> dict[str, Any]:
    f = db.get(ProjectFolder, fid)
    if f is None:
        raise HTTPException(404, "folder not found")
    f.name = _folder_name(db, f.project_id, body.name, own_id=f.id)
    db.commit()
    count = db.scalar(select(func.count(Asset.id)).where(Asset.folder_id == f.id)) or 0
    return {"id": f.id, "project_id": f.project_id, "name": f.name, "asset_count": int(count)}


@app.delete("/api/folders/{fid}")
def delete_folder(fid: str, db: Session = Depends(get_session)) -> dict[str, Any]:
    """Deletes the folder only: its assets stay in the project and go back to no folder (PL-195)."""
    f = db.get(ProjectFolder, fid)
    if f is None:
        raise HTTPException(404, "folder not found")
    for a in db.scalars(select(Asset).where(Asset.folder_id == f.id)).all():
        a.folder_id = None
    db.delete(f)
    db.commit()
    return {"ok": True, "deleted": fid}


async def _delete_busy_aware(ids: list[str], what: str, stop: bool, remove: Callable[[Session], None]) -> None:
    """The shared delete of an asset or a project. Busy work is refused with the list of busy steps (409); with `stop`
    it is stopped first, the delete waits up to assetdelete.WAIT_LIMIT for running steps to end, and answers 409
    "still stopping" if some do not. The final check and the delete run under the queue's lock."""
    try:
        if not stop:
            assetdelete.refuse_if_busy(ids, what)
        else:
            assetdelete.stop_now(ids)
            await asyncio.to_thread(assetdelete.wait_until_idle, ids)
        await asyncio.to_thread(assetdelete.delete_when_idle, ids, what, remove)
    except assetdelete.Busy as e:
        raise HTTPException(409, e.payload) from e


@app.delete("/api/projects/{pid}")
async def delete_project(pid: str, stop: bool = False) -> dict[str, Any]:
    with session_factory()() as db:
        _project(db, pid)
        ids = list(db.scalars(select(Asset.id).where(Asset.project_id == pid)))

    def remove(db: Session) -> None:
        p = db.get(Project, pid)
        if p is None:
            raise HTTPException(404, "project not found")
        db.delete(p)
        db.commit()

    await _delete_busy_aware(ids, "project", stop, remove)
    library.remove_tree(library.project_dir(pid))
    return {"ok": True, "deleted": pid}


@app.get("/api/projects/{pid}/busy")
def project_busy(pid: str, db: Session = Depends(get_session)) -> dict[str, Any]:
    """What is going on in the project's assets (the same `busy` list the delete answers 409 with); empty when idle."""
    _project(db, pid)
    return {"busy": assetdelete.busy_steps(db, list(db.scalars(select(Asset.id).where(Asset.project_id == pid))))}


@app.get("/api/assets/{aid}/busy")
def asset_busy(aid: str, db: Session = Depends(get_session)) -> dict[str, Any]:
    _asset(db, aid)
    return {"busy": assetdelete.busy_steps(db, [aid])}


@app.post("/api/projects/{pid}/stop")
async def stop_project(pid: str, db: Session = Depends(get_session)) -> dict[str, Any]:
    """Stop all: the autopilot and every queued or running step of every asset in the project. Nothing made is lost."""
    _project(db, pid)
    ids = list(db.scalars(select(Asset.id).where(Asset.project_id == pid)))
    busy = assetdelete.busy_steps(db, ids)
    stopped = assetdelete.stop_now([b["asset_id"] for b in busy])
    return {"stopped": stopped, "assets": [b["asset_id"] for b in busy]}


# ---------------------------------------------------------------------------
# Assets
# ---------------------------------------------------------------------------


@app.get("/api/projects/{pid}/assets")
def list_assets(pid: str, db: Session = Depends(get_session)) -> list[dict[str, Any]]:
    _project(db, pid)
    rows = db.scalars(select(Asset).where(Asset.project_id == pid).options(selectinload(Asset.versions))
                      .order_by(Asset.created_at.desc())).all()
    return [asset_to_dict(a, with_stages=True) for a in rows]


@app.post("/api/projects/{pid}/assets", status_code=201)
def create_asset(pid: str, body: AssetIn, db: Session = Depends(get_session)) -> dict[str, Any]:
    p = _project(db, pid)
    _validate_category(body.category)
    _validate_style(body.style_preset)
    _check_project_look(p, body)
    platform = body.platform_target or p.platform_target
    _validate_platform(platform)
    cat = reference.category(body.category)
    _check_concept_model("concept_model", body.concept_model)
    picture = own_images.decode_or_400(body.image) if body.image else None  # start from a picture: checked first
    features = compose.check(body.category, body.features or [])
    movement = _movement(body.movement, body.category)
    edit_addons = _edit_choices(body.edit_addons)  # checked before anything is saved
    size = _size(body.category, body.size)
    asks = isinstance(body.build, dict) and (body.build.get("shows") == "part" or bool(str(body.build.get("details") or "").strip()))
    if asks and picture is None:
        raise HTTPException(400, guidance.PARTIAL_NO_PICTURE)
    build = partial.clean(body.category, body.style_preset, body.build, body.prompt)
    if build is not None and picture is None:
        raise HTTPException(400, guidance.PARTIAL_NO_PICTURE)
    if build is not None and features:
        raise HTTPException(400, guidance.PARTIAL_WITH_PHOTOS)
    role = None
    if (build is None and picture is None and len(features) == 1 and features[0][0]["role"] == "face"
            and body.category == "humanoid" and partial.offered(body.category, body.style_preset, "part")):
        # A lone face photo with a description: the whole person is drawn from it, as from any part.
        role = {"role": "face", "note": features[0][0]["note"]}
        build = {"shows": "part", "drawing": False, "what": "", "details": " ".join((role["note"] or "").split())[:partial.DETAILS_MAX]}
    prompt = body.prompt if body.prompt.strip() or not build else build.get("what") or ""
    a = Asset(project_id=pid, name=body.name, category=body.category, style_preset=body.style_preset, platform_target=platform, prompt=prompt)
    a.build = build
    a.concept_model = body.concept_model
    a.size = size
    a.folder_id = _folder_of(db, pid, body.folder_id)
    if body.face_matters is False:
        a.face_matters = False
    a.wears_armour = body.wears_armour
    a.body_is_metal = body.body_is_metal
    from . import declared_parts

    a.movement = movement
    # The parts the person typed, else the moving part the item's own name names (declared_parts.item_defaults).
    a.parts = _declared(body.parts, body.category) if body.parts is not None else declared_parts.item_defaults(
        body.category, body.name, body.prompt, [str(n) for n in (cat.get("parts_default") or [])], movement)
    # Make it move: the person's answer; else on when they named a moving part (those are made in step 5), else the
    # category default (off for a solid object or a building).
    typed_moving = body.parts is not None and any(p.get("kind") in declared_parts.MOVING_KINDS for p in a.parts)
    a.make_it_move = body.make_it_move if body.make_it_move is not None else (
        typed_moving or (bool(cat.get("moves_by_default", True)) and movement != ["none"]))
    if body.build_views is not None:
        if body.build_views not in reference.BUILD_VIEWS_OPTIONS:
            raise HTTPException(400, f"unknown build_views {body.build_views!r}; choose from {list(reference.BUILD_VIEWS_OPTIONS)}")
        a.build_views = body.build_views
    # Hover: the person's slider; else on (the default slider) when the description names something that
    # floats. Hover on turns Make it move on, as a named moving part does.
    if body.hover is not None:
        a.hover = _hover_values(body.hover)
    else:
        a.hover = declared_parts.default_hover(body.category, body.name, body.prompt, movement)
    if declared_parts.hover_on(a.hover):
        a.make_it_move = True
    db.add(a)
    db.commit()
    db.refresh(a)
    items.on_create(db, a, body.items)
    db.refresh(a)
    if body.hair is not None:
        hairlib.set_choice(db, a, body.hair, changed_by="form")
        db.refresh(a)
    face_closeup = compose.keep_face_closeup(a, features)
    extra: dict[str, Any] = {"face_closeup": True} if face_closeup else {}
    if compose.face_closeup_too_small(a, features):
        extra["face_closeup_too_small"] = True
    if build is not None:
        given = {"build": build, "movement": movement, "face_matters": a.face_matters, "wears_armour": a.wears_armour}
        if role is not None:
            started = compose.start(db, a, [], features[0][1], edit_addons=edit_addons, answers=given, applied=True, role=role)
        else:
            started = compose.start(db, a, [], picture, edit_addons=edit_addons, answers=given, applied=True)
        db.refresh(a)
        return {**asset_to_dict(a), **extra, "compose": started}
    if compose.needs_drawing(features, picture):
        started = compose.start(db, a, features, picture, edit_addons=edit_addons)
        db.refresh(a)
        return {**asset_to_dict(a), **extra, "compose": started}
    if picture is None:
        return {**asset_to_dict(a), **extra}
    started = own_images.start_concept_from_picture(db, a, picture)
    db.refresh(a)
    return {**asset_to_dict(a), **extra, "upload": started}


class CompleteIn(BaseModel):
    # The picture to draw from (base64 or a data: URL); else the person's picture behind from_version, or behind the kept
    # step 1 picture.
    image: str | None = Field(default=None, max_length=own_images.IMAGE_FIELD_MAX)
    from_version: str | None = None
    # partial.py's build; sent as null: the picture used as it is. Each answer left out comes from the newest answers.
    build: dict[str, Any] | None = None
    movement: list[str] | None = Field(default=None, max_length=16)
    wears_armour: bool | None = None
    face_matters: bool | None = None
    edit_addons: dict[str, str] | None = None


@app.post("/api/assets/{aid}/stages/concept/complete")
def complete_concept(aid: str, body: CompleteIn, db: Session = Depends(get_session)) -> dict[str, Any]:
    """Draw step 1 again from the person's one picture with these answers (or use it as it is). Nothing on the asset
    changes here: the answers go on when the drawing succeeds (compose.after_drawing). -> {job, version}"""
    a = db.get(Asset, aid)
    if a is None:
        raise HTTPException(404, "asset not found")
    compose.refuse(db, a)
    sent = body.model_fields_set
    base = None
    if body.from_version:
        base = db.get(Version, body.from_version)
        if base is None or base.asset_id != a.id or base.stage != "concept":
            raise HTTPException(400, guidance.PARTIAL_OTHER_VERSION)
    if body.image:
        picture, role = own_images.decode_or_400(body.image), {"role": "character", "note": None}
    else:
        base = base or pipeline.selected(db, a.id, "concept")
        roles, files = compose.originals(db, base) if base is not None else ([], [])
        if len(files) > 1:
            raise HTTPException(409, guidance.PARTIAL_SEVERAL)
        if not files:
            raise HTTPException(409, "The pictures this one was combined from are no longer in the library, so it cannot be combined again.")
        with Image.open(files[0]) as im:
            picture = im.copy()
        role = roles[0]
    newest = compose.answers(a)
    if "build" in sent:
        build = partial.clean(a.category, a.style_preset, body.build, a.prompt)
        if body.build is not None and build is None:
            raise HTTPException(409, guidance.PARTIAL_NOTHING_ASKED)
    elif newest is None:
        raise HTTPException(409, guidance.PARTIAL_OTHER_KIND)
    else:
        build = newest["build"]
    given: dict[str, Any] = {"build": build}
    for key in ("movement", "wears_armour", "face_matters"):
        given[key] = getattr(body, key) if key in sent else (newest or {}).get(key)
    given["movement"] = _movement(given["movement"], a.category)
    addons = _edit_choices(body.edit_addons) if "edit_addons" in sent else (newest or {}).get("edit_addons")
    return compose.draw(db, a, picture, role, given, addons)


class VariantIn(BaseModel):
    change: str
    name: str | None = None
    params: dict[str, Any] | None = None


@app.post("/api/assets/{aid}/variants", status_code=201)
def create_variant(aid: str, body: VariantIn, db: Session = Depends(get_session)) -> dict[str, Any]:
    """A variant is a sibling asset that keeps the base's identity: the base's selected concept is copied as the
    variant's first concept version and a refine with the change runs on it. Later stages run as usual."""
    base = _asset(db, aid)
    src = pipeline.selected(db, base.id, "concept")
    if src is None or src.status != "done":
        raise HTTPException(409, "the base asset needs a finished, selected concept first")
    change = body.change.strip()
    if not change:
        raise HTTPException(400, "change must not be empty")
    a = Asset(project_id=base.project_id, name=body.name or f"{base.name} - {change[:40]}", category=base.category,
              style_preset=base.style_preset, platform_target=base.platform_target,
              prompt=(base.prompt.rstrip(". ") + ". " + change) if base.prompt else change)
    settings = get_settings()
    a.parts = list(base.parts)
    a.movement = base.movement
    a.size = base.size
    a.hover = base.hover
    a.base_asset_id = base.id
    a.variant_change = change
    a.folder_id = base.folder_id
    a.hair_json = base.hair_json
    a.face_matters = base.face_matters
    a.make_it_move = base.make_it_move
    a.build_views = base.build_views
    a.wears_armour = base.wears_armour
    a.body_is_metal = base.body_is_metal
    a.soft_motion = base.soft_motion
    a.build = base.build
    db.add(a)
    db.commit()
    db.refresh(a)
    # Copy the base concept (files included) as a done, selected concept version of the variant.
    copy = Version(asset_id=a.id, stage="concept", parent_version_id=None, status="done", selected=True)
    params, copy.resolved = redo.carried(db, src, "copy")
    copy.params = {**params, "copied_from_version": src.id, "copied_from_asset": base.id}
    copy.metrics = dict(src.metrics)
    db.add(copy)
    db.commit()
    db.refresh(copy)
    folder = library.version_dir(a, copy, settings)
    files: dict[str, str] = {}
    for key, rel in src.files.items():
        try:
            dst = library.import_file(folder, library.abs_path(rel, settings))
            files[key] = library.rel_path(dst, settings)
        except Exception as e:  # noqa: BLE001
            log.warning("variant of %s: could not copy %s (%s): %s", src.id[:8], key, rel, e)
            continue
    # An edit or an upscale of a drawing from the person's picture: the picture it was drawn from (with its stick figure
    # and face) and the drawing's mark come along, so Draw it again works on the variant too. Its mark names another
    # version, so the copy is drawn and not a fresh drawing.
    drawn_from = compose.origin_of(db, src) if "compose_1" not in files else None
    if drawn_from is not None and compose.drawn(drawn_from):
        for key in ("compose_1", "compose_guide", "face_crop"):
            rel = (drawn_from.files or {}).get(key)
            if rel:
                files[key] = library.rel_path(library.import_file(folder, library.abs_path(rel, settings)), settings)
        copy.metrics = {**copy.metrics, "drawn": compose.mark(drawn_from)}
        copy.params = {**copy.params, "compose_roles": list((drawn_from.params or {}).get("compose_roles") or [])}
    copy.files = files
    db.commit()
    # Refine with the change so the identity holds.
    vparams = _params("concept", body.params, a.category)
    v = pipeline.new_version(db, a, "concept", copy, {**redo.carried(db, copy, "tune")[0], **redo.mark_own("concept", vparams)})
    job = pipeline.submit(db, a, v, "refine", {"instruction": change, "view": None, "mask_png": None, "params": vparams})
    return {"asset": asset_to_dict(a), "job": job_to_dict(job), "version": version_to_dict(v)}


@app.get("/api/assets/{aid}")
def get_asset(aid: str, db: Session = Depends(get_session)) -> dict[str, Any]:
    return asset_to_dict(_asset(db, aid))


@app.put("/api/assets/{aid}")
def update_asset(aid: str, body: AssetPatch, db: Session = Depends(get_session)) -> dict[str, Any]:
    from . import declared_parts

    a = _asset(db, aid)
    if body.name is not None:
        a.name = body.name
    if body.prompt is not None:
        a.prompt = body.prompt
    if body.category is not None:
        _validate_category(body.category)
        if asset_size.on_grid(body.category) != asset_size.on_grid(a.category) or not asset_size.sized(body.category):
            a.size = None  # an answer in metres means nothing on the grid, and the other way round
        if body.category != a.category:
            a.build = None  # the answers of a drawing belong to its kind of asset
        a.category = body.category
    if body.size is not None:
        a.size = _size(a.category, body.size)
    if body.parts is not None:
        a.parts = _declared(body.parts, a.category)
    if body.platform_target is not None:
        _validate_platform(body.platform_target)
        a.platform_target = body.platform_target
    if body.style_preset is not None:
        _validate_style(body.style_preset)
        a.style_preset = body.style_preset
    if body.face_matters is not None:
        a.face_matters = body.face_matters
    if body.make_it_move is not None:
        a.make_it_move = body.make_it_move
    if body.build_views is not None:
        if body.build_views not in reference.BUILD_VIEWS_OPTIONS:
            raise HTTPException(400, f"unknown build_views {body.build_views!r}; choose from {list(reference.BUILD_VIEWS_OPTIONS)}")
        a.build_views = body.build_views
    if body.hover is not None:
        a.hover = _hover_values(body.hover)
        if declared_parts.hover_on(a.hover):
            a.make_it_move = True
    if body.movement is not None:
        declared_parts.apply_movement(a, _movement(body.movement, a.category), keep_parts=body.parts is not None,
                        keep_hover=body.hover is not None, keep_move=body.make_it_move is not None)
    if body.wears_armour is not None:
        a.wears_armour = body.wears_armour
    if body.body_is_metal is not None:
        a.body_is_metal = body.body_is_metal
    if body.show_on_project is not None:
        a.show_on_project = body.show_on_project
    if "folder_id" in body.model_fields_set:
        # The folder is set on the asset and its variants together, so a stack of variants stays in one folder.
        fid = _folder_of(db, a.project_id, body.folder_id)
        a.folder_id = fid
        for v in db.scalars(select(Asset).where(Asset.base_asset_id == a.id)).all():
            v.folder_id = fid
    db.commit()
    db.refresh(a)
    return asset_to_dict(a)


@app.delete("/api/assets/{aid}")
async def delete_asset(aid: str, stop: bool = False) -> dict[str, Any]:
    with session_factory()() as db:
        pid = _asset(db, aid).project_id

    def remove(db: Session) -> None:
        a = _asset(db, aid)
        # Items come off the characters that list them; a deleted character leaves its items unlinked.
        items.forget_asset(db, a)
        db.delete(a)
        db.commit()

    await _delete_busy_aware([aid], "asset", stop, remove)
    library.remove_tree(library.asset_dir(pid, aid))
    return {"ok": True, "deleted": aid}


# ---------------------------------------------------------------------------
# Running stages
# ---------------------------------------------------------------------------


@app.post("/api/assets/{aid}/stages/{stage}/run")
def run_stage(aid: str, stage: str, body: RunIn, db: Session = Depends(get_session)) -> Any:
    a = _asset(db, aid)
    params = dict(body.params)
    _remember_size(db, a, stage, _params(stage, body.params, a.category) if stage == "prep" else None)
    repeats = None
    if body.again_of:
        old = _version(db, body.again_of)
        if old.asset_id != a.id or old.stage != stage:
            raise HTTPException(400, "Try again repeats a version of this step of this asset")
        if stage == "concept" and (own := compose.repeat(db, a, old)) is not None:
            return own[0]
        repeats, params = old, {**redo.carried(db, old, "again")[0], **params}
    # Your own side and back views (turnaround params provided_views {view: picture}): checked here, written before the job.
    prepare = own_images.provided_views_prepare(db, a, params) if stage == "turnaround" else None
    pairs = pipeline.run_stage(db, a, stage, count=body.count, params=params, parent_version_id=body.parent_version_id, prepare=prepare, repeats=repeats)
    return pairs if len(pairs) > 1 else pairs[0]


class AutopilotIn(BaseModel):
    until_stage: str = "export"
    stop_on: str = "block"
    fix: dict[str, Any] | None = None
    # Go back to this step: it is made again and every step after it is rebuilt (the old results are set aside).
    from_stage: str | None = None
    # Settings the person chose for a step's first build ({stage: params}); used when the run starts that step afresh.
    stage_params: dict[str, dict[str, Any]] | None = None


@app.post("/api/assets/{aid}/autopilot")
async def start_autopilot(aid: str, body: AutopilotIn | None = None, db: Session = Depends(get_session)) -> dict[str, Any]:
    a = _asset(db, aid)
    body = body or AutopilotIn()
    if body.fix and compose.redrawing(a) is not None:
        raise HTTPException(409, guidance.PARTIAL_DRAWING_NOW)  # its result would be set aside when the drawing takes over
    if body.fix and body.fix.get("stage") in STAGES:
        body.fix = {**body.fix, "params": _params(body.fix["stage"], body.fix.get("params"), a.category)}
        _remember_size(db, a, body.fix["stage"], body.fix["params"])
    # Left out (None): the settings stored by an earlier start stay. Sent (even {}): they are replaced.
    stage_params = None
    if body.stage_params is not None:
        unknown = [k for k in body.stage_params if k not in STAGES]
        if unknown:
            raise HTTPException(400, f"unknown stage {unknown[0]!r} in stage_params")
        stage_params = {k: _params(k, v, a.category) for k, v in body.stage_params.items() if v}
        _remember_size(db, a, "prep", stage_params.get("prep"))
    try:
        return autopilot.start(a.id, until_stage=body.until_stage, stop_on=body.stop_on, fix=body.fix, from_stage=body.from_stage,
                               stage_params=stage_params)
    except ValueError as e:
        raise HTTPException(400, str(e))


class StepDefaultsIn(BaseModel):
    # {step id: {setting: value}}: replaces the saved settings of each step named; an empty set clears that step.
    stages: dict[str, dict[str, Any]]


@app.get("/api/step-defaults")
def get_step_defaults(platform: str, look: str, category: str | None = None) -> dict[str, Any]:
    """The person's saved step settings for a platform and look: `saved` as stored, `applied` clamped to the look's
    limits for `category`, and `notes` saying plainly what was brought down."""
    try:
        return step_defaults.get(platform, look, category)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.put("/api/step-defaults")
def put_step_defaults(platform: str, look: str, body: StepDefaultsIn, category: str | None = None) -> dict[str, Any]:
    """Save settings for the steps named (400 with a plain message, nothing saved, if any value is refused)."""
    try:
        step_defaults.save(platform, look, body.stages)
        return step_defaults.get(platform, look, category)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.delete("/api/step-defaults")
def delete_step_defaults(platform: str, look: str, stage: str | None = None, category: str | None = None) -> dict[str, Any]:
    """Forget the saved settings of one step (`stage`) or of every step for this platform and look."""
    try:
        step_defaults.clear(platform, look, stage)
        return step_defaults.get(platform, look, category)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/assets/{aid}/autopilot")
def get_autopilot(aid: str, db: Session = Depends(get_session)) -> dict[str, Any]:
    return autopilot.get_state(_asset(db, aid))


def _stop_asset(aid: str, stage: str | None) -> dict[str, Any]:
    """Stop now: the autopilot when it is running (then every step of the asset stops), else the one stage."""
    with session_factory()() as db:
        a = db.get(Asset, aid)
        if a is None:
            raise HTTPException(404, "asset not found")
        ap_running = autopilot.get_state(a).get("status") == "running"
    state = autopilot.stop(aid) if ap_running else None
    q = active_queue()
    stopped = q.stop_asset(aid, None if ap_running else stage) if q is not None else []
    if state is None:
        with session_factory()() as db:
            state = autopilot.get_state(db.get(Asset, aid))
    return {"stopped": stopped, "autopilot": state}


@app.post("/api/assets/{aid}/autopilot/stop")
async def stop_autopilot(aid: str, db: Session = Depends(get_session)) -> dict[str, Any]:
    """Stops the autopilot and the step in progress now (the same as POST /api/assets/{aid}/stop)."""
    _asset(db, aid)
    return _stop_asset(aid, None)["autopilot"]


@app.post("/api/assets/{aid}/autopilot/dismiss")
def dismiss_autopilot(aid: str, db: Session = Depends(get_session)) -> dict[str, Any]:
    """"Steer by hand instead": the autopilot goes idle for this asset and the steps it left stopped are set aside, so
    nothing offers to resume it when the person comes back. Everything made stays."""
    _asset(db, aid)
    state = autopilot.steer_by_hand(aid)
    q = active_queue()
    if state.get("status") == "idle" and q is not None:
        for s in STAGES:
            q.dismiss_stopped(aid, s)
    return state


class StageIn(BaseModel):
    stage: str | None = None


@app.post("/api/assets/{aid}/stop")
async def stop_asset(aid: str, body: StageIn | None = None) -> dict[str, Any]:
    """The Stop button. Stops what is queued or running for this asset now: one step when `stage` is given and the
    autopilot is not running, else everything, and the autopilot pauses. Nothing kept is lost."""
    stage = (body.stage if body else None) or None
    if stage and stage not in STAGES:
        raise HTTPException(400, f"unknown stage {stage!r}")
    return _stop_asset(aid, stage)


def _newest_stopped_drawing(a: Asset) -> Version | None:
    """The newest stopped step 1 version, when it has a mark (a drawing, or a picture used as it is)."""
    stopped = [v for v in a.versions if v.stage == "concept" and is_stopped(v)]
    v = max(stopped, key=lambda x: x.created_at) if stopped else None
    return v if v is not None and compose.mark(v) else None


@app.post("/api/assets/{aid}/resume")
async def resume_asset(aid: str, body: StageIn | None = None, db: Session = Depends(get_session)) -> dict[str, Any]:
    """The Resume button. Puts the stopped versions back in the queue with the same settings (the step runs again
    from its start). When the autopilot was stopped by the person it starts again and carries on from that step."""
    a = _asset(db, aid)
    stage = (body.stage if body else None) or None
    if stage and stage not in STAGES:
        raise HTTPException(400, f"unknown stage {stage!r}")
    state = autopilot.get_state(a)
    stopped = _newest_stopped_drawing(a)
    if stopped is not None and stage in (None, "concept"):
        # A stopped drawing from the person's picture: never brought back under a running build; a Resume that names no
        # step, of a build stopped at a later step, leaves a redraw the person carried on past set aside.
        if state.get("status") == "running":
            raise HTTPException(409, guidance.PARTIAL_BUILD_RUNNING)
        if stage is None and state.get("stage") not in (None, "concept") and compose.mark(stopped).get("replaces"):
            _queue().dismiss_stopped(aid, "concept")
    resumed = _queue().resume_asset(aid, stage)
    if state.get("stopped_by_user") and state.get("status") == "paused":
        state = autopilot.start(aid, until_stage=state.get("until_stage", "export"), stop_on=state.get("stop_on", "block"))
    return {"resumed": resumed, "autopilot": state}


@app.post("/api/assets/{aid}/stopped/dismiss")
def dismiss_stopped(aid: str, body: StageIn, db: Session = Depends(get_session)) -> dict[str, Any]:
    """Set a step's stopped versions aside ("Leave it stopped"): they stay in the history, Resume is no longer offered."""
    _asset(db, aid)
    if body.stage not in STAGES:
        raise HTTPException(400, f"unknown stage {body.stage!r}")
    return {"dismissed": _queue().dismiss_stopped(aid, body.stage)}


def _refine_views(parent: Version, body: RefineIn) -> list[str] | None:
    """The views a turnaround redraw names (`views`, else `view`), checked before anything is made: a view the
    version does not have is a 400 here, not a failed version in the history. A turnaround redraw always names its
    views: with none named there is nothing to redraw (never a quiet fall back to the front view)."""
    if parent.stage != "turnaround":
        if body.views is not None:
            raise HTTPException(400, "only the turnaround step redraws views")
        return None
    wanted = list(dict.fromkeys(body.views if body.views is not None else ([body.view] if body.view else [])))
    if not wanted:
        raise HTTPException(400, "Choose which views to change. Nothing was redrawn.")
    from .stages.turnaround import turnaround_views  # late: the stage module loads the imaging code

    have = turnaround_views(parent)
    for view in wanted:
        if view not in reference.TURNAROUND_VIEWS:
            raise HTTPException(400, f"unknown view {view!r}")
        if view not in have:
            raise HTTPException(400, f"this version has no {view} view to redraw")
    return wanted


class ReadChangeIn(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


@app.post("/api/versions/{vid}/read-change")
def read_change_version(vid: str, body: ReadChangeIn, db: Session = Depends(get_session)) -> dict[str, Any]:
    """What the typed words would do on this version (change_resolve.py). Starts no job and writes nothing."""
    v = _version(db, vid)
    if v.status != "done":
        raise HTTPException(409, f"version is {v.status}, not done")
    if v.stage not in read_change.STEPS:
        raise HTTPException(400, "typed changes are read at steps 4 and 5")
    if (why := paintsave.refusal(v)):
        raise HTTPException(409, why)
    a = _asset(db, v.asset_id)
    facts = change_resolve.Facts(a.category, platform=a.platform_target, face_matters=a.face_matters is not False, metrics=v.metrics or {},
                                 size_answer=a.size, reading=asset_size.reading(a.category, a.prompt) if asset_size.sized(a.category)
                                 and not asset_size.on_grid(a.category) else None)
    out = change_resolve.read_change(v.stage, facts, redo.used(v), body.text)
    # What the page must say about where a change made from this version ends up.
    kept = pipeline.selected(db, a.id, v.stage)
    busy = db.query(Version).filter(Version.asset_id == a.id, Version.stage == v.stage, Version.status.in_(("queued", "running"))).count()
    return {**out, "kept": {"none_kept": kept is None, "from_kept": kept is not None and kept.id == v.id}, "busy": busy > 0}


@app.post("/api/versions/{vid}/refine")
def refine_version(vid: str, body: RefineIn, db: Session = Depends(get_session)) -> dict[str, Any]:
    parent = _version(db, vid)
    if parent.status != "done":
        raise HTTPException(409, f"version is {parent.status}, not done")
    if (why := paintsave.refusal(parent)):
        raise HTTPException(409, why)
    a = _asset(db, parent.asset_id)
    if (why := change_words.refusal(parent.stage, reference.category(a.category), parent, body.params)):
        raise HTTPException(409, why)
    if body.view and body.view not in reference.TURNAROUND_VIEWS:
        raise HTTPException(400, f"unknown view {body.view!r}")
    views = _refine_views(parent, body)
    _check_mask(body.mask_png)
    reference_img = own_images.check_reference(parent, a, body.reference_image)  # experimental, 400 before anything is made
    rparams = _params(parent.stage, body.params, a.category)
    if body.edit_addons is not None or "edit_addons" in rparams:
        # This refine's own LoRA choice: the request's, never the parent's (picture_loras.py).
        rparams["edit_addons"] = _edit_choices(body.edit_addons if body.edit_addons is not None else rparams["edit_addons"])
    elif parent.stage == "concept":
        # Nothing chosen for this refine: your LoRAs that start on for refines of this kind of asset (lora_defaults.py).
        rparams = lora_defaults.fill("concept", a.category, rparams, knobs=["edit_addons"])
    inherited = {k: val for k, val in redo.carried(db, parent, "tune")[0].items()
                 if k not in ("reference_experimental", "edit_addons", "edit_addons_applied", "edit_addons_by_default", "edit_addons_own")}
    # The checks this redraw was made to fix (fixes.compose): recorded on the new version only, never inherited.
    fix_for = fixes.check_fix_for(body.fix_for or [])
    if body.fix_for and parent.stage != "concept":
        raise HTTPException(400, "only the first picture is redrawn to fix checks")
    v = pipeline.new_version(db, a, parent.stage, parent,
                             {**inherited, **redo.mark_own(parent.stage, rparams), **({"fix_for": fix_for} if fix_for else {})})
    if reference_img is not None:
        own_images.write_reference(db, a, v, reference_img)
    job = pipeline.submit(db, a, v, "refine", {"instruction": body.instruction, "view": body.view, "views": views, "mask_png": body.mask_png,
                                               "params": rparams})
    return {"job": job_to_dict(job), "version": version_to_dict(v)}


@app.post("/api/versions/{vid}/adjust")
def adjust_version(vid: str, body: AdjustIn, db: Session = Depends(get_session)) -> dict[str, Any]:
    parent = _version(db, vid)
    if parent.status != "done":
        raise HTTPException(409, f"version is {parent.status}, not done")
    a = _asset(db, parent.asset_id)
    aparams = _params(parent.stage, body.params, a.category)
    # A tint-only change keeps painted and reshaped work (vgac/tint.py); every other change rebuilds it.
    if not tint.only_change(parent, aparams) and (why := paintsave.refusal(parent)):
        raise HTTPException(409, why)
    if parent.stage == "concept" and compose.drawn(parent):
        raise HTTPException(409, guidance.PARTIAL_NO_FINE_TUNE)
    if parent.stage == "concept" and (parent.params or {}).get("source") in ("compose", "compose_edit") and aparams.get("prompt_override"):
        raise HTTPException(409, compose.YOUR_OWN)  # other words would paint over the person's pictures
    _remember_size(db, a, parent.stage, aparams)
    v = pipeline.new_version(db, a, parent.stage, parent, {**redo.carried(db, parent, "tune")[0], **redo.mark_own(parent.stage, aparams)})
    job = pipeline.submit(db, a, v, "adjust", {"params": aparams})
    return {"job": job_to_dict(job), "version": version_to_dict(v)}


def _copy_of(db: Session, a: Asset, source: Version) -> Version:
    """A new clean-up version that works on `source` as it is: its settings and what was worked out, unchanged."""
    params, resolved = redo.carried(db, source, "copy")
    params.pop("fix_for", None)
    return pipeline.new_version(db, a, "prep", source, params, resolved=resolved)


@app.post("/api/versions/{vid}/paint")
def paint_version(vid: str, body: PaintIn, db: Session = Depends(get_session)) -> dict[str, Any]:
    """Touch up save (WP-23): a new clean-up version made from this one, with the painted picture merged in. The
    geometry, the other maps and the settings are this version's; the job pads the paint and writes the model."""
    parent = _version(db, vid)
    if parent.status != "done":
        raise HTTPException(409, f"version is {parent.status}, not done")
    if parent.stage != "prep":
        raise HTTPException(400, "only the clean-up step (step 4) can be painted")
    a = _asset(db, parent.asset_id)
    if a.category == "material":
        raise HTTPException(400, "a material has no 3D model to paint on")
    try:
        inputs = paintsave.decode_inputs(body.picture_png, body.mask_png, body.strokes, shine_b64=body.shine_png,
                                         shine_mask_b64=body.shine_mask_png, metal_b64=body.metal_png, metal_mask_b64=body.metal_mask_png,
                                         glow_b64=body.glow_png, glow_mask_b64=body.glow_mask_png)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    v = _copy_of(db, a, parent)
    paintsave.write_inputs(library.version_dir(a, v, get_settings()), inputs)
    job = pipeline.submit(db, a, v, "paint", {})
    return {"job": job_to_dict(job), "version": version_to_dict(v)}


@app.post("/api/versions/{vid}/reshape")
def reshape_version(vid: str, body: ReshapeIn, db: Session = Depends(get_session)) -> dict[str, Any]:
    """Touch up shape brushes save: a new clean-up version made from this one, with the moved points and removed pieces.
    The texture layout and the pictures stay as they are; the job recomputes normals and runs the clean-up checks."""
    parent = _version(db, vid)
    if parent.status != "done":
        raise HTTPException(409, f"version is {parent.status}, not done")
    if parent.stage != "prep":
        raise HTTPException(400, "only the clean-up step (step 4) can be reshaped")
    a = _asset(db, parent.asset_id)
    glb = library.version_file(parent, "glb", get_settings())
    if a.category == "material" or glb is None:
        raise HTTPException(400, "this version has no 3D model to reshape")
    if (why := reshape.refusal(parent)):
        raise HTTPException(409, why)
    request = body.model_dump()
    try:
        reshape.check(glb, request)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    v = _copy_of(db, a, parent)
    reshape.write_input(library.version_dir(a, v, get_settings()), request)
    job = pipeline.submit(db, a, v, "reshape", {})
    return {"job": job_to_dict(job), "version": version_to_dict(v)}


@app.post("/api/versions/{vid}/describe")
def describe_version(vid: str, body: DescribeIn, db: Session = Depends(get_session)) -> dict[str, Any]:
    """Touch up "Describe a change": a new clean-up version made from this one, with the marked area changed as typed.
    The job runs on the card a Refine would use (describe.py)."""
    from PIL import Image

    from .stages import decode_mask

    parent = _version(db, vid)
    if parent.status != "done":
        raise HTTPException(409, f"version is {parent.status}, not done")
    if parent.stage != "prep":
        raise HTTPException(400, "only the clean-up step (step 4) can be changed this way")
    a = _asset(db, parent.asset_id)
    glb = library.version_file(parent, "glb", get_settings())
    base = library.version_file(parent, "base_color", get_settings())
    if a.category == "material" or glb is None or base is None:
        raise HTTPException(400, "this version has no 3D model with a picture to change")
    try:
        instruction, view = describe.check_request(body.instruction, body.view)
        mask = decode_mask(body.mask_png)
        with Image.open(base) as im:
            describe.read_mask(mask, im.size)
    except (ValueError, OSError) as e:
        raise HTTPException(400, str(e)) from None
    v = _copy_of(db, a, parent)
    describe.write_inputs(library.version_dir(a, v, get_settings()), mask, instruction, view, body.relief, body.seed)
    job = describe.submit(db, a, v)
    return {"job": job_to_dict(job), "version": version_to_dict(v)}


@app.post("/api/versions/{vid}/smooth")
def smooth_version(vid: str, body: SmoothIn, db: Session = Depends(get_session)) -> dict[str, Any]:
    """Smooth the paint (WP-24): a new clean-up version from this painted one, with the paint smoothed inside its mask.
    Only a painted clean-up can be smoothed; the job copies the parent's files and writes the new picture."""
    parent = _version(db, vid)
    if parent.status != "done":
        raise HTTPException(409, f"version is {parent.status}, not done")
    if parent.stage != "prep" or not paintsave.is_painted(parent):
        raise HTTPException(400, "only a painted clean-up can be smoothed")
    a = _asset(db, parent.asset_id)
    v = _copy_of(db, a, parent)
    job = pipeline.submit(db, a, v, "smooth", {"params": {"strength": body.strength}})
    return {"job": job_to_dict(job), "version": version_to_dict(v)}


@app.post("/api/versions/{vid}/shape/preview")
def shape_preview(vid: str, body: ShapeIn, db: Session = Depends(get_session)) -> dict[str, Any]:
    """Where each arm's cut would start on this rig (shape.preview). Computes only: no job, no version."""
    rig = _version(db, vid)
    if rig.stage != "rig" or rig.status != "done":
        raise HTTPException(400, "the shape tab works on a finished rig")
    glb = library.version_file(rig, "glb", get_settings())
    if glb is None:
        raise HTTPException(400, "this rig has no model to measure")
    try:
        return shape.preview(glb, start=body.start, gap=body.gap)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None


@app.post("/api/versions/{vid}/shape")
def shape_version(vid: str, body: ShapeIn, db: Session = Depends(get_session)) -> dict[str, Any]:
    """Separate a fused arm (WP-26): a new clean-up version from the one this rig was made from. The job runs the
    engine on the library's files; a refusal fails the job with the plain reasons and makes no model."""
    rig = _version(db, vid)
    if rig.stage != "rig" or rig.status != "done":
        raise HTTPException(409, "the arm can be separated from a finished rig")
    a = _asset(db, rig.asset_id)
    try:
        params = shape.parse(body.model_dump())
        source = shape.cut_source(db, rig, pipeline.selected(db, a.id, "prep"))
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    if source.status != "done":
        raise HTTPException(409, f"the clean-up is {source.status}, not done")
    v = _copy_of(db, a, source)
    job = pipeline.submit(db, a, v, "shape", {"params": {**params, "rig_version_id": rig.id}})
    return {"job": job_to_dict(job), "version": version_to_dict(v)}


@app.post("/api/versions/{vid}/fix-plan")
def fix_plan(vid: str, body: FixPlanIn, db: Session = Depends(get_session)) -> dict[str, Any]:
    """The one redraw instruction for the ticked failed checks on this first picture (fixes.compose), for the card to
    show and then send to the refine. Nothing is made here. A tick that is not failing on this version is left out."""
    v = _version(db, vid)
    a = _asset(db, v.asset_id)
    if v.stage != "concept":
        raise HTTPException(400, "only the first picture is redrawn to fix checks")
    checks = v.metrics.get("checks") if isinstance(v.metrics, dict) else None
    failing = {c.get("id") or c.get("name") for c in (checks if isinstance(checks, list) else [])
               if isinstance(c, dict) and not bool(c.get("passed", c.get("ok", True)))}
    ticked = [c for c in dict.fromkeys(body.checks) if c in failing]
    out = fixes.compose(ticked, a.category)
    out["max_changes"] = int(fixes.data().get("max_changes") or 3)
    return out


@app.post("/api/versions/{vid}/select")
def select_version(vid: str, db: Session = Depends(get_session)) -> dict[str, Any]:
    v = _version(db, vid)
    pipeline.select(db, v)
    db.refresh(v)
    return version_to_dict(v)


@app.post("/api/versions/{vid}/reject")
def reject_version(vid: str, db: Session = Depends(get_session)) -> dict[str, Any]:
    v = _version(db, vid)
    queue = active_queue()
    if v.status in ("queued", "running") and v.job_id and queue is not None:
        queue.cancel(v.job_id)
    v.status = "rejected"
    v.selected = False
    v.metrics = {**v.metrics, handwork.REJECTED_BY: {"who": "you"}}  # its hand work is not carried on
    db.commit()
    db.refresh(v)
    return version_to_dict(v)


@app.post("/api/versions/{vid}/restore")
def restore_version(vid: str, db: Session = Depends(get_session)) -> dict[str, Any]:
    """Bring back a rejected version whose making job ended done and whose files are still on disk. It becomes done
    again and is not kept, so the person keeps it as usual. A version rejected while queued or running (its job did
    not finish), a stopped one and a failed one stay rejected (409). Versions made from it are not touched."""
    v = _version(db, vid)
    job = db.get(Job, v.job_id) if v.job_id else None
    if v.status != "rejected" or is_stopped(v) or job is None or job.status != "done":
        raise HTTPException(409, "only a rejected version whose making finished can be brought back")

    def _on_disk(rel: str) -> bool:
        try:
            return library.abs_path(rel).is_file()
        except ValueError:
            return False

    if not v.files or not all(_on_disk(rel) for rel in v.files.values()):
        raise HTTPException(409, "this version's files are gone, so it cannot be brought back")
    v.status = "done"
    v.error = None
    v.selected = False
    v.metrics = {k: val for k, val in v.metrics.items() if k != handwork.REJECTED_BY}
    db.commit()
    db.refresh(v)
    return version_to_dict(v)


@app.delete("/api/versions/{vid}")
def delete_version(vid: str, db: Session = Depends(get_session)) -> dict[str, Any]:
    """Remove one version with its files and its job log lines, and nothing else. A finished kept version, or one
    still in the queue, stays (409). A stopped or failed version goes even if an older row still marks it kept.
    Versions made from it stay and stand on their own: a file of theirs that points into this version's folder is
    copied into their own folder first, and their parent link moves up to this version's parent."""
    v = _version(db, vid)
    if v.selected and not (is_stopped(v) or v.status == "error"):
        raise HTTPException(409, "this version is kept; keep another version first, or reject it")
    if v.status in ("queued", "running"):
        raise HTTPException(409, "this version is still in the queue; stop it first")
    jobs = db.scalars(select(Job).where(Job.version_id == v.id)).all()
    if any(j.status in ("queued", "running") for j in jobs):
        raise HTTPException(409, "this version still has work in the queue; stop it first")
    a = _asset(db, v.asset_id)
    others = db.scalars(select(Version).where(Version.asset_id == v.asset_id, Version.id != v.id)).all()
    if any(x.status in ("queued", "running") and (x.parent_version_id == v.id or _links_into(x, a, v)) for x in others):
        raise HTTPException(409, "a version made from this one is still in the queue; stop it first")
    folder = library.version_dir(a, v, create=False)
    for x in others:
        _take_over_files(x, a, v, folder)
        if x.parent_version_id == v.id:
            x.parent_version_id = v.parent_version_id
    for j in jobs:
        db.delete(j)
    db.flush()
    db.delete(v)
    db.commit()
    library.remove_tree(folder)
    return {"ok": True, "deleted": vid, "deleted_ids": [vid]}


def _links_into(x: Version, a: Asset, gone: Version) -> bool:
    """True when a file of version x lies inside the folder of version `gone`."""
    folder = library.version_dir(a, gone, create=False).resolve()
    for rel in x.files.values():
        try:
            library.abs_path(rel).relative_to(folder)
            return True
        except (ValueError, TypeError, OSError):
            continue
    return False


def _take_over_files(x: Version, a: Asset, gone: Version, folder: Path) -> None:
    """Copy each file of version x that lies inside `folder` (the folder of `gone`) into x's own folder and point x
    at the copy, so removing `gone` cannot break x. A name already taken there gets a numbered one."""
    folder = folder.resolve()
    own: Path | None = None
    files = dict(x.files)
    changed = False
    for key, rel in files.items():
        try:
            src = library.abs_path(rel)
            sub = src.relative_to(folder)
        except (ValueError, TypeError, OSError):
            continue
        if not src.is_file():
            continue
        if own is None:
            own = library.version_dir(a, x)
        dest = own / sub
        n = 1
        while dest.exists():
            dest = own / sub.parent / f"{sub.stem}_from_{n}{sub.suffix}"
            n += 1
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        files[key] = library.rel_path(dest)
        changed = True
    if changed:
        x.files = files


@app.get("/api/versions/{vid}")
def get_version(vid: str, db: Session = Depends(get_session)) -> dict[str, Any]:
    return version_to_dict(_version(db, vid))


def _version_files(v: Version) -> list[tuple[str, Path]]:
    """The version's files that exist inside the library, as (name to show, path). Nothing outside the library is listed."""
    root = get_settings().library_path.resolve()
    out: list[tuple[str, Path]] = []
    for rel in v.files.values():
        p = (root / rel).resolve()
        try:
            p.relative_to(root)
        except ValueError:
            continue
        if p.is_file() and p.name not in {x[0] for x in out}:
            out.append((p.name, p))
    return out


@app.get("/api/versions/{vid}/zip")
def version_zip(vid: str, db: Session = Depends(get_session)) -> FileResponse:
    """Every file of a version in one .zip ("Download everything" on the finish card)."""
    import tempfile
    import zipfile

    from starlette.background import BackgroundTask

    v = _version(db, vid)
    files = _version_files(v)
    if not files:
        raise HTTPException(404, "This version has no files to download.")
    fd, name = tempfile.mkstemp(suffix=".zip")
    os.close(fd)
    tmp = Path(name)
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name, path in files:
            z.write(path, name)
    return FileResponse(tmp, media_type="application/zip", filename=f"{vid[:8]}-files.zip", background=BackgroundTask(tmp.unlink, missing_ok=True))


@app.post("/api/versions/{vid}/open-folder")
def version_open_folder(vid: str, where: str = "files", db: Session = Depends(get_session)) -> dict[str, Any]:
    """Open the folder holding a version's files (the delivered folder when the export has one) in the file explorer."""
    v = _version(db, vid)
    delivered = v.metrics.get("delivered_to")
    if where == "unity":
        delivered = (v.metrics.get("unity_project_import") or {}).get("folder")
    folder: Path | None = Path(str(delivered)) if delivered else None
    if folder is None or not folder.is_dir():
        files = _version_files(v)
        folder = files[0][1].parent if files else None
    if folder is None:
        raise HTTPException(404, "This version has no folder yet.")
    try:
        shown = user_addons._launch_explorer(folder)
    except OSError as e:
        raise HTTPException(500, f"The folder could not be opened: {e.strerror or e}")
    return {"opened": True, "folder": str(folder), **(shown or {})}


@app.post("/api/assets/{aid}/open-folder")
def asset_open_folder(aid: str, db: Session = Depends(get_session)) -> dict[str, Any]:
    """Open the asset's own folder in the library, which holds every step's files, in the file explorer."""
    a = _asset(db, aid)
    folder = library.asset_dir(a.project_id, a.id, get_settings())
    try:
        folder.mkdir(parents=True, exist_ok=True)
        shown = user_addons._launch_explorer(folder)
    except OSError as e:
        raise HTTPException(500, f"The folder could not be opened: {e.strerror or e}")
    return {"opened": True, "folder": str(folder), **(shown or {})}


@app.post("/api/versions/{vid}/send-to-unity", status_code=202)
def version_send_to_unity(vid: str, db: Session = Depends(get_session)) -> dict[str, Any]:
    """Queue an import of a finished Hand off version into the project's Unity project, with the same importer the
    Hand off step uses. The version's status is not touched; the outcome is metrics.unity_project_import."""
    v = _version(db, vid)
    a = _asset(db, v.asset_id)
    if v.stage != "export" or v.status != "done":
        raise HTTPException(409, "Only a finished Hand off can be sent to Unity.")
    if not any(name.lower().endswith(".fbx") for name, _ in _version_files(v)):
        raise HTTPException(409, "This asset has no FBX file to send to Unity.")
    project = _project(db, a.project_id)
    if not project.unity_project_path:
        raise HTTPException(409, "This project has no Unity project yet. Associate one on the Project page.")
    _check_unity_project(project.unity_project_path)
    q = _queue()
    running = db.scalars(select(Job).where(Job.kind == "export.unity", Job.asset_id == a.id,
                                           Job.status.in_(("queued", "running")))).all()
    job = next((j for j in running if j.payload.get("version_id") == v.id), None)
    if job is None:
        # No version_id on the job: the finished version keeps its status whatever happens in Unity.
        job = q.submit(HOST, "export.unity", a.id, None, {"version_id": v.id, "op": "unity"})
    return job_to_dict(job)


@app.post("/api/versions/{vid}/feedback")
def feedback_version(vid: str, body: FeedbackIn, db: Session = Depends(get_session)) -> dict[str, Any]:
    """Thumbs up or down (or neither) plus an optional note, kept on metrics.feedback. It stays local."""
    v = _version(db, vid)
    if body.thumbs is None and not body.note:
        library.update_metrics(v, feedback=None)
    else:
        library.update_metrics(v, feedback={"thumbs": body.thumbs, "note": (body.note or "").strip() or None, "at": _iso(utcnow())})
    db.commit()
    db.refresh(v)
    out = version_to_dict(v)
    bus.publish_threadsafe({"type": "version", "version": out})  # plain def endpoints run in a worker thread
    return out


@app.post("/api/versions/{vid}/judge")
async def judge_version(vid: str, body: JudgeIn, db: Session = Depends(get_session)) -> dict[str, Any]:
    v = _version(db, vid)
    a = _asset(db, v.asset_id)
    if body.mode == "metrics":
        from . import stages as stages_mod

        try:
            queue = active_queue()
            await stages_mod.judge_metrics(v.id, get_settings(), queue.clients if queue else {})
        except Exception as e:
            raise HTTPException(500, f"judge failed: {e}")
        db.expire_all()
        return version_to_dict(_version(db, vid))
    if body.mode == "local":
        if v.status != "done":
            raise HTTPException(409, f"version is {v.status}, not done")
        q = _queue()
        instance, message = q.place(JUDGE, a.category)  # judge_instance, or the card that takes over while it is off
        job = q.submit(instance, job_kind(v.stage, "judge", a.category), a.id, v.id, {"version_id": v.id, "op": "judge", "mode": "local"},
                       message=message)
        db.expire_all()
        out = version_to_dict(_version(db, vid))
        out["judge_job"] = job_to_dict(job)
        return out
    raise HTTPException(400, "mode must be metrics or local")


# ---------------------------------------------------------------------------
# Gallery
# ---------------------------------------------------------------------------


@app.get("/api/gallery")
def gallery(db: Session = Depends(get_session)) -> list[dict[str, Any]]:
    """Every asset with a finished export, newest first: one card per asset with its thumbnail and deliverables."""
    exports = db.scalars(select(Version).where(Version.stage == "export", Version.status == "done")
                         .order_by(Version.created_at.desc(), Version.id)).all()
    if not exports:
        return []
    asset_ids = {ex.asset_id for ex in exports}
    assets = {a.id: a for a in db.scalars(select(Asset).where(Asset.id.in_(asset_ids))).all()}
    projects = {p.id: p for p in db.scalars(select(Project).where(Project.id.in_({a.project_id for a in assets.values()}))).all()}
    kept: dict[tuple[str, str], Version] = {(v.asset_id, v.stage): v for v in db.scalars(
        select(Version).where(Version.asset_id.in_(asset_ids), Version.selected == True)).all()}  # noqa: E712
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for ex in exports:
        a = assets.get(ex.asset_id)
        if a is None or a.id in seen:
            continue
        # The kept export wins over a newer unkept one.
        k = kept.get((a.id, "export"))
        if k is not None and k.status == "done":
            ex = k
        seen.add(a.id)
        pr = projects.get(a.project_id)
        concept = kept.get((a.id, "concept"))
        files = ex.files
        thumb = None
        if concept is not None:
            thumb = concept.files.get("image") or concept.files.get("cutout")
        preview = files.get("glb")
        if preview is None:
            mesh = kept.get((a.id, "prep")) or kept.get((a.id, "mesh"))
            preview = mesh.files.get("glb") if mesh is not None else None
        out.append({
            "asset_id": a.id, "asset_name": a.name, "project_id": a.project_id,
            "project_name": pr.name if pr is not None else None,
            "category": a.category, "style_preset": a.style_preset,
            "platform_target": a.platform_target or (pr.platform_target if pr is not None else None),
            "created_at": _iso(a.created_at), "finished_at": _iso(ex.created_at),
            "export_version_id": ex.id,
            "thumbnail": thumb, "preview": preview,
            "delivered_to": ex.metrics.get("delivered_to"),
            "fbx": files.get("fbx"), "glb": files.get("glb"),
        })
    return out


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------


@app.get("/api/jobs")
def list_jobs(asset_id: str | None = None, status: str | None = None, limit: int = 200, db: Session = Depends(get_session)) -> list[dict[str, Any]]:
    q = select(Job)
    if asset_id:
        q = q.where(Job.asset_id == asset_id)
    if status:
        q = q.where(Job.status == status)
    rows = db.scalars(q.order_by(Job.created_at.desc()).limit(max(1, min(limit, 500)))).all()
    return [job_to_dict(j) for j in rows]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, db: Session = Depends(get_session)) -> dict[str, Any]:
    j = db.get(Job, job_id)
    if j is None:
        raise HTTPException(404, "job not found")
    return job_to_dict(j)


@app.get("/api/report")
def bug_report(job_id: str | None = None, db: Session = Depends(get_session)) -> dict[str, Any]:
    """The text for a bug report (report.py): {text, lines_removed}. With job_id, that job's failure and the end of the
    backend log are included. Sync, so the hardware read runs in the thread pool and not on the event loop."""
    job = None
    if job_id:
        j = db.get(Job, job_id)
        if j is None:
            raise HTTPException(404, "job not found")
        job = job_to_dict(j)
    return bug_report_mod.build(job)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict[str, Any]:
    j = _queue().cancel(job_id)
    if j is None:
        raise HTTPException(404, "job not found")
    return job_to_dict(j)


@app.post("/api/queue/{instance}/pause")
def pause_queue(instance: str, paused: bool = True) -> dict[str, Any]:
    q = _queue()
    if instance not in q.workers:
        raise HTTPException(404, "unknown instance")
    q.set_paused(instance, paused)
    return q.status()


class GpuIn(BaseModel):
    enabled: bool | None = None
    # Kinds of work this card may do: pictures, model, rigging, review (jobs.KIND_GROUPS).
    allowed_kinds: list[str] | None = None
    free_after_job: bool | None = None
    # Start the card's engine with its picture models kept in memory between graphs (applies at its next start).
    keep_loaded: bool | None = None
    # Shut down an engine the app started after this many minutes without work; 0 = never.
    stop_when_idle_minutes: int | None = Field(default=None, ge=0, le=1440)


async def _gpu_list(q: JobQueue) -> list[dict[str, Any]]:
    names = list(q.settings.instances)
    summaries = await asyncio.gather(*((q.clients.get(n) or _health_client(n, q.settings.instances[n].url)).cached_vram_summary(HEALTH_STATS_MAX_AGE)
                                       for n in names))
    # The same read (and 3 s cache) as /api/health, so the card panel and the Checks list show one figure; the
    # "gpus" event, sent without a read, carries the idle loop's last one.
    try:
        cards = await asyncio.to_thread(cardmem.read)
    except Exception:  # noqa: BLE001
        cards = None
    await asyncio.to_thread(hardware_setup.see_cards, cards)
    return q.gpus(dict(zip(names, summaries)), cards)


@app.get("/api/gpus")
async def list_gpus() -> list[dict[str, Any]]:
    """The graphics cards: on or off in the app, reachable, memory, what each is doing and what it can run."""
    return await _gpu_list(_queue())


class GpuSharingIn(BaseModel):
    # The card work goes to first, for every step it can run; null: each step's usual card. Left out: unchanged.
    default_instance: str | None = None
    # A card with nothing to do takes waiting work from a busy card it can run.
    share_when_busy: bool | None = None


@app.put("/api/gpus")
async def set_gpu_sharing(body: GpuSharingIn) -> list[dict[str, Any]]:
    """The settings shared by the cards (saved in prefs.json): the default card and sharing work when one is busy.
    Each card entry of the answer carries `is_default` and `share_when_busy`."""
    q = _queue()
    kwargs: dict[str, Any] = {}
    if "default_instance" in body.model_fields_set:
        kwargs["default_instance"] = body.default_instance or None
    if body.share_when_busy is not None:
        kwargs["share_when_busy"] = body.share_when_busy
    try:
        q.set_sharing(**kwargs)
    except KeyError:
        raise HTTPException(404, f"unknown graphics card {body.default_instance!r}; known: {list(q.settings.instances)}")
    return await _gpu_list(q)


@app.put("/api/gpus/{instance}")
async def set_gpu(instance: str, body: GpuIn) -> list[dict[str, Any]]:
    """Turn a card on or off, set what it may do and whether it frees its memory after each job (saved in
    prefs.json; fields left out stay). Async on purpose: the change runs on the workers' loop, so a worker never
    starts a job in the middle of it moving."""
    q = _queue()
    if instance not in q.settings.instances:
        raise HTTPException(404, f"unknown graphics card {instance!r}; known: {list(q.settings.instances)}")
    try:
        q.configure(instance, enabled=body.enabled, allowed_kinds=body.allowed_kinds, free_after_job=body.free_after_job,
                    stop_when_idle_minutes=body.stop_when_idle_minutes, keep_loaded=body.keep_loaded)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return await _gpu_list(q)


@app.post("/api/gpus/{instance}/start")
async def start_gpu_engine(instance: str) -> list[dict[str, Any]]:
    """Start the card's ComfyUI now (the Start and Try again buttons). Returns at once with the card "starting"; the
    "gpus" event follows the start. 409 with a plain message when the card is off or has no start script."""
    q = _queue()
    if instance not in q.settings.instances:
        raise HTTPException(404, f"unknown graphics card {instance!r}; known: {list(q.settings.instances)}")
    try:
        q.start_engine(instance)
    except ValueError as e:
        raise HTTPException(409, str(e))
    await asyncio.sleep(0)  # let the start begin, so the answer already says "starting"
    return await _gpu_list(q)


class RestartBody(BaseModel):
    engines: str = "keep"  # "keep": the engines the app started keep running; "restart": they are stopped and started again
    force: bool = False  # skips only the check for running or waiting steps


class QuitBody(BaseModel):
    force: bool = False  # skips only the check for running or waiting steps


def _write_launcher_request(kind: str, engines: str, force: bool, request: Request) -> dict[str, Any]:
    host = request.client.host if request.client else ""
    if host not in ("127.0.0.1", "::1"):
        raise HTTPException(403, "Only this computer can restart or close the app.")
    q = _queue()
    sup = q.supervisor
    owned = {n: sup.engines[n].owned_pid for n in q.settings.instances
             if sup is not None and n in sup.engines and sup.owned(n) and sup.engines[n].state in ("running", "starting")}
    starting = [n for n in q.settings.instances if sup is not None and n not in owned and sup.starting(n)]
    try:
        return restart_mod.write_request(engines, force, restart_mod.work_in_flight(q.status()), owned, kind=kind,
                                         starting=starting)
    except restart_mod.RestartRefused as e:
        raise HTTPException(e.status, str(e))


@app.post("/api/restart")
async def restart_backend(body: RestartBody, request: Request) -> dict[str, Any]:
    """Ask the launcher to restart this backend (see vgac/restart.py). Returns before the backend stops, with the id;
    after the restart GET /api/health `backend.restart_id` shows the same id. Loopback callers only; a browser page
    from another origin is refused by the same check as every other changing call (_block_foreign_origins)."""
    return _write_launcher_request("restart", body.engines, body.force, request)


@app.post("/api/quit")
async def quit_launcher(body: QuitBody, request: Request) -> dict[str, Any]:
    """Ask the launcher to close the app as its Quit does: it stops this backend, the engines the app started, and itself.
    Same guards, one-use id and 60 second life as /api/restart. The backend is gone afterwards: the caller confirms by
    the launcher process having exited."""
    return _write_launcher_request("quit", "keep", body.force, request)


@app.post("/api/gpus/{instance}/stop")
async def stop_gpu_engine(instance: str) -> list[dict[str, Any]]:
    """Stop the card's ComfyUI, only if the app started it. 409 with a plain message for an engine started by
    someone else (ComfyUI Desktop, the launcher) or one busy with a step."""
    q = _queue()
    if instance not in q.settings.instances:
        raise HTTPException(404, f"unknown graphics card {instance!r}; known: {list(q.settings.instances)}")
    try:
        q.stop_engine(instance)
    except ValueError as e:
        raise HTTPException(409, str(e))
    return await _gpu_list(q)


@app.websocket("/api/ws/events")
async def ws_events(ws: WebSocket) -> None:
    origin = ws.headers.get("origin")
    if origin and not is_allowed_origin(origin):
        await ws.close(code=1008)  # policy violation: a foreign page must not read the event stream
        return
    await ws.accept()
    q = bus.subscribe()
    try:
        await ws.send_json({"type": "hello", "version": __version__})
        while True:
            event = await q.get()
            await ws.send_json(event)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        bus.unsubscribe(q)


# ---------------------------------------------------------------------------
# Library files
# ---------------------------------------------------------------------------


def library_validators(target: Path) -> tuple[str, float]:
    """The ETag and Last-Modified time (whole seconds) of a library file. The tag holds the size and the
    modification time in nanoseconds, so a rewritten file gets a new tag."""
    st = target.stat()
    return f'"{st.st_size:x}-{st.st_mtime_ns:x}"', float(int(st.st_mtime))


def not_modified(headers: Any, tag: str) -> bool:
    """True when the browser already holds this file by its ETag. Only If-None-Match decides: a file rewritten
    within the same second keeps its Last-Modified, so a date comparison could wrongly answer 304. A weak tag
    (W/"...") matches the strong tag it names."""
    if_none_match = headers.get("if-none-match")
    if if_none_match is None:
        return False
    if if_none_match.strip() == "*":
        return True
    return tag in [t.strip().removeprefix("W/") for t in if_none_match.split(",")]


_PROP_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,39}$")  # becomes a file name (blender/split_props.py NAME_RE)
_RESERVED_NAMES = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(10)), *(f"lpt{i}" for i in range(10))}


def _prop_name_ok(n: str) -> bool:
    return bool(_PROP_NAME.match(n)) and n.casefold() not in _RESERVED_NAMES


class SplitPropsIn(BaseModel):
    names: list[str] = Field(default_factory=list, max_length=25)
    turns: dict[str, float] = Field(default_factory=dict, max_length=25)
    straighten: bool = True

    @field_validator("names")
    @classmethod
    def _names_are_file_names(cls, v: list[str]) -> list[str]:
        for n in v:
            if not _prop_name_ok(n):
                raise ValueError(f"prop name {n!r}: letters, digits, _ and - only, up to 40")
        return v

    @field_validator("turns")
    @classmethod
    def _turns_name_props(cls, v: dict[str, float]) -> dict[str, float]:
        for n, deg in v.items():
            if not _prop_name_ok(n) or not -360.0 <= float(deg) <= 360.0:
                raise ValueError(f"turn {n!r}={deg}: a prop name and -360 to 360 degrees")
        return v


@app.post("/api/versions/{vid}/split-props")
def split_version_props(vid: str, body: SplitPropsIn | None = None, db: Session = Depends(get_session)) -> dict[str, Any]:
    """Split a multi-prop GLB version into separate upright prop GLBs (P2.6 Prop Sheets)."""
    from . import propsheet

    body = body or SplitPropsIn()

    v = db.get(Version, vid)
    if v is None:
        raise HTTPException(404, "version not found")
    settings = get_settings()
    glb = library.version_file(v, "glb", settings)
    if glb is None or not glb.is_file():
        raise HTTPException(400, "version has no GLB to split")
    out_dir = glb.parent / "props"
    try:
        return propsheet.split_sheet(settings, glb, out_dir, names=body.names or None,
                                     turns=body.turns or None, straighten=body.straighten)
    except Exception as e:
        raise HTTPException(500, f"prop split failed: {e}") from None


class SoftMotionIn(BaseModel):
    preset: Literal["off", "subtle", "bouncy"] = "subtle"
    spots: list[dict[str, Any]] | None = None
    auto_suggest: bool = True


class SoftSpotsSaveIn(BaseModel):
    spots: list[dict[str, Any]] | None = None
    enabled: bool | None = None  # the asset's soft motion switch
    preset: Literal["subtle", "bouncy"] | None = None


def _soft_glb_source(db: Session, vid: str) -> tuple[Any, Path | None]:
    v = _version(db, vid)
    settings = get_settings()
    glb = library.version_file(v, "anim_glb", settings) or library.version_file(v, "glb", settings)
    return v, glb if glb is not None and glb.is_file() else None


@app.get("/api/versions/{vid}/soft-spots")
def get_version_soft_spots(vid: str, db: Session = Depends(get_session)) -> dict[str, Any]:
    """The version's soft spots (applied and left off), whether soft motion is on and whether it is baked in."""
    from . import soft_tissue, softgate

    v, glb = _soft_glb_source(db, vid)
    out = {"spots": [], "saved": False, "enabled": v.asset.soft_motion is not False, "baked": False, "preset": "subtle",
           "solver_available": soft_tissue.available()}
    if glb is None:
        return out
    saved = softgate.read_sidecar(glb)
    return {**out, "spots": saved["spots"], "saved": saved["source"] == "person", "preset": saved["preset"],
            "baked": softgate.soft_glb_of(glb).is_file()}


@app.post("/api/versions/{vid}/soft-spots/suggest")
def suggest_version_soft_spots(vid: str, db: Session = Depends(get_session)) -> dict[str, Any]:
    """Suggest soft spots and say which of them the asset's materials and parts allow."""
    from . import soft_tissue, softgate

    v, glb = _soft_glb_source(db, vid)
    if glb is None:
        raise HTTPException(400, "version has no GLB to inspect for soft spots")
    try:
        spots = softgate.evaluate(db, v, v.asset, reference.category(v.asset.category), get_settings(), glb)
        return {"spots": spots, "count": len(spots), "solver_available": soft_tissue.available()}
    except Exception as e:
        raise HTTPException(500, f"soft-spot suggestion failed: {e}") from None


def _bake_soft(glb: Path, spots: list[dict[str, Any]], preset: str, source: str = "person") -> dict[str, Any]:
    """Bake and then save the list: a person's list the solver refuses changes nothing on disk."""
    from . import softgate

    try:
        record = softgate.bake(glb, spots, preset=preset, drop_refused=source != "person")
    except FileNotFoundError as e:
        raise HTTPException(503, str(e)) from None
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    except Exception as e:
        raise HTTPException(500, f"soft motion failed: {e}") from None
    softgate.write(glb, spots, source, preset)
    return record


@app.put("/api/versions/{vid}/soft-spots")
def save_version_soft_spots(vid: str, body: SoftSpotsSaveIn, db: Session = Depends(get_session)) -> dict[str, Any]:
    """Save the person's own spot list and or the asset's soft motion switch; the baked copy follows at once."""
    from . import soft_tissue, softgate

    v, glb = _soft_glb_source(db, vid)
    if glb is None:
        raise HTTPException(400, "version has no GLB to attach soft spots to")
    enabled = body.enabled if body.enabled is not None else v.asset.soft_motion is not False
    saved = softgate.read_sidecar(glb)
    spots, preset = saved["spots"] if body.spots is None else body.spots, body.preset or saved["preset"]
    source = "person" if body.spots is not None else saved["source"]
    reason, baked = None, False
    try:
        if enabled and source is None:      # rigged while the switch was off: nothing has been suggested yet
            spots = softgate.evaluate(db, v, v.asset, reference.category(v.asset.category), get_settings(), glb)
            source = "auto" if spots else None
        if enabled and soft_tissue.available() and source:
            _bake_soft(glb, spots, preset, source)
            baked = True
    except (HTTPException, ValueError) as e:
        if body.spots is not None or getattr(e, "status_code", 400) != 400:
            raise
        reason = str(getattr(e, "detail", e))      # the switch and softness are still saved
    if not baked:
        if not enabled:
            softgate.soft_glb_of(glb).unlink(missing_ok=True)
        if source and (body.spots is not None or body.preset or saved["source"] is None):
            softgate.write(glb, spots, source, preset)
    if body.enabled is not None:
        v.asset.soft_motion = body.enabled
        db.commit()
    return {"saved": True, "count": len(spots), "spots": spots, "enabled": enabled,
            "baked": softgate.soft_glb_of(glb).is_file(), **({"reason": reason} if reason else {})}


@app.post("/api/versions/{vid}/soft-motion")
def add_version_soft_motion(vid: str, body: SoftMotionIn | None = None,
                            db: Session = Depends(get_session)) -> dict[str, Any]:
    """Bake soft motion into the animated model's `_soft.glb` copy, from the given or saved spots."""
    from . import soft_tissue, softgate

    body = body or SoftMotionIn()
    v, glb = _soft_glb_source(db, vid)
    if glb is None:
        raise HTTPException(400, "version has no GLB for soft motion")
    if body.preset == "off":
        return {"applied": False, "reason": "softness off"}
    saved = softgate.read_sidecar(glb)
    spots, source = (saved["spots"], saved["source"]) if body.spots is None else (body.spots, "person")
    if not spots and body.auto_suggest and saved["source"] is None:      # a saved empty list means none
        spots = softgate.evaluate(db, v, v.asset, reference.category(v.asset.category), get_settings(), glb)
        source = "auto"
    return _bake_soft(glb, spots, body.preset, source or "auto")


class PrintExportIn(BaseModel):
    height_mm: float = Field(default=150.0, gt=1.0, le=2000.0)
    format: Literal["3mf", "stl"] = "3mf"
    y_up_to_z_up: bool = True


@app.post("/api/versions/{vid}/export-3dprint")
def export_version_3dprint(vid: str, body: PrintExportIn | None = None,
                           db: Session = Depends(get_session)) -> dict[str, Any]:
    """Export a version's mesh as a slicer-ready .3MF or .STL."""
    from . import print_export

    body = body or PrintExportIn()
    v = _version(db, vid)
    settings = get_settings()
    glb = library.version_file(v, "glb", settings) or library.version_file(v, "anim_glb", settings)
    if glb is None or not glb.is_file():
        raise HTTPException(400, "version has no GLB to export for 3D printing")
    out_path = glb.with_name(f"{glb.stem}_print.{body.format}")
    try:
        report = print_export.export_for_3dprint(
            glb, out_path, height_mm=body.height_mm, fmt=body.format,
            y_up_to_z_up=body.y_up_to_z_up,
        )
        return report.to_dict()
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    except Exception as e:
        raise HTTPException(500, f"3D print export failed: {e}") from None


class CompressGlbIn(BaseModel):
    format: Literal["jpeg", "webp", "png"] = "jpeg"
    quality: int = Field(default=90, ge=1, le=100)
    map_quality: int = Field(default=90, ge=1, le=100)
    max_size: int | None = Field(default=2048, ge=64, le=8192)
    map_size: int | None = Field(default=1024, ge=64, le=8192)
    normal_size: int | None = Field(default=2048, ge=64, le=8192)
    drop_surface_maps: bool = False
    roughness: float = Field(default=0.65, ge=0.0, le=1.0)


@app.post("/api/versions/{vid}/compress-glb")
def compress_version_glb(vid: str, body: CompressGlbIn | None = None,
                         db: Session = Depends(get_session)) -> dict[str, Any]:
    """Re-encode a version's GLB textures (JPEG/WebP/PNG) without altering geometry or rigs."""
    from . import glb_compress

    body = body or CompressGlbIn()
    v = _version(db, vid)
    settings = get_settings()
    glb = library.version_file(v, "glb", settings) or library.version_file(v, "anim_glb", settings)
    if glb is None or not glb.is_file():
        raise HTTPException(400, "version has no GLB to compress")
    out_glb = glb.with_name(f"{glb.stem}_compressed.glb")
    try:
        return glb_compress.compress_glb(
            glb, out_glb, fmt=body.format, quality=body.quality,
            map_quality=body.map_quality, max_size=body.max_size,
            map_size=body.map_size, normal_size=body.normal_size,
            drop_surface_maps=body.drop_surface_maps, roughness=body.roughness,
        )
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    except Exception as e:
        raise HTTPException(500, f"GLB compression failed: {e}") from None


class RobloxExportIn(BaseModel):
    kind: Literal["prop", "character", "accessory"] | None = None
    max_texture: int = Field(default=2048, ge=64, le=2048)
    height_studs: float | None = Field(default=None, ge=0.05, le=2048.0)
    longest_studs: float | None = Field(default=None, ge=0.05, le=2048.0)


@app.post("/api/versions/{vid}/export-roblox")
def export_version_roblox(vid: str, body: RobloxExportIn | None = None,
                          db: Session = Depends(get_session)) -> dict[str, Any]:
    """Export a Roblox Studio-ready folder (studs scale, PNG maps, loose ORM, limit check)."""
    from . import roblox_export

    body = body or RobloxExportIn()
    v = _version(db, vid)
    settings = get_settings()
    glb = library.version_file(v, "glb", settings) or library.version_file(v, "anim_glb", settings)
    if glb is None or not glb.is_file():
        raise HTTPException(400, "version has no GLB to export for Roblox")
    out_dir = glb.parent / "roblox"
    try:
        return roblox_export.export_for_roblox(
            glb, out_dir, kind=body.kind, max_texture=body.max_texture,
            height_studs=body.height_studs, longest_studs=body.longest_studs,
        )
    except (roblox_export.RobloxExportError, ValueError) as e:
        raise HTTPException(400, str(e)) from None
    except Exception as e:
        raise HTTPException(500, f"Roblox export failed: {e}") from None


class HeroFaceCropIn(BaseModel):
    head_box: list[int] | None = Field(default=None, min_length=4, max_length=4)


@app.post("/api/versions/{vid}/hero-face-crop")
def hero_face_crop_version(vid: str, body: HeroFaceCropIn | None = None,
                           db: Session = Depends(get_session)) -> dict[str, Any]:
    """Crop the head region of a version's front/concept picture. The 4x upscale runs in the face pass (hero_face_esrgan)."""
    from . import hero_face

    body = body or HeroFaceCropIn()
    v = _version(db, vid)
    settings = get_settings()
    img = (library.version_file(v, "front", settings)
           or library.version_file(v, "cutout", settings)
           or library.version_file(v, "image", settings))
    if img is None or not img.is_file():
        raise HTTPException(400, "version has no front/concept picture to crop")
    if body.head_box is not None:
        head_box = (int(body.head_box[0]), int(body.head_box[1]), int(body.head_box[2]), int(body.head_box[3]))
    else:
        with Image.open(img) as im:
            rgba = im.convert("RGBA")
            bbox = rgba.getchannel("A").point(lambda a: 255 if a > 128 else 0).getbbox() or (0, 0, rgba.width, rgba.height)
            bx0, by0, bx1, by1 = bbox
            bw, bh = max(1, bx1 - bx0), max(1, by1 - by0)
            # Top 28% of subject height, centered horizontally around upper torso/head
            cx = (bx0 + bx1) // 2
            hw = max(1, int(round(bw * 0.45)))
            hh = max(1, int(round(bh * 0.28)))
            head_box = (max(0, cx - hw // 2), by0, min(rgba.width, cx + hw // 2), min(rgba.height, by0 + hh))
    crop_out = img.with_name(f"{img.stem}_head.png")
    try:
        meta = hero_face.crop_head(img, head_box, crop_out)
        return {"source": str(img), "crop": meta["path"], "box": meta["box"], "size": meta["size"]}
    except FileNotFoundError as e:
        raise HTTPException(503, str(e)) from None
    except Exception as e:
        raise HTTPException(500, f"hero face crop failed: {e}") from None


@app.get("/api/provenance/check")
def check_provenance_policy(models: str = Query(default=""), commercial_only: bool = Query(default=False)) -> dict[str, Any]:
    """Pre-run licence policy check across one or more comma-separated model ids (and their companions)."""
    from . import provenance

    ids = [m.strip() for m in models.split(",") if m.strip()]
    return provenance.validate_run_policy(ids, commercial_only=commercial_only)


@app.get("/api/library/{path:path}")
def library_file(path: str, request: Request) -> Response:
    try:
        target = safepath.inside(get_settings().library_path, path)
    except safepath.UnsafePath:
        raise HTTPException(403, "path outside library")
    if not target.is_file():
        raise HTTPException(404, "file not found")
    if target.suffix.lower().startswith(".sqlite") or target == Path(get_settings().db_path).resolve():
        raise HTTPException(403, "the database is not served")
    media_type = {"glb": "model/gltf-binary", "fbx": "application/octet-stream", "json": "application/json"}.get(target.suffix.lower().lstrip("."))
    tag, modified = library_validators(target)
    if not_modified(request.headers, tag):
        return Response(status_code=304, headers={"ETag": tag, "Last-Modified": formatdate(modified, usegmt=True)})
    return FileResponse(target, media_type=media_type, headers={"ETag": tag, "Last-Modified": formatdate(modified, usegmt=True)})


# ---------------------------------------------------------------------------
# Frontend (built) at /
# ---------------------------------------------------------------------------

class SpaStaticFiles(StaticFiles):
    """The built app with client-side routes: any path that is not a real file gets index.html, so deep links
    such as /gallery or /assets/<id> and a browser refresh work (the API keeps its own 404s). A missing file under
    assets/ is a 404. index.html is never reused without asking: it names the built files of the current build."""

    def file_response(self, full_path, stat_result, scope, status_code=200):  # type: ignore[override]
        response = super().file_response(full_path, stat_result, scope, status_code)
        if os.path.basename(full_path) == "index.html":
            response.headers["Cache-Control"] = "no-cache"
        return response

    async def get_response(self, path: str, scope):  # type: ignore[override]
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as e:
            # Starlette joins the path with the OS separator, so it is "api\x" on Windows.
            route = path.replace("\\", "/").lstrip("/")
            # the built files and the asset pages share assets/: only a file name has a dot
            built_file = route.startswith("assets/") and "." in route.rsplit("/", 1)[-1]
            if e.status_code == 404 and not route.startswith("api/") and not built_file:
                return await super().get_response("index.html", scope)
            raise


if FRONTEND_DIST.is_dir() and (FRONTEND_DIST / "index.html").is_file():
    app.mount("/", SpaStaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
else:

    @app.get("/")
    def root_placeholder() -> dict[str, Any]:
        return {
            "app": "Video Game Asset Creator",
            "version": __version__,
            "note": "frontend/dist not built; run npm run build in frontend, or use the Vite dev server",
            "health": "/api/health",
        }
