"""Reference data: categories, styles, platforms, models, stage adjust schemas.

Loaded once from backend/vgac/data and served by /api/categories, /api/styles, /api/platforms, /api/models
and /api/stages. Call reload() after editing the YAML files while the server runs.

Single sources (docs/CODE-AUDIT.md D1, D2): STAGE_ORDER is the one stage tuple (db, jobs, stages, guidance and
autopilot import it), and the concept models are the `concept: true` entries of data/models.yaml.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import yaml

from .config import DATA_DIR

STAGE_ORDER = ("concept", "turnaround", "mesh", "prep", "rig", "export")
# The one source of step names (UX-03). The plain name leads; the technical line is the industry term, three to six words.
# guidance.py reads it for the help text and /api/stages sends both; the frontend has no copy of its own.
STAGE_NAMES = {
    "concept": {"plain": "Describe", "technical": "Concept art (text-to-image)"},
    "turnaround": {"plain": "Check all sides", "technical": "Multi-view turnaround"},
    "mesh": {"plain": "Build the 3D model", "technical": "Image-to-3D mesh generation"},
    "prep": {"plain": "Clean up for the game", "technical": "Retopology, UV unwrap, texture bake"},
    "rig": {"plain": "Make it move", "technical": "Rigging, skin weights, animation"},
    "export": {"plain": "Hand off to the game", "technical": "Export: FBX / GLB, LODs, colliders, Unity prefab"},
}
STAGE_LABELS = {s: n["plain"] for s, n in STAGE_NAMES.items()}
TURNAROUND_VIEWS = ("front", "left", "back", "right", "quarter", "quarter2", "top")
# How many views step 2 draws before step 3 builds the 3D model (db.Asset.build_views):
# - "all_sides": full turnaround (default; preserves existing behaviour for all assets)
# - "front_back": step 2 draws front and back only (skips left, right, quarter views)
# - "single": skips step 2 completely and builds directly from the step 1 picture
BUILD_VIEWS_OPTIONS = ("all_sides", "front_back", "single")
DEFAULT_BUILD_VIEWS = "all_sides"

# Knobs that apply to some categories only carry `categories` (docs/GREAT-ASSETS-PLAN.md 2.3). Material has no mesh
# to size, turn or clean. Environment pieces are sized by the grid (G15, plan 3.8): they get the grid knobs instead
# of the size knob, and their pivot is always the minimum corner, so the pivot knob leaves them out too.
SURFACE_CATEGORIES = ["humanoid", "quadruped", "winged", "multileg", "serpent", "vehicle", "prop_rigid", "prop_articulated",
                      "environment", "foliage"]
SIZE_CATEGORIES = [c for c in SURFACE_CATEGORIES if c != "environment"]
# Mirroring the halves doubles a model that is not built from two matching halves (a building, a plant, a coiled or
# four-legged or winged body, a prop with moving parts), so those categories do not offer it.
SYMMETRIC_CATEGORIES = [c for c in SURFACE_CATEGORIES
                        if c not in ("environment", "foliage", "serpent", "quadruped", "winged", "prop_articulated")]
FACING_CATEGORIES = list(SURFACE_CATEGORIES)
GRID_CATEGORIES = ["environment"]
PIVOT_CATEGORIES = SIZE_CATEGORIES + ["material"]
# Grid choices (G15, plan 3.8 B). Whole numbers stay ints so the option labels' keys read "1", not "1.0".
GRID_M_OPTIONS: list[Any] = [0.5, 1, 2, 4]
GRID_FOOTPRINT_OPTIONS: list[Any] = ["auto", "1x1", "2x1", "2x2", "4x1", "4x4"]
GRID_HEIGHT_OPTIONS: list[Any] = ["auto", 0.5, 1, 3, 4]
# The prep turn choices, in degrees counter-clockwise seen from above ("auto" lets prep decide from the mesh audit).
FACE_YAW_OPTIONS: list[Any] = ["auto", 0, 90, 180, 270]
# Painted-on shadows (G07): auto follows the style.
DELIGHT_OPTIONS = ("auto", "remove", "keep")
# Recipes: an add-on's three strength steps, plus "off"; the prep shading choice (auto follows the recipe).
STRENGTH_NAMES = ("subtle", "normal", "strong")
ADDON_CHOICES = ("off",) + STRENGTH_NAMES
# The one model id a personal LoRA made for Qwen-Image-Edit names. It has an entry in models.yaml (qwen_edit) but no
# `concept` flag, so it is not a painter and is not offered in the concept step.
EDIT_MODEL = "qwen_edit"
# A picture-edit step takes at most this many of the person's LoRAs at once (docs/PLAN-qwen-edit-loras-2026-11-18.md).
MAX_EDIT_LORAS = 2
# The knobs that take the person's LoRAs for a picture-edit use; the schema read adds their catalogue (_schema).
EDIT_ADDON_KNOBS = ("edit_addons", "view_addons", "pose_addons", "face_addons")
SHADING_OPTIONS = ("auto", "smooth", "flat")
# Step 3's builders (stages/mesh.py): TRELLIS.2 from one picture (the default), or Pixal3D from four views.
MESH_BUILDERS = ("trellis2", "pixal3d")


def _param(name: str, type_: str, default: Any, label: str | None = None, description: str | None = None, **extra: Any) -> dict[str, Any]:
    """Adjust knob: {name, label, type: number|integer|boolean|select|multiselect|string, min, max, step, default, options, description}."""
    d: dict[str, Any] = {"name": name, "label": label or name.replace("_", " "), "type": type_, "default": default}
    if description:
        d["description"] = description
    d.update(extra)
    return d


# The Adjust knobs per stage, as docs/API.md lists them. Defaults that depend on the asset
# (budgets, size, symmetry) are filled in by the stage module at run time.
STAGE_SCHEMAS: dict[str, list[dict[str, Any]]] = {
    "concept": [
        # options are filled from models.yaml when the schema is read (_schema), so a new model needs no edit here.
        _param("model", "select", "zturbo", options=None, description="Concept engine; the project style lock or style preset decides when empty"),
        _param("seed", "integer", None, min=0, max=2**31 - 1, description="Random when empty"),
        _param("width", "integer", 1024, min=512, max=2048, step=64),
        _param("height", "integer", 1024, min=512, max=2048, step=64),
        _param("steps", "integer", None, min=1, max=60, description="Model default when empty"),
        _param("readiness_block", "boolean", True, description="Append the category pose block to the prompt"),
        _param("cutout_polish", "boolean", False, label="Polish cut-outs (trial)",
               description="Fills small holes the cut-out made inside the figure and bleeds edge colour outward. Off by default: on a "
                           "photo it can fill a real gap, such as an arm on the hip"),
        _param("pose_recipe", "select", "standard", label="Pose prompt recipe", options=["standard", "palms_down"],
               categories=["humanoid"],
               description="Standard A-pose, or palms-down A-pose with clearly defined eyes"),
        _param("prompt_override", "string", "", description="Replaces the asset prompt for this version"),
        # {add-on id: off | subtle | normal | strong}; ids missing here keep the recipe and style lock choice. The
        # schema read (_schema) adds `catalog`: the concept add-ons with label, help, strengths and base models.
        _param("addons", "addons", None, label="Style add-ons (LoRAs)", options=list(ADDON_CHOICES),
               description="The recipe and the style lock decide when empty"),
    ],
    "turnaround": [
        _param("views", "multiselect", ["front", "left", "back", "right", "quarter"], options=list(TURNAROUND_VIEWS)),
        # stages/turnaround.py TURN_METHODS: the standard way for every category, one more way for characters and
        # rigid props (options_by_category); the categories without a second way do not show the knob.
        _param("turn_method", "select", "standard", label="How to turn the views", options=["standard", "sheet", "shadow_free"],
               categories=["humanoid", "prop_rigid"],
               options_by_category={"humanoid": ["standard", "sheet"], "prop_rigid": ["standard", "shadow_free"]}),
        _param("lora_strength", "number", 0.9, min=0.0, max=1.5, step=0.05),
        # The person's own LoRAs for the views and the pose redraw (docs/PLAN-qwen-edit-loras-2026-11-18.md). A view
        # LoRA can stop the views turning, so a changed choice redraws every view it applies to.
        _param("view_addons", "edit_addons", None, label="Your side-view add-ons (LoRAs)", options=list(ADDON_CHOICES),
               description="Your own LoRAs for the side views, loaded after the built-in views LoRA. Can stop the views turning correctly; when not set, the ones you set to start on for this kind of asset (System, Your library)"),
        _param("pose_addons", "edit_addons", None, categories=["humanoid"], label="Your pose-redraw add-ons (LoRAs)",
               options=list(ADDON_CHOICES),
               description="Your own LoRAs for the pose redraw only. The posed picture feeds the 3D build; when not set, the ones you set to start on for this kind of asset (System, Your library)"),
        _param("seed", "integer", None, min=0, max=2**31 - 1),
        _param("auto_reroll", "boolean", True, description="Re-roll a failing view once"),
        _param("second_quarter", "boolean", False, categories=["humanoid"], label="Draw the other three-quarter view",
               description="Also draws the second three-quarter view (quarter2) for characters when quarter is drawn. Off by default; turn on to draw both three-quarter views"),
        # Before any angle is drawn the front picture is edited once (stages/turnaround.py POSE_READY); the original stays.
        _param("pose_ready", "boolean", None, categories=["humanoid"], label="Pose for 3D first (wide A-pose, open empty hands)",
               description="The step 1 picture is redrawn once into a wide A-pose: arms held out about 45 degrees from the body, feet apart, each hand open with the fingers apart and nothing held; every side is then drawn from it and the 3D build uses it. The redraw is compared with your picture and not used when it changed the character (colours, gloves added, parts removed, face); one more try, then your own picture is used. Removes held things and designed extra arms or tools. About a minute, two with the second try; off when empty"),
        _param("neutral_mouth", "boolean", None, categories=["humanoid"], label="Close the mouth too",
               description="Added to the Pose for 3D first redraw: a relaxed closed mouth, same face. Only with pose_ready; off when empty"),
    ],
    "mesh": [
        _param("engine", "select", "trellis", options=["trellis", "hy3d"]),
        # Which model builds with the TRELLIS engine (vgac/pixal3d.py): TRELLIS.2 from one picture, or Pixal3D from the
        # front, left, back and right views. Pixal3D is listed only when its files are present (_schema).
        _param("builder", "select", "trellis2", label="3D builder", options=list(MESH_BUILDERS)),
        # Pixal3D only: the camera angle the four views are taken as seen with; empty is the front picture's own estimate.
        _param("camera_angle", "number", None, min=1.0, max=170.0, step=0.5, label="Camera angle for Pixal3D (degrees)",
               description="Empty uses the front picture's own angle, estimated from the picture; 20 is the builder's own default"),
        _param("input_view", "select", "concept", options=["concept", "front", "quarter", "quarter2"]),
        _param("target_faces", "integer", None, min=200, max=500000, description="The recipe's share of the category and platform budget when empty"),
        _param("texture_size", "select", None, options=[256, 512, 1024, 2048, 4096],
               description="The recipe's texture size (4096 for humanoids where the platform allows it; never over the platform's) when empty"),
        _param("upsample", "select", 1024, options=[1024, 1536]),
        _param("tex_steps", "select", 24, options=[12, 24]),
        # The head built on its own (vgac/headgraft.py): people on the bald route (hair from the library) only.
        _param("head_build", "boolean", None, categories=["humanoid"], label="Build the head on its own",
               description="With hair from the library: a second build from a close crop of the head, joined at the neck; about 5 minutes more. Off when empty"),
        _param("head_crop", "number", None, min=0.18, max=0.4, step=0.02, categories=["humanoid"], label="Head crop (share of the height)",
               description="How much of the figure, from the top, the head build sees; 0.26 when empty"),
        # Hands redrawn before the build (docs/HANDS-PLAN.md, phase 0: the only change that gave the build separate fingers).
        _param("hand_edit", "boolean", None, categories=["humanoid"], label="Open the hands first (hands only)",
               description="The picture the build starts from is edited once so each hand is open, back toward the camera, fingers straight and slightly apart; the build then resolves separate fingers. Skipped when the side views step already made a pose_ready picture. One more picture edit (about a minute); off when empty"),
        _param("seed", "integer", None, min=0, max=2**31 - 1),
        _param("remesh", "boolean", None, description="Watertight remesh before decimation; on by default for every category when empty (it closes holes, so textures are not stretched across them)"),
        # G03: UnwrapMesh accepts 0 to 16 texels; the plan's 64 is beyond the node.
        _param("padding", "integer", None, min=1, max=16, label="Seam space in pixels (UV padding)",
               description="Automatic when empty: 4 px at 1024, 8 at 2048, 16 at 4096"),
    ],
    "prep": [
        # height_m (the old name) is still read from older versions as an alias meaning the height.
        _param("size_m", "number", None, min=0.01, max=100.0, step=0.01, categories=SIZE_CATEGORIES,
               description="In metres along the category's size axis; the category size, or a size in the description, when empty"),
        _param("face_yaw", "select", "auto", options=FACE_YAW_OPTIONS, categories=FACING_CATEGORIES,
               description="Pick the picture where the front faces you. The game treats that side as forward."),
        # G15: scenery is rounded to the grid; footprint and height are in the simple layer, the grid size in Advanced.
        _param("grid_footprint", "select", "auto", label="Size on the grid", options=GRID_FOOTPRINT_OPTIONS, categories=GRID_CATEGORIES,
               description="Automatic rounds each side to the nearest whole square; a choice sets the size in squares."),
        _param("grid_height", "select", "auto", label="How tall is it?", options=GRID_HEIGHT_OPTIONS, categories=GRID_CATEGORIES,
               description="Automatic rounds the height to the nearest half square."),
        _param("grid_m", "select", 1, label="Grid size", options=GRID_M_OPTIONS, categories=GRID_CATEGORIES,
               description="The side of one grid square in metres; use the same grid for every piece in a set."),
        _param("symmetric", "boolean", False, categories=SYMMETRIC_CATEGORIES,
               description="Off unless turned on; mirroring makes prep paint the textures again (G05)"),
        _param("pivot", "select", "base", options=["base", "center"], categories=PIVOT_CATEGORIES),
        _param("smooth_angle", "number", 60.0, min=0.0, max=180.0),
        _param("shading", "select", "auto", label="Shading", options=list(SHADING_OPTIONS), categories=SURFACE_CATEGORIES,
               description="Automatic follows the recipe: flat for low-poly, smooth for the rest"),
        # G07, G08: the style decides when empty (data/styles.yaml delight_default and pbr_fix_default).
        _param("delight", "select", "auto", options=list(DELIGHT_OPTIONS), categories=SURFACE_CATEGORIES, label="Remove painted-on shadows (delight)"),
        _param("pbr_fix", "boolean", None, categories=SURFACE_CATEGORIES, label="Realistic colour range (PBR range check)",
               description="On for realistic styles, off for others, when empty"),
        # The finished-model pass (vgac/evenfinish.py). The person's choice only: the outcome is in metrics.even_finish.
        _param("even_finish", "boolean", None, categories=SURFACE_CATEGORIES, label="Even out the light in the colours",
               description="Shadows and uneven light are taken down in the finished colours; when empty, decided by the kind of asset"),
        # A gain on the finished colour maps (vgac/tint.py), last in the step. Empty or 0: as painted.
        _param("tint", "integer", None, min=-50, max=50, step=10, categories=SURFACE_CATEGORIES, label="Lighter or darker colours",
               description="Lightens or darkens the finished colours, not the pictures; 0 or empty leaves them as painted"),
        _param("rebake", "boolean", False, categories=SURFACE_CATEGORIES, label="Paint the surface again (rebake)",
               description="Prep repaints by itself when mirroring or shrinking changes the shape"),
        # The picture painted into the base colour (vgac/srcproject.py). Empty: by itself for a character on a smooth
        # look. On: any model. Off: never.
        _param("source_project", "boolean", None, categories=SURFACE_CATEGORIES, label="Paint the picture onto the model",
               description="Puts your picture's own colours and detail on the side it shows. When empty: on for characters, creatures, buildings and rigid props"),
        # The face detail pass (stages/face_detail.py): humanoids only; skipped by itself for flat looks.
        _param("face_detail", "boolean", True, categories=["humanoid"], label="Match the face to the picture",
               description="Paints the face from the picture so the eyes and mouth are sharp; skipped when there is no face to paint"),
        _param("face_strength", "number", 1.0, min=0.0, max=1.0, step=0.1, categories=["humanoid"], label="Face strength",
               description="How much of the painted face goes onto the model: 1 is all of it"),
        _param("face_density", "select", "auto", options=["auto", "standard", "high"], categories=["humanoid"],
               label="Face sharpness (texel density)",
               description="Automatic picks High where the platform's texture allows it and the picture has the detail, else Standard"),
        _param("face_closeup", "boolean", True, categories=["humanoid"], label="Close-up source (a larger picture of the face)",
               description="When the face in the picture is small, draw a close-up of it and use it if it is still the same face"),
        # Your own LoRAs for the face close-up only (never the sharpening redraw): docs/PLAN-qwen-edit-loras-2026-11-18.md.
        _param("face_addons", "edit_addons", None, categories=["humanoid"], label="Your face add-ons (LoRAs)",
               options=list(ADDON_CHOICES), description="Your own LoRAs for the face close-up only; when not set, the ones you set to start on for this kind of asset (System, Your library)"),
        _param("face_closeup_guided", "boolean", True, categories=["humanoid"], label="Guide the close-up by your face picture (optional)",
               description="With a face picture given with the new asset, or a step 4 close-up that cannot be lined up, the close-up is drawn with that face's features; off lines your picture up directly instead"),
        # The two three-quarter pictures painted onto the model (vgac/srcproject.py) and the face pass's cheeks; off
        # paints from the front, the sides and the back only.
        _param("quarter_pictures", "boolean", True, categories=["humanoid"], label="Paint from the three-quarter pictures",
               description="Off paints the model from the front, side and back pictures only"),
        _param("front_face_priority", "boolean", False, categories=["humanoid"], label="Prefer the front picture on the face",
               description="Keeps the front picture dominant across the eyes, nose and cheeks so three-quarter views stay on the ears and side hair. Off by default: a hand-over this low has creased the cheek before"),
        # The painter's two limits (vgac/srcproject.py limit_head_front): head pictures stay within the head, front
        # pictures within 55 degrees of head-on. Off keeps the painter as it was.
        _param("head_front_limits", "boolean", True, categories=["humanoid"], label="Keep the painted head and front within the head",
               description="Head pictures paint only within the head and front pictures only close to head-on, so the shoulders keep their own colour and no plate is painted twice. Turn it off to let every picture paint as far as it reaches"),
        # The body texture from the built model (vgac/bodybake.py): materials from redraws of the model, fine detail from the
        # pictures, the head left alone. Off keeps the painter's body.
        _param("body_from_model", "boolean", True, categories=["humanoid"], label="Body materials from the model",
               description="Redraws the model from six sides and takes each material from those redraws, keeping fine detail from your pictures where they fit. The head is not changed. Needs a graphics card and adds several minutes"),
        # The head from close-up redraws (vgac/headbake.py), after the picture paint and before the face pass.
        _param("head_bake", "boolean", True, categories=["humanoid"], label="Redraw the whole head from close-ups",
               description="Redraws the head from seven close-up pictures of your model, for one clean face and one hair colour from every side; needs a graphics card and takes several minutes. Skipped when hair hangs over the face. Turn it off for a quicker clean-up that keeps the painted head"),
        # Larger redraws for the two passes above (vgac/modelviews.py HIRES_*).
        _param("hires_redraws", "boolean", False, categories=["humanoid"], label="Sharper redraws (trial)",
               description="Redraws the body and head pictures larger, for a sharper texture. Each redraw takes about twice as long. A trial, off by default"),
        # Own-hair piece from a haired build placed onto a bald build (vgac/ownhair.py), on by default for humanoids.
        _param("own_hair_piece", "boolean", True, categories=["humanoid"], label="Attach own hair as a separate piece",
               description="Splits the character's hair from a haired build, refines its shape and colour, and attaches it as an alpha-cutout piece on the bald model; skipped cleanly if no haired build is found. Turn it off to skip own-hair attachment"),
        _param("winding_fix", "boolean", False, label="Turn inward-facing triangles out (trial)",
               description="Flips triangles the build cameras see from behind before the bake. Off by default: it can flip thin "
                           "one-sided parts such as capes, signs and hair cards"),
        _param("camera_seed", "boolean", False, label="Start the picture fit from the 3D build's camera (trial)",
               description="Adds the lens the 3D model was built with to the lenses the picture paint tries"),
        _param("surface_calm", "boolean", False, categories=["humanoid"], label="Calm front surface ridges (high detail)",
               description="Front-weighted Taubin smoothing before painting; applies only at 40,000+ triangles so low-poly details stay sharp"),
        # Ultra Detail (vgac/ultra_detail.py): hidden by _schema until its weights are installed.
        _param("ultra_detail", "boolean", False, categories=["humanoid", "vehicle"], label="Ultra Detail sculpt refinement (Direct3D-V3 1.1)",
               description="Makes a dense sculpt of the model and bakes its fine detail into the normal map; the shape and colours stay as built. "
                           "Sharper armour and panels; softens fur and faces on creatures, so it is offered for characters and vehicles only. "
                           "Off by default, about 1 to 3 minutes on a graphics card with 10 GB or more. Uses Meta's DINOv3 picture encoder under "
                           "its licence: commercial use is allowed, military uses are not"),
        # Direct3D-V3 base colour (vgac/d3d_albedo.py): hidden by _schema until its weights are installed.
        _param("d3d_albedo", "boolean", False, categories=["humanoid", "vehicle"], label="Base colour from Direct3D-V3 (trial)",
               description="Repaints the finished model's base colour from the front picture with Direct3D-V3, on the same texture "
                           "layout; the other maps stay. Closer to the picture on characters and vehicles, and a believable back. "
                           "Off by default, about 1 to 7 minutes on a graphics card with 10 GB or more. Uses Meta's DINOv3 picture "
                           "encoder under its licence: commercial use is allowed, military uses are not"),
        _param("hero_face_esrgan", "boolean", False, categories=["humanoid"], label="Hero Face: upscale the painted head (no redraw)",
               description="Enlarges the painted head up to 4 times with VGAC's upscale model instead of redrawing a close-up, so the face cannot drift"),
        _param("hero_face_upscaler", "select", "photo", categories=["humanoid"], options=["photo", "art"],
               label="Hero Face upscaler (photo looks)",
               description="The upscale model Hero Face uses on a photo look: photo (4xRealWebPhoto, the default) or art (RealESRGAN x2plus). A painted look always uses the art model"),
        _param("face_sides", "boolean", True, categories=["humanoid"], label="Paint the cheeks from the side views (optional)",
               description="Hides the seam where the front painting ends on the cheek; turn off if it leaves smudges by the ears or neck"),
        # The hair detail pass (stages/hair_detail.py): humanoids; skipped by itself for flat looks.
        _param("hair_detail", "boolean", True, categories=["humanoid"], label="Hair detail (strands and shading painted on)",
               description="Paints strands, clumps and shading along the hair; skipped when the hair cannot be told from skin or clothes"),
        _param("hair_strength", "number", 1.0, min=0.0, max=1.0, step=0.1, categories=["humanoid"], label="Hair strength",
               description="How strongly the hair detail is painted: 1 is full, 0 changes nothing"),
        # Hair as its own material (vgac/hairmat.py): automatic on PC and Showcase budgets, off on Phone.
        _param("hair_material", "select", "auto", options=["auto", "on", "off"], categories=["humanoid"],
               label="Hair material (its own texture and shader)",
               description="The hair gets a second material with its own texture, so it is sharper and shines like hair in Unity; costs one more draw call. Automatic: on for PC and Showcase, off for Phone"),
        # More triangles on the head (vgac/headtris.py): humanoids in looks with smooth shading and the full budget.
        _param("head_triangles", "boolean", True, categories=["humanoid"], label="More triangles on the head (weighted decimation)",
               description="When the 3D model was built with room for it, the head keeps about twice its share of the triangles and the body gives them up; the total stays inside the budget"),
        _param("hand_triangles", "boolean", True, categories=["humanoid"], label="More triangles on the hands (weighted decimation)",
               description="Only with head_triangles: the hands keep about three times their even share of the triangles; needs the 3D model built with room (the head weighting's)"),
    ],
    "rig": [
        _param("template", "select", "auto", options=["auto", "mixamo", "generic", "none"]),
        _param("target_faces", "integer", 0, min=0, max=5000000, description="0 keeps the mesh as is"),
        _param("group_per_vertex", "integer", 4, min=1, max=8),
        _param("bottom_center_origin", "boolean", True),
        _param("bend_test", "boolean", True, description="Render bend tests at 35 and 90 degrees"),
        _param("motion", "select", None, options=["legs", "wings", "wave", "none"], categories=["quadruped", "multileg", "winged", "serpent"],
               description="From the category when empty"),
        _param("moves", "multiselect", None, options=["idle", "walk", "run", "turn", "attack", "hit", "death", "jump", "crouch", "roll", "interact",
                                                      "flap", "glide", "takeoff", "land", "slither"],
               categories=["humanoid", "quadruped", "multileg", "winged", "serpent"], description="Every move of the category when empty"),
        _param("clips_source", "select", "auto", options=["auto", "library", "procedural"], categories=["humanoid", "quadruped"],
               description="Automatic uses the app's move library for human-shaped characters when it is installed"),
        _param("move_size", "select", "normal", options=["small", "normal", "big"], categories=["humanoid", "quadruped", "multileg", "winged", "serpent"]),
        _param("move_speed", "select", "normal", options=["slow", "normal", "fast"], categories=["humanoid", "quadruped", "multileg", "winged", "serpent"]),
        _param("hitboxes", "select", None, options=["detailed", "simple", "none"], categories=["humanoid", "quadruped", "multileg", "winged", "serpent"],
               description="detailed on PC and Showcase, simple on Phone when empty"),
        _param("hitbox_fit", "select", "normal", options=["snug", "normal", "loose"], categories=["humanoid", "quadruped", "multileg", "winged", "serpent"]),
        _param("hitbox_regions", "multiselect", None,
               options=["head", "neck", "chest", "hips", "body", "tail", "upper_arm_l", "forearm_l", "upper_arm_r", "forearm_r", "thigh_l", "shin_l",
                        "thigh_r", "shin_r", "leg_fl", "leg_fr", "leg_bl", "leg_br", "leg_l", "leg_r", "wing_l", "wing_r", "wings"],
               categories=["humanoid", "quadruped", "multileg", "winged", "serpent"], description="Every region found when empty"),
        # Spring bones (vgac/springs.py): humanoids; parts that hang clear of the body sway in every move.
        _param("part_legs", "boolean", True, categories=["humanoid"], label="Part legs joined near the feet",
               description="Where the 3D build joined the legs low down (a strand between the shoes), split them so they move apart; a tabard or cape between the legs is left whole"),
        _param("springs", "boolean", True, categories=["humanoid"], label="Spring bones (small extra bones that sway on their own)",
               description="A ponytail, braid, cape or tail that hangs clear of the body gets a short chain of bones and sways in every move; hair resting on the shoulders and rigid things like a scabbard are left alone"),
        _param("head_sway", "select", "auto", options=["auto", "hair", "all", "none"], categories=["humanoid"],
               label="What may sway on the head",
               description="Automatic: only hair sways, and a headscarf, ribbon or veil named in the description; a hat's brim, a hood or a helmet moves with the head. Hair only, or everything that hangs (as before). Nothing on the head sways holds the head still, hair included, built-in or from the library"),
        # How far the arms hang from the sides in the built-in walk, idle and turn moves (blender/gait.py ARM_POSE_SHIFT_DEG).
        _param("arm_pose", "select", "relaxed", options=["close", "relaxed", "open"], categories=["humanoid"], label="Arm pose", group="Resting pose",
               description="How far the arms hang from the sides in the walk, the stand still and the turns. Close tucks them in, Relaxed is the usual pose, Open holds them a little further out. The character's body and skin are not changed"),
        # WP-76: the resting hand in every built-in move (blender/procanim.py HAND_SHAPES); the rest pose and the skin stay open.
        _param("hand_pose", "select", "relaxed", options=["open", "relaxed", "fist"], categories=["humanoid"], label="Hand shape", group="Resting pose",
               description="How the hands hold themselves in the moves. Relaxed is a gentle curl that rises from the index finger to the little finger, with the thumb tucked a little and the wrist bent a touch. Loose fist curls them further. Open keeps the hands flat, as before. Attacks still close the hand into a grip. The rest pose and the skin are not changed"),
        _param("finger_curl", "number", 1.0, min=0, max=1.5, step=0.1, label="Finger curl", group="Resting pose", categories=["humanoid"],
               description="How far the chosen hand shape curls the fingers: 0 leaves them straight, 1 is the shape as designed, 1.5 curls more"),
        _param("neutral_pose", "boolean", False, categories=["humanoid"], label="Neutral pose clip",
               description="Adds one still frame, a clip named Neutral pose, that holds the stand-still arm angle (with the Arm pose setting). Off by default. The rest pose and the skin are not changed"),
    ],
    "export": [
        _param("lods", "string", None, description="LOD ratios after LOD0, comma separated, e.g. 0.5, 0.25, 0.1; category default when empty"),
        _param("collider", "select", "auto", label="Collision shape (collider)", options=["auto", "hull", "decompose", "mesh", "none"],
               categories=["prop_rigid", "prop_articulated", "vehicle", "environment", "foliage"],
               description="The invisible shapes the game uses to know where this is solid."),
        _param("collider_max_parts", "integer", None, label="Most shapes (max collider parts)", min=1, max=32,
               categories=["prop_rigid", "prop_articulated", "vehicle", "environment"],
               description="Automatic when empty: 8 for props, 16 for scenery, 6 for vehicles, half on Phone"),
        _param("movement_shape", "select", "auto", options=["auto", "upright", "along", "box", "none"], categories=["humanoid", "quadruped", "multileg", "winged", "serpent"]),
        _param("drive_prefab", "boolean", False, label="Make it drivable in Unity", categories=["vehicle"],
               description="Also build a second prefab that drives when you press Play. Needs at least 3 wheels that turn."),
        _param("formats", "multiselect", ["fbx", "glb"], options=["fbx", "glb"]),
        _param("unity", "boolean", True, description="Import into the Unity sandbox and build the prefab"),
        _param("clips_library", "select", "ual1", options=["ual1", "ual2", "none"], categories=["humanoid"]),  # a Humanoid retarget
        _param("sprites", "boolean", False),
        _param("sprite_directions", "integer", 8, min=1, max=16),
        _param("sprite_frames", "integer", 8, min=1, max=64, description="Frames per clip in the sprite sheet"),
        _param("sprite_size", "integer", 128, min=32, max=1024),
    ],
}

MAX_STRING_PARAM = 4000
# The turn move is offered as "turn"; step 5 records the two clips it makes, and Try again sends them back.
MOVE_NAMES_RECORDED = ("turn_left", "turn_right")


def _match_option(value: Any, opts: list[Any]) -> Any:
    """The option equal to value, or the one whose text equals it ("90" for 90, as a form may send it); else value."""
    if not isinstance(value, bool) and value in opts:
        return value
    for o in opts:
        if str(o) == str(value):
            return o
    return value


def validate_params(stage: str, params: dict[str, Any] | None, category: str | None = None) -> dict[str, Any]:
    """Check the Adjust knobs of a stage against STAGE_SCHEMAS: type, range and options. Raises ValueError with a
    plain message. Keys the schema does not know (internal markers such as instruction or refine_of) pass through,
    and None means "use the default". With `category`, a knob whose `categories` list leaves it out is accepted and
    dropped (it does not apply to that kind of asset)."""
    out = dict(params or {})
    if stage not in STAGE_SCHEMAS:
        return out
    spec = {p["name"]: p for p in _schema(stage)}
    for key, value in list(out.items()):
        p = spec.get(key)
        if p is None or value is None:
            continue
        if category and p.get("categories") is not None and category not in p["categories"]:
            del out[key]
            continue
        t = p["type"]
        if t in ("integer", "number"):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{key} must be a number")
            lo, hi = p.get("min"), p.get("max")
            if (lo is not None and value < lo) or (hi is not None and value > hi):
                raise ValueError(f"{key} must be between {lo} and {hi}")
            out[key] = int(value) if t == "integer" else float(value)
        elif t == "boolean":
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be true or false")
        elif t == "select":
            opts = p.get("options")
            # A knob whose choices depend on the kind of asset (turn_method) offers only that category's.
            if category and (p.get("options_by_category") or {}).get(category):
                opts = p["options_by_category"][category]
            if opts:
                value = _match_option(value, opts)
                if isinstance(value, bool) or value not in opts:
                    raise ValueError(f"{key} must be one of {opts}")
                out[key] = value
        elif t == "multiselect":
            opts = p.get("options") or []
            if key == "moves":
                opts = [*opts, *MOVE_NAMES_RECORDED]
            if not isinstance(value, list):
                raise ValueError(f"{key} must be a list drawn from {opts}")
            value = [_match_option(v, opts) for v in value]
            if any(v not in opts for v in value):
                raise ValueError(f"{key} must be a list drawn from {opts}")
            out[key] = value
        elif t == "string":
            if key == "lods" and isinstance(value, list) and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in value):
                value = out[key] = ", ".join(str(x) for x in value)  # step 6 records the ratios as a list, and Try again sends it back
            if not isinstance(value, str):
                raise ValueError(f"{key} must be text")
            if len(value) > MAX_STRING_PARAM:
                raise ValueError(f"{key} is too long (max {MAX_STRING_PARAM} characters)")
        elif t == "edit_addons":
            out[key] = clean_edit_choices(value, key)
        elif t == "addons":
            # {add-on id: off | subtle | normal | strong}. Ids the registry does not know are kept here and reported
            # (not applied) by resolve_addons, so an add-on removed from addons.yaml never breaks an older version.
            opts = p.get("options") or list(ADDON_CHOICES)
            if not isinstance(value, dict):
                raise ValueError(f"{key} must map each LoRA to one of {opts}")
            clean: dict[str, str] = {}
            for aid, choice in value.items():
                if not isinstance(aid, str) or not aid or len(aid) > 100:
                    raise ValueError(f"{key} has a LoRA id that is not text")
                if not isinstance(choice, str) or choice.lower() not in opts:
                    raise ValueError(f"{key}: {aid} must be one of {opts}")
                clean[aid] = choice.lower()
            out[key] = clean
    return out


def clean_edit_choices(value: Any, key: str = "edit_addons") -> dict[str, str]:
    """One picture-edit use's LoRA choices ({id: off | subtle | normal | strong}), checked as the schema checks them:
    a plain ValueError for anything else, and at most MAX_EDIT_LORAS LoRAs on at once."""
    opts = list(ADDON_CHOICES)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must map each LoRA to one of {opts}")
    clean: dict[str, str] = {}
    for aid, choice in value.items():
        if not isinstance(aid, str) or not aid or len(aid) > 100:
            raise ValueError(f"{key} has a LoRA id that is not text")
        if not isinstance(choice, str) or choice.lower() not in opts:
            raise ValueError(f"{key}: {aid} must be one of {opts}")
        clean[aid] = choice.lower()
    if sum(1 for c in clean.values() if c != "off") > MAX_EDIT_LORAS:
        raise ValueError(f"{key}: at most {MAX_EDIT_LORAS} of your LoRAs can be used at once in one step")
    return clean


def _load_yaml(path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _platform_table(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Platform rows by id. Every platform must carry lod_screen_heights (LOD0..LOD3 switch heights, each a fraction in
    (0, 1], falling as the level gets lighter) and lod_reference_height_px. The last level must still show at least
    LOD_CULL_MIN_PX on that reference screen, so it never culls an object that is still that tall. A platform without
    these stops the app from loading."""
    table: dict[str, dict[str, Any]] = {}
    for p in rows:
        pid = p.get("id")
        heights = p.get("lod_screen_heights")
        if not isinstance(heights, list) or len(heights) != 4:
            raise ValueError(f"platform {pid!r} needs lod_screen_heights: four switch heights (LOD0..LOD3) in platforms.yaml")
        vals = [float(h) for h in heights]
        if not all(0 < h <= 1 for h in vals) or any(b >= a for a, b in zip(vals, vals[1:])):
            raise ValueError(f"platform {pid!r} lod_screen_heights must fall from 1 down to 0, each in (0, 1]: {vals}")
        ref = p.get("lod_reference_height_px")
        if not isinstance(ref, (int, float)) or ref <= 0:
            raise ValueError(f"platform {pid!r} needs lod_reference_height_px (the screen height the heights are judged on)")
        if vals[-1] * ref < LOD_CULL_MIN_PX:
            raise ValueError(f"platform {pid!r}: the last LOD height {vals[-1]} on {ref:g} px culls below {LOD_CULL_MIN_PX:g} px")
        table[pid] = p
    return table


def lod_screen_heights(platform_id: str) -> list[float]:
    """The Unity switch heights for a platform, LOD0..LOD3 (platforms.yaml)."""
    return [float(h) for h in platform(platform_id)["lod_screen_heights"]]


# The smallest on-screen height (pixels, on the platform's reference screen) the last LOD may cull at.
LOD_CULL_MIN_PX = 32


@lru_cache(maxsize=1)
def _data() -> dict[str, Any]:
    categories: dict[str, dict[str, Any]] = {}
    for p in sorted((DATA_DIR / "categories").glob("*.yaml")):
        c = _load_yaml(p)
        c.setdefault("id", p.stem)
        c["pose_block"] = " ".join(str(c.get("pose_block", "")).split())
        for key in ("pose_block_lettered", "long_body_lead", "long_body_pose_block"):
            if c.get(key):
                c[key] = " ".join(str(c[key]).split())
        categories[c["id"]] = c
    styles = {s["id"]: {**s, "prompt_block": " ".join(str(s.get("prompt_block", "")).split())}
              for s in _load_yaml(DATA_DIR / "styles.yaml").get("styles", [])}
    platforms = _platform_table(_load_yaml(DATA_DIR / "platforms.yaml").get("platforms", []))
    models = _load_yaml(DATA_DIR / "models.yaml").get("models", {})
    addon_path = DATA_DIR / "addons.yaml"
    addon_list = (_load_yaml(addon_path).get("addons") or []) if addon_path.is_file() else []
    addons_ = {a["id"]: a for a in addon_list if isinstance(a, dict) and a.get("id")}
    return {"categories": categories, "styles": styles, "platforms": platforms, "models": models, "addons": addons_}


def reload() -> None:
    _data.cache_clear()


def categories() -> list[dict[str, Any]]:
    return list(_data()["categories"].values())


def category(cid: str) -> dict[str, Any]:
    try:
        return _data()["categories"][cid]
    except KeyError:
        raise KeyError(f"unknown category {cid!r}; known: {sorted(_data()['categories'])}")


def styles() -> list[dict[str, Any]]:
    return list(_data()["styles"].values())


def style(sid: str) -> dict[str, Any]:
    try:
        return _data()["styles"][sid]
    except KeyError:
        raise KeyError(f"unknown style {sid!r}; known: {sorted(_data()['styles'])}")


def platforms() -> list[dict[str, Any]]:
    return list(_data()["platforms"].values())


def platform(pid: str) -> dict[str, Any]:
    try:
        return _data()["platforms"][pid]
    except KeyError:
        raise KeyError(f"unknown platform {pid!r}; known: {sorted(_data()['platforms'])}")


def models() -> dict[str, dict[str, Any]]:
    return _data()["models"]


MANIFEST_MODEL_KEYS = ("name", "file", "licence", "version")


def model_record(mid: str) -> dict[str, Any]:
    """The model as the export manifest records it: id, name, file, licence, version."""
    m = models().get(mid)
    if m is None:
        return {"id": mid, "name": mid, "licence": "unknown", "version": ""}
    return {"id": mid, **{k: m[k] for k in MANIFEST_MODEL_KEYS if k in m}}


def concept_models() -> tuple[str, ...]:
    """Ids of the concept painters, in models.yaml order."""
    return tuple(mid for mid, m in models().items() if m.get("concept"))


def concept_model(mid: str) -> dict[str, Any]:
    """A concept model's models.yaml entry with its id. Raises KeyError for an id that is not a concept model."""
    m = models().get(mid)
    if m is None or not m.get("concept"):
        raise KeyError(f"unknown concept model {mid!r}; known: {list(concept_models())}")
    return {"id": mid, **m}


def model_label(mid: str | None) -> str:
    """The short app label of a model, or the id when models.yaml has none."""
    if not mid:
        return ""
    m = models().get(mid) or {}
    return str(m.get("label") or m.get("name") or mid)


def models_public() -> list[dict[str, Any]]:
    """GET /api/models: the concept painters with what the app shows about them."""
    out = []
    for mid in concept_models():
        m = models()[mid]
        out.append({"id": mid, "label": model_label(mid), "description": m.get("description", ""), "name": m.get("name", mid),
                    "licence": m.get("licence", "unknown"), "version": m.get("version", ""), "default_steps": m.get("default_steps"),
                    "negative": bool(m.get("negative"))})
    return out


def _schema(stage: str) -> list[dict[str, Any]]:
    """STAGE_SCHEMAS[stage] with live option lists (the concept model knob reads models.yaml) and, on size_m, the
    per-category label, hint, default, axis and axis word from the category files (`by_category`)."""
    out = []
    for entry in STAGE_SCHEMAS[stage]:
        if stage == "concept" and entry["name"] == "model":
            entry = {**entry, "options": list(concept_models())}
        if stage == "concept" and entry["name"] == "addons":
            entry = {**entry, "catalog": [addon_public(a) for a in addons() if a.get("stage") == "concept"]}
        if entry["name"] in EDIT_ADDON_KNOBS:
            entry = {**entry, "catalog": [addon_public(a) for a in addons() if a.get("stage") == "edit"]}
        if stage == "mesh" and entry["name"] == "builder":
            from . import pixal3d

            entry = {**entry, "options": [b for b in entry["options"] if b != "pixal3d" or pixal3d.available()],
                     # What each category builds with when none is chosen (the category's builder_default); the knob shows it.
                     "by_category": {cid: {"default": c.get("builder_default") or entry["default"]} for cid, c in _data()["categories"].items()}}
        if stage == "prep" and entry["name"] == "ultra_detail":
            from . import ultra_detail

            if not ultra_detail.available():
                continue  # the Ultra Detail weights are an extra download: the switch shows only once they are in place
        if stage == "prep" and entry["name"] == "d3d_albedo":
            from . import d3d_albedo

            if not d3d_albedo.available():
                continue  # the albedo weights are an extra download: the switch shows only once they are in place
        if stage == "prep" and entry["name"] in ("ultra_detail", "surface_calm"):
            # Platforms that switch a clean-up option on by default (platforms.yaml `defaults`): the form starts there.
            by_platform = {p["id"]: {"default": bool(p["defaults"][entry["name"]])} for p in platforms()
                           if entry["name"] in (p.get("defaults") or {})}
            if by_platform:
                entry = {**entry, "by_platform": by_platform}
        if stage == "prep" and entry["name"] == "size_m":
            entry = {**entry, "by_category": {cid: size_spec(cid) for cid in entry.get("categories") or []}}
        out.append(entry)
    return out


def stages() -> list[dict[str, Any]]:
    from . import guidance
    out = []
    for s in STAGE_ORDER:
        g = guidance.stage_guide(s)
        schema = []
        for entry in _schema(s):
            ph = guidance.param_help(entry["name"])
            item = {**entry, "help": ph["help"], "simple": ph["simple"]}
            labels = ph.get("options")
            if labels and entry["type"] in ("select", "multiselect"):
                item["option_labels"] = {str(k): v for k, v in labels.items()}
            schema.append(item)
        out.append({"id": s, "label": STAGE_LABELS[s], "plain_name": g.get("plain_name", STAGE_LABELS[s]), "technical_short": g.get("technical_short", ""),
                    "plain_verb": g.get("plain_verb", "Run"), "help": g.get("help", {}),
                    "estimate_seconds": g.get("estimate_seconds", 60), "adjust_schema": schema})
    return out


def stage_defaults(stage: str) -> dict[str, Any]:
    return {p["name"]: p["default"] for p in STAGE_SCHEMAS[stage]}


def inherited_params(stage: str, parent_params: dict[str, Any] | None) -> dict[str, Any]:
    """The parent version's params that a refine or adjust child carries on. A concept's prompt_override is for the one
    attempt it was given for, so a child of a concept does not carry it: the asset's description (the one the person
    edits) is used again, and a description edit reaches the next step 1 picture. Other stages keep theirs (material
    refines build on the prompt they were given)."""
    out = dict(parent_params or {})
    if stage == "concept":
        out.pop("prompt_override", None)
    return out


DEFAULT_TEXTURE_SIZE = 2048
HUMANOID_DEFAULT_TEXTURE_SIZE = 4096


def default_texture_size(category_id: str | None = None, platform_id: str | None = None) -> int:
    """Default texture size: 4096 for humanoids (capped by platform budget when given, e.g. pc_mid = 2048),
    2048 for other categories."""
    if platform_id:
        return int(budget(category_id or "humanoid", platform_id)["texture"])
    return HUMANOID_DEFAULT_TEXTURE_SIZE if category_id == "humanoid" else DEFAULT_TEXTURE_SIZE


def budget(category_id: str, platform_id: str) -> dict[str, int | bool]:
    """Triangle and texture budget for a category on a platform, falling back to the platform table. A platform with
    `unlimited: true` (Max detail) has triangles 0 and "unlimited": True: no triangle limit, and no code may read the 0
    as a count (stages/mesh.py default_target_faces). The key is only present for such a platform."""
    c = category(category_id)
    p = platform(platform_id)
    b = (c.get("budgets") or {}).get(platform_id)
    if b:
        out: dict[str, int | bool] = {"triangles": int(b.get("triangles", 0)),
                                      "texture": int(b.get("texture", default_texture_size(category_id)))}
    else:
        is_character = c.get("rig_engine", "none") != "none"
        out = {"triangles": int(p["triangles_character"] if is_character else p["triangles_prop"]), "texture": int(p["texture"])}
    if p.get("unlimited"):
        out["unlimited"] = True
    return out


def prep_defaults(platform_id: str | None, category_id: str | None) -> dict[str, bool]:
    """The clean-up switches a platform turns on by default for a category (platforms.yaml `defaults`), only those the
    category offers. Empty for the three platforms that set none, so their settings are unchanged."""
    if not platform_id:
        return {}
    try:
        wanted = platform(platform_id).get("defaults") or {}
    except KeyError:
        return {}
    cat = category(category_id) if category_id else {}
    allowed = {p["name"]: p.get("categories") for p in STAGE_SCHEMAS["prep"]}
    out: dict[str, bool] = {}
    for name, on in wanted.items():
        if name not in allowed:
            continue
        cats = allowed[name]
        if cats is not None and category_id and category_id not in cats:
            continue
        out[name] = bool(on)
    return out


def lod_ratios(platform_id: str | None, category_id: str) -> list[float]:
    """The reduced copies a platform ships (platforms.yaml `lod_ratios`, [] for none), else the category's, else the
    two-copy default. Only the platform row decides when it sets the key."""
    if platform_id:
        try:
            if "lod_ratios" in platform(platform_id):
                return [float(x) for x in platform(platform_id)["lod_ratios"] or []]
        except KeyError:
            pass
    return list(category(category_id).get("lod_ratios") or [0.5, 0.25])


def style_presets() -> list[dict[str, Any]]:
    """The one list of looks (docs/UI-REVIEW-2026-11-12.md UI-01). Each style in data/styles.yaml is also a look: its `lock`
    is the painting part a project's look carries, the rest of the entry is the pipeline part. The id is the style id, so an
    asset's `style_preset` and a project's `style_lock.preset` name the same thing. `style_preset` is kept in each entry
    for older clients."""
    out: list[dict[str, Any]] = []
    for s in styles():
        lock = s.get("lock")
        if not lock:
            continue
        out.append({
            "id": s["id"],
            "label": s.get("look_label") or s.get("label") or s["id"],
            "description": s.get("look_description", ""),
            "style_preset": s["id"],
            "example_prompt": s.get("example_prompt", ""),
            "style_lock": {"preset": s["id"], "model": lock.get("model"), "prompt_block": lock.get("prompt_block", ""),
                           "loras": list(lock.get("loras") or []), "palette": list(lock.get("palette") or []),
                           "negative": lock.get("negative", "")},
        })
    return out


def step1_lock(project_lock: dict[str, Any] | None, style_id: str | None) -> dict[str, Any]:
    """The look settings step 1 paints an asset with: the project's, or, when the asset's look is not the project's
    (the person chose another for it), that look's own words, painter, add-ons, palette and avoid list. The project's
    rules apply either way. A project that names no look (a custom one with nothing it is based on) keeps its own."""
    lock = project_lock or {}
    base = lock.get("preset") or lock.get("based_on")
    if not base or not style_id or style_id == base:
        return lock
    own = next((p["style_lock"] for p in style_presets() if p["id"] == style_id), None)
    return lock if own is None else {**own, "rules": list(lock.get("rules") or [])}


def painter(lock: dict[str, Any], style_id: str | None, platform_id: str | None) -> tuple[str, str]:
    """The painter for step 1 when nobody chose one for the asset: (model id, "project" | "showcase" | "look").
    "project": the look settings name a painter other than their look's own. "showcase": a painted asset for the
    showcase platform gets the slower, higher-quality one. `lock` is step1_lock's answer."""
    s = next((x for x in styles() if x["id"] == style_id), None) or {}
    own = lock.get("model")
    preset = next((p["style_lock"] for p in style_presets() if p["id"] == lock.get("preset")), None) or {}
    if own and own != preset.get("model"):
        return own, "project"
    if style_id == "painted" and platform_id in ("high", "max_detail"):
        return "zbase", "showcase"
    return s.get("model") or own or "zturbo", "look"


# --- Add-ons (data/addons.yaml, plus the person's own in user_addons.py) --------------------------------------------
#
# The registry is the only list of add-ons: the tested ones in data/addons.yaml, then the person's own from
# <library_path>/my_addons.json (user_addons.entries(), each `mine: true`). A user entry whose id is a built-in one is
# dropped, so it never shadows a built-in add-on. Nothing in the app lists a models folder except lora_folders.py,
# which lists only the LoRA folders the person linked. An add-on applies only when the chosen model is in its base_models.


def _user_addons() -> dict[str, dict[str, Any]]:
    """The person's own add-ons by id, without any whose id is a built-in one (empty when no settings load)."""
    from . import user_addons

    try:
        items = user_addons.entries()
    except (OSError, ValueError, KeyError):
        return {}
    builtin = _data()["addons"]
    return {a["id"]: a for a in items if a["id"] not in builtin}


def _mine_file_present(a: dict[str, Any]) -> bool:
    """Whether a user add-on's file is still where the person chose it (one of their LoRA folders)."""
    from . import user_addons

    try:
        return user_addons.addon_path(a).is_file() and bool(a.get("file_name"))
    except (OSError, ValueError):
        return False


def addons() -> list[dict[str, Any]]:
    return list(_data()["addons"].values()) + list(_user_addons().values())


def addon(aid: str) -> dict[str, Any] | None:
    return _data()["addons"].get(aid) or _user_addons().get(aid)


def look_addons(stage: str = "concept") -> list[dict[str, Any]]:
    """The add-ons of the registry that a look's recipe loads by default for a stage (Retro 64: the late-90s add-on), each
    once: [{id, label, file, looks: [the looks' names]}]. The setup check asks the engine for these files."""
    out: dict[str, dict[str, Any]] = {}
    for s in styles():
        recs = [s.get("recipe") or {}] + [(o or {}).get("recipe") or {} for o in (s.get("by_category") or {}).values()]
        for rec in recs:
            for entry in rec.get("addons") or []:
                aid = entry.get("id") if isinstance(entry, dict) else str(entry).split(":", 1)[0]
                a = _data()["addons"].get(aid)
                if not a or a.get("stage", "concept") != stage or not a.get("file"):
                    continue
                row = out.setdefault(aid, {"id": aid, "label": a.get("label") or aid, "file": a["file"], "looks": []})
                name = s.get("look_label") or s.get("look") or s["id"]
                if name not in row["looks"]:
                    row["looks"].append(name)
    return list(out.values())


def addon_required(a: dict[str, Any]) -> bool:
    """True when the step cannot run without it (`required`)."""
    return bool(a.get("required"))


def addon_strength(a: dict[str, Any], name: str) -> float:
    """The strength a step name loads the add-on at (an unknown name reads as the add-on's default step)."""
    s = a.get("strengths") or {}
    if name not in s:
        name = a.get("default_strength") or "normal"
    return float(s.get(name, 1.0))


def addon_public(a: dict[str, Any]) -> dict[str, Any]:
    """What the app shows about an add-on: id, label, help, stage, base_models, strengths, default_strength,
    required, trigger, licence, source. The file name is not shown."""
    return {"id": a["id"], "label": a.get("label") or a["id"], "help": a.get("help") or {}, "stage": a.get("stage", "concept"),
            "base_models": list(a.get("base_models") or []), "strengths": dict(a.get("strengths") or {}),
            "default_strength": a.get("default_strength") or "normal", "required": addon_required(a),
            "trigger": a.get("trigger") or "",
            "licence": a.get("licence") or "unknown", "source": a.get("source") or "", "mine": bool(a.get("mine")),
            "turn_method": a.get("turn_method")}


def addon_record(aid: str) -> dict[str, Any]:
    """The add-on as the export manifest records it: id, name, file, licence, source (and mine: true for the
    person's own, whose source is the "Where it came from" they typed)."""
    a = addon(aid) or {}
    out = {"id": aid, "name": a.get("label") or aid, "file": a.get("file") or "", "licence": a.get("licence") or "unknown",
           "source": a.get("source") or "", "kind": "addon"}
    if a.get("mine"):
        out["mine"] = True
    return out


def _parse_strength(value: Any) -> tuple[str, float | None] | None:
    """A strength as the style lock or a recipe writes it: a step name, or a number from 0 to 2."""
    if value is None or value == "":
        return None
    if isinstance(value, str) and value.lower() in ADDON_CHOICES:
        return value.lower(), None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return ("custom", f) if 0.0 <= f <= 2.0 else None


def parse_lock_addons(items: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """The project style lock's `loras`: each an id, "id:strength" (a step name or a number), or {id, strength}.
    -> ([{id, strength, value}], unknown) where unknown lists entries that are not in the registry (or unreadable)."""
    out: list[dict[str, Any]] = []
    unknown: list[str] = []
    for item in items or []:
        aid, strength = None, None
        if isinstance(item, dict):
            aid, strength = item.get("id"), item.get("strength")
        elif isinstance(item, str):
            aid, _, strength = item.strip().partition(":")
            strength = strength.strip() or None
        if not isinstance(aid, str) or not aid.strip() or addon(aid.strip()) is None:
            unknown.append(str(aid if aid else item)[:100])
            continue
        parsed = _parse_strength(strength) if strength is not None else None
        name, value = parsed if parsed else (None, None)
        out.append({"id": aid.strip(), "strength": name, "value": value})
    return out, unknown


def resolve_addons(model: str, stage: str, defaults: list[dict[str, Any]] | None = None, lock: Any = None,
                   choices: dict[str, str] | None = None) -> dict[str, Any]:
    """The add-ons a step loads, in order: the recipe defaults, then the style lock's `loras`, then the version's
    `addons` choices ({id: off | subtle | normal | strong}). Later sources change the strength of an earlier entry or
    add one; "off" removes it unless it is required. Only add-ons for this stage whose base_models hold `model` apply.
    Required add-ons for this model are always there. ->
    {applied: [{id, label, strength (step name or "custom"), value, file, trigger, required}],
     ignored: [{id, reason}], unknown: [ids from the lock or the choices that the registry does not know]}"""
    order: list[str] = []
    picked: dict[str, dict[str, Any]] = {}
    ignored: list[dict[str, Any]] = []
    lock_items, unknown = parse_lock_addons(lock)

    def put(aid: str, name: str | None, value: float | None, source: str) -> None:
        a = addon(aid)
        if a is None:
            if aid not in unknown:
                unknown.append(aid)
            return
        if a.get("stage", "concept") != stage:
            return
        if model not in (a.get("base_models") or []):
            ignored.append({"id": aid, "reason": f"does not work with {model_label(model) or model}", "source": source})
            picked.pop(aid, None)
            return
        if a.get("mine") and name != "off" and not _mine_file_present(a):
            # Never send ComfyUI a file it does not have: its "not in list" error would name every LoRA file.
            ignored.append({"id": aid, "reason": "its file is no longer in the LoRA folder", "source": source})
            picked.pop(aid, None)
            return
        if name == "off":
            if addon_required(a):
                ignored.append({"id": aid, "reason": "required, cannot be switched off", "source": source})
                return
            picked.pop(aid, None)
            return
        if aid not in order:
            order.append(aid)
        name = name or (picked.get(aid) or {}).get("strength") or a.get("default_strength") or "normal"
        picked[aid] = {"strength": name, "value": value if value is not None else addon_strength(a, name), "source": source}

    for a in addons():
        if a.get("stage", "concept") == stage and model in (a.get("base_models") or []) and addon_required(a):
            put(a["id"], None, None, "required")
    for d in defaults or []:
        parsed = _parse_strength(d.get("strength"))
        put(d["id"], *(parsed or (None, None)), "recipe")
    for item in lock_items:
        put(item["id"], item["strength"], item["value"], "style lock")
    for aid, choice in (choices or {}).items():
        parsed = _parse_strength(choice)
        if parsed is None:
            continue
        put(aid, parsed[0], parsed[1], "version")
    applied = []
    for aid in order:
        if aid not in picked:
            continue
        a = addon(aid) or {}
        p = picked[aid]
        applied.append({"id": aid, "label": a.get("label") or aid, "strength": p["strength"], "value": round(float(p["value"]), 4),
                        "file": a.get("file") or "", "trigger": a.get("trigger") or "",
                        "required": addon_required(a), "source": p["source"]})
    return {"applied": applied, "ignored": ignored, "unknown": unknown}


# --- Recipes: the chosen look carried through every step ------------------------------------------------------------
#
# reference.recipe(style, category, platform) resolves a style's `recipe` (styles.yaml), merged with its by_category
# override, over RECIPE_DEFAULTS (today's behaviour), and turns the shares into numbers for the platform budget.

RECIPE_DEFAULTS: dict[str, Any] = {
    "concept": {"steps": None, "negative": ""},
    "addons": [],
    "turnaround": {"lora_strength": None, "prompt_suffix": ""},
    "mesh": {"triangle_scale": 1.0, "triangle_floor": 0, "texture_cap": None, "normal_map": True, "upsample": 1024},
    "surface": {"shading": "smooth"},
}
SHADINGS = ("smooth", "flat")
# Clean-up switches a look may turn on (styles.yaml recipe.surface): face_layout gives the face more of the texture before
# the pictures are painted, with no face paint pass; colour_per_face gives every triangle one colour after the painting;
# face_keeps_texture leaves the front of a character's head as painted.
SURFACE_SWITCHES = ("face_layout", "colour_per_face", "face_keeps_texture")
# Recipe fields a look may set that RECIPE_DEFAULTS leaves out (absent means today's behaviour; reference.recipe adds
# them to the resolved recipe only when set, so a look without them keeps its recipe and digest).
RECIPE_OPTIONAL: dict[str, tuple[str, ...]] = {"mesh": ("triangle_cap", "bake_texture", "floor_error_px", "floor_picture_px"), "surface": SURFACE_SWITCHES}
# The noun of the recipe's plain sentence, per category.
# The picker's headings (UX-08), in order. The category keys and labels are unchanged; only the grouping is new.
CATEGORY_GROUPS = (
    ("Characters and creatures", ("humanoid", "quadruped", "multileg", "winged", "serpent")),
    ("Objects and vehicles", ("prop_rigid", "prop_articulated", "vehicle")),
    ("Places and plants", ("environment", "foliage")),
    ("Surfaces", ("material",)),
)


def category_group(category_id: str) -> str:
    """The heading a category sits under in the picker; a category in no group goes under the last one."""
    for name, ids in CATEGORY_GROUPS:
        if category_id in ids:
            return name
    return CATEGORY_GROUPS[-1][0]


def category_order(category_id: str) -> int:
    """Where a category sits in the picker: by group, then in the order the group lists it."""
    flat = [i for _name, ids in CATEGORY_GROUPS for i in ids]
    return flat.index(category_id) if category_id in flat else len(flat)


CATEGORY_NOUNS = {"humanoid": "character", "quadruped": "creature", "winged": "flying creature", "multileg": "creature",
                  "serpent": "creature", "vehicle": "vehicle", "prop_rigid": "prop", "prop_articulated": "prop",
                  "environment": "scenery piece", "foliage": "plant", "material": "material"}


def _deep_merge(base: dict[str, Any], over: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _as_choice(value: Any, options: tuple[str, ...], default: str) -> str:
    return value if value in options else default


def recipe(style_id: str, category_id: str, platform_id: str, strict: bool = True) -> dict[str, Any]:
    """The fully resolved recipe for a style, category and platform:
    {id (short digest), style, category, platform, plain, concept {model, steps, prompt_block, negative},
     addons [{id, strength}], turnaround {lora_strength, prompt_suffix}, mesh {triangle_scale, triangle_floor,
     triangles, budget_triangles, texture_cap, texture, budget_texture, normal_map, [triangle_cap], [bake_texture]},
     surface {shading, delight, pbr_fix, [face_layout], [colour_per_face], [face_keeps_texture]}}; the keys in
     brackets only when the look sets them.
    With strict=False an unknown style reads as today's defaults with the Z-Image Turbo painter (a custom style id on
    an older asset); unknown categories and platforms always raise KeyError."""
    try:
        s = style(style_id)
    except KeyError:
        if strict:
            raise
        s = {"id": style_id, "label": style_id, "model": "zturbo", "prompt_block": ""}
    cat = category(category_id)
    budget_ = budget(category_id, platform_id)
    over = (s.get("by_category") or {}).get(category_id) or {}
    raw = _deep_merge(_deep_merge(RECIPE_DEFAULTS, s.get("recipe") or {}), over.get("recipe") or {})

    concept = {"model": s.get("model") or "zturbo", "steps": raw["concept"].get("steps"),
               "prompt_block": s.get("prompt_block") or "", "negative": " ".join(str(raw["concept"].get("negative") or "").split())}
    mesh_raw = raw["mesh"]
    scale = float(mesh_raw.get("triangle_scale") or 1.0)
    floor = int(mesh_raw.get("triangle_floor") or 0)
    tris_budget = int(budget_.get("triangles") or 0)
    unlimited = bool(budget_.get("unlimited"))
    tris = min(tris_budget, max(floor, int(round(tris_budget * scale)))) if tris_budget else None
    tex_budget = int(budget_.get("texture") or default_texture_size(category_id))
    cap = mesh_raw.get("texture_cap")
    tex = min(int(cap), tex_budget) if cap else tex_budget
    # A platform's own upsample (Max detail: 1536) raises the look's; the other platforms set none.
    upsample = int(mesh_raw.get("upsample") or 1024)
    if platform(platform_id).get("upsample"):
        upsample = max(upsample, int(platform(platform_id)["upsample"]))
    mesh = {"triangle_scale": scale, "triangle_floor": floor, "triangles": tris, "budget_triangles": tris_budget or None,
            "texture_cap": int(cap) if cap else None, "texture": tex, "budget_texture": tex_budget,
            "normal_map": bool(mesh_raw.get("normal_map", True)),
            # Detail level of the 3D builder: 1536 is several times slower and only worth it for the Photoreal look.
            "upsample": 1536 if upsample >= 1536 else 1024}
    # A look that sets them (Retro 64, Low-poly): a fixed triangle ceiling whatever the platform, and a bake size above
    # the shipped texture (the 3D step bakes and the clean-up paints at it; the colour is shrunk to `texture` at the end).
    # Left out of the recipe otherwise, so every other look's recipe and its digest stay as they were.
    tcap = mesh_raw.get("triangle_cap")
    if tcap:
        mesh["triangle_cap"] = int(tcap)
        if tris:
            mesh["triangles"] = max(min(floor, tris_budget), min(tris, int(tcap)))
        elif unlimited:
            # No platform limit: the look's own ceiling is the triangle count (the build and the clean-up both read it).
            mesh["triangles"] = int(tcap)
    # triangle floor (trifloor.py): the allowed surface error in picture pixels and the picture's width in pixels
    if mesh_raw.get("floor_error_px"):
        mesh["floor_error_px"] = float(mesh_raw["floor_error_px"])
        mesh["floor_picture_px"] = int(mesh_raw.get("floor_picture_px") or 1024)
    bake = mesh_raw.get("bake_texture")
    if bake and int(bake) > tex:
        mesh["bake_texture"] = min(int(bake), tex_budget)
    sr = raw["surface"]
    surface = {"shading": _as_choice(sr.get("shading"), SHADINGS, "smooth"),
               "delight": "remove" if s.get("delight_default") == "remove" else "keep",
               "pbr_fix": bool(s.get("pbr_fix_default", False))}
    for key in SURFACE_SWITCHES:  # only when the look sets them (as above)
        if sr.get(key):
            surface[key] = True

    defaults: list[dict[str, Any]] = []
    for d in raw.get("addons") or []:
        if isinstance(d, dict) and d.get("id") and addon(d["id"]) is not None:
            defaults.append({"id": d["id"], "strength": d.get("strength") or addon(d["id"]).get("default_strength") or "normal"})
    for a in addons():
        if addon_required(a) and a.get("stage") == "concept" and concept["model"] in (a.get("base_models") or []) \
                or (a.get("required") and a.get("stage") == "turnaround"):
            if not any(d["id"] == a["id"] for d in defaults):
                defaults.append({"id": a["id"], "strength": a.get("default_strength") or "normal"})
    turn_raw = raw["turnaround"]
    lora = turn_raw.get("lora_strength")
    if lora is None:
        angles = addon("qwen_angles")
        pick = next((d["strength"] for d in defaults if d["id"] == "qwen_angles"), None)
        lora = addon_strength(angles, pick or "normal") if angles else 0.9
    turnaround = {"lora_strength": float(lora), "prompt_suffix": " ".join(str(turn_raw.get("prompt_suffix") or "").split())}

    look = s.get("look") or s.get("label") or style_id
    text = (over.get("plain") or s.get("plain") or "the full pipeline for your platform.").strip()
    noun = CATEGORY_NOUNS.get(category_id) or str(cat.get("label") or category_id).lower()
    plain = f"{look} {noun}: {text}"
    if not plain.endswith("."):
        plain += "."
    # Plain notes shown with the recipe: where the look falls short for this category, and the platform it needs.
    notes: list[str] = []
    caveat = " ".join(str(over.get("caveat") or "").split())
    if caveat:
        notes.append(caveat)
    wanted = s.get("recommend_platforms") or []
    if wanted and platform_id not in wanted and s.get("platform_note"):
        notes.append(" ".join(str(s["platform_note"]).split()))
    out = {"style": s["id"], "category": category_id, "platform": platform_id, "plain": plain, "notes": notes, "concept": concept,
           "addons": defaults, "turnaround": turnaround, "mesh": mesh, "surface": surface}
    out["id"] = recipe_digest(out)
    return out


def default_recipe(style_id: str = "") -> dict[str, Any]:
    """Today's behaviour as a recipe, without a category or platform to size it (triangles and texture empty)."""
    d = RECIPE_DEFAULTS
    out = {"style": style_id or "", "category": None, "platform": None, "plain": "", "concept": {"model": "zturbo", "prompt_block": "", **d["concept"]},
           "addons": [{"id": a["id"], "strength": a.get("default_strength") or "normal"} for a in addons()
                      if a.get("required") and a.get("stage") == "turnaround"],
           "turnaround": {"lora_strength": addon_strength(addon("qwen_angles"), "normal") if addon("qwen_angles") else 0.9, "prompt_suffix": ""},
           "mesh": {**d["mesh"], "triangles": None, "budget_triangles": None, "texture": None, "budget_texture": None},
           "surface": {**d["surface"], "delight": "keep", "pbr_fix": False}}
    out["id"] = recipe_digest(out)
    return out


def recipe_digest(r: dict[str, Any]) -> str:
    """A short hash of a resolved recipe (everything but its own id), so a version records exactly which one ran."""
    import hashlib
    import json

    body = {k: v for k, v in r.items() if k != "id"}
    return hashlib.sha1(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:12]


def recipe_record(r: dict[str, Any], *sections: str) -> dict[str, Any]:
    """What a version's metrics.recipe holds: id, style, category, platform, plain, and the named sections."""
    out = {k: r[k] for k in ("id", "style", "category", "platform", "plain")}
    for s in sections:
        out[s] = r[s]
    return out


def turn_methods_for(category_id: str | None) -> list[str]:
    """The ways of turning the views (turnaround turn_method) offered for a category: standard for every one."""
    p = next(x for x in STAGE_SCHEMAS["turnaround"] if x["name"] == "turn_method")
    return list((p.get("options_by_category") or {}).get(category_id or "") or ["standard"])


def recipe_public(style_id: str, category_id: str, platform_id: str) -> dict[str, Any]:
    """GET /api/recipe: the recipe plus `addon_entries`, every add-on that works with the recipe's painter or the
    turnaround (addon_public, with `on` and `strength` from the recipe defaults)."""
    r = recipe(style_id, category_id, platform_id)
    model = r["concept"]["model"]
    chosen = {d["id"]: d["strength"] for d in r["addons"]}
    entries = []
    turns = turn_methods_for(category_id)
    for a in addons():
        stage = a.get("stage", "concept")
        # A turnaround add-on tied to a way of turning the views is listed only where that way is offered.
        works = model in (a.get("base_models") or []) if stage == "concept" else (a.get("turn_method") or "standard") in turns
        if not works:
            continue
        e = addon_public(a)
        e["on"] = a["id"] in chosen
        e["strength"] = chosen.get(a["id"], e["default_strength"])
        entries.append(e)
    return {**r, "addon_entries": entries}


# --- Size along the category's axis (G12) and from the description (light G13) --------------------------------

SIZE_AXES = ("height", "horizontal", "longest")
AXIS_WORD_DEFAULT = {"height": "tall", "horizontal": "long", "longest": "long"}


def size_spec(category_id: str) -> dict[str, Any]:
    """How a category is sized: axis (height: the up extent; horizontal: the larger ground-plane extent; longest: the
    largest of all three), the default size in metres, the axis word for sentences, and the knob label and hint."""
    c = category(category_id)
    axis = c.get("size_axis") if c.get("size_axis") in SIZE_AXES else "height"
    return {"axis": axis, "default": float(c.get("size_m") or 1.0), "word": c.get("size_word") or AXIS_WORD_DEFAULT[axis],
            "label": c.get("size_label") or "How big is it?", "hint": c.get("size_hint") or "In metres."}


_NUMBER_WORDS = {w: i for i, w in enumerate(("one two three four five six seven eight nine ten eleven twelve thirteen "
                                             "fourteen fifteen sixteen seventeen eighteen nineteen twenty").split(), start=1)}
_UNITS = {"m": 1.0, "metre": 1.0, "metres": 1.0, "meter": 1.0, "meters": 1.0, "cm": 0.01, "ft": 0.3048, "foot": 0.3048, "feet": 0.3048}
_INCH = 0.0254
_AXIS_WORDS = {"tall": ("height", "tall"), "high": ("height", "tall"), "long": ("horizontal", "long"),
               "wide": ("horizontal", "across"), "across": ("horizontal", "across")}
# Longer number words first so "seventeen" is not read as "seven".
_NUM = r"(?:\d+(?:\.\d+)?|" + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True)) + ")"
_SIZE_RE = re.compile(
    r"(?<![\w.])(?:"
    # 5 ft 8 in, five feet eight inches
    rf"(?P<feet>{_NUM})\s*-?\s*(?:feet|foot|ft\.?)\s*-?\s*(?:and\s+)?(?P<inches>{_NUM})\s*-?\s*(?:inches\b|inch\b|in\b|[\"”″])"
    # 5'8", 5' 8"
    r"|(?P<qfeet>\d{1,2})\s*['’′]\s*(?P<qinches>1[01]|\d)(?![\d.])(?:\s*[\"”″])?"
    rf"|(?P<num>{_NUM})\s*-?\s*(?P<unit>metres|metre|meters|meter|feet|foot|cm|ft|m)\b"
    # inches alone only with an axis word, so "2 in a row" is not a size
    rf"|(?P<only>{_NUM})\s*-?\s*(?:inches|inch|in)\b(?=\s*-?\s*(?:tall|high|long|wide|across)\b)"
    r")(?:\s*-?\s*(?P<axis>tall|high|long|wide|across)\b)?",
    re.IGNORECASE)


def _metres(m: re.Match) -> float:
    def n(raw: str) -> float:
        return float(_NUMBER_WORDS.get(raw.lower(), raw))

    if m.group("feet") or m.group("qfeet"):
        return n(m.group("feet") or m.group("qfeet")) * _UNITS["ft"] + n(m.group("inches") or m.group("qinches")) * _INCH
    if m.group("only"):
        return n(m.group("only")) * _INCH
    return n(m.group("num")) * _UNITS[m.group("unit").lower()]


# A description is read clause by clause. The first clause names the subject; its head phrase ends at the first word that
# turns to something else (a part, a held item, a neighbour). frontend/src/help.ts has the same rules.
_CLAUSE_END = r"\.(?!\d)|[,;()!?\n]|\s[-–—]\s"
_CLAUSE_END_RE = re.compile(_CLAUSE_END)
# The first of these may also be a colon, which ends the subject's name ("Reading lamp: base only 15 cm wide").
_NAME_END_RE = re.compile(_CLAUSE_END + r"|:(?!\d)")
_TURNS_AWAY = (r"\b(?:with|without|has|have|having|had|holding|holds|held|carrying|carries|wearing|wears|featuring|features|"
               r"including|includes|plus|on|upon|onto|atop|beside|besides|near|next|behind|around|under|beneath|above|below|"
               r"between|against|by|at|from|to|into|inside|outside|of|for|in|its|his|her|their|whose|where|guarding|guards|"
               r"pulling|pulls|riding|rides|leaning|surrounded|topped|and\s+(?:a|an|the|some|its|his|her|their))\b"
               r"|(?<!\bit)['’]s\b")
_TURNS_AWAY_RE = re.compile(_TURNS_AWAY, re.IGNORECASE)
# Words that only introduce a measurement of the subject, taken out before looking for the words above.
_MEASURING_RE = re.compile(
    r"\b(?:that|which|who)\s+(?:is|stands|measures)\b|\b(?:stands?|standing|measures?|measuring|sized)(?:\s+at)?\b"
    r"|\b(?:height|length|width|size)\s+of\b", re.IGNORECASE)
_ROUGHLY_RE = re.compile(
    r"(?:\b(?:about|around|roughly|approximately|approx|nearly|almost|just|over|under|up\s+to|close\s+to|only|some|at\s+least)"
    r"[\s.]*)+$", re.IGNORECASE)
# The only words a later clause may hold before its size, besides the subject's own words.
_SIZE_FILLER = frozenset("a an the and or is are it its it's he she they very in at of total overall real life height length "
                         "width size tall high long wide across x".split()) - {"its"}
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’]*")


def _of_the_subject(text: str, m: re.Match) -> bool:
    """Whether this size is about the whole subject. In the first clause: nothing before it turns to something else.
    In a later clause: the clause says nothing but the size (and may name the subject again)."""
    ends = [e.end() for e in _CLAUSE_END_RE.finditer(text, 0, m.start())]
    name_end = _NAME_END_RE.search(text, 0, m.start())
    colon = name_end.end() if name_end and name_end.group(0) == ":" else None
    if colon:
        ends.insert(0, colon)
    start = ends[-1] if ends else 0
    opening = _WORD_RE.findall(text[:start])
    before = _ROUGHLY_RE.sub("", _MEASURING_RE.sub(" ", text[start:m.start()]))
    if _TURNS_AWAY_RE.search(before):
        return False
    # The first clause; a bare name before it ("Old Moss, a 6 ft tall sailor") does not count.
    # After a colon the name is only skipped when what follows starts the subject afresh ("Sir Aldo: a ... knight").
    named = len(opening) <= 5 and all(w[0].isupper() for w in opening)
    if not opening or (named and (start != colon or re.match(r"\s*an?\b", text[start:], re.IGNORECASE))):
        return True
    stop = _CLAUSE_END_RE.search(text, m.end())
    after = text[m.end():stop.start() if stop else len(text)]
    subject = {w.lower() for w in _WORD_RE.findall(_head_phrase(text))}
    if any(w.lower() not in _SIZE_FILLER and w.lower() not in subject for w in _WORD_RE.findall(before)):
        return False
    first = _WORD_RE.search(after)
    return (first is None or first.group(0).lower() in _SIZE_FILLER or first.group(0).lower() in subject
            or bool(_TURNS_AWAY_RE.match(after.lstrip())))


def _head_phrase(text: str) -> str:
    """The first clause, up to the first word that turns to something else."""
    text = text.lstrip(" \t\r\n.,;-")
    end = _NAME_END_RE.search(text)
    clause = text[:end.start()] if end else text
    turn = _TURNS_AWAY_RE.search(clause)
    return clause[:turn.start()] if turn else clause


def parse_size(text: str | None, default_m: float | None = None) -> dict[str, Any] | None:
    """A size written in a description ("two metres wide", "6 ft tall", "4.5 m long"): {size_m, axis, word, text}, or
    None. Digits or the words one to twenty; units m, metre(s), meter(s), cm, ft, foot, feet, feet with inches
    ("5 ft 8 in", 5'8"), and inches alone before an axis word; axis words tall or high
    (height), long, wide or across (horizontal), and nothing else. Only a size of the whole subject is read
    (_of_the_subject): not one of a part, a held item or another object. A size with an axis word wins over one without;
    axis and word are None when no axis word follows. Sizes outside 0.01 to 100 m are ignored. With default_m (the
    category size), a size without an axis word is ignored unless it is within a factor of four of it."""
    found = []
    for m in _SIZE_RE.finditer(text or ""):
        if not _of_the_subject(text, m):
            continue
        metres = round(_metres(m), 3)
        if not 0.01 <= metres <= 100:
            continue
        axis, word = _AXIS_WORDS.get((m.group("axis") or "").lower(), (None, None))
        if axis is None and default_m and not default_m / 4 <= metres <= default_m * 4:
            continue
        found.append({"size_m": metres, "axis": axis, "word": word, "text": m.group(0)})
    if not found:
        return None
    return next((f for f in found if f["axis"]), found[0])


@lru_cache(maxsize=1)
def _object_sizes() -> dict[str, Any]:
    """data/object_sizes.yaml: {categories: set of ids, objects: [{label, pattern, size_m, axis}]}, one pattern per entry
    built from its words (whole words, any case, longest word first)."""
    raw = _load_yaml(DATA_DIR / "object_sizes.yaml")
    shared = set(raw.get("categories") or [])
    objects = []
    for label, row in (raw.get("objects") or {}).items():
        words = sorted((w.lower() for w in row["words"]), key=len, reverse=True)
        pattern = re.compile(r"(?<![\w-])(?:" + "|".join(re.escape(w) for w in words) + r")\s*$", re.IGNORECASE)
        objects.append({"label": label, "pattern": pattern, "size_m": float(row["size_m"]), "axis": row["axis"],
                        "categories": set(row.get("categories") or shared), "own": bool(row.get("categories"))})
    return {"categories": shared.union(*(o["categories"] for o in objects)), "objects": objects}


# Words that may follow the subject's noun in its phrase ("a barrel prop", "an old gate hanging open").
_AFTER_NOUN = frozenset("full open closed empty prop model asset piece object item game".split())
# A thing named as bigger or smaller than usual has no usual size: the animals' and buildings' entries stand back.
_NOT_USUAL = frozenset("giant huge colossal enormous massive tiny miniature mini baby toy model".split())
# Where the subject's phrase stops besides _TURNS_AWAY: what follows describes it.
_DESCRIBING_RE = re.compile(r"\b(?:that|which|who|is|are|made|full|and)\b", re.IGNORECASE)


def object_size(category_id: str, description: str | None) -> dict[str, Any] | None:
    """A common thing the description is about (data/object_sizes.yaml): {size_m, axis, label, text}, or None. Only the
    categories an entry applies to use it (object categories, four-legged and winged animals, snakes, buildings).
    The object must be the head noun of the first clause ("a wheelbarrow full of apples"), not a part of it, something
    it carries or stands by, or a word that only describes another noun ("a box truck")."""
    table = _object_sizes()
    if category_id not in table["categories"] or not description:
        return None
    phrase = _SIZE_RE.sub(" ", _head_phrase(description))
    cut = _DESCRIBING_RE.search(phrase)
    words = (phrase[:cut.start()] if cut else phrase).split()
    unusual = any(w.strip("'\"").lower() in _NOT_USUAL for w in words)
    objects = [o for o in table["objects"] if category_id in o["categories"] and not (o["own"] and unusual)]
    while words:
        tail = " ".join(words)
        named = [(m, obj) for obj in objects if (m := obj["pattern"].search(tail))]
        if named:
            m, obj = max(named, key=lambda x: len(x[0].group(0)))  # the longer name wins
            return {"size_m": obj["size_m"], "axis": obj["axis"], "label": obj["label"], "text": m.group(0).strip()}
        last = words[-1].strip("'\"").lower()
        if not (last in _AFTER_NOUN or last in _SIZE_FILLER or last.endswith(("ing", "ed", "ly"))):
            return None
        words.pop()
    return None
