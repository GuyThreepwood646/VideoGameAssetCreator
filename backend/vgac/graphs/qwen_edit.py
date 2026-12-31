"""Qwen-Image-Edit-2511 graphs: multiple-angles turnaround views and free instruction edits.

View names are SUBJECT-relative: "left" shows the
subject's left side, and the LoRA's "left side view" shows the subject's RIGHT side, so the prompt table
swaps them. edit_graph is the same pipeline without the angles LoRA, for Refine instructions.
"""

from __future__ import annotations

from typing import Any

from . import BS
from .birefnet import cutout_graph
from .concept import lora_name, prompt_with_triggers

Q = "Qwen" + BS

VIEWS = {
    "front":   "<sks> front view eye-level shot medium shot",
    "left":    "<sks> right side view eye-level shot medium shot",
    "back":    "<sks> back view eye-level shot medium shot",
    "right":   "<sks> left side view eye-level shot medium shot",
    "quarter": "<sks> front-right quarter view eye-level shot medium shot",
    # The three-quarter view from the other side (the angles LoRA's own tag for it). Without it one cheek and one flank
    # have no picture between the front and the full side, and a seam shows there (vgac/srcproject.py, face_detail.py).
    "quarter2": "<sks> front-left quarter view eye-level shot medium shot",
    # Not validated in the bake-off; same prompt grammar as the LoRA's documented tags.
    "top":     "<sks> top view high-angle shot medium shot",
}


def add_references(g: dict[str, Any], names: list[str]) -> None:
    """Extra pictures for the text encoder: names[0] becomes image2 and names[1] image3 (the node takes image1 to image3,
    each shown to the model as "Picture N" and added as a reference latent). The same loader, scale and encoder nodes as
    the graph already has, so the engine reloads no model for them."""
    if not 0 <= len(names) <= COMPOSE_MAX - 1:
        raise ValueError(f"a view takes up to {COMPOSE_MAX - 1} reference pictures, got {len(names)}")
    for i, name in enumerate(names, start=2):
        g[f"img{i}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
        g[f"sc{i}"] = {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": [f"img{i}", 0], "upscale_method": "lanczos", "megapixels": 1.0, "resolution_steps": 8}}
        for enc in ("pos", "neg"):
            if enc in g:
                g[enc]["inputs"][f"image{i}"] = [f"sc{i}", 0]


def add_personal_loras(g: dict[str, Any], loras: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Chain the person's LoRAs in front of the sampler: one LoraLoaderModelOnly each, fed by whatever the sampler's
    model input (node "ms") reads now, so they come after Lightning and after any view LoRA. `ms` is pointed at the
    last one. The triggers go on the positive prompt only; the negative stays empty.

    `loras` are reference.resolve_addons(...)["applied"] entries for the edit stage: `file` (VGAC/mine/...), `value`
    (the strength) and `trigger`. With no LoRAs the graph is returned unchanged, node for node."""
    chained = [a for a in loras or [] if a.get("file")]
    if not chained:
        return g
    prev = list(g["ms"]["inputs"]["model"])
    for i, a in enumerate(chained, start=1):
        nid = f"my{i}"
        g[nid] = {"class_type": "LoraLoaderModelOnly",
                  "inputs": {"model": prev, "lora_name": lora_name(a["file"]), "strength_model": float(a.get("value", 1.0))}}
        prev = [nid, 0]
    g["ms"]["inputs"]["model"] = prev
    g["pos"]["inputs"]["prompt"] = prompt_with_triggers(g["pos"]["inputs"]["prompt"], chained)
    return g


def angle_graph(image_name: str, prompt: str, seed: int, prefix: str, lora_strength: float = 0.9,
                zero_negative: bool = False, references: list[str] | None = None,
                loras: list[dict[str, Any]] | None = None, cfg: float = 1.0) -> dict[str, Any]:
    """The view graph. zero_negative (UNTESTED ON A CARD, docs/SPEED-AUDIT.md O7): the negative is the positive with its
    values zeroed (ConditioningZeroOut) instead of a second pass of the picture through the 7B text encoder. The sampler
    here runs at cfg 1.0, and at cfg 1.0 ComfyUI 0.45.3 never evaluates the negative: comfy/samplers.py
    sampling_function sets uncond_ = None when math.isclose(cond_scale, 1.0) and the model options do not carry
    disable_cfg1_optimization (only the cfg++ samplers set it, comfy/k_diffusion/sampling.py; this graph uses euler), and
    _calc_cond_batch then returns zeros for the missing cond. CFGNorm's default (pre_cfg false) post function reads only
    args["cond_denoised"] and args["denoised"] (comfy_extras/nodes_cfg.py). So the picture cannot depend on the negative.
    Zeroing is only enabled when cfg <= 1.0."""
    g = _angle_graph(image_name, prompt, seed, prefix, lora_strength)
    g["ks"]["inputs"]["cfg"] = float(cfg)
    if zero_negative and cfg <= 1.0:
        del g["neg"]
        g["negr"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["posr", 0]}}
    if references:
        add_references(g, references)
    return add_personal_loras(g, loras)


def _angle_graph(image_name: str, prompt: str, seed: int, prefix: str, lora_strength: float = 0.9) -> dict[str, Any]:
    return {
        "u": {"class_type": "UNETLoader", "inputs": {"unet_name": Q + "qwen_image_edit_2511_fp8mixed.safetensors", "weight_dtype": "default"}},
        "l1": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["u", 0], "lora_name": Q + "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors", "strength_model": 1.0}},
        "l2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["l1", 0], "lora_name": Q + "qwen-image-edit-2511-multiple-angles-lora.safetensors", "strength_model": lora_strength}},
        "ms": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["l2", 0], "shift": 3.1}},
        "cn": {"class_type": "CFGNorm", "inputs": {"model": ["ms", 0], "strength": 1.0}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": Q + "qwen_2.5_vl_7b_fp8_scaled.safetensors", "type": "qwen_image", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": Q + "qwen_image_vae.safetensors"}},
        "img": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "sc": {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": ["img", 0], "upscale_method": "lanczos", "megapixels": 1.0, "resolution_steps": 8}},
        "pos": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["clip", 0], "prompt": prompt, "vae": ["vae", 0], "image1": ["sc", 0]}},
        "neg": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["clip", 0], "prompt": "", "vae": ["vae", 0], "image1": ["sc", 0]}},
        "posr": {"class_type": "FluxKontextMultiReferenceLatentMethod", "inputs": {"conditioning": ["pos", 0], "reference_latents_method": "index_timestep_zero"}},
        "negr": {"class_type": "FluxKontextMultiReferenceLatentMethod", "inputs": {"conditioning": ["neg", 0], "reference_latents_method": "index_timestep_zero"}},
        "lat": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
        "ks": {"class_type": "KSampler", "inputs": {"model": ["cn", 0], "positive": ["posr", 0], "negative": ["negr", 0], "latent_image": ["lat", 0],
                                                   "seed": seed, "steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["ks", 0], "vae": ["vae", 0]}},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["dec", 0], "filename_prefix": prefix}},
    }


# UNTESTED ON A CARD. The view's picture and its cut-out in ONE graph (docs/SPEED-AUDIT.md O2 a): the cut-out nodes of
# birefnet.cutout_graph hang on the decoded picture instead of a picture loaded from disk by a separate job. Two jobs in a
# row used to swap each other's loader nodes out of the engine's cache (the drawing model's loaders ran again for every
# view); now consecutive views share every loader node. Every node of angle_graph is unchanged (so the picture is
# computed the same way from the same seed); every cut-out node is cutout_graph's with the loaded picture replaced by the
# decoder's output, saved under CUT_NODE. What differs from the two-job path: the cut-out model sees the decoder's
# floating point picture, not its 8-bit PNG copy read back from disk, so the mask can differ in a few edge pixels.
CUT_NODE = "cut_save"


def angle_cutout_graph(image_name: str, prompt: str, seed: int, prefix: str, cutout_prefix: str,
                       lora_strength: float = 0.9, zero_negative: bool = False, references: list[str] | None = None,
                       loras: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    g = angle_graph(image_name, prompt, seed, prefix, lora_strength=lora_strength, zero_negative=zero_negative,
                    references=references, loras=loras)
    for key, node in cutout_graph("unused.png", cutout_prefix).items():
        if key == "img":
            continue  # the picture comes from the decoder
        inputs = {k: (["dec", 0] if v == ["img", 0] else ([f"co_{v[0]}", v[1]] if isinstance(v, list) else v))
                  for k, v in node["inputs"].items()}
        g[CUT_NODE if key == "save" else f"co_{key}"] = {"class_type": node["class_type"], "inputs": inputs}
    return g


# The two other ways to turn the views (docs/RECIPES-BAKEOFF.md sections 5.1 and 5.2).
# Each REPLACES the angles LoRA in slot l2; two view LoRAs are never stacked.
VGAC = "VGAC" + BS
SHEET_LORA = VGAC + "qie2511_turnaround_sheet_tarn59.safetensors"
CAMERA_LORA = VGAC + "qie2511_camera_angle_berkerdooo.safetensors"
SHEET_PROMPT = "Character turnaround sheet"
SHEET_SIZE = (2592, 1088)  # one wide picture: front, right, back, left, quarter (subject-relative), left to right
SHEET_INPUT = (600, 1080)  # the LoRA was trained on a 600 x 1080 portrait input
SHEET_ORDER = ("front", "right", "back", "left", "quarter")
# The camera LoRA turns the camera relative to the source (taken as the front). +90 shows the subject's left side
# and +45 a front-LEFT quarter in the bake-off, so the app's front-right quarter is -45 (not run in the bake-off).
CAMERA_TURNS = {"left": (90, "right"), "back": (180, "right"), "right": (90, "left"), "quarter": (45, "left")}


def camera_prompt(view: str, extra: str = "") -> str:
    if view not in CAMERA_TURNS:
        raise ValueError(f"the shadow-free turn has no {view!r} view; known: {sorted(CAMERA_TURNS)}")
    deg, side = CAMERA_TURNS[view]
    p = (f"Move the camera {deg} degrees to the {side} around the object. Target camera elevation: 0 degrees. "
         "Keep the object, its colors, and the white background the same.")
    return (p + " " + extra.strip()) if extra and extra.strip() else p


def sheet_graph(image_name: str, seed: int, prefix: str, strength: float = 1.0,
                loras: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """All five views in one picture with the character turnaround sheet LoRA (run_sheet in turn_ab.py): the input
    is kept near its own size (0.65 MP), the output is SHEET_SIZE."""
    g = angle_graph(image_name, SHEET_PROMPT, seed, prefix, lora_strength=strength, loras=loras)
    g["l2"]["inputs"]["lora_name"] = SHEET_LORA
    g["lat"]["inputs"]["width"], g["lat"]["inputs"]["height"] = SHEET_SIZE
    g["sc"]["inputs"]["megapixels"] = 0.65
    return g


def camera_graph(image_name: str, view: str, seed: int, prefix: str, strength: float = 1.0, extra: str = "",
                 loras: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """One view with the camera-angle LoRA (run_cam in turn_ab.py), from the source composited on white."""
    g = angle_graph(image_name, camera_prompt(view, extra), seed, prefix, lora_strength=strength, loras=loras)
    g["l2"]["inputs"]["lora_name"] = CAMERA_LORA
    return g


def edit_graph(image_name: str, instruction: str, seed: int, prefix: str, width: int = 1024, height: int = 1024,
               reference_name: str | None = None, loras: list[dict[str, Any]] | None = None,
               cfg: float = 1.0, zero_negative: bool | None = None) -> dict[str, Any]:
    """Instruction edit of one image: the angle graph without the angles LoRA.

    When cfg <= 1.0 and zero_negative is not explicitly False, uses ConditioningZeroOut instead of a second text-encoder
    pass for the unused negative prompt.

    EXPERIMENTAL, reference_name: a second picture wired into image2 of both TextEncodeQwenImageEditPlus nodes (the
    node takes image1 to image3 and adds each as "Picture N" plus a reference latent). The prompt then names the
    pictures. The wiring matches the node's inputs; how well the model follows a reference is not yet measured."""
    prompt = reference_prompt(instruction) if reference_name else instruction
    use_zero = (cfg <= 1.0) if zero_negative is None else (bool(zero_negative) and cfg <= 1.0)
    g = angle_graph(image_name, prompt, seed, prefix, zero_negative=use_zero, cfg=cfg)
    del g["l2"]
    g["ms"]["inputs"]["model"] = ["l1", 0]
    g["lat"]["inputs"]["width"] = width
    g["lat"]["inputs"]["height"] = height
    if reference_name:
        g["img2"] = {"class_type": "LoadImage", "inputs": {"image": reference_name}}
        g["sc2"] = {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": ["img2", 0], "upscale_method": "lanczos", "megapixels": 1.0, "resolution_steps": 8}}
        g["pos"]["inputs"]["image2"] = ["sc2", 0]
        if "neg" in g:
            g["neg"]["inputs"]["image2"] = ["sc2", 0]
    return add_personal_loras(g, loras)


COMPOSE_MAX = 3  # TextEncodeQwenImageEditPlus takes image1 to image3


def _full_size_reference(g: dict[str, Any], size: int, count: int) -> None:
    """TextEncodeQwenImageEditPlus shrinks every reference latent to 1024 x 1024 itself, so scaling Picture 1 up before it
    does nothing. Here the encoder gets no VAE (it still shows the pictures to the text model), and each picture is encoded
    and attached with ReferenceLatent in the same order: Picture 1 at size, the others at 1 MP as before."""
    if "neg" in g:
        raise ValueError("full size references need the zeroed negative")
    g["sc"]["inputs"]["megapixels"] = round((size / 1024) ** 2, 4)
    del g["pos"]["inputs"]["vae"]
    cond: list[Any] = ["pos", 0]
    for i in range(1, count + 1):
        g[f"enc{i}"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["sc" if i == 1 else f"sc{i}", 0], "vae": ["vae", 0]}}
        g[f"ref{i}"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": cond, "latent": [f"enc{i}", 0]}}
        cond = [f"ref{i}", 0]
    g["posr"]["inputs"]["conditioning"] = cond


def compose_graph(image_names: list[str], prompt: str, seed: int, prefix: str, width: int = 1024,
                  height: int = 1024, loras: list[dict[str, Any]] | None = None,
                  cfg: float = 1.0, zero_negative: bool | None = None,
                  ref_size: int | None = None) -> dict[str, Any]:
    """One new picture from up to three source pictures (feature photos, vgac/compose.py): the edit graph with each
    picture wired into image1..image3 of the text encoder, so the prompt can name them as Picture 1 to Picture 3. The
    output size is the latent's, not the first picture's. Uses ConditioningZeroOut when cfg <= 1.0 unless
    zero_negative=False. ref_size over 1024 lets Picture 1 be read at that side (see _full_size_reference)."""
    if not 1 <= len(image_names) <= COMPOSE_MAX:
        raise ValueError(f"compose takes 1 to {COMPOSE_MAX} pictures, got {len(image_names)}")
    g = edit_graph(image_names[0], prompt, seed, prefix, width=width, height=height, loras=loras,
                   cfg=cfg, zero_negative=zero_negative)
    for i, name in enumerate(image_names[1:], start=2):
        g[f"img{i}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
        g[f"sc{i}"] = {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": [f"img{i}", 0], "upscale_method": "lanczos", "megapixels": 1.0, "resolution_steps": 8}}
        g["pos"]["inputs"][f"image{i}"] = [f"sc{i}", 0]
        if "neg" in g:
            g["neg"]["inputs"][f"image{i}"] = [f"sc{i}", 0]
    if ref_size and ref_size > 1024:
        _full_size_reference(g, ref_size, len(image_names))
    return g


def meaning_graph(image_name: str, shown_name: str, prompt: str, seed: int, prefix: str, width: int = 1024,
                  height: int = 1024, loras: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """An edit of Picture 1 with a Picture 2 that is only understood: both go to the text encoders, which get no vae and
    so add no reference latent of their own; Picture 1 alone is encoded and is the one reference latent. Picture 2's
    pixels never reach the sampler, so its shape and colour cannot leak into the picture (compose.HOVER's demo)."""
    g = compose_graph([image_name, shown_name], prompt, seed, prefix, width=width, height=height, loras=loras)
    g["e1"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["sc", 0], "vae": ["vae", 0]}}
    for enc in ("pos", "neg"):
        if enc not in g:
            continue
        del g[enc]["inputs"]["vae"]
        g[f"rl_{enc}"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": [enc, 0], "latent": ["e1", 0]}}
        g[f"{enc}r"]["inputs"]["conditioning"] = [f"rl_{enc}", 0]
    return g


def understood_graph(image_names: list[str], shown_names: list[str], prompt: str, seed: int, prefix: str,
                     width: int = 1024, height: int = 1024, loras: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """compose_graph with demo pictures after the drawn-from ones: every picture goes to the text encoders, which get no
    vae, and only `image_names` are encoded as reference latents, in order. So a demo is understood but its pixels never
    reach the sampler (meaning_graph's rule, for more than one picture to draw from)."""
    names = [*image_names, *shown_names]
    g = compose_graph(names, prompt, seed, prefix, width=width, height=height, loras=loras)
    for enc in ("pos", "neg"):
        if enc not in g:
            continue
        del g[enc]["inputs"]["vae"]
        last = [enc, 0]
        for i in range(1, len(image_names) + 1):
            scale = "sc" if i == 1 else f"sc{i}"
            g.setdefault(f"e{i}", {"class_type": "VAEEncode", "inputs": {"pixels": [scale, 0], "vae": ["vae", 0]}})
            g[f"rl{i}_{enc}"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": last, "latent": [f"e{i}", 0]}}
            last = [f"rl{i}_{enc}", 0]
        g[f"{enc}r"]["inputs"]["conditioning"] = last
    return g


def reference_prompt(instruction: str) -> str:
    """The edit prompt when a reference picture rides along as Picture 2."""
    return (f"Edit Picture 1. {instruction.strip()} Use Picture 2 only as a reference for what is asked; keep the "
            "subject, pose, framing and background of Picture 1.")


# UNTESTED (written 2026-11-13 with no graphics card to try it): the realistic test's drawn front and side views came out
# with the arms hanging although the picture held them out. The angles LoRA is trained on the bare tags in VIEWS, so
# this sentence may be ignored or may shift the look; try it on a few pictures before keeping it. To undo, empty it.
POSE_KEEP = "Keep the exact pose, with the arms and legs where they are in the picture."


# UNTESTED ON A CARD (2026-11-13). The back view's hair came out unlike the other views' (a narrow column down the back
# where the sides show hair to the collarbones). The back is drawn last, so the two finished side views ride along as
# Picture 2 (the character's left side) and Picture 3 (the right), the kept picture staying Picture 1, and this sentence
# names them. To undo, empty it and turn `back_references` off.
# CARD TRIAL 2026-11-14 (Mage, long silver hair swept out to one side in the back view, sweep 1.74 against a limit of 1.0): with
# this sentence added to the back prompt, 4 of 4 draws came out hanging straight (sweep 0.016 to 0.036), pose_held ok, 60 to 90 s;
# the redraws without it repeated the sweep (2.29, 2.01) because the kept front picture fans out. A woman with straight chestnut
# hair to the waist came out straight too (0.14 and 0.19, pose ok). NOT tried on tied-up hair (a ponytail or a braid to one side),
# short hair or hair meant to be styled to a side: see turnaround.BACK_HAIR_WORDS.
# CARD TEST 2026-11-14 (3080, seed 301, 5 characters): added from the FIRST draw it damaged all five: two short-haired men were
# drawn with long straight hair down the back, and a braid, a braid-to-ponytail and a cartoon ponytail all became a loose
# straight curtain. So it is used only on a redraw after the sweep check failed (loose long hair swept to a side).
BACK_HAIR_SENTENCE = ("The hair hangs straight down the back, as when standing still with no wind. It does not stream out to "
                      "either side.")
BACK_SIDES_SENTENCE = ("Picture 2 shows this character's left side and Picture 3 the right side. The hair, seen from behind, "
                       "must match them: the same length, ending at the same place against the shoulders, and falling as wide. "
                       "Do not copy the pose or the turn of Pictures 2 and 3; show the back of Picture 1.")


# D21 (2026-11-18): only humanoids get POSE_KEEP. On a static building or prop the sentence put people into the pictures
# (4 of 6 with it, 0 of 6 without, same seed). Non-humanoid views get the bare view tag and nothing else. Do not add
# "nothing is added" wording, and do not use a negative prompt: these views run at cfg 1.0, where negatives do nothing.
# Card check 2026-11-18 (WP-01, five categories, seed 7, left turn; animal also back): no pose sentence, the pictures kept
# their subjects and the animal kept four legs in the left and back views. Not run through the full app pipeline.
# Animal categories get one sentence on the front view: with the bare tag the front came back as the step 1 picture when
# that picture is at an angle. Side and back views keep the bare tag; a worded back did not turn the body reliably.
ANIMAL_CATEGORIES = ("quadruped", "multileg", "winged")
ANIMAL_VIEW_WORDS = {
    "front": "Seen straight on from the front: the head and chest face the camera and the body is square to it, not turned.",
}


def view_prompt(view: str, extra: str = "", category: str | None = None) -> str:
    if view not in VIEWS:
        raise ValueError(f"unknown view {view!r}; known: {sorted(VIEWS)}")
    if category == "humanoid":
        base = VIEWS[view] + " " + POSE_KEEP
    elif category in ANIMAL_CATEGORIES and view in ANIMAL_VIEW_WORDS:
        base = VIEWS[view] + " " + ANIMAL_VIEW_WORDS[view]
    else:
        base = VIEWS[view]
    p = base.strip()
    return (p + " " + extra.strip()) if extra and extra.strip() else p
