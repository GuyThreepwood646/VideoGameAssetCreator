"""Graphs of the even-light helper (evenlight.py): Marigold V2 albedo on the Qwen-Image-Edit 2511 model, and the FLUX.2 Klein
4B redraw of a contact sheet. Both only read the sheet: their pictures are never kept, they say which pixels are one material.

Every node is a literal dict with "class_type" in double quotes: preflight.graph_nodes and tests/test_model_list.py find nodes
and file names by that text.
"""

from __future__ import annotations

from typing import Any

from . import BS


def albedo_graph(image: str, prefix: str) -> dict[str, Any]:
    """One deterministic step of the Marigold V2 albedo LoRA on the app's Qwen edit model: the sheet with the light taken out,
    in the same places to the pixel. No prompt and no seed. Node "save" is the result."""
    return {
        "u": {"class_type": "UNETLoader", "inputs": {"unet_name": "Qwen" + BS + "qwen_image_edit_2511_fp8mixed.safetensors", "weight_dtype": "default"}},
        "l": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["u", 0], "lora_name": "Qwen" + BS + "marigold_v2_albedo.safetensors", "strength_model": 1.0}},
        "m": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["l", 0], "shift": 1.73, "sampling": "img_to_img_velocity"}},
        "c": {"class_type": "ConditioningLoader", "inputs": {"conditioning_name": "marigold_v2_albedo_conditioning.safetensors"}},
        "v": {"class_type": "VAELoader", "inputs": {"vae_name": "Qwen" + BS + "marigold_v2_albedo_vae.safetensors"}},
        "i": {"class_type": "LoadImage", "inputs": {"image": image}},
        "e": {"class_type": "VAEEncode", "inputs": {"pixels": ["i", 0], "vae": ["v", 0]}},
        "n": {"class_type": "DisableNoise", "inputs": {}},
        "k": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "s": {"class_type": "ManualSigmas", "inputs": {"sigmas": "0.5, 0"}},
        "g": {"class_type": "BasicGuider", "inputs": {"model": ["m", 0], "conditioning": ["c", 0]}},
        "a": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["n", 0], "guider": ["g", 0], "sampler": ["k", 0], "sigmas": ["s", 0],
                                                                "latent_image": ["e", 0]}},
        "d": {"class_type": "VAEDecode", "inputs": {"samples": ["a", 0], "vae": ["v", 0]}},
        "p": {"class_type": "MarigoldV2PostProcess", "inputs": {"image": ["d", 0], "prediction": "albedo"}},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["p", 0], "filename_prefix": prefix}},
    }


def flat_graph(image: str, prompt: str, seed: int, prefix: str, width: int, height: int, steps: int = 4) -> dict[str, Any]:
    """FLUX.2 Klein 4B redraws the sheet from the sheet itself (a reference latent on the prompt and on the zeroed negative,
    guidance 1.0). Not concept.klein_graph: that one has no reference picture. Node "save" is the result."""
    mp = width * height / 1e6
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "Flux2" + BS + "flux-2-klein-4b-fp8.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "flux2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "Flux" + BS + "flux2-vae.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "z": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
        "i": {"class_type": "LoadImage", "inputs": {"image": image}},
        "s": {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": ["i", 0], "upscale_method": "lanczos", "megapixels": mp, "resolution_steps": 16}},
        "e": {"class_type": "VAEEncode", "inputs": {"pixels": ["s", 0], "vae": ["3", 0]}},
        "rp": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["4", 0], "latent": ["e", 0]}},
        "rn": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["z", 0], "latent": ["e", 0]}},
        "5": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "6": {"class_type": "Flux2Scheduler", "inputs": {"steps": steps, "width": width, "height": height}},
        "7": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "9": {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": ["rp", 0], "negative": ["rn", 0], "cfg": 1.0}},
        "10": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["7", 0], "guider": ["9", 0], "sampler": ["8", 0], "sigmas": ["6", 0],
                                                                 "latent_image": ["5", 0]}},
        "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["3", 0]}},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["11", 0], "filename_prefix": prefix}},
    }
