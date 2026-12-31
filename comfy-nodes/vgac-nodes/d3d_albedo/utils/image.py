# Vendored from visualbruno/ComfyUI-Direct3D-V3 (MIT, see LICENSE in this folder) at commit 18f04d8; changed for VGAC: only the
# texture picture preparation is kept (VGAC passes a cut-out, so no background-removal model is ever fetched).
import numpy as np
import torch
from PIL import Image, ImageOps


def prepare_texture_image(image, size, *, remove_background=None):
    """Use the reference mask or segment an unmasked image, then composite over black."""
    if isinstance(image, Image.Image):
        rgba = image.convert("RGBA")
    else:
        with Image.open(image) as source:
            rgba = source.convert("RGBA")
    alpha = rgba.getchannel("A")
    low, high = alpha.getextrema()
    if low == high and high > 0 and remove_background is not None:
        rgba = remove_background(rgba)
        alpha = rgba.getchannel("A")
        low, high = alpha.getextrema()
    if high == 0:
        raise ValueError("Texture reference is fully transparent.")
    if low == high:
        canvas = ImageOps.pad(rgba, (size, size), method=Image.Resampling.BICUBIC)
    else:
        bbox = alpha.point(lambda value: 255 if value >= 128 else 0).getbbox() or alpha.getbbox()
        foreground = rgba.crop(bbox)
        scale = size / (1.06 * max(foreground.size))
        width, height = (max(1, round(d * scale)) for d in foreground.size)
        canvas = Image.new("RGBA", (size, size))
        canvas.paste(foreground.resize((width, height), Image.Resampling.BICUBIC),
                     ((size - width) // 2, (size - height) // 2))
    pixels = np.asarray(canvas, dtype=np.float32) / 255
    return torch.from_numpy(pixels[..., :3] * pixels[..., 3:]).permute(2, 0, 1).unsqueeze(0)
