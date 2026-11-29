# The refine mask: apply_mask takes the edited picture where the mask is white and the original where it is
# black, and blends the two along a soft edge, so the picture the person sees and the saved one agree at the border.
from PIL import Image

from vgac.imaging import apply_mask


def _solid(path, size, rgb):
    Image.new("RGB", size, rgb).save(path)
    return path


def test_outside_a_hard_mask_the_original_is_kept_exactly(tmp_path):
    orig = _solid(tmp_path / "orig.png", (8, 8), (10, 20, 30))
    edit = _solid(tmp_path / "edit.png", (8, 8), (200, 100, 50))
    mask = Image.new("L", (8, 8), 0)
    for x in range(4):
        for y in range(8):
            mask.putpixel((x, y), 255)
    mask_path = tmp_path / "mask.png"
    mask.save(mask_path)
    out = Image.open(apply_mask(orig, edit, mask_path, tmp_path / "out.png")).convert("RGB")
    assert out.getpixel((0, 0)) == (200, 100, 50)
    assert out.getpixel((7, 7)) == (10, 20, 30)


def test_a_soft_mask_edge_blends_between_the_two_pictures(tmp_path):
    orig = _solid(tmp_path / "orig.png", (9, 1), (0, 0, 0))
    edit = _solid(tmp_path / "edit.png", (9, 1), (255, 255, 255))
    mask = Image.new("L", (9, 1), 0)
    for x, level in enumerate([0, 0, 0, 64, 128, 191, 255, 255, 255]):
        mask.putpixel((x, 0), level)
    mask_path = tmp_path / "mask.png"
    mask.save(mask_path)
    out = Image.open(apply_mask(orig, edit, mask_path, tmp_path / "out.png")).convert("RGB")
    values = [out.getpixel((x, 0))[0] for x in range(9)]
    assert values[:3] == [0, 0, 0] and values[6:] == [255, 255, 255]
    # Along the ramp the picture rises monotonically from the original to the edited one.
    assert values[3] < values[4] < values[5]
    assert 0 < values[4] < 255
