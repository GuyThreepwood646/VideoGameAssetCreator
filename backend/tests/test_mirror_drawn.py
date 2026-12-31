"""PL-426: quarter2 and the right side view are drawn from the mirrored start picture with the other side's tag, then
mirrored back (turnaround.MIRROR_DRAWN), for humanoids; a version's `mirror_drawn: false` draws them as before."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from test_view_graph_cutout import RecordingSC
from vgac.graphs import qwen_edit
from vgac.stages import turnaround


class MirrorSC(RecordingSC):
    def __init__(self, tmp: Path, params: dict, category: str = "humanoid"):
        super().__init__(tmp, params)
        self.asset = SimpleNamespace(category=category)
        self.staged: dict[str, Path] = {}

    async def stage_input(self, path, name, instance=None):
        self.staged[name] = Path(path)
        return name

    async def download_image(self, entry, node, dest, instance=None):
        self.downloads.append(node)
        a = np.zeros((8, 8, 4), dtype=np.uint8)
        a[..., 3] = 255
        a[:, :2, 0] = 255           # a red stripe on the left of whatever the engine gave back
        Image.fromarray(a).save(dest)
        return Path(dest)


def start_picture(tmp: Path) -> Path:
    a = np.zeros((8, 8, 3), dtype=np.uint8)
    a[:, :2, 1] = 255               # green on the left of the start picture
    p = tmp / "concept.png"
    Image.fromarray(a).save(p)
    return p


def run(tmp, view, params=None, category="humanoid", src=True):
    sc = MirrorSC(tmp, params or {}, category)
    files = asyncio.run(turnaround._generate_view(sc, "in.png", view, 7, 0.9, "", 0.0, 0.1,
                                                  src_path=start_picture(tmp) if src else None))
    return sc, files


def prompt_of(graph):
    return graph["pos"]["inputs"]["prompt"]


def test_quarter2_and_right_are_drawn_from_the_mirror_with_the_other_sides_tag(tmp_path):
    for view, tag in (("quarter2", "quarter"), ("right", "left")):
        sc, files = run(tmp_path, view)
        assert prompt_of(sc.graphs[0]) == qwen_edit.view_prompt(tag, "", "humanoid")
        name = sc.graphs[0]["img"]["inputs"]["image"]
        flipped = np.asarray(Image.open(sc.staged[name]))
        assert flipped[:, -2:, 1].min() == 255 and flipped[:, :2, 1].max() == 0   # the start picture went in mirrored
        for key in ("raw", "cutout"):
            back = np.asarray(Image.open(files[key]))
            assert back[:, -2:, 0].min() == 255 and back[:, :2, 0].max() == 0   # and the drawing came back mirrored
        assert files["mirror_drawn"] is True


def test_the_other_views_and_other_categories_are_drawn_as_before(tmp_path):
    for view, category in (("quarter", "humanoid"), ("left", "humanoid"), ("front", "humanoid"), ("right", "vehicle")):
        sc, files = run(tmp_path, view, category=category)
        assert prompt_of(sc.graphs[0]) == qwen_edit.view_prompt(view, "", category)
        assert sc.graphs[0]["img"]["inputs"]["image"] == "in.png" and files["mirror_drawn"] is False


def test_a_version_can_turn_it_off_and_callers_without_a_start_picture_are_unchanged(tmp_path):
    sc, files = run(tmp_path, "quarter2", {"mirror_drawn": False})
    assert prompt_of(sc.graphs[0]) == qwen_edit.view_prompt("quarter2", "", "humanoid") and not files["mirror_drawn"]
    sc, files = run(tmp_path, "right", src=False)
    assert prompt_of(sc.graphs[0]) == qwen_edit.view_prompt("right", "", "humanoid") and not files["mirror_drawn"]


def test_the_two_job_path_mirrors_the_raw_picture_before_its_cutout(tmp_path):
    sc, files = run(tmp_path, "quarter2", {"cutout_in_graph": False})
    assert sc.cutouts == ["quarter2"] and prompt_of(sc.graphs[0]) == qwen_edit.view_prompt("quarter", "", "humanoid")
    raw = np.asarray(Image.open(files["raw"]))
    assert raw[:, -2:, 0].min() == 255 and raw[:, :2, 0].max() == 0


def draw_with(tmp_path, extra="", typed="", loras=None):
    sc = MirrorSC(tmp_path, {})
    files = asyncio.run(turnaround._generate_view(sc, "in.png", "quarter2", 7, 0.9, extra, 0.0, 0.1, loras=loras,
                                                  src_path=start_picture(tmp_path), typed=typed))
    return sc, files


def test_typed_words_naming_a_side_and_the_persons_own_loras_keep_the_view_unmirrored(tmp_path):
    shield = "a shield on her Left arm"
    for sc, files in (draw_with(tmp_path, extra=shield, typed=shield),
                      draw_with(tmp_path, loras=[{"file": "VGAC/mine/x.safetensors", "value": 1.0}])):
        assert not files["mirror_drawn"] and sc.graphs[0]["img"]["inputs"]["image"] == "in.png"


def test_a_side_word_in_the_recipe_or_project_rules_does_not_switch_the_route_off(tmp_path):
    sc, files = draw_with(tmp_path, extra="left-handed swordsman, keep the right glove", typed="")
    assert files["mirror_drawn"] and prompt_of(sc.graphs[0]).endswith("left-handed swordsman, keep the right glove")
    sc, files = draw_with(tmp_path, extra="painted look add a red scarf", typed="add a red scarf")
    assert files["mirror_drawn"]


def test_the_mirrored_start_picture_is_staged_per_card(tmp_path):
    sc = MirrorSC(tmp_path, {})
    asyncio.run(turnaround._generate_view(sc, "in.png", "right", 7, 0.9, "", 0.0, 0.1, instance="b",
                                          src_path=start_picture(tmp_path)))
    assert list(sc.staged) == [f"vgac_{'v' * 8}_right_mirror_src_b.png"]
