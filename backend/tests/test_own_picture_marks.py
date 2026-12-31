"""Which step 1 pictures still count as the person's own after an edit (autopilot.redo_from keeps those): a described
change or a Fine-tune of their picture does; a picture painted afresh from words does not, whatever it was made from.
The real stage functions run up to the first call to the engine."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from vgac import autopilot, compose, library, reference
from vgac.stages import concept, material


class Engine(Exception):
    """The step reached the engine: its settings are recorded by then."""


class Step:
    def __init__(self, parent_params: dict, tmp_path, category: str = "prop_rigid"):
        self.parent = SimpleNamespace(id="parent", params=dict(parent_params), files={"image": "image.png"})
        # What the endpoint gives a refine or Fine-tune version before its job runs: the parent's settings.
        self.version = SimpleNamespace(id="child0000", stage="concept", params={k: v for k, v in parent_params.items() if k != "prompt_override"})
        self.asset = SimpleNamespace(prompt="a brass lantern", parts=[], category=category, equipment=None, held_item=None,
                                     style_preset="painted", concept_model=None)
        self.project = SimpleNamespace(style_lock={})
        self.style, self.category, self.platform = reference.style("painted"), reference.category(category), "pc_mid"
        self.budget, self.settings, self.dir, self.models_used = {"texture": 1024}, None, tmp_path, {}

    def set_params(self, **values):
        self.version.params.update(values)

    def set_metrics(self, **values):
        pass

    def use_model(self, model_id):
        pass

    def prefix(self, name):
        return name

    def client(self):
        raise Engine

    async def stage_input(self, *a, **k):
        raise Engine

    comfy = cutout = stage_input

    def file(self, name):
        return self.dir / "image.png"

    def copy_in(self, src, name):
        return self.dir / name

    def register(self, *a):
        pass


def _run(step, call) -> dict:
    with pytest.raises(Engine):
        asyncio.run(call)
    return step.version.params


def _own(step) -> bool:
    child = SimpleNamespace(id=step.version.id, params=step.version.params)
    return autopilot._own_picture(SimpleNamespace(versions=[step.parent, child]), child)


@pytest.fixture(autouse=True)
def _files(monkeypatch, tmp_path):
    (tmp_path / "image.png").write_bytes(b"png")
    monkeypatch.setattr(library, "version_file", lambda *a, **k: tmp_path / "image.png")


@pytest.mark.parametrize("source, after", [("upload", "upload_edit"), ("upload_edit", "upload_edit"), ("compose", "compose_edit"),
                                           ("compose_edit", "compose_edit")])
def test_a_described_change_stays_the_persons_own(tmp_path, source, after):
    step = Step({"source": source}, tmp_path)
    assert _run(step, concept.refine(step, "add a chain", None, None, {}))["source"] == after
    assert _own(step)


@pytest.mark.parametrize("source", ["upload", "upload_edit"])
def test_a_fine_tune_of_an_uploaded_picture_keeps_it(tmp_path, source):
    step = Step({"source": source}, tmp_path)
    assert _run(step, concept.adjust(step, {}))["source"] == source and _own(step)


def test_a_fine_tune_of_a_combined_picture_combines_it_again(tmp_path):
    step = Step({"source": "compose", "compose_roles": []}, tmp_path)
    seen = {}

    async def run(sc, params):
        seen.update(sc.version.params, source="compose")
        raise Engine

    original, compose.run = compose.run, run
    try:
        _run(step, concept.adjust(step, {}))
    finally:
        compose.run = original
    assert seen["source"] == "compose" and _own(step)


@pytest.mark.parametrize("parent", [
    {"source": "compose_edit"},  # an edit of a combined picture: its folder has no source pictures
    {"source": "compose", "upscaled_from": "parent"},  # a combined picture made bigger: the same
])
def test_a_fine_tune_of_an_edited_or_enlarged_combine_keeps_its_picture(tmp_path, monkeypatch, parent):
    seen = []

    def version_file(v, key, *a, **k):
        seen.append(key)
        return None if key == "compose_1" else tmp_path / "image.png"

    monkeypatch.setattr(library, "version_file", version_file)
    step = Step(parent, tmp_path)
    made = _run(step, concept.adjust(step, {}))
    assert made["source"] == parent["source"] and _own(step) and ("compose_1" in seen) == (parent["source"] == "compose")


@pytest.mark.parametrize("parent", [{"source": "compose"}, {"source": "compose_edit"},
                                    {"source": "compose", "upscaled_from": "parent"}])
def test_other_words_on_a_combined_picture_are_refused(tmp_path, parent):
    step = Step(parent, tmp_path)
    with pytest.raises(ValueError, match="your own picture"):
        asyncio.run(concept.adjust(step, {"prompt_override": "a red lantern"}))


@pytest.mark.parametrize("parent, params", [
    ({"source": "upload"}, {"prompt_override": "a red lantern"}),
    ({"source": "upload_edit", "upscaled_from": "parent"}, {"prompt_override": "a red lantern"}),
])
def test_a_picture_painted_from_words_is_not_the_persons_own(tmp_path, parent, params):
    step = Step(parent, tmp_path)
    step.version.params.update(params)
    made = _run(step, concept.adjust(step, params))
    assert made.get("source") is None and made.get("upscaled_from") is None and not _own(step)


def test_a_material_painted_from_words_is_not_the_persons_own(tmp_path, monkeypatch):
    step = Step({"source": "upload"}, tmp_path, "material")

    async def size(*a, **k):
        return 1024

    monkeypatch.setattr(material, "concept_draw_size", size)
    step.client = lambda: None
    step.version.params["prompt_override"] = "red brick"
    made = _run(step, material.adjust(step, {"prompt_override": "red brick"}))
    assert made.get("source") is None and not _own(step)
