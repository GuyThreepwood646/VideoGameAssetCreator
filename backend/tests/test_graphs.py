"""Graph builders: node structures and settings. workflows/*.json pins each default graph node for node."""

from __future__ import annotations

from pathlib import Path

import pytest

from vgac.graphs import concept, hy3d, judge, material, qwen_edit, skintoken, trellis


def test_zimage_is_three_split_files():
    g = concept.zimage_graph("a knight", 123, "vgac/concept/image")
    assert g["1"] == {"class_type": "UNETLoader", "inputs": {"unet_name": "Z-Image\\z_image_turbo_int8_convrot.safetensors", "weight_dtype": "default"}}
    assert g["1c"]["inputs"]["clip_name"] == "qwen_3_4b.safetensors" and g["1c"]["inputs"]["type"] == "lumina2"
    assert g["1v"] == {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}}
    assert not any(n["class_type"] == "CheckpointLoaderSimple" for n in g.values())


def test_concept_dispatch_and_save_nodes():
    from vgac import reference

    assert reference.concept_models() == ("zturbo", "zbase", "klein", "anima", "chroma")
    for model in reference.concept_models():
        g = concept.concept_graph(model, "p", 1, "pre", width=1024, height=1024)
        node = g[concept.save_node(model)]
        assert node["class_type"] == "SaveImage" and node["inputs"]["filename_prefix"] == "pre"
    g = concept.concept_graph("zbase", "p", 1, "pre", negative="bad")
    assert g["5"]["inputs"]["text"] == "bad"
    with pytest.raises(ValueError):
        concept.concept_graph("nope", "p", 1, "pre")


def test_view_names_are_subject_relative():
    assert qwen_edit.VIEWS["left"] == "<sks> right side view eye-level shot medium shot"


def test_edit_graph_drops_angle_lora():
    g = qwen_edit.edit_graph("img.png", "make the cloak red", 1, "p")
    assert "l2" not in g
    assert g["ms"]["inputs"]["model"] == ["l1", 0]
    assert g["pos"]["inputs"]["prompt"] == "make the cloak red"


def test_trellis_mesh_settings():
    g = trellis.convert_graph("in.png", "x")
    assert g["remesh"]["inputs"]["sign_mode.fill"] == 20 and g["remesh"]["inputs"]["sign_mode.qef"] is False
    assert set(trellis.IMAGE_NODES) <= set(g)
    assert "remesh" not in trellis.convert_graph("in.png", "x", remesh=False)


def test_hy3d_defaults_are_tencents_settings():
    names = {v: f"{v}.png" for v in ("front", "left", "back", "right")}
    g = hy3d.hy3d_graph(names, "x")
    assert g["ks"]["inputs"]["steps"] == 50
    assert g["ks"]["inputs"]["cfg"] == 5.0
    assert g["dec"]["inputs"]["octree_resolution"] == 384
    g = hy3d.hy3d_graph(names, "x", octree_resolution=256)
    assert g["dec"]["inputs"]["octree_resolution"] == 256


def test_skintoken_templates():
    assert skintoken.TEMPLATES == {"mixamo": "Mixamo", "generic": "Keep model names"}


def test_material_draws_from_split_files():
    g = material.t2i_graph("stone", 3, 1024, "vgac/material/raw")
    assert g["1"]["class_type"] == "UNETLoader" and not any(n["class_type"] == "CheckpointLoaderSimple" for n in g.values())


def test_judge_verdict_parses():
    v = judge.parse_verdict('Here you go:\n```json\n{"scores": {"pose": 4}, "defects": ["crop tighter"], "summary": "fine"}\n```')
    assert v["scores"] == {"pose": 4} and v["defects"] == ["crop tighter"] and v["model"] == "gemma-3-12b-it"
    assert "raw" in judge.parse_verdict("no json here")


def test_workflow_json_files_match_builders():
    import json

    wf = Path(__file__).resolve().parent.parent.parent / "workflows"
    if not (wf / "trellis_convert.json").is_file():
        pytest.skip("workflows not generated")
    from vgac.workflows import DEFAULTS

    for name, builder in DEFAULTS.items():
        saved = json.loads((wf / f"{name}.json").read_text(encoding="utf-8"))
        assert saved == builder(), name


def test_trellis_memory_settings_of_the_later_stages():
    g = trellis.convert_graph("in.png", "x")
    assert g["remesh"]["inputs"]["precluster_max_verts"] == trellis.PRECLUSTER_MAX_VERTS < 20_000_000
    assert g["bake"]["inputs"]["reference_mesh"] == ["refdec", 0] and g["refdec"]["class_type"] == "VGACThinMesh"
    assert g["refdec"]["inputs"]["mesh"] == ["info", 0]


def test_edit_and_compose_zero_negative_follows_cfg():
    for builder, args in (
        (qwen_edit.edit_graph, ("img.png", "edit", 1, "p")),
        (qwen_edit.compose_graph, (["a.png", "b.png"], "compose", 1, "p")),
    ):
        g_zero = builder(*args, cfg=1.0)
        enc_zero = [n for n in g_zero.values() if n["class_type"] == "TextEncodeQwenImageEditPlus"]
        assert len(enc_zero) == 1 and "neg" not in g_zero
        assert g_zero["negr"] == {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["posr", 0]}}

        for g_keep in (builder(*args, cfg=1.5), builder(*args, cfg=1.0, zero_negative=False),
                       builder(*args, cfg=1.5, zero_negative=True)):
            enc_keep = [n for n in g_keep.values() if n["class_type"] == "TextEncodeQwenImageEditPlus"]
            assert len(enc_keep) == 2 and "neg" in g_keep
            assert g_keep["negr"]["class_type"] == "FluxKontextMultiReferenceLatentMethod"
