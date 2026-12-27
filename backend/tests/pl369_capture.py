"""PL-369 byte-identity capture: what the three existing platforms resolve to, for every look, category and platform.

The fixture backend/tests/data/pl369_master_hashes.json holds one SHA-256 per look x category x platform, of the canonical
JSON of that row (sorted keys, no spaces), as the code at master 8ed3b06 produced it (the commit is in the fixture).
test_pl369_recipes.py recomputes the hashes on the current code and compares. Run this file directly with the backend
folder as the working folder to rewrite the fixture; only do that from the code at the commit named in the fixture.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

OLD_PLATFORMS = ("mobile_low", "pc_mid", "high")
PREP_PARAMS = ({}, {"surface_calm": True}, {"ultra_detail": True}, {"target_faces": 20000}, {"symmetric": True})
MESH_PARAMS = ({}, {"target_faces": 12345}, {"texture_size": 1024})


def capture() -> dict:
    from vgac import headtris, reference, srcproject
    from vgac.stages import face_detail, mesh, prep

    out: dict = {}
    for style in sorted(s["id"] for s in reference.styles()):
        for cat in sorted(c["id"] for c in reference.categories()):
            for plat in OLD_PLATFORMS:
                rec = reference.recipe(style, cat, plat, strict=False)
                budget = reference.budget(cat, plat)
                row: dict = {"recipe": rec, "budget": budget, "painter": reference.painter({}, style, plat),
                             "recipe_public": reference.recipe_public(style, cat, plat),
                             "lod_ratios": list(reference.category(cat).get("lod_ratios") or []),
                             "mesh_defaults": reference.stage_defaults("mesh"), "prep_defaults": reference.stage_defaults("prep"),
                             "rig_defaults": reference.stage_defaults("rig"), "export_defaults": reference.stage_defaults("export"),
                             "texture_look": prep.texture_look(rec), "head_applies": headtris.applies(rec, cat),
                             "face_skip": face_detail.skip_reason(cat, rec, {}, True),
                             "srcproject_on": srcproject.on({}, cat, prep.texture_look(rec))}
                row["mesh"] = []
                for mp in MESH_PARAMS:
                    targets = mesh.resolve_targets(rec, mp, budget, cat)
                    row["mesh"].append({"params": mp, "targets": targets,
                                        "default_target_faces": mesh.default_target_faces(budget.get("triangles")),
                                        "recipe_target_faces": mesh.recipe_target_faces(rec, budget.get("triangles")),
                                        "triangle_target": mesh.triangle_target(rec, {**mp, **targets}, budget)})
                row["prep"] = []
                for pp in PREP_PARAMS:
                    mp = {**mesh.resolve_targets(rec, {}, budget, cat), "target_faces_source": "recipe"}
                    row["prep"].append({"params": pp,
                                        "triangle_limit": prep.prep_triangle_limit(rec, mp, budget),
                                        "shading": prep.resolve_shading(rec, pp),
                                        "head_plan": headtris.plan(rec, cat, pp, prep.resolve_shading(rec, pp)["shading"], mp)})
                out[f"{style}|{cat}|{plat}"] = row
    return out


def canonical(row: dict) -> str:
    """The JSON text a row is hashed from: sorted keys and no spaces, so the hash does not depend on dict order."""
    return json.dumps(row, sort_keys=True, separators=(",", ":"), default=str)


def digest(row: dict) -> str:
    import hashlib

    return hashlib.sha256(canonical(row).encode("utf-8")).hexdigest()


def document() -> dict:
    rows = capture()
    return {"commit": "8ed3b06", "platforms": list(OLD_PLATFORMS), "hashes": {k: digest(v) for k, v in sorted(rows.items())}}


def dumps(doc: dict) -> str:
    return json.dumps(doc, sort_keys=True, indent=1, default=str) + "\n"


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.write_text(dumps(document()), encoding="utf-8", newline="\n")
    print("wrote", dest)
