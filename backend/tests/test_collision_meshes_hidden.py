"""The Unity prefab never draws the collision meshes. Setting an FBX's clips imports the model again, which switches
objects an instance had hidden back on, so they are hidden after the clips and before the prefab is saved."""
from pathlib import Path

IMPORTER = (Path(__file__).resolve().parents[2] / "unity-sandbox" / "Assets" / "Editor" / "VgacImport.cs").read_text(encoding="utf-8")


def test_collision_meshes_are_hidden_after_the_last_import_of_the_model():
    body = IMPORTER[IMPORTER.index("static Report Import(ImportArgs a)"):]
    saved = body.index("PrefabUtility.SaveAsPrefabAsset(instance, prefabPath)")
    last_import = max(body.rfind(call, 0, saved) for call in ("SetPartClips(", "SetClipLoops(", "FaceForward("))
    assert last_import > 0
    assert "HideColliderMeshes(instance);" in body[last_import:saved]


def test_settings_the_import_reverts_are_made_again_after_it():
    """The detail-level heights and cross-fade, scenery's static flags and root motion off are set on the instance before
    the clips; the import that follows puts the model's own values back, so each is made again."""
    body = IMPORTER[IMPORTER.index("static Report Import(ImportArgs a)"):]
    saved = body.index("PrefabUtility.SaveAsPrefabAsset(instance, prefabPath)")
    last_import = max(body.rfind(call, 0, saved) for call in ("SetPartClips(", "SetClipLoops(", "FaceForward("))
    after = body[last_import:saved]
    for call in ("SetLodLevels();", "SetSceneryStatic();", "animator.applyRootMotion = false;"):
        assert call in after, call
    # and before the report reads root motion back
    assert after.index("animator.applyRootMotion = false;") < after.index("report.controller.applyRootMotion = animator.applyRootMotion;")
