from datetime import datetime, timezone

from sqlalchemy import select, text

from vgac import library
from vgac.db import Asset, Job, Project, Version, asset_to_dict, job_to_dict, project_to_dict, session_factory, version_to_dict

# The indexes added to the version table: name -> (table, columns in order).
NEW_INDEXES = {
    "ix_version_asset_created": ("version", ("asset_id", "created_at")),
    "ix_version_asset_stage": ("version", ("asset_id", "stage")),
    "ix_version_parent_version_id": ("version", ("parent_version_id",)),
}


def _indexes_in(engine) -> dict[str, tuple[str, tuple[str, ...]]]:
    with engine.connect() as conn:
        names = conn.execute(text("SELECT name, tbl_name FROM sqlite_master WHERE type = 'index' AND sql IS NOT NULL")).fetchall()
        out = {}
        for name, tbl in names:
            cols = tuple(row[2] for row in conn.execute(text(f"PRAGMA index_info('{name}')")).fetchall())
            out[name] = (tbl, cols)
    return out


def _declared_indexes() -> dict[str, tuple[str, tuple[str, ...]]]:
    from vgac.db import Base

    return {ix.name: (t.name, tuple(c.name for c in ix.columns)) for t in Base.metadata.sorted_tables for ix in t.indexes}


def _all_rows(engine) -> dict[str, list]:
    with engine.connect() as conn:
        return {t: [tuple(r) for r in conn.execute(text(f"SELECT * FROM {t} ORDER BY id")).fetchall()]
                for t in ("project", "asset", "version", "job")}


def test_every_declared_index_is_put_back_after_it_is_dropped(settings):
    from vgac import db

    engine = db.get_engine()
    declared = _declared_indexes()
    for name, shape in NEW_INDEXES.items():
        assert declared.get(name) == shape, name
    with engine.begin() as conn:
        for name in declared:
            conn.execute(text(f'DROP INDEX "{name}"'))
    assert not (set(declared) & set(_indexes_in(engine)))
    db.init_db()
    have = _indexes_in(engine)
    for name, shape in declared.items():
        assert have.get(name) == shape, name


def test_library_from_before_the_columns_gets_them_and_their_indexes(settings):
    from vgac import db

    engine = db.get_engine()
    with engine.begin() as conn:
        for name in ("ix_asset_base_asset_id", "ix_asset_folder_id"):
            conn.execute(text(f"DROP INDEX {name}"))
        conn.execute(text("ALTER TABLE asset DROP COLUMN base_asset_id"))
        conn.execute(text("ALTER TABLE asset DROP COLUMN folder_id"))
    db.init_db()
    with engine.connect() as conn:
        cols = {row[1] for row in conn.execute(text("PRAGMA table_info(asset)")).fetchall()}
    assert {"base_asset_id", "folder_id"} <= cols
    have = _indexes_in(engine)
    assert have["ix_asset_base_asset_id"] == ("asset", ("base_asset_id",))
    assert have["ix_asset_folder_id"] == ("asset", ("folder_id",))


def test_init_db_twice_adds_no_index_and_changes_no_row(settings):
    from vgac import db

    Session = session_factory()
    with Session() as s:
        p = Project(name="twice")
        s.add(p)
        s.commit()
        a = Asset(project_id=p.id, name="n", category="prop_rigid", style_preset="painted")
        s.add(a)
        s.commit()
        s.add(Version(asset_id=a.id, stage="concept", status="done"))
        s.commit()
    engine = db.get_engine()
    indexes = _indexes_in(engine)
    rows = _all_rows(engine)
    db.init_db()
    db.init_db()
    assert set(NEW_INDEXES) <= set(indexes)
    assert _indexes_in(engine) == indexes
    assert _all_rows(engine) == rows


def test_same_rows_in_the_same_order_with_and_without_the_new_indexes(settings):
    from vgac import db

    Session = session_factory()
    stamp = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)
    with Session() as s:
        p = Project(name="order")
        s.add(p)
        s.commit()
        assets = [Asset(project_id=p.id, name=f"a{i}", category="prop_rigid", style_preset="painted") for i in range(3)]
        s.add_all(assets)
        s.commit()
        # Ties on created_at on purpose: a plan that changes the scan order would show here.
        for a in assets:
            first = Version(asset_id=a.id, stage="concept", status="done", selected=True, created_at=stamp)
            s.add(first)
            s.flush()
            s.add(Version(asset_id=a.id, stage="concept", status="done", parent_version_id=first.id, created_at=stamp))
            s.add(Version(asset_id=a.id, stage="turnaround", status="done", created_at=stamp))
            s.add(Version(asset_id=a.id, stage="mesh", status="rejected", created_at=stamp))
        s.commit()
        ids = [a.id for a in assets]
        parent_ids = list(s.scalars(select(Version.id).where(Version.parent_version_id.is_not(None))))
        parent = s.scalars(select(Version.parent_version_id).where(Version.parent_version_id.is_not(None))).first()

    queries = {
        "versions of asset, no order": [select(Version.id).where(Version.asset_id == i) for i in ids],
        "versions of asset and stage": [select(Version.id).where(Version.asset_id == i, Version.stage == "concept") for i in ids],
        "versions of asset by created": [select(Version.id).where(Version.asset_id == i).order_by(Version.created_at) for i in ids],
        "selected in assets": [select(Version.id).where(Version.asset_id.in_(ids), Version.selected.is_(True))],
        "children of a version": [select(Version.id).where(Version.parent_version_id == parent)],
    }

    def run() -> dict[str, list]:
        out: dict[str, list] = {}
        with Session() as s:
            for name, stmts in queries.items():
                out[name] = [list(s.scalars(stmt)) for stmt in stmts]
            for i in ids:
                out[f"Asset.versions of {i}"] = [v.id for v in s.get(Asset, i).versions]
        return out

    engine = db.get_engine()
    assert parent_ids  # the parent link exists in the data
    with engine.begin() as conn:
        for name in NEW_INDEXES:
            conn.execute(text(f'DROP INDEX IF EXISTS "{name}"'))
    without = run()
    db.init_db()
    assert set(NEW_INDEXES) <= set(_indexes_in(engine))
    assert run() == without


def test_round_trip_project_asset_version_job(settings):
    Session = session_factory()
    with Session() as db:
        p = Project(name="p1", platform_target="pc_mid")
        p.style_lock = {"prompt_block": "painted", "model": "zturbo", "loras": [], "palette": ["#fff"], "negative": ""}
        db.add(p)
        db.commit()
        a = Asset(project_id=p.id, name="knight", category="humanoid", style_preset="painted", platform_target="pc_mid", prompt="a knight")
        a.parts = [{"name": "shield", "kind": "separate"}]
        db.add(a)
        db.commit()
        v = Version(asset_id=a.id, stage="concept", status="queued")
        v.params = {"seed": 7}
        db.add(v)
        db.commit()
        v2 = Version(asset_id=a.id, stage="concept", parent_version_id=v.id, status="done", selected=True)
        v2.files = {"image": "projects/x/image.png"}
        v2.metrics = {"seed": 8, "checks": []}
        db.add(v2)
        db.flush()
        j = Job(instance="b", kind="concept.run", asset_id=a.id, version_id=v2.id)
        j.payload = {"version_id": v2.id}
        db.add(j)
        db.commit()
        ids = (p.id, a.id, v.id, v2.id, j.id)

    with Session() as db:
        p = db.get(Project, ids[0])
        assert p.style_lock["palette"] == ["#fff"]
        d = project_to_dict(p)
        assert d["created_at"].endswith("Z") and len(d["id"]) == 36
        a = db.get(Asset, ids[1])
        ad = asset_to_dict(a)
        assert ad["parts"] == [{"name": "shield", "kind": "separate"}]
        assert [x["id"] for x in ad["stages"]["concept"]] == [ids[2], ids[3]]
        assert ad["selected"] == {"concept": ids[3]}
        assert set(ad["stages"]) == {"concept", "turnaround", "mesh", "prep", "rig", "export"}
        v2 = db.get(Version, ids[3])
        vd = version_to_dict(v2)
        assert vd["parent_version_id"] == ids[2] and vd["files"]["image"].endswith("image.png") and vd["selected"] is True
        j = db.get(Job, ids[4])
        jd = job_to_dict(j)
        assert jd["status"] == "queued" and jd["progress"] == 0.0 and jd["version_id"] == ids[3]
        assert set(jd) == {"id", "instance", "kind", "asset_id", "version_id", "status", "progress", "message", "created_at", "started_at", "finished_at", "error", "result"}
        assert jd["result"] is None  # only a job that makes no version (style from a picture) has one


def test_cascade_delete_and_library_paths(settings):
    Session = session_factory()
    with Session() as db:
        p = Project(name="p")
        db.add(p)
        db.commit()
        a = Asset(project_id=p.id, name="n", category="prop_rigid", style_preset="painted")
        db.add(a)
        db.commit()
        v = Version(asset_id=a.id, stage="mesh")
        db.add(v)
        db.commit()
        d = library.version_dir(a, v, settings)
        assert d.is_dir()
        assert d.relative_to(settings.library_path).as_posix() == f"projects/{p.id}/assets/{a.id}/mesh/{v.id}"
        f = d / "model.glb"
        f.write_bytes(b"glb")
        rel = library.register_file(v, "glb", f, settings)
        assert rel == f"projects/{p.id}/assets/{a.id}/mesh/{v.id}/model.glb"
        assert library.version_file(v, "glb", settings) == f.resolve()
        db.commit()
        db.delete(p)
        db.commit()
        assert db.get(Asset, a.id) is None and db.get(Version, v.id) is None


def test_index_build_does_not_fail_when_another_process_holds_the_write_lock(settings):
    import sqlite3

    from vgac import db

    engine = db.get_engine()
    with engine.begin() as conn:
        conn.execute(text('DROP INDEX "ix_version_asset_stage"'))
    holder = sqlite3.connect(str(settings.db_path), isolation_level=None, timeout=0)
    holder.execute("BEGIN IMMEDIATE")
    try:
        db._ensure_indexes(engine)  # must return: the start goes on and the index comes at the next start
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert "ix_version_asset_stage" not in _indexes_in(engine)
    db._ensure_indexes(engine)
    assert _indexes_in(engine)["ix_version_asset_stage"] == ("version", ("asset_id", "stage"))
