"""SQLAlchemy models and SQLite session factory.

Tables: project, asset, version, job, matching docs/API.md. Ids are uuid4 strings. JSON-valued
fields are stored as text columns with dict accessors. Schema management is create_all plus a forward-only
column migration (_ADDED_COLUMNS): new nullable columns are added with ALTER TABLE at startup. Indexes the models
declare are created at startup where missing (_ensure_indexes), since create_all skips tables that already exist.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Iterator

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, String, Text, create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, object_session, relationship, sessionmaker

from . import skinmetal
from .config import get_settings
from .reference import STAGE_ORDER as STAGES  # the one stage tuple (docs/CODE-AUDIT.md D2)

logger = logging.getLogger(__name__)
VERSION_STATUSES = ("queued", "running", "done", "error", "rejected")
JOB_STATUSES = ("queued", "running", "done", "error", "cancelled")
INSTANCES = ("a", "b", "host")


def utcnow() -> datetime:
    """The one clock. Serialise with _iso(), which writes UTC with a "Z" suffix (docs/CODE-AUDIT.md D5)."""
    return datetime.now(timezone.utc)


def new_id() -> str:
    return str(uuid.uuid4())


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _loads(text: str | None, default: Any) -> Any:
    if not text:
        return default
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return default


class Base(DeclarativeBase):
    pass


UNITY_SETTINGS_DEFAULTS: dict[str, Any] = {"folder": "VGAC", "by_type": False, "by_folder": False, "preview_scene": True,
                                           "import_format": "fbx"}


class Project(Base):
    __tablename__ = "project"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    style_lock_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    platform_target: Mapped[str] = mapped_column(String(50), nullable=False, default="pc_mid")
    unity_project_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Where and how assets land in that Unity project (stages/export.py unity_folder); None is the defaults.
    unity_settings_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    assets: Mapped[list["Asset"]] = relationship(back_populates="project", cascade="all, delete-orphan")
    folders: Mapped[list["ProjectFolder"]] = relationship(back_populates="project", cascade="all, delete-orphan",
                                                         order_by="ProjectFolder.created_at")

    @property
    def style_lock(self) -> dict[str, Any]:
        return _loads(self.style_lock_json, {})

    @style_lock.setter
    def style_lock(self, value: dict[str, Any]) -> None:
        self.style_lock_json = _dumps(value or {})

    @property
    def unity_settings(self) -> dict[str, Any]:
        return {**UNITY_SETTINGS_DEFAULTS, **_loads(self.unity_settings_json, {})}

    @unity_settings.setter
    def unity_settings(self, value: dict[str, Any] | None) -> None:
        self.unity_settings_json = _dumps(value) if value else None


class ProjectFolder(Base):
    """A folder the person made inside a project (PL-195). Folders are one level deep; an asset is in at most one."""
    __tablename__ = "project_folder"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    project_id: Mapped[str] = mapped_column(ForeignKey("project.id"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(60), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    project: Mapped[Project] = relationship(back_populates="folders")


class Asset(Base):
    __tablename__ = "asset"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    project_id: Mapped[str] = mapped_column(ForeignKey("project.id"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    category: Mapped[str] = mapped_column(String(50), nullable=False, default="humanoid")
    style_preset: Mapped[str] = mapped_column(String(50), nullable=False, default="painted")
    platform_target: Mapped[str] = mapped_column(String(50), nullable=False, default="pc_mid")
    prompt: Mapped[str] = mapped_column(Text, nullable=False, default="")
    parts_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    base_asset_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    variant_change: Mapped[str | None] = mapped_column(Text, nullable=True)
    concept_model: Mapped[str | None] = mapped_column(String(50), nullable=True)
    autopilot_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Items (vgac/items.py). On an item: what it is and whose it is ({type, label, kind, phrase, character_id}). On a
    # character: the items set aside from its description and what is attached where ({choice, set_aside, attachments}).
    held_item_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    equipment_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Hair from the library (vgac/hairlib.py): {source: "library"|"model", pick, picked_at, changed_by}. None is today's hair.
    hair_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    # "The face matters" (on unless turned off): off skips the face detail pass in step 4 and hides the face advice, for
    # a character whose face is hidden or too simple to gain from it (a hood with glowing eyes, a mask, a robot).
    face_matters: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    # "Make it move" (the rig step, pipeline.skipped_stages): False skips it, so autopilot and export go from Clean up to
    # Hand off. Set at setup from the category (off for a solid object or a building); existing assets are on.
    make_it_move: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    # "Build views" (reference.BUILD_VIEWS_OPTIONS): "all_sides" (default / NULL), "front_back" (step 2 draws front + back
    # only), or "single" (step 2 skipped; step 3 builds directly from the step 1 picture).
    build_views: Mapped[str | None] = mapped_column(String(20), nullable=True)
    # Hover: the settings from the setup form (declared_parts.HOVER_OFF), NULL = off. The rig step's own settings (the
    # version's parts file) win over these.
    hover_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    # "How big is it?" (asset_size.py): the person's answer; NULL = not answered, step 4 reads the description.
    size_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    # "How does it move?" for a vehicle (declared_parts.MOVEMENTS), NULL = not answered.
    movement_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    # What the person asked of the step 1 drawing made from their one picture (partial.clean: shows, drawing, what,
    # details, choices), from the drawing whose answers were applied last. NULL is today's route.
    build_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    # What the character is made of, the person's own answer from the two tick boxes on step 1 (never a rewrite of the
    # description): wears_armour = "wears metal armour", body_is_metal = "its body is metal (a robot, a statue)". None = never
    # answered: the clean-up then reads the description (skinmetal.armoured / metal_body). True or False wins over the
    # description either way. asset_to_dict shows the answer in force.
    wears_armour: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    body_is_metal: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    # "Show on the project tile" (the asset card's tick box): False keeps this asset's picture off the project's cover on
    # the Projects page. None (never changed) shows it.
    show_on_project: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    # Soft motion baked in at the end of step 5 (vgac/softgate.py): False turns it off; None (never changed) is on.
    soft_motion: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    # The project folder this asset is in (PL-195); None is no folder. Deleting the folder sets it back to None.
    folder_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    # The name of this asset's export folder and files (stages/export.py), fixed at its first Hand off so that a rename
    # never changes it. NULL: not handed off yet, or last handed off before the column existed.
    export_name: Mapped[str | None] = mapped_column(String(40), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    project: Mapped[Project] = relationship(back_populates="assets")
    versions: Mapped[list["Version"]] = relationship(
        back_populates="asset", cascade="all, delete-orphan", order_by="Version.created_at"
    )

    @property
    def armour_in_force(self) -> bool:
        return self.wears_armour if self.wears_armour is not None else skinmetal.armoured(self.prompt)

    @property
    def metal_in_force(self) -> bool:
        return self.body_is_metal if self.body_is_metal is not None else skinmetal.metal_body(self.prompt)

    @property
    def autopilot(self) -> dict[str, Any] | None:
        return _loads(self.autopilot_json, None) if self.autopilot_json else None

    @autopilot.setter
    def autopilot(self, value: dict[str, Any] | None) -> None:
        self.autopilot_json = _dumps(value) if value is not None else None

    @property
    def held_item(self) -> dict[str, Any] | None:
        return _loads(self.held_item_json, None) if self.held_item_json else None

    @held_item.setter
    def held_item(self, value: dict[str, Any] | None) -> None:
        self.held_item_json = _dumps(value) if value is not None else None

    @property
    def equipment(self) -> dict[str, Any] | None:
        return _loads(self.equipment_json, None) if self.equipment_json else None

    @equipment.setter
    def equipment(self, value: dict[str, Any] | None) -> None:
        self.equipment_json = _dumps(value) if value is not None else None

    @property
    def hover(self) -> dict[str, float | bool] | None:
        """The Hover settings from setup (declared_parts.HOVER_OFF), None when off."""
        return _loads(self.hover_json, None) if self.hover_json else None

    @hover.setter
    def hover(self, value: dict[str, float | bool] | None) -> None:
        self.hover_json = _dumps(value) if value is not None else None

    @property
    def size(self) -> dict[str, Any] | None:
        return _loads(self.size_json, None) if self.size_json else None

    @size.setter
    def size(self, value: dict[str, Any] | None) -> None:
        self.size_json = _dumps(value) if value else None

    @property
    def movement(self) -> list[str] | None:
        """The answer to "How does it move?" (declared_parts.MOVEMENTS), None when not answered."""
        return _loads(self.movement_json, None) if self.movement_json else None

    @movement.setter
    def movement(self, value: list[str] | None) -> None:
        self.movement_json = _dumps(value) if value else None

    @property
    def build(self) -> dict[str, Any] | None:
        """What the person asked of the drawing made from their one picture (partial.clean), None for today's route."""
        return _loads(self.build_json, None) if self.build_json else None

    @build.setter
    def build(self, value: dict[str, Any] | None) -> None:
        self.build_json = _dumps(value) if value else None

    @property
    def hair(self) -> dict[str, Any] | None:
        return _loads(self.hair_json, None) if self.hair_json else None

    @hair.setter
    def hair(self, value: dict[str, Any] | None) -> None:
        self.hair_json = _dumps(value) if value is not None else None

    @property
    def parts(self) -> list[dict[str, str]]:
        """The declared parts: [{name, kind}] (declared_parts.py). Rows in the old label form read as none."""
        from . import declared_parts

        return declared_parts.read_stored(_loads(self.parts_json, []))

    @parts.setter
    def parts(self, value: list[dict[str, str]]) -> None:
        from . import declared_parts

        # with the mark of a category default, which step 1 does not draw
        self.parts_json = _dumps(declared_parts.read_stored(value or []))


class Version(Base):
    __tablename__ = "version"
    __table_args__ = (
        Index("ix_version_asset_created", "asset_id", "created_at"),
        Index("ix_version_asset_stage", "asset_id", "stage"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    asset_id: Mapped[str] = mapped_column(ForeignKey("asset.id"), nullable=False, index=True)
    stage: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    parent_version_id: Mapped[str | None] = mapped_column(ForeignKey("version.id"), nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="queued")
    params_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    files_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    metrics_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    # What the step worked out (redo.py); NULL for a version made before params held only what the person set.
    resolved_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    job_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    selected: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    asset: Mapped[Asset] = relationship(back_populates="versions")
    parent: Mapped["Version | None"] = relationship(remote_side=[id])

    @property
    def params(self) -> dict[str, Any]:
        return _loads(self.params_json, {})

    @params.setter
    def params(self, value: dict[str, Any]) -> None:
        self.params_json = _dumps(value or {})

    @property
    def files(self) -> dict[str, str]:
        return _loads(self.files_json, {})

    @files.setter
    def files(self, value: dict[str, str]) -> None:
        self.files_json = _dumps(value or {})

    @property
    def metrics(self) -> dict[str, Any]:
        return _loads(self.metrics_json, {})

    @metrics.setter
    def metrics(self, value: dict[str, Any]) -> None:
        self.metrics_json = _dumps(value or {})

    @property
    def resolved(self) -> dict[str, Any] | None:
        return None if self.resolved_json is None else _loads(self.resolved_json, {})

    @resolved.setter
    def resolved(self, value: dict[str, Any] | None) -> None:
        self.resolved_json = None if value is None else _dumps(value)


class Job(Base):
    __tablename__ = "job"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    instance: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    kind: Mapped[str] = mapped_column(String(50), nullable=False)
    asset_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    version_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="queued", index=True)
    progress: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    message: Mapped[str] = mapped_column(Text, nullable=False, default="")
    payload_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    # What a job that makes no version hands back (the style description from a picture), as JSON.
    result_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    @property
    def payload(self) -> dict[str, Any]:
        return _loads(self.payload_json, {})

    @payload.setter
    def payload(self, value: dict[str, Any]) -> None:
        self.payload_json = _dumps(value or {})

    @property
    def result(self) -> dict[str, Any] | None:
        return _loads(self.result_json, None) if self.result_json else None

    @result.setter
    def result(self, value: dict[str, Any] | None) -> None:
        self.result_json = _dumps(value) if value is not None else None


_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None


def get_engine() -> Engine:
    global _engine, _SessionLocal
    if _engine is None:
        settings = get_settings()
        settings.db_path.parent.mkdir(parents=True, exist_ok=True)
        url = "sqlite:///" + settings.db_path.as_posix()
        _engine = create_engine(url, connect_args={"check_same_thread": False})

        @event.listens_for(_engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

        _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False)
    return _engine


def reset_engine() -> None:
    """Dispose the engine so the next call rebuilds it from current settings (tests)."""
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionLocal = None


def init_db() -> None:
    engine = get_engine()
    Base.metadata.create_all(engine)
    _ensure_columns(engine)
    _ensure_indexes(engine)
    migrate_looks(engine)
    unkeep_stopped_and_failed(engine)


def unkeep_stopped_and_failed(engine) -> int:
    """A stopped or failed version is not kept (WP-02). Rows stopped before that change still say kept, which showed
    "stopped" and "kept" on one version and made step 1 and step 2 disagree about what to do next (UX-06). Idempotent.
    Returns how many rows changed."""
    from sqlalchemy import text
    with engine.begin() as conn:
        res = conn.execute(text("UPDATE version SET selected = 0 WHERE selected = 1 AND "
                                "status IN ('rejected', 'error')"))
        return int(res.rowcount or 0)


_ADDED_COLUMNS = {"project": {"unity_project_path": "TEXT", "unity_settings_json": "TEXT"}, "asset": {"base_asset_id": "VARCHAR(36)", "variant_change": "TEXT", "concept_model": "VARCHAR(50)", "autopilot_json": "TEXT",
                                                                                          "held_item_json": "TEXT", "equipment_json": "TEXT", "hair_json": "TEXT", "face_matters": "BOOLEAN",
                                                                                          "make_it_move": "BOOLEAN NOT NULL DEFAULT 1", "hover_json": "TEXT", "movement_json": "TEXT", "build_json": "TEXT", "size_json": "TEXT",
                                                                                          "wears_armour": "BOOLEAN", "body_is_metal": "BOOLEAN", "show_on_project": "BOOLEAN",
                                                                                          "folder_id": "VARCHAR(36)", "export_name": "VARCHAR(40)", "build_views": "VARCHAR(20)", "soft_motion": "BOOLEAN"},
                  "job": {"result_json": "TEXT"}, "version": {"resolved_json": "TEXT"}}


# One list of looks (UI-01): the old look ids a project's style lock carried now name the style they were paired with, so a
# look and a style are one id. Old style ids stay as they are.
LOOK_ID_MIGRATION = {"painted_fantasy": "painted", "clean_cartoon": "cel", "realistic": "realistic_pbr", "clay_toy": "clay"}


def migrate_looks(engine) -> int:
    """Map old look ids to the merged ids on projects, and unknown asset styles to the project's look. Idempotent. Copies
    the database file next to itself first when anything has to change. Returns how many rows changed."""
    import shutil

    from sqlalchemy import text

    from . import reference

    known = {s["id"] for s in reference.styles()}
    changed = 0
    with engine.begin() as conn:
        projects = conn.execute(text("SELECT id, style_lock_json FROM project")).fetchall()
        plan_projects: list[tuple[str, str]] = []
        look_of: dict[str, str] = {}
        for pid, raw in projects:
            lock = _loads(raw, {})
            preset = lock.get("preset")
            new = LOOK_ID_MIGRATION.get(preset, preset)
            if new and new not in known:
                new = None  # a look that no longer exists: the lock keeps its own fields and says what it is based on
                lock["based_on"] = lock.get("based_on") if lock.get("based_on") in known else "painted"
            if new != preset:
                lock["preset"] = new
                plan_projects.append((pid, _dumps(lock)))
            look_of[pid] = new or (lock.get("based_on") if lock.get("based_on") in known else "painted")
        assets = conn.execute(text("SELECT id, project_id, style_preset FROM asset")).fetchall()
        plan_assets = [(aid, look_of.get(pid) or "painted") for aid, pid, sp in assets if sp not in known]
        if plan_projects or plan_assets:
            path = get_settings().db_path
            if path.is_file():
                # never over an earlier copy: a later look removal (Pixel art) adds its own, dated
                copy = path.with_name(path.name + ".before-looks-merge")
                if copy.exists():
                    copy = path.with_name(f"{path.name}.before-looks-merge-{datetime.now().strftime('%Y%m%d-%H%M%S')}")
                shutil.copy2(path, copy)
            for pid, raw in plan_projects:
                conn.execute(text("UPDATE project SET style_lock_json = :j WHERE id = :i"), {"j": raw, "i": pid})
            for aid, sp in plan_assets:
                conn.execute(text("UPDATE asset SET style_preset = :s WHERE id = :i"), {"s": sp, "i": aid})
            changed = len(plan_projects) + len(plan_assets)
    return changed


def _ensure_columns(engine) -> None:
    """Tiny forward-only migration for columns added after create_all shipped (SQLite ALTER TABLE ADD COLUMN)."""
    from sqlalchemy import text
    with engine.begin() as conn:
        for table, cols in _ADDED_COLUMNS.items():
            existing = {row[1] for row in conn.execute(text(f"PRAGMA table_info({table})")).fetchall()}
            for col, ddl in cols.items():
                if col not in existing:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}"))


def _ensure_indexes(engine) -> None:
    """Create every index the models declare that the database lacks. create_all adds an index only to a table it
    creates, so an index on a column added later, or on a table that already existed, would never be made on an older
    library. Runs after _ensure_columns, so the columns are there; IF NOT EXISTS keeps it repeatable."""
    from sqlalchemy.exc import OperationalError
    from sqlalchemy.schema import CreateIndex

    # IF NOT EXISTS on an index that is there takes no write lock, so a normal start never waits on a writer. A
    # missing index needs one; when another process holds the lock the start goes on and the index is built at the
    # next start (all of them in one transaction, so a failed attempt leaves none half made).
    try:
        with engine.begin() as conn:
            for table in Base.metadata.sorted_tables:
                for ix in table.indexes:
                    conn.execute(CreateIndex(ix, if_not_exists=True))
    except OperationalError as exc:
        if "locked" not in str(exc).lower():
            raise
        logger.warning("Index build skipped, the database is busy: %s", exc)


def session_factory() -> sessionmaker[Session]:
    get_engine()
    assert _SessionLocal is not None
    return _SessionLocal


def get_session() -> Iterator[Session]:
    """FastAPI dependency: one session per request."""
    db = session_factory()()
    try:
        yield db
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Serialisation to the API shapes
# ---------------------------------------------------------------------------


def _iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def project_to_dict(p: Project) -> dict[str, Any]:
    return {
        "id": p.id,
        "name": p.name,
        "created_at": _iso(p.created_at),
        "style_lock": p.style_lock,
        "platform_target": p.platform_target,
        "unity_project_path": p.unity_project_path,
        "unity_settings": p.unity_settings,
    }


# A version the person stopped (Stop button, or cancel in the job log) is "rejected" with this error. It can be
# resumed: the same job goes back in the queue with the same settings. Setting it aside changes the error.
STOPPED_ERROR = "cancelled"
SET_ASIDE_ERROR = "stopped and set aside"
# A rejected version (stopped, set aside, replaced or turned down) or a failed one is never the kept version (WP-02).
UNKEPT_STATUSES = ("rejected", "error")


def is_stopped(v: "Version") -> bool:
    return v.status == "rejected" and v.error == STOPPED_ERROR


def _with_fix_notes(metrics: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
    """The version's metrics with each failed check saying what a person can do about it (fixnotes), also for versions
    stored before that existed. Never raises: a note is a courtesy."""
    try:
        from . import check_tiers, fixnotes, guidance
        return check_tiers.annotate_metrics(fixnotes.after_fix_notes(fixnotes.annotate_checks(guidance.refresh_check_wording(metrics)), params))
    except Exception:  # noqa: BLE001
        return metrics


def _making_times(v: Version) -> tuple[str | None, str | None]:
    """When the job that made this version started and finished (None when unknown: no job, or detached from a session)."""
    if not v.job_id:
        return None, None
    session = object_session(v)
    job = session.get(Job, v.job_id) if session is not None else None
    if job is None:
        return None, None
    return _iso(job.started_at), _iso(job.finished_at)


def version_to_dict(v: Version) -> dict[str, Any]:
    started_at, finished_at = _making_times(v)
    return {
        "stopped": is_stopped(v),
        "id": v.id,
        "asset_id": v.asset_id,
        "stage": v.stage,
        "parent_version_id": v.parent_version_id,
        "status": v.status,
        "params": v.params,
        "resolved": v.resolved,
        "files": v.files,
        "metrics": _with_fix_notes(v.metrics, v.params),
        "job_id": v.job_id,
        "error": v.error,
        "created_at": _iso(v.created_at),
        "started_at": started_at,
        "finished_at": finished_at,
        "selected": bool(v.selected) and v.status not in UNKEPT_STATUSES,
    }


def asset_to_dict(a: Asset, with_stages: bool = True) -> dict[str, Any]:
    from . import declared_parts

    out: dict[str, Any] = {
        "id": a.id,
        "project_id": a.project_id,
        "name": a.name,
        "category": a.category,
        "style_preset": a.style_preset,
        "platform_target": a.platform_target,
        "prompt": a.prompt,
        "parts": a.parts,
        "base_asset_id": a.base_asset_id,
        "variant_change": a.variant_change,
        "concept_model": a.concept_model,
        "autopilot": a.autopilot,
        "held_item": a.held_item,
        "equipment": a.equipment,
        "hair": a.hair,
        "face_matters": a.face_matters is not False,
        "make_it_move": bool(a.make_it_move),
        "build_views": a.build_views or "all_sides",
        "hover": a.hover,
        "size": a.size,
        # The answer, else what the name and description say; movement_set says which.
        "movement": declared_parts.movement_in_force(a.category, a.movement, a.name, a.prompt),
        "movement_set": a.movement is not None,
        "build": a.build,
        "show_on_project": a.show_on_project is not False,
        "folder_id": a.folder_id,
        # The answer in force (the person's tick, else what the description says); wears_armour_set / body_is_metal_set
        # say whether the person has answered, so the card can tell "you said" from "the app read your description".
        "wears_armour": a.armour_in_force,
        "body_is_metal": a.metal_in_force,
        "wears_armour_set": a.wears_armour is not None,
        "body_is_metal_set": a.body_is_metal is not None,
        "created_at": _iso(a.created_at),
        "selected": {},
        "stages": {s: [] for s in STAGES},
    }
    if with_stages:
        for v in sorted(a.versions, key=lambda x: (x.created_at, x.id)):
            out["stages"].setdefault(v.stage, []).append(version_to_dict(v))
            if v.selected and v.status not in UNKEPT_STATUSES:
                out["selected"][v.stage] = v.id
    return out


def job_to_dict(j: Job) -> dict[str, Any]:
    return {
        "id": j.id,
        "instance": j.instance,
        "kind": j.kind,
        "asset_id": j.asset_id,
        "version_id": j.version_id,
        "status": j.status,
        "progress": float(j.progress or 0.0),
        "message": j.message or "",
        "created_at": _iso(j.created_at),
        "started_at": _iso(j.started_at),
        "finished_at": _iso(j.finished_at),
        "error": j.error,
        "result": j.result,
    }
