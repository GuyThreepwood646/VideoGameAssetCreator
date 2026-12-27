"""The per-asset provenance file (provenance.json), written beside manifest.json at export.

It lists every model the asset's steps used, with its version, licence and where it comes from. The models come from
the job records: each stage's metrics.models, walked along the lineage (stages/base.py manifest_provenance). A companion
file (a text encoder, VAE or image encoder that a model loads) is listed when a model it is used_by was used. Finders
(the suggested item finder's own models) are not listed: they run outside the asset's steps.
"""
from __future__ import annotations

import re

from functools import lru_cache
from typing import Any, Iterable

import yaml

from .config import DATA_DIR

PROVENANCE_FILE = "provenance.json"
FIELDS = ("name", "file", "version", "licence", "source", "note")


@lru_cache(maxsize=1)
def _registry() -> dict[str, Any]:
    with open(DATA_DIR / "models.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def companions_for(model_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
    """The companion files (models.yaml `companions`) that a used model loads, by companion id."""
    used = set(model_ids)
    return {cid: c for cid, c in (_registry().get("companions") or {}).items() if used & set(c.get("used_by") or [])}


def _row(mid: str, role: str, job: dict[str, Any], known: dict[str, Any], used_by: list[str] | None = None) -> dict[str, Any]:
    """One entry: what the job record says, with anything it lacks filled from models.yaml."""
    row: dict[str, Any] = {"id": mid, "role": role, "name": job.get("name") or known.get("name") or mid}
    for key in FIELDS:
        if key == "name":
            continue
        value = job.get(key) if job.get(key) not in (None, "") else known.get(key)
        if value not in (None, ""):
            row[key] = value
    row.setdefault("licence", "unknown")
    if used_by:
        row["used_by"] = sorted(used_by)
    return row


def provenance_doc(models: dict[str, dict[str, Any]], asset_name: str, export_name: str) -> dict[str, Any]:
    """The provenance answer for one asset: `models` is manifest_provenance's models (id to job record)."""
    reg = _registry()
    known_models = reg.get("models") or {}
    rows = [_row(mid, "model", job or {}, known_models.get(mid) or {}) for mid, job in sorted(models.items())]
    for cid, c in sorted(companions_for(models).items()):
        rows.append(_row(cid, "companion", {}, c, used_by=[u for u in c.get("used_by") or [] if u in models]))
    licences = sorted({r["licence"] for r in rows})
    return {"asset": asset_name, "export_name": export_name, "models": rows, "licences": licences}


# Licences whose terms put no condition on commercial use of what they make. Anything else (a community, non-commercial,
# research or custom licence, or none stated) is flagged. An allow-list, because matching words such as "nc" against
# free text hit "Licence" and "Tencent" and missed "DINOv3 License". A "(tool)" licence covers a program the person runs
# (Blender, Unity), not a model whose terms reach the output.
_OPEN_LICENCE = re.compile(r"^(apache-2\.0|mit|bsd-[23]-clause|cc0(-1\.0)?|cc-by-4\.0)$")


def licence_is_open(licence: str | None) -> bool:
    """True when every part of `licence` (parts split on ";") is an open licence or a tool's own licence."""
    parts = [x.strip() for x in str(licence or "").split(";") if x.strip()]
    if not parts:
        return False
    return all(_OPEN_LICENCE.match(x.lower()) or x.lower().endswith("(tool)") or _open_code_note(x) for x in parts)


def _open_code_note(part: str) -> bool:
    # "NAF code Apache-2.0": a note about bundled code under an open licence, alongside the model's own licence.
    words = part.lower().split()
    return len(words) >= 2 and "code" in words and bool(_OPEN_LICENCE.match(words[-1]))


def validate_run_policy(model_ids: Iterable[str], *, commercial_only: bool = False) -> dict[str, Any]:
    """Pre-run licence check for a set of model ids (plus their companions from models.yaml).

    Flags any model or companion whose licence contains non-commercial, research-only, gated, or
    unknown terms (anything not on the open-licence list). When ``commercial_only=True``, those entries are placed in ``blocked`` and
    ``ok`` becomes False; otherwise they are returned in ``warnings`` so the user can proceed
    with eyes open.
    """
    reg = _registry()
    known_models = reg.get("models") or {}
    ids = [m for m in dict.fromkeys(str(x).strip() for x in model_ids if str(x).strip())]
    rows = [_row(mid, "model", {}, known_models.get(mid) or {}) for mid in ids]
    for cid, c in sorted(companions_for(ids).items()):
        rows.append(_row(cid, "companion", {}, c, used_by=[u for u in c.get("used_by") or [] if u in ids]))

    warnings: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    for row in rows:
        lic = str(row.get("licence") or "unknown")
        if not licence_is_open(lic):
            entry = {"id": row["id"], "name": row["name"], "role": row["role"], "licence": lic,
                     "reason": f"{row['name']} uses licence '{lic}'"}
            if commercial_only:
                blocked.append(entry)
            else:
                warnings.append(entry)

    licences = sorted({r["licence"] for r in rows})
    return {
        "ok": len(blocked) == 0,
        "commercial_only": commercial_only,
        "models": rows,
        "licences": licences,
        "warnings": warnings,
        "blocked": blocked,
    }
