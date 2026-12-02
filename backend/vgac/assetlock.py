"""The one lock that queueing a job and deleting an asset both take, so a delete never lands between "nothing is
running" and a new step being queued for the same asset (PL-290)."""

from __future__ import annotations

import threading

from sqlalchemy.orm import Session

from .db import Asset

lock = threading.RLock()


def asset_exists(db: Session, asset_id: str | None) -> bool:
    """True for no asset at all (a job that belongs to none) and for an asset that is still there."""
    return asset_id is None or db.get(Asset, asset_id) is not None
