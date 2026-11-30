"""A size written about a part, a held item or another object does not size the whole asset. The table of invented
sentences (tests/data/size_sentences.json) is shared with the frontend's copy of the rule (frontend/tests)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from vgac import reference
from vgac.stages import prep

ROWS = json.loads((Path(__file__).parent / "data" / "size_sentences.json").read_text(encoding="utf-8"))["rows"]


@pytest.mark.parametrize("row", ROWS, ids=[r["text"] for r in ROWS])
def test_the_size_a_description_gives(row):
    found = reference.parse_size(row["text"], reference.size_spec(row["category"])["default"])
    assert (None if found is None else [found["size_m"], found["axis"], found["word"]]) == row["parse"]
    size = prep.resolve_size(row["category"], {}, row["text"])
    assert [size["size_m"], size["size_source"]] == row["size"]
