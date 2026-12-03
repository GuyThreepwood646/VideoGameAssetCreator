"""The notices generator (tools/make_credits.py): the shipped package table holds only what the backend installs, never a
test-only tool, and the JavaScript licence overrides carry their source link."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("make_credits_under_test", ROOT / "tools" / "make_credits.py")
mc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mc)

TEST_TOOLS = {"pytest", "pytest-xdist", "pluggy", "iniconfig", "execnet"}


def _shipped_python_rows(notices: str) -> list[str]:
    head = "## Python packages (backend)"
    body = notices[notices.index(head): notices.index("## JavaScript packages in the frontend build")]
    return [line.split("|")[1].strip() for line in body.splitlines() if line.startswith("| ") and not line.startswith("| Package")]


def test_test_only_packages_are_never_in_the_shipped_table():
    shipped, test_only = mc.python_packages()
    shipped_names = {n.lower() for n, _v, _l in shipped}
    assert not (TEST_TOOLS & shipped_names), TEST_TOOLS & shipped_names
    assert {"pytest", "pytest-xdist"} <= {n.lower() for n, _v, _l in test_only}


def test_generated_notices_list_no_test_tool_as_shipped():
    rows = {r.lower() for r in _shipped_python_rows(mc.render_notices())}
    assert not (TEST_TOOLS & rows), TEST_TOOLS & rows


def test_three_mesh_bvh_licence_comes_from_the_recorded_override():
    source = "https://github.com/gkjohnson/three-mesh-bvh"
    assert mc.JS_LICENCE_OVERRIDES["three-mesh-bvh"] == ("MIT", source)
    assert f"MIT (source: {source}; the lock file states no licence)" in mc.render_notices()
