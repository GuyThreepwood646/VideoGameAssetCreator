"""setup/Setup-Extras.ps1 asks for the licence sentences the app asks for: those of setup/downloads.json."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
REAL = json.loads((ROOT / "setup" / "downloads.json").read_text(encoding="utf-8-sig"))

PROBE = r"""
param([string]$Script)
. $Script
function Read-Host { param($Prompt) return $script:answer }
function Try-Gate($Key, $Answer) { $script:answer = $Answer; $g = $OptIn["$Key"]; return [bool](Ask-Phrase $g.Notice $g.Phrase 6>$null) }
$out = @{}
foreach ($k in @($OptIn.Keys) + 'unlisted') {
    $p = [string]$OptIn[$k].Phrase
    $out[$k] = @{ phrase = $p; blank = (Try-Gate $k ''); wrong = (Try-Gate $k 'yes'); case = (Try-Gate $k $p.ToUpper()); exact = (Try-Gate $k "$p ") }
}
$out | ConvertTo-Json -Depth 4 -Compress
"""


def probe(tmp_path: Path, catalogue: dict) -> dict:
    ps = shutil.which("powershell")
    if not ps:
        pytest.skip("Windows PowerShell is not here")
    (tmp_path / "setup").mkdir()
    shutil.copy(ROOT / "setup" / "Setup-Extras.ps1", tmp_path / "setup")
    (tmp_path / "setup" / "downloads.json").write_text(json.dumps(catalogue), encoding="utf-8")
    (tmp_path / "probe.ps1").write_text(PROBE, encoding="ascii")
    r = subprocess.run([ps, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(tmp_path / "probe.ps1"),
                        "-Script", str(tmp_path / "setup" / "Setup-Extras.ps1")], capture_output=True, text=True, timeout=90)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_every_gate_of_the_list_asks_for_its_exact_sentence(tmp_path):
    got = probe(tmp_path, REAL)
    used = {v["optin"] for part in ("models", "addons") for v in REAL[part].values() if v.get("optin")}
    assert used and used <= set(got)
    for key, gate in REAL["gates"].items():
        assert got[key] == {"phrase": gate["phrase"], "blank": False, "wrong": False, "case": False, "exact": True}, key


def test_a_gate_without_a_sentence_is_never_accepted(tmp_path):
    got = probe(tmp_path, {"gates": {"empty": {"notice": ["x"], "phrase": ""}}})
    for key in ("empty", "unlisted"):
        assert not any(got[key][a] for a in ("blank", "wrong", "case", "exact")), key
