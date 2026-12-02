"""The bug report text (report.py): the fields it carries, and that the home folder, the user name and
key-like lines never reach it."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

from vgac import hardware_setup, report
from test_gpus import client, fake_execute  # noqa: F401  (the app client fixture)


def _fake_hardware(monkeypatch):
    card = SimpleNamespace(name="NVIDIA GeForce RTX 3060", gb=12.0)
    hw = hardware_setup.Hardware(cards=[card], ram_total_gb=32.0, ram_free_gb=10.5)
    monkeypatch.setattr(report.hardware_setup, "read_hardware", lambda: hw)


def _write_log(project: Path, lines: list[str]) -> None:
    logs = project / "runtime" / "logs"
    logs.mkdir(parents=True)
    (logs / "backend.log").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_general_report_has_the_machine_fields(tmp_path, monkeypatch):
    _fake_hardware(monkeypatch)
    out = report.build(None, project=tmp_path)
    text = out["text"]
    for field in ("VGAC bug report", "App version:", "Git commit:", "Git branch:", "Windows:", "Graphics cards:",
                  "NVIDIA GeForce RTX 3060, 12.0 GB", "Computer memory: 32.0 GB (10.5 GB free)"):
        assert field in text
    assert "Failed job" not in text
    assert out["lines_removed"] == 0


def test_failed_job_report_has_the_job_and_the_log_tail(tmp_path, monkeypatch):
    _fake_hardware(monkeypatch)
    _write_log(tmp_path, [f"line {i}" for i in range(250)])
    job = {"kind": "shape.run", "instance": "a", "status": "error", "message": "Shape failed", "error": "ValueError: bad mesh"}
    text = report.build(job, project=tmp_path)["text"]
    assert "Kind: shape.run" in text
    assert "Error: ValueError: bad mesh" in text
    lines = text.splitlines()
    assert "line 249" in lines and "line 50" in lines
    assert "line 49" not in lines  # only the last 200 lines go in


def test_home_folder_and_user_name_are_replaced(tmp_path, monkeypatch):
    _fake_hardware(monkeypatch)
    home = str(Path.home())
    user = os.environ.get("USERNAME") or Path.home().name
    _write_log(tmp_path, [f"opened {home}\\VGAC\\library.db", f"{home}/data/x.png", f"user {user} started"])
    job = {"kind": "k", "instance": "a", "status": "error", "message": "", "error": home}
    text = report.build(job, project=tmp_path)["text"]
    assert home not in text
    assert home.replace("\\", "/") not in text
    assert "<home>" in text
    assert "<user>" in text


def test_key_like_lines_are_dropped(tmp_path, monkeypatch):
    _fake_hardware(monkeypatch)
    _write_log(tmp_path, ["api_key=abcdef1234", "Authorization: Bearer xyz", "token: secret-value", "sk-abcdefghijkl", "fine line"])
    out = report.build(None, project=tmp_path)
    assert out["lines_removed"] == 0  # the general report has no log part
    job = {"kind": "k", "instance": "a", "status": "error", "message": "", "error": ""}
    out = report.build(job, project=tmp_path)
    text = out["text"]
    assert "abcdef1234" not in text and "secret-value" not in text
    assert "sk-abcdefghijkl" not in text
    assert "Authorization" not in text
    assert "fine line" in text
    assert out["lines_removed"] == 4


def test_scrub_counts_removed_lines():
    text, dropped = report.scrub("ok\napi_key = 123\nmore\n")
    assert dropped == 1
    assert "api_key" not in text
    assert text.count(report.REMOVED) == 1


def test_missing_log_is_said_in_plain_words(tmp_path, monkeypatch):
    _fake_hardware(monkeypatch)
    job = {"kind": "k", "instance": "a", "status": "error", "message": "", "error": "x"}
    text = report.build(job, project=tmp_path)["text"]
    assert "no backend log" in text


def test_report_endpoint_answers_and_404s_an_unknown_job(client, monkeypatch):
    _fake_hardware(monkeypatch)
    r = client.get("/api/report")
    assert r.status_code == 200 and "VGAC bug report" in r.json()["text"]
    assert client.get("/api/report", params={"job_id": "no-such-job"}).status_code == 404


def test_log_tail_is_the_last_lines_read_from_the_end(tmp_path, monkeypatch):
    # A small block and a short tail, so the read crosses block boundaries inside multi-byte characters.
    monkeypatch.setattr(report, "LOG_LINES", 5)
    monkeypatch.setattr(report, "LOG_BLOCK", 7)
    lines = [f"line {n} \u00e9\u00e8 end" for n in range(60)]
    _write_log(tmp_path, lines)
    assert report._log_tail(tmp_path) == lines[-5:]


def test_log_tail_does_not_read_the_whole_log(tmp_path, monkeypatch):
    _write_log(tmp_path, [f"entry {n} " + "x" * 300 for n in range(5000)])  # about 1.5 MB

    def whole(self, *a, **kw):
        raise AssertionError("the whole log was read")

    monkeypatch.setattr(report.Path, "read_text", whole)
    tail = report._log_tail(tmp_path)
    assert len(tail) == report.LOG_LINES
    assert tail[-1].startswith("entry 4999 ")
    assert tail[0].startswith("entry 4800 ")
