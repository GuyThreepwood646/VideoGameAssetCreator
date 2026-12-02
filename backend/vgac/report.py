"""The plain-text bug report the Copy report buttons give the person.

build() gathers what a report needs: the app version and git commit and branch, Windows, the graphics cards and
computer memory, and, when a failed job is named, that job's kind, status, message and error with the last lines of
the backend log. Before anything leaves this module the home folder becomes `<home>` and the user name `<user>`, and
any line that looks like a key or token is dropped (its place says so), so the text can be posted in a public issue.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
from pathlib import Path
from typing import Any

from . import __version__, downloader, hardware_setup

LOG_LINES = 200  # the end of the backend log that goes into a report
GIT_SECONDS = 5  # a git answer that takes longer is reported as unknown
# A line with a key word and a value, or a common key prefix, is dropped rather than guessed at.
SECRET = re.compile(r"(?i)(api[_ -]?key|access[_ -]?key|token|secret|password|passwd|authorization|bearer)\s*[:=]|\bsk-[A-Za-z0-9]{10,}|\bhf_[A-Za-z0-9]{10,}")
REMOVED = "[line removed: it looks like a key or token]"


def _git(project: Path, *args: str) -> str:
    try:
        out = subprocess.run(["git", "-C", str(project), *args], capture_output=True, text=True, timeout=GIT_SECONDS, check=False)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    text = out.stdout.strip()
    return text if out.returncode == 0 and text else "unknown"


def scrub(text: str) -> tuple[str, int]:
    """The text with the home folder and user name replaced, and key-like lines dropped. Returns (text, lines dropped)."""
    home = str(Path.home())
    user = os.environ.get("USERNAME") or Path.home().name
    dropped = 0
    kept: list[str] = []
    for line in text.splitlines():
        if SECRET.search(line):
            kept.append(REMOVED)
            dropped += 1
        else:
            kept.append(line)
    out = "\n".join(kept)
    # Longer forms first: the home folder carries the user name in it.
    for form in {home, home.replace("\\", "/"), home.replace("/", "\\")}:
        if form:
            out = out.replace(form, "<home>")
    if user:
        out = re.sub(rf"(?i)(?<![A-Za-z0-9]){re.escape(user)}(?![A-Za-z0-9])", "<user>", out)
    return out, dropped


LOG_BLOCK = 64 * 1024  # bytes read from the end of the log per step until enough lines are in hand


def _log_tail(project: Path) -> list[str]:
    """The last LOG_LINES lines of the backend log, read from the end so a long log is not loaded whole."""
    path = project / "runtime" / "logs" / "backend.log"
    try:
        with path.open("rb") as f:
            pos = f.seek(0, os.SEEK_END)
            data = b""
            while pos > 0 and data.count(b"\n") <= LOG_LINES:
                step = min(LOG_BLOCK, pos)
                pos -= step
                f.seek(pos)
                data = f.read(step) + data
    except OSError:
        return [f"(no backend log at {path.name})"]
    lines = data.decode("utf-8", errors="replace").splitlines()
    if pos > 0:
        lines = lines[1:]  # the first line may begin partway through, so it is dropped
    return lines[-LOG_LINES:]


def build(job: dict[str, Any] | None = None, project: Path | None = None) -> dict[str, Any]:
    """{text, lines_removed}: the report as shown to the person before they copy it. `job` is the job_to_dict() of a
    failed job, or None for the general report."""
    project = project or downloader.project_dir()
    hw = hardware_setup.read_hardware()
    cards = [f"{c.name}, {c.gb:.1f} GB" for c in hw.cards] + hw.other_cards
    card_text = "; ".join(cards) if cards else "none found"
    if not cards and hw.smi_problem:
        card_text += f" ({hw.smi_problem})"
    lines = [
        "VGAC bug report",
        f"App version: {__version__}",
        f"Git commit: {_git(project, 'rev-parse', '--short', 'HEAD')}",
        f"Git branch: {_git(project, 'rev-parse', '--abbrev-ref', 'HEAD')}",
        f"Windows: {platform.platform()}",
        f"Graphics cards: {card_text}",
        f"Computer memory: {hw.ram_total_gb:.1f} GB ({hw.ram_free_gb:.1f} GB free)",
    ]
    if job is not None:
        lines += [
            "",
            "Failed job",
            f"Kind: {job.get('kind', '')}",
            f"Graphics engine: {job.get('instance', '')}",
            f"Status: {job.get('status', '')}",
            f"Message: {job.get('message', '')}",
            f"Error: {job.get('error') or ''}",
            "",
            f"Last {LOG_LINES} lines of the backend log",
            *_log_tail(project),
        ]
    text, dropped = scrub("\n".join(lines) + "\n")
    return {"text": text, "lines_removed": dropped}
