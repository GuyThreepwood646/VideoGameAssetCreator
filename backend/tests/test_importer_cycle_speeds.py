"""The speeds at which Unity's locomotion blend places walk and run: a speed measured on the model is already metres per
second there, so only the fall-backs are scaled for a creature's size. The importer's own function is compiled with the
Windows C# compiler and run."""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

IMPORTER = Path(__file__).resolve().parents[2] / "unity-sandbox" / "Assets" / "Editor" / "VgacImport.cs"
CSC = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Microsoft.NET" / "Framework64" / "v4.0.30319" / "csc.exe"


def _function(source: str, signature: str) -> str:
    start = source.index(signature)
    depth, i = 0, source.index("{", start)
    while True:
        depth += {"{": 1, "}": -1}.get(source[i], 0)
        i += 1
        if depth == 0:
            return source[start:i]


@pytest.fixture(scope="module")
def speeds(tmp_path_factory):
    if not CSC.is_file():
        pytest.skip("needs the Windows C# compiler")
    method = _function(IMPORTER.read_text(encoding="utf-8"), "public static float[] CycleSpeeds(")
    tmp = tmp_path_factory.mktemp("cs")
    (tmp / "speeds.cs").write_text("""using System;
using System.Globalization;
static class Program
{
    %s
    static float? Read(string s) { return s == "-" ? (float?)null : float.Parse(s, CultureInfo.InvariantCulture); }
    static void Main(string[] a)
    {
        var v = CycleSpeeds(Read(a[0]), Read(a[1]), float.Parse(a[2], CultureInfo.InvariantCulture));
        Console.WriteLine(v[0].ToString(CultureInfo.InvariantCulture) + " " + v[1].ToString(CultureInfo.InvariantCulture));
    }
}
""" % method, encoding="utf-8")
    exe = tmp / "speeds.exe"
    subprocess.run([str(CSC), "/nologo", f"/out:{exe}", str(tmp / "speeds.cs")], check=True, capture_output=True, timeout=120)

    def run(walk, run_, scale):
        args = ["-" if x is None else str(x) for x in (walk, run_)] + [str(scale)]
        out = subprocess.run([str(exe), *args], check=True, capture_output=True, text=True, timeout=60).stdout.split()
        return [float(x) for x in out]

    return run


@pytest.mark.parametrize("walk, run, scale, expected", [
    (0.579, None, 0.8333, [0.579, 2.9166]),  # a measured walk stays; the unmeasured run is scaled
    (None, 2.4, 0.8333, [1.1666, 2.4]),
    (0.9, 2.4, 2.0, [0.9, 2.4]),  # both measured: the size changes nothing
    (None, None, 0.5, [0.7, 1.75]),
    (None, None, 1.0, [1.4, 3.5]),  # a person
    (1.0, None, 0.2, [1.0, 2.5]),  # a small creature's scaled run would sit under its measured walk
    (None, 0.4, 1.0, [0.16, 0.4]),
])
def test_only_the_fall_back_speeds_are_scaled(speeds, walk, run, scale, expected):
    assert speeds(walk, run, scale) == pytest.approx(expected, abs=1e-3)


def test_the_blend_tree_uses_those_speeds_and_the_version_is_raised():
    source = IMPORTER.read_text(encoding="utf-8")
    assert "var speeds = CycleSpeeds(walkMeasured, runMeasured, speedScale);" in source
    assert "cycle.Add((walk, speeds[0]))" in source and "cycle.Add((run, speeds[1]))" in source
    assert not re.search(r"Measured \?\? [\d.]+f\) \* speedScale", source)
    assert 'Version = "31"' in source
