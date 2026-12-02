"""CoACD in its own process, so a Stop can end it (the library runs in native code and cannot be interrupted from a thread).

Usage: python coacd_worker.py <in.npz> <out.npz>
in.npz: v, f, max_hulls, seed, settings (JSON text). out.npz: count, then v_<i> and f_<i> for each convex part.
colliders.decompose starts it and reads the parts back; the settings and the result are those of running CoACD in-process.
"""
from __future__ import annotations

import json
import sys

import numpy as np


def main(src: str, dst: str) -> int:
    from vgac import colliders

    d = np.load(src, allow_pickle=False)
    parts = colliders.decompose_here(d["v"], d["f"], int(d["max_hulls"]), int(d["seed"]), **json.loads(str(d["settings"])))
    out: dict[str, np.ndarray] = {"count": np.array(len(parts))}
    for i, (pv, pf) in enumerate(parts):
        out[f"v_{i}"] = pv
        out[f"f_{i}"] = pf
    np.savez(dst, **out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
