"""Estimate a scroll's centre line from the scan alone, for scrolls without a published umbilicus.

    python centre_line.py SCAN.zarr umbilicus.json

SCAN.zarr  folder, https:// or s3:// address of an original volume. Only its smallest copy (level 5) is read.

At every 256th height it takes the middle of the filled outline of the scroll. No surface, mesh or
prediction is used. run.py needs the line only to tell which way is outwards.
"""
import itertools
import json
import os
import sys

import numpy as np
from scipy import ndimage as nd

from ink3d.volume import B, get, public, remote

LEVEL = 5
SCALE = 2 ** LEVEL


def small_copy(path):
    """The whole level 5 array."""
    p = f"{public(path)}/{LEVEL}"
    if remote(p):
        read = lambda name: get(f"{p}/{name}")
    else:
        read = lambda name: open(f"{p}/{name}", "rb").read() if os.path.exists(f"{p}/{name}") else None
    m = read(".zarray")
    if not m:
        raise SystemExit(f"no .zarray found in {p}")
    m = json.loads(m)
    if m["chunks"] != [B] * 3 or m["dtype"] not in ("|u1", "u1") or m["order"] != "C" or m["compressor"] or m.get("filters"):
        raise SystemExit(f"{p}: expected raw 8-bit chunks of 128 voxels, as in the original volumes")
    sep, n = m.get("dimension_separator", "."), [-(-s // B) for s in m["shape"]]
    out = np.zeros([k * B for k in n], "u1")
    for k in itertools.product(*map(range, n)):
        d = read(sep.join(map(str, k)))
        if d is not None:
            out[tuple(slice(i * B, i * B + B) for i in k)] = np.frombuffer(d, "u1").reshape(B, B, B)
    return out[tuple(slice(s) for s in m["shape"])]


def middle(a):
    """Middle of the largest filled piece of a slice, or None where that is no cross-section of the scroll."""
    labels, n = nd.label(a > 5)
    sizes = np.bincount(labels.ravel())
    # a small piece is a tip or debris, and an almost full slice lies outside the scanned scroll
    if not n or not 0.05 < sizes[1:].max() / a.size < 0.6:
        return None
    y, x = np.nonzero(nd.binary_fill_holes(labels == 1 + sizes[1:].argmax()))
    return y.mean(), x.mean()


def centre_line(a):
    points = [(z, *c) for z in range(4, len(a), 8) if (c := middle(a[z])) is not None]
    if not points:
        raise SystemExit("the scroll was not found in this scan")
    line = np.array(points) * SCALE + (SCALE - 1) / 2
    # keep the longest unbroken run, so loose pieces past the ends are left out
    line = max(np.split(line, np.flatnonzero(np.diff(line[:, 0]) > 1024) + 1), key=len)
    if len(line) < 3:
        raise SystemExit("too little of the scroll was found in this scan")
    line[:, 1:] = nd.median_filter(line[:, 1:], (5, 1), mode="nearest")
    return line


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    line = centre_line(small_copy(sys.argv[1]))
    with open(sys.argv[2], "w") as f:
        json.dump(dict(control_points=[dict(zip("zyx", map(float, p))) for p in line]), f, indent=1)
    print(f"{len(line)} points, z {line[0, 0]:.0f} to {line[-1, 0]:.0f}")
