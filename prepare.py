"""Build the test inputs for one published window from the public label release.

    python prepare.py RELEASE/w058 centre-1447.json surface.npz [--window ROW COL ROWS COLS]

RELEASE/w058  one winding of ink-8um-pherc1447-surfaces: tifxyz/x.tif, y.tif, z.tif and
              labels/inklabels.png, labels/mask.png
centre.json   the scroll's centre line: {"control_points": [{"z": .., "y": .., "x": ..}, ...]}

Writes surface.npz (Q, N, good, ink, mask) and prints which part of the scan run.py has to read.
The two default windows are the ones in the README, in steps of 8 voxels on the published surface.
They came from a fixed rule: the largest rectangle with a complete surface, draft and stored scan,
then the 169 rows with the most labelled area. No ink score was used.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
REACH = 48  # voxels to each side of the surface that the test looks at
WINDOWS = {"w058": (312, 271, 169, 240), "w060": (89, 291, 169, 240)}


def surface(folder, centre, window):
    X = np.stack([np.asarray(Image.open(folder / f"tifxyz/{c}.tif"), "f4") for c in "xyz"], -1)
    ok = X[..., 2] > 0
    label = lambda n: np.asarray(Image.open(folder / f"labels/{n}.png").convert("L"))[::4, ::4][: X.shape[0], : X.shape[1]] > 127
    ink, mask = label("inklabels"), label("mask") & ok

    # normals from unbroken grid cells only, so a tear never tilts one
    cell = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]
    along = np.linalg.norm(np.diff(X, axis=1), axis=-1) <= 8
    down = np.linalg.norm(np.diff(X, axis=0), axis=-1) <= 8
    cell &= along[:-1] & along[1:] & down[:, :-1] & down[:, 1:]
    n = np.cross(X[1:, 1:] - X[:-1, :-1], X[1:, :-1] - X[:-1, 1:])
    n[~cell] = 0
    N = np.zeros_like(X)
    for i in (0, 1):
        for j in (0, 1):
            N[i : X.shape[0] - 1 + i, j : X.shape[1] - 1 + j] += n
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)

    good = (ok & (np.linalg.norm(N, axis=-1) > 0.5))[::2, ::2]
    r, c, h, w = window
    s, d = np.s_[r : r + h, c : c + w], np.s_[2 * r : 2 * (r + h), 2 * c : 2 * (c + w)]
    Q, N, good, ink, mask = X[::2, ::2][s], N[::2, ::2][s], good[s], ink[d], mask[d]

    # normals point away from the centre line
    axis = np.stack([np.interp(Q[..., 2], centre[:, 0], centre[:, k]) for k in (2, 1)], -1)
    if ((Q[..., :2] - axis) * N[..., :2]).sum(-1)[good].mean() < 0:
        N = -N

    return dict(Q=Q, N=N, good=good, ink=ink, mask=mask)


def part(Q, good):
    """The part of the scan that holds the surface, as options for run.py."""
    q = Q[good][:, ::-1]
    lo, hi = np.maximum(np.floor(q.min(0)) - REACH, 0).astype(int), (np.ceil(q.max(0)) + REACH).astype(int)
    return f"--z0 {lo[0]} --z1 {hi[0]} --box {lo[1]} {hi[1]} {lo[2]} {hi[2]}"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("winding", type=Path)
    p.add_argument("centre", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--window", type=int, nargs=4)
    a = p.parse_args()
    C = np.array([[k["z"], k["y"], k["x"]] for k in json.loads(a.centre.read_text())["control_points"]])
    S = surface(a.winding, C, a.window or WINDOWS[a.winding.name])
    np.savez_compressed(a.out, **S)
    print(part(S["Q"], S["good"]))
