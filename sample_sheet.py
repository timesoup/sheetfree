"""Sample the 3D ink scores along a published papyrus surface.

    python sample_sheet.py surface.npz scores.zarr sampled.npy [--reach 40]

surface.npz   Q (rows, cols, 3) x, y, z in scan voxels on an 8-voxel grid; N unit normals
scores.zarr   output of run.py
sampled.npy   scores at every whole voxel from -reach to +reach along the normal, 4 pixels per grid step

The ink reader never sees the surface. It is used here only to look at the result.
"""
import argparse
import json
import zlib
from pathlib import Path

import numpy as np
from scipy import ndimage as nd


def read(folder, i):
    """Scores at whole voxels i (..., 3), z, y, x. Not a number where nothing was read."""
    m = json.loads((Path(folder) / "0/.zarray").read_text())
    ok = ((i >= 0) & (i < m["shape"])).all(-1)
    out, at = np.full(i.shape[:-1], np.nan, "f4"), i[ok]
    values = np.full(len(at), np.nan, "f4")
    chunks, which = np.unique(at // 128, axis=0, return_inverse=True)
    order = np.argsort(which.ravel(), kind="stable")
    cuts = np.searchsorted(which.ravel()[order], np.arange(len(chunks) + 1))
    for k, a, b in zip(chunks, cuts[:-1], cuts[1:]):
        path = Path(folder) / "0" / "/".join(map(str, k))
        if not path.exists():
            continue
        v = np.frombuffer(zlib.decompress(path.read_bytes()), "u1").reshape(128, 128, 128)
        q = at[order[a:b]] - k * 128
        v = v[q[:, 0], q[:, 1], q[:, 2]].astype("f4")
        values[order[a:b]] = np.where(v > 0, (v - 1) / 127.5 - 0.5, np.nan)
    out[ok] = values
    return out


def sample(Q, N, folder, reach):
    grid = np.indices((Q.shape[0] * 4, Q.shape[1] * 4)) / 4.0
    fine = lambda A: np.stack([nd.map_coordinates(A[..., k].astype(float), grid, order=1, mode="nearest") for k in range(3)], -1)
    q, n = fine(Q)[..., ::-1], fine(N)[..., ::-1]
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    return np.stack([read(folder, np.rint(q + d * n).astype(int)) for d in range(-reach, reach + 1)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("surface")
    p.add_argument("scores")
    p.add_argument("out")
    p.add_argument("--reach", type=int, default=40)
    a = p.parse_args()
    s = np.load(a.surface)
    r = sample(s["Q"], s["N"], a.scores, a.reach)
    np.save(a.out, r)
    print("sampled", r.shape, "share read:", round(float(np.isfinite(r).mean()), 3))
