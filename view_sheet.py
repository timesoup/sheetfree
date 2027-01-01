"""Look at finished 3D scores along a traced sheet of any size, for example every winding of a scroll side by side.

    python view_sheet.py TIFXYZ_FOLDER scores.zarr ink.tif

TIFXYZ_FOLDER   x.tif, y.tif and z.tif, one node every few voxels; 0 or less means no sheet
scores.zarr     output of run.py
ink.tif         one pixel per node: 0 where nothing was read, otherwise 1 to 255 for scores of -0.5 to 1.5

Each pixel is the mean of nine voxels across the sheet. The ink reader never sees the sheet; it is used only to look.
Add --shrink 2 if the scores were saved at half size, like the PHerc0814 download.
"""
import argparse
import json
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import tifffile

TILE, REACH = 256, 4


def start(sheet, scores, out, shrink):
    global SHEET, SCORES, SHAPE, OUT, SHRINK
    SHRINK = shrink
    SHEET, OUT = np.load(sheet, mmap_mode="r"), np.load(out, mmap_mode="r+")
    SCORES, SHAPE = Path(scores) / "0", json.loads((Path(scores) / "0/.zarray").read_text())["shape"]


def look(i):
    """Scores at whole voxels i (n, 3), not a number where nothing was read."""
    v, inside = np.full(len(i), np.nan, "f4"), ((i >= 0) & (i < SHAPE)).all(1)
    k = i >> 7
    key = np.where(inside, k[:, 0] << 40 | k[:, 1] << 20 | k[:, 2], -1)
    order = np.argsort(key, kind="stable")
    names, first = np.unique(key[order], return_index=True)
    for name, a, b in zip(names, first, [*first[1:], len(key)]):
        path = SCORES / str(name >> 40) / str(name >> 20 & 0xFFFFF) / str(name & 0xFFFFF)
        if name < 0 or not path.exists():
            continue
        chunk = np.frombuffer(zlib.decompress(path.read_bytes()), "u1").reshape(128, 128, 128)
        j = i[order[a:b]] & 127
        e = chunk[j[:, 0], j[:, 1], j[:, 2]].astype("f4")
        v[order[a:b]] = np.where(e > 0, (e - 1) / 127.5 - 0.5, np.nan)
    return v


def tile(corner):
    r, c = corner
    r0, c0 = max(r - 1, 0), max(c - 1, 0)
    P = np.moveaxis(np.array(SHEET[:, r0 : r + TILE + 1, c0 : c + TILE + 1], "f4"), 0, -1)
    P[~(P > 0).all(-1)] = np.nan
    if min(P.shape[:2]) < 2 or not np.isfinite(P).any():
        return 0
    N = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-9)
    s = np.s_[r - r0 : r - r0 + TILE, c - c0 : c - c0 + TILE]
    P, N = P[s], N[s]
    ok = np.isfinite(P).all(-1) & np.isfinite(N).all(-1)
    if not ok.any():
        return 0
    steps = np.arange(-REACH, REACH + 1)[:, None, None]
    at = np.rint(P[ok][None] + steps * N[ok][None]).astype("i8").reshape(-1, 3)
    v = look(at // SHRINK).reshape(len(steps), -1)
    there = np.isfinite(v)
    mean = np.where(there, v, 0).sum(0) / np.maximum(there.sum(0), 1)
    out = np.zeros(ok.shape, "u1")
    out[ok] = np.where(there.sum(0) > REACH, np.clip((mean + 0.5) * 127.5 + 1, 1, 255).round(), 0)
    OUT[r : r + out.shape[0], c : c + out.shape[1]] = out
    return int((out > 0).sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sheet")
    p.add_argument("scores")
    p.add_argument("out")
    p.add_argument("--shrink", type=int, default=1, help="how many scan voxels one score voxel covers")
    p.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 8))
    a = p.parse_args()
    began, parts = time.time(), [a.out + ".sheet.npy", a.out + ".part.npy"]
    sheet = np.stack([tifffile.imread(f"{a.sheet}/{c}.tif").astype("f4") for c in "zyx"])
    size = sheet.shape[1:]
    np.save(parts[0], sheet)
    del sheet
    np.lib.format.open_memmap(parts[1], "w+", "u1", size).flush()
    with ProcessPoolExecutor(a.workers, initializer=start, initargs=(parts[0], a.scores, parts[1], a.shrink)) as pool:
        places = [(r, c) for c in range(0, size[1], TILE) for r in range(0, size[0], TILE)]
        read = sum(pool.map(tile, places, chunksize=4))
    tifffile.imwrite(a.out, np.load(parts[1]), compression="zlib", tile=(256, 256))
    for f in parts:
        os.remove(f)
    print(f"{size[0]} x {size[1]} nodes, {read} of them read, {time.time() - began:.0f} s")
