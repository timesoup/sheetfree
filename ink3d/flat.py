"""The ordinary way to read a traced sheet: 17 layers parallel to it, through a flat ink reader in overlapping tiles.

read_sheet.py averages this with the 3D reading. The two make different mistakes: this one follows the trace
even where the trace leaves the papyrus, the 3D reading follows the papyrus but sees only 2.4 mm at a time.
"""
import itertools
import multiprocessing as mp
import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage as nd

from .reader import normalisation
from .volume import B

TILE, STEP, HALF = 256, 128, 8


def start(scan):
    global SCAN
    os.nice(5) if hasattr(os, "nice") else None
    SCAN = scan


def box(lo, hi):
    out = np.zeros(hi - lo, "u1")
    for k in itertools.product(*[range(a // B, (b - 1) // B + 1) for a, b in zip(lo, hi)]):
        v = SCAN.chunk(k)
        if v is None:
            continue
        a = [max(i, q * B) for i, q in zip(lo, k)]
        b = [min(j, q * B + B) for j, q in zip(hi, k)]
        out[tuple(slice(i - o, j - o) for i, j, o in zip(a, b, lo))] = v[
            tuple(slice(i - q * B, j - q * B) for i, j, q in zip(a, b, k))
        ]
    return out


def slab(job):
    """17 layers of one tile, one pixel per voxel, from the written side inwards as the readers expect."""
    at, first, nodes, normals, whole, step, up = job
    grid = np.meshgrid(*[(o + np.arange(TILE)) / step - f for o, f in zip(at, first)], indexing="ij")
    ok = nd.map_coordinates(whole.astype("f4"), grid, order=1, mode="nearest") > 0.99
    if ok.mean() < 0.05:
        return at, None
    fine = lambda A: np.stack([nd.map_coordinates(A[..., k], grid, order=1, mode="nearest") for k in range(3)], -1)
    p, n = fine(nodes), fine(normals)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    out = np.zeros((2 * HALF + 1, TILE, TILE), "u1")
    for y, x in itertools.product(range(0, TILE, 64), repeat=2):  # small pieces keep the boxes small
        s = np.s_[y : y + 64, x : x + 64]
        if not ok[s].any():
            continue
        q = p[s][None] + (up * np.arange(-HALF, HALF + 1))[:, None, None, None] * n[s][None]
        inside = q[:, ok[s]].reshape(-1, 3)
        lo, hi = np.maximum(np.floor(inside.min(0)).astype(int) - 1, 0), np.ceil(inside.max(0)).astype(int) + 2
        if ((hi - lo) > 512).any():  # a tear in the trace, not papyrus
            continue
        v = nd.map_coordinates(box(lo, hi), np.moveaxis(q - lo, -1, 0), order=1, mode="nearest", output="f4")
        out[(slice(None),) + s] = np.clip(v + 0.5, 0, 255) * ok[s]
    return at, (out, ok)


def workers(source, n=None):
    """Processes that cut the layers. source: a Scan on disk."""
    n = n or min(24, os.cpu_count() or 8)
    return ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"), initializer=start, initargs=(source,))


def chunks(nodes, normals, whole, step):
    """The scan chunks the layers pass through."""
    p, n = nodes[whole], normals[whole]
    edge = np.array(list(itertools.product((-1, 1), repeat=3))) * max(step, 2)
    found = set()
    for d in (-HALF, 0, HALF):
        for e in edge:
            k = np.floor((p + d * n + e) / B).astype("i8")
            k = k[(k >= 0).all(1)]
            found.update(np.unique(k[:, 0] << 42 | k[:, 1] << 21 | k[:, 2]).tolist())
    return [(c >> 42, c >> 21 & 0x1FFFFF, c & 0x1FFFFF) for c in sorted(found)]


def read(pool, nodes, normals, whole, step, up, net, pixel=4):
    """Ink probability on the sheet, one value per `pixel` voxels, 0 to 1 and not a number outside the sheet.

    nodes, normals   (rows, cols, 3) z, y, x, one node every `step` voxels; whole: where the sheet exists
    up               +1 or -1: which way along the normals the written side faces
    """
    import torch

    size = [int((n - 1) * step) // pixel * pixel for n in whole.shape]
    if min(size) < TILE:
        raise ValueError("the sheet is smaller than one tile of 256 voxels")
    starts = [sorted({*range(0, n - TILE + 1, STEP), n - TILE}) for n in size]
    w = torch.hann_window(TILE + 2, periodic=False)[1:-1]
    w = (w[:, None] * w[None] + 1e-3).numpy()
    num, den = np.zeros(size, "f4"), np.zeros(size, "f4")

    def job(at):
        a = [int(o / step) for o in at]
        s = tuple(slice(f, int((o + TILE) / step) + 2) for f, o in zip(a, at))
        return pool.submit(slab, (at, a, nodes[s], normals[s], whole[s], step, up))

    todo, jobs = deque(itertools.product(*starts)), deque()
    with torch.inference_mode():
        while todo or jobs:
            while todo and len(jobs) < 64:
                jobs.append(job(todo.popleft()))
            tiles = [t for t in (jobs.popleft().result() for _ in range(min(8, len(jobs)))) if t[1] is not None]
            if not tiles:
                continue
            table = normalisation(np.stack([np.bincount(t[1][0].ravel(), minlength=256) for t in tiles]))
            X = torch.stack([torch.from_numpy(table[k][t[1][0]]) for k, t in enumerate(tiles)]).to(net.device)
            Y = 0
            for half in (0, 2):  # two opposed turns; with two networks each takes one
                which = (half // 2) % len(net.models)
                Y = Y + torch.rot90(net.forward(torch.rot90(X, half, (-2, -1)), which), -half, (-2, -1)) / 2
            for (at, (_, ok)), y in zip(tiles, Y.cpu().numpy()):
                s = np.s_[at[0] : at[0] + TILE, at[1] : at[1] + TILE]
                num[s] += y * w * ok
                den[s] += w * ok
    shrink = lambda a: a.reshape(size[0] // pixel, pixel, size[1] // pixel, pixel).sum((1, 3))
    num, den = shrink(num), shrink(den)
    return np.where(den > 1e-6, num / np.maximum(den, 1e-9), np.nan)


def together(flat, deep):
    """The two readings as one. Weights were set on five sheets of PHerc0841 and PHerc1447."""
    return np.where(np.isfinite(deep) & np.isfinite(flat), 0.6 * flat + 0.4 * deep, np.where(np.isfinite(flat), flat, deep))
