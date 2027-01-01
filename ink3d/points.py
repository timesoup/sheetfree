"""Ink scores at chosen points of a scan, for example along a traced sheet. Reads only the cubes the points touch.

The scores are the ones run.py writes for the same voxels: a point far from its sheet, or between two sheets,
gets what the 3D reading says there. The points never influence how a cube is read.
"""
import itertools
import multiprocessing as mp
import os
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

from .volume import B, PAD, SIZE, Scan, get, level_zero, public, remote

LEAST = 0.02  # cubes with less papyrus than this share are skipped


def start(scan, line, flip):
    global SCAN, LINE, FLIP
    os.nice(5) if hasattr(os, "nice") else None
    SCAN, LINE, FLIP = scan, line, flip


def prepare(pos):
    """One cube, read from disk and fitted on its own. Runs in a worker process."""
    from .geometry import fit

    ct = np.ascontiguousarray(SCAN.cube(pos))
    if ct.min() == ct.max() or (ct[::4, ::4, ::4] > 0).mean() < LEAST:
        return pos, None
    R, shift, side = fit(ct, np.asarray(pos) + (B - 1) / 2, LINE)
    return pos, (ct, R, shift, -side if FLIP else side)


def face(pos):
    """Only the fitted normal and written side of a cube, for the vote below."""
    pos, item = prepare(pos)
    return pos, None if item is None else (item[1][:, 0], item[3])


class Cache:
    """Chunks of a remote scan, fetched once and kept in a folder. A chunk the store does not have is empty air."""

    def __init__(self, url, sep, folder, threads=64):
        self.url, self.sep, self.folder = url, sep, folder
        os.makedirs(folder, exist_ok=True)
        self.pool, self.jobs = ThreadPoolExecutor(threads), {}

    def one(self, k):
        p = f"{self.folder}/{'.'.join(map(str, k))}"
        if os.path.exists(p) or os.path.exists(p + ".empty"):
            return
        d = get(f"{self.url}/{self.sep.join(map(str, k))}")
        if d is not None and len(d) != B**3:
            raise OSError(f"chunk {k}: {len(d)} bytes arrived")
        p += "" if d and any(d) else ".empty"
        part = f"{p}.{os.getpid()}.part"  # two runs may share the folder
        with open(part, "wb") as f:
            f.write(d if d and any(d) else b"")
        os.replace(part, p)

    def want(self, chunks):
        for k in chunks:
            if k not in self.jobs:
                self.jobs[k] = self.pool.submit(self.one, k)

    def wait(self, chunks):
        for k in chunks:
            self.jobs[k].result()

    def all(self, chunks):
        self.want(chunks)
        self.wait(chunks)


def chunks_of(pos, shape):
    lo = [max(p - PAD, 0) // B for p in pos]
    hi = [(min(p - PAD + SIZE, n) - 1) // B + 1 for p, n in zip(pos, shape)]
    return list(itertools.product(*[range(a, b) for a, b in zip(lo, hi)]))


def cubes_for(points, shape):
    """Every cube that covers one of the points, on the 128-voxel grid run.py uses."""
    k = np.unique(np.floor((points + PAD) / B).astype(int), axis=0)
    c = np.unique(np.concatenate([k - e for e in itertools.product((0, 1), repeat=3)]), axis=0) * B
    return [tuple(int(v) for v in p) for p in c[(c >= 0).all(1) & (c < np.array(shape)).all(1)]]


def read(scan, points, normals, depths, net, line=None, cache=None, workers=None, flip=False, one_face=False, note=print):
    """Scores between -0.5 and 1.5 for (depths, points), not a number where nothing was read, and the written side:
    +1 if it faces along the normals, -1 if against them, 0 if one_face was not asked for.

    points, normals   (n, 3) z, y, x in scan voxels; each point is read at points + depth * normals
    net               a Reader
    flip              read every sheet from its wrong side, as a control
    one_face          the points lie on one traced sheet, so its written side is the same everywhere: every cube votes,
                      and all are read from the side that wins. Without it each cube decides for itself, as in run.py.
                      "both" returns the two together, (2, depths, points) with each cube's own choice first; only the
                      cubes that lost the vote are read twice
    """
    import torch

    path, shape, sep = level_zero(public(scan))
    P, N, D = np.asarray(points, "f4"), np.asarray(normals, "f4"), np.asarray(depths, "f4")
    ends = np.unique(np.concatenate([np.rint(P + d * N).astype("i4") // 8 * 8 for d in D[:: max(len(D) // 4, 1)]] + [np.rint(P + D[-1] * N).astype("i4") // 8 * 8]), axis=0)
    cubes = cubes_for(ends, shape)
    fetch, source = None, Scan(path, shape, sep)
    if remote(path):
        fetch, source = Cache(path, sep, cache or "scan-cache"), Scan(cache or "scan-cache", shape, ".")

    # points sorted by the 128-voxel cell they lie in, so a cube finds its own quickly
    cell = (P // B).astype("i4")
    names, which = np.unique(cell, axis=0, return_inverse=True)
    order = np.argsort(which.ravel(), kind="stable")
    cuts = np.searchsorted(which.ravel()[order], np.arange(len(names) + 1))
    where = {tuple(int(v) for v in k): order[a:b] for k, a, b in zip(names, cuts[:-1], cuts[1:])}

    d = net.device
    both = one_face == "both"
    num = torch.zeros((1 + both, len(D), len(P)))
    den = torch.zeros_like(num)
    began, done = time.time(), 0
    workers = workers or min(24, os.cpu_count() or 8)
    pool = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=start, initargs=(source, line, flip))
    with pool, ThreadPoolExecutor(2) as adder:
        waiting, todo, adding = deque(), deque(cubes), deque()
        if fetch:
            for c in cubes:
                fetch.want(chunks_of(c, shape))

        def fill():
            while todo and len(waiting) < 3 * workers:
                if fetch:
                    fetch.wait(chunks_of(todo[0], shape))
                waiting.append(pool.submit(prepare, todo.popleft()))

        def around(pos):
            near = [where.get(tuple(p // B + e for p, e in zip(pos, k))) for k in itertools.product((-1, 0, 1), repeat=3)]
            return np.concatenate([n for n in near if n is not None] or [np.zeros(0, "i8")])

        up = 0
        if one_face:
            some = cubes[:: max(len(cubes) // 400, 1)]
            for c in some:
                if fetch:
                    fetch.wait(chunks_of(c, shape))
            votes = 0.0
            for pos, item in pool.map(face, some, chunksize=2):
                near = around(pos)
                if item is not None and len(near):
                    c = item[0] @ N[near].mean(0)
                    votes += c * item[1] * len(near)
                    up += abs(c) * abs(item[1]) * len(near)
            if note:
                note(f"written side: {abs(votes) / max(up, 1e-9):.0%} net agreement between {len(some)} cubes", flush=True)
            up = int(np.sign(votes)) or 1

        fill()
        while waiting:
            pos, item = waiting.popleft().result()
            fill()
            done += 1
            if item is not None:
                near = around(pos)
                if len(near):
                    voted = int(np.sign(item[1][:, 0] @ N[near].mean(0))) * up
                    sides = [item[3], voted] if both else [voted if one_face else item[3]]
                    p, n = torch.from_numpy(P[near]).to(d), torch.from_numpy(N[near]).to(d)
                    low = torch.tensor(pos, device=d) - PAD
                    i = (p[None] + torch.from_numpy(D).to(d)[:, None, None] * n[None]).round().int() - low
                    ok = ((i >= 0) & (i < SIZE)).all(-1)
                    i = i.clamp(0, SIZE - 1).long()
                    k = torch.from_numpy(near)
                    for side in dict.fromkeys(sides):
                        a, b = net((*item[:3], side))
                        v = (a[i[..., 0], i[..., 1], i[..., 2]].float() * ok).cpu()
                        w = (b[i[..., 0], i[..., 1], i[..., 2]].float() * ok).cpu()
                        for q, s in enumerate(sides):
                            if s == side:
                                num[q][:, k] += v
                                den[q][:, k] += w
            if note and done % 200 == 0:
                s = time.time() - began
                note(f"{done} of {len(cubes)} cubes, {done / s:.2f} a second", flush=True)
    s = time.time() - began
    if note:
        note(f"{len(cubes)} cubes in {s:.0f} s, {len(cubes) / max(s, 1e-9):.2f} a second", flush=True)
    out = torch.where(den > 1e-6, num / den.clamp_min(1e-9), torch.nan).numpy()
    return out if both else out[0], up
