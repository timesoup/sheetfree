"""Score every voxel of a scan, or of a range of z, for ink. No traced sheet is used.

python run.py SCAN.zarr OUT.zarr --micron 9.362 --umbilicus umbilicus.json --top-third
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse
import json
import multiprocessing as mp
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ink3d.volume import B, PAD, SIZE, Download, Scan, Scores, level_zero, public, remote

HERE = Path(__file__).resolve().parent
LEAST = 0.02  # cubes with less papyrus than this share are skipped


def start(scan, line, flip):
    global SCAN, LINE, FLIP
    os.nice(5) if hasattr(os, "nice") else None
    SCAN, LINE, FLIP = scan, line, flip


def prepare(pos):
    """One cube, read from disk and fitted on its own. Runs in a worker process."""
    from ink3d.geometry import fit

    ct = np.ascontiguousarray(SCAN.cube(pos))
    if ct.min() == ct.max() or (ct[::4, ::4, ::4] > 0).mean() < LEAST:
        return pos, None
    rotation, shift, side = fit(ct, np.asarray(pos) + (B - 1) / 2, LINE)
    return pos, (ct, rotation, shift, -side if FLIP else side)


def options():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scan", help="original volume: a folder, or an https:// or s3:// address")
    p.add_argument("out", help="new zarr folder for the scores; give the same folder again to resume")
    p.add_argument("--micron", type=float, required=True, help="voxel size of the scan")
    p.add_argument("--umbilicus", help="centre line, JSON with control_points of z, y, x")
    p.add_argument("--z0", type=int, default=0)
    p.add_argument("--z1", type=int)
    p.add_argument("--top-third", action="store_true", help="only the third with the highest z")
    p.add_argument("--box", type=int, nargs=4, metavar=("Y0", "Y1", "X0", "X1"), help="only this part of each layer, for a quick test")
    p.add_argument("--weights", nargs="+", default=[str(HERE / "reader-v3.pth"), str(HERE / "argus-v3.pth")], help="one or two checkpoints; two share the work, so both choices take the same time")
    p.add_argument("--wrong-side", action="store_true", help="read every sheet from its back, as a control")
    p.add_argument("--device", help="cuda, mps or cpu (default: the best one present)")
    p.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 8), help="processes that fit the sheets")
    p.add_argument("--batch", type=int, default=19, help="slabs per network call; does not change the method")
    a = p.parse_args()
    if not 0 < a.micron * SIZE <= 2500:
        p.error("a cube would be larger than 2.5 mm")
    return a


def main():
    a = options()
    import torch

    from ink3d.reader import KNOWN, Reader, digest

    device = a.device or (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    path, shape, sep = level_zero(public(a.scan))
    z0, z1 = (-(-2 * shape[0] // 3), shape[0]) if a.top_third else (a.z0, a.z1 or shape[0])
    if not 0 <= z0 < z1 <= shape[0]:
        raise SystemExit(f"z must lie within 0 to {shape[0]}")
    line = None
    if a.umbilicus:
        line = np.array([[q["z"], q["y"], q["x"]] for q in json.load(open(a.umbilicus))["control_points"]], "d")
        if len(line) < 2 or (np.diff(line[:, 0]) <= 0).any():
            raise SystemExit("the centre line needs at least two points in order of increasing z")
    if len(a.weights) > 2:
        raise SystemExit("give one or two checkpoints")
    weights = [digest(w) for w in a.weights]
    print("ink readers:", ", ".join(KNOWN.get(w, "untested " + Path(f).name) for w, f in zip(weights, a.weights)))
    settings = dict(
        scan=path, shape=shape, micron=a.micron, weights=weights, umbilicus=None if line is None else line.tolist()
    )
    if a.wrong_side:
        settings["wrong_side"] = True
    box = None
    if a.box:
        y0, y1, x0, x1 = a.box
        if not (0 <= y0 < y1 <= shape[1] and 0 <= x0 < x1 <= shape[2]):
            raise SystemExit(f"the box must lie within 0 to {shape[1]} and 0 to {shape[2]}")
        box = (y0 // B, -(-y1 // B)), (x0 // B, -(-x1 // B))
        settings["box"] = a.box
    sink = Scores(a.out, shape, settings, z0 // B, -(-z1 // B), box)
    cubes = sink.cubes()
    if not cubes:
        return print("already complete")
    print(
        f"z {z0} to {z1}, written in whole layers of {B}: {len(sink.layers)} layers, {len(cubes)} cube positions, {device}"
    )
    fetch, scan = None, Scan(path, shape, sep)
    if remote(path):
        first, end = max(cubes[0][0] // B - 1, 0), min(cubes[-1][0] // B + 2, -(-shape[0] // B))
        fetch = Download(path, shape, sep, f"{a.out}/scan", first, end, sink.around(2))
        scan = Scan(f"{a.out}/scan", shape, ".")
    reads = lambda z: [k for k in (z // B - 1, z // B, z // B + 1) if 0 <= k < -(-shape[0] // B)]
    net = Reader(a.weights, device, a.batch)
    began, done, read = time.time(), 0, 0

    def papyrus(ct):
        """1 near anything in the scan, 0 in empty space: blocks of 8 voxels, and their neighbours."""
        full = torch.nn.functional.max_pool3d((torch.from_numpy(ct).to(device) > 0).float()[None], 8)
        full = torch.nn.functional.max_pool3d(full, 3, stride=1, padding=1)[0]
        return full.repeat_interleave(8, 0).repeat_interleave(8, 1).repeat_interleave(8, 2)

    def store(pos, both):
        sink.add(pos, *both.cpu().numpy())
        sink.finished(pos)

    pool = ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), initializer=start, initargs=(scan, line, a.wrong_side))
    with pool, ThreadPoolExecutor(1) as writer:
        waiting, storing, todo = deque(), deque(), deque(cubes)

        def fill():
            while todo and len(waiting) < 3 * a.workers:
                z = todo[0][0]
                if fetch:
                    if waiting and not fetch.has(reads(z)):
                        return
                    fetch.wait(reads(z))
                waiting.append(pool.submit(prepare, todo.popleft()))

        fill()
        while waiting:
            pos, item = waiting.popleft().result()
            if fetch:
                fetch.used(pos[0] // B - 1)
            fill()
            done += 1
            if item is None:
                storing.append(writer.submit(sink.finished, pos))
            else:
                storing.append(writer.submit(store, pos, torch.stack(net(item)) * papyrus(item[0])))
                read += 1
            while len(storing) > 4:
                storing.popleft().result()
            if done % 500 == 0:
                s = time.time() - began
                print(f"{done} of {len(cubes)} positions, {read} cubes read, {read / s:.2f} a second", flush=True)
        for s in storing:
            s.result()
    sink.close()
    if fetch:
        import shutil

        shutil.rmtree(f"{a.out}/scan")
    s = time.time() - began
    print(f"DONE: {read} cubes read in {s:.0f} s, {read / s:.2f} a second")


if __name__ == "__main__":
    main()
