"""Rank the places in finished 3D scores by how much strong ink they hold, so a person knows where to trace first.

    python where_to_trace.py scores.zarr places.csv

Every block of 128 voxels gets one number: the share of its voxels above the cut. The cut is the 99th percentile of all
the scores, so no labels and no sheet are used. The blocks are written strongest first, with their centres in scan voxels.
"""
import argparse
import csv
import json
import os
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def count(path):
    """How many voxels hold each of the 256 values."""
    return np.bincount(np.frombuffer(zlib.decompress(Path(path).read_bytes()), "u1"), minlength=256)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scores")
    p.add_argument("out")
    p.add_argument("--percentile", type=float, default=99)
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8))
    a = p.parse_args()
    top = Path(a.scores) / "0"
    size = json.loads((top / ".zarray").read_text())["chunks"]
    files = sorted(top.glob("*/*/*"))
    with ProcessPoolExecutor(a.workers) as pool:
        counts = np.array(list(pool.map(count, files, chunksize=16)))
    counts[:, 0] = 0  # not read
    read, everything = counts.sum(1), counts.sum(0)
    cut = int(np.searchsorted(everything.cumsum(), a.percentile / 100 * everything.sum()))
    share = counts[:, cut + 1 :].sum(1) / np.maximum(read, 1)
    share[read < 0.05 * np.prod(size)] = 0  # almost no papyrus
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "z", "y", "x", "strong_ink_share"])
        for rank, i in enumerate(np.argsort(-share, kind="stable"), 1):
            at = [int(k) * s + s // 2 for k, s in zip(files[i].relative_to(top).parts, size)]
            w.writerow([rank, *at, f"{share[i]:.5f}"])
    print(f"{len(files)} blocks, cut at a score of {(cut - 1) / 127.5 - 0.5:.2f}")
