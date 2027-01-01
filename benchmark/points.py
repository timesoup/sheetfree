"""Score labelled points of a scan, read with no sheet given and, with --sheet, with one written side per sheet.

    python benchmark/points.py benchmark/PHerc0846B/*.npz --scan SCAN.zarr --umbilicus umbilicus.json

Each file is one sheet: zyx and n, the (n, 3) places and unit normals in scan voxels, ink, true or false, and
optionally tile, a number per point. This is the layout ToukoUrsin's ink3d uses for PHerc0846A.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def auc(score, ink):
    r, n = rankdata(score), int(ink.sum())
    return (r[ink].sum() - n * (n + 1) / 2) / (n * (len(ink) - n))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--scan", required=True)
    p.add_argument("--umbilicus")
    p.add_argument("--weights", nargs="+", default=[str(HERE.parent / "reader-v3.pth"), str(HERE.parent / "argus-v3.pth")])
    p.add_argument("--cache", default="scan-cache", help="folder for downloaded scan chunks")
    p.add_argument("--sheet", action="store_true", help="the points of a file share one written side")
    p.add_argument("--wrong-side", action="store_true", help="read every sheet from its back, as a control")
    p.add_argument("--device")
    a = p.parse_args()
    import torch

    from ink3d import points
    from ink3d.reader import Reader

    device = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    line = None
    if a.umbilicus:
        line = np.array([[q["z"], q["y"], q["x"]] for q in json.load(open(a.umbilicus))["control_points"]], "d")
        line = line[np.argsort(line[:, 0])]
    net, rows = Reader(a.weights, device), []
    for f in a.files:
        z = np.load(f)
        ink = z["ink"].astype(bool)
        n = z["n"] / np.maximum(np.linalg.norm(z["n"], axis=1, keepdims=True), 1e-9)
        r, _ = points.read(a.scan, z["zyx"], n, np.arange(-4, 5), net, line, cache=a.cache, flip=a.wrong_side, one_face=a.sheet, note=None)
        ok = np.isfinite(r).all(0)
        near, tile = r.mean(0), z["tile"] if "tile" in z.files else np.zeros(len(ink), int)
        each = [auc(near[ok & (tile == t)], ink[ok & (tile == t)]) for t in np.unique(tile)]
        rows.append((auc(r[4][ok], ink[ok]), auc(near[ok], ink[ok])))
        print(f"{f.stem}: at the surface {rows[-1][0]:.3f}, averaged over 9 voxels {rows[-1][1]:.3f}, by tile {[round(float(v), 2) for v in each]}, read {ok.mean():.1%}", flush=True)
    print("mean of the sheets: at the surface %.3f, averaged over 9 voxels %.3f" % tuple(np.mean(rows, 0)))


if __name__ == "__main__":
    main()
