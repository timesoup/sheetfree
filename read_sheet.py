"""Ink on a traced sheet, straight from the scan. Reads only the cubes the sheet passes through.

    python read_sheet.py SHEET.tifxyz SCAN.zarr OUT --micron 9.366 --umbilicus centre.json

SHEET.tifxyz  folder with x.tif, y.tif, z.tif (and meta.json) in the voxels of SCAN
SCAN.zarr     original volume: a folder, or an https:// or s3:// address
OUT           new folder: ink.tif (8-bit, 0 = not read, else (value - 1) / 127.5 - 0.5) and ink.png, ready to
              look at; parts.npz holds the ordinary reading, and the 3D one at every depth asked for

Two readings of the sheet are averaged: the ordinary one, along the trace, and the 3D one of run.py.

The sheet says where to look and which cubes belong together. Each cube still finds its own layers, as in
run.py, so a trace that is a little off its sheet does not bend the slabs the ink reader sees. All cubes vote
on the written side and the whole sheet is read from the side that wins.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

Image.MAX_IMAGE_PIXELS = None
HERE = Path(__file__).resolve().parent


def load(folder, window=None, step=None):
    """Nodes and unit normals (rows, cols, 3) as z, y, x, where the sheet exists, and the voxels between nodes."""
    folder = Path(folder)
    X = np.stack([np.asarray(Image.open(folder / f"{c}.tif"), "f4") for c in "zyx"], -1)
    if step is None:
        meta = folder / "meta.json"
        step = 1 / json.loads(meta.read_text())["scale"][0] if meta.exists() else 20.0
    if window:
        r0, r1, c0, c1 = window
        X = X[r0:r1, c0:c1]
    ok = (X > 0).all(-1)
    if not ok.any():
        raise SystemExit("no sheet in this window")
    # holes are filled from the nearest node so that normals at their edges stay sound
    X = X[tuple(nd.distance_transform_edt(~ok, return_distances=False, return_indices=True))]
    smooth = nd.gaussian_filter(X, (20 / step, 20 / step, 0))
    N = np.cross(np.gradient(smooth, axis=0), np.gradient(smooth, axis=1))
    return X, N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-9), ok, step


def spread(X, N, ok, step, pixel):
    """The middle of every output pixel: place, normal, and whether it lies on the sheet."""
    size = [int((n - 1) * step) // pixel for n in ok.shape]
    grid = np.meshgrid(*[((np.arange(s) + 0.5) * pixel - 0.5) / step for s in size], indexing="ij")
    fine = lambda A: np.stack([nd.map_coordinates(A[..., k], grid, order=1, mode="nearest", output="f4") for k in range(3)], -1)
    n = fine(N)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    return fine(X), n, nd.map_coordinates(ok.astype("f4"), grid, order=1) > 0.99


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sheet")
    p.add_argument("scan")
    p.add_argument("out", type=Path)
    p.add_argument("--micron", type=float, required=True, help="voxel size of the scan")
    p.add_argument("--umbilicus", help="centre line, JSON with control_points of z, y, x")
    p.add_argument("--window", type=int, nargs=4, metavar=("R0", "R1", "C0", "C1"), help="only these rows and columns of the tifxyz grid")
    p.add_argument("--pixel", type=int, default=4, choices=(1, 2, 4, 8), help="voxels per output pixel")
    p.add_argument("--step", type=float, help="voxels between tifxyz nodes (default: from meta.json, else 20)")
    p.add_argument("--reach", type=int, default=4, help="read this many voxels to each side of the sheet")
    p.add_argument("--wrong-side", action="store_true", help="read every sheet from its back, as a control")
    p.add_argument("--weights", nargs="+", default=[str(HERE / "reader-v3.pth"), str(HERE / "argus-v3.pth")])
    p.add_argument("--device", help="cuda, mps or cpu (default: the best one present)")
    p.add_argument("--workers", type=int)
    p.add_argument("--cache", help="folder for downloaded scan chunks (default: OUT/scan); reuse it to avoid fetching twice")
    a = p.parse_args()
    if not 0 < a.micron * 256 <= 2500:
        p.error("a cube would be larger than 2.5 mm")
    import torch

    from ink3d import flat, points
    from ink3d.volume import Scan, level_zero, public, remote
    from ink3d.reader import Reader

    device = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    line = None
    if a.umbilicus:
        line = np.array([[q["z"], q["y"], q["x"]] for q in json.load(open(a.umbilicus))["control_points"]], "d")
        line = line[np.argsort(line[:, 0])]
    nodes, normals, whole, step = load(a.sheet, a.window, a.step)
    P, N, ok = spread(nodes, normals, whole, step, a.pixel)
    area = ok.sum() * (a.pixel * a.micron / 1e4) ** 2
    print(f"{area:.1f} cm2 of papyrus, {P.shape[0]} x {P.shape[1]} pixels, {device}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    cache = a.cache or str(a.out / "scan")
    net = Reader(a.weights, device)
    depths = np.arange(-a.reach, a.reach + 1)
    r, up = points.read(a.scan, P[ok], N[ok], depths, net, line, cache=cache, workers=a.workers, flip=a.wrong_side, one_face=True)
    deep = np.full((len(depths),) + ok.shape, np.nan, "f4")
    deep[:, ok] = r
    path, shape, sep = level_zero(public(a.scan))
    scan = Scan(path, shape, sep)
    if remote(path):
        scan = Scan(cache, shape, ".")
        points.Cache(path, sep, cache).all(flat.chunks(nodes, normals, whole, step))
    with flat.workers(scan, a.workers) as pool:
        plain = flat.read(pool, nodes, normals, whole, step, up, net, a.pixel)
    mid = flat.together(plain, deep[max(a.reach - 4, 0) : a.reach + 5].mean(0))
    mid[~ok] = np.nan
    byte = np.where(np.isfinite(mid), np.clip(np.rint((np.nan_to_num(mid) + 0.5) * 127.5), 0, 254) + 1, 0).astype("u1")
    Image.fromarray(byte).save(a.out / "ink.tif", compression="tiff_deflate")
    view = np.where(np.isfinite(mid), 255 - np.clip((np.nan_to_num(mid) - 0.25) / 0.75, 0, 1) * 255, 200).astype("u1")
    Image.fromarray(view).save(a.out / "ink.png")
    np.savez_compressed(a.out / "parts.npz", ordinary=plain.astype("f2"), deep=deep.astype("f2"), depths=depths)
    print("read", f"{np.isfinite(mid)[ok].mean():.1%} of the sheet; see {a.out}/ink.png")


if __name__ == "__main__":
    main()
