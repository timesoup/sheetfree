"""Letters of PHerc0139, PHerc0814 and PHerc1451, read with no sheet given and, with --sheet, along the traced one.

    python benchmark/letters.py PHerc0814_batch1_main_tifxyz_labels.zip PHerc0814 out/

The zip is GreenTomato5's label set (https://huggingface.co/datasets/GreenTomato5/herculaneum-strips, labels MIT).
Which letters and which pixels count was fixed by Yupeng Tang before his own test of vesuvius-3d-ink
(benchmark/label_test_letters_prep.py there, MIT): all letter boxes in a random order (seed 0) until 3,000 cubes
are needed, every second labelled pixel. Same letters, same pixels, same centre lines, so the values compare
letter by letter with his results_letters.json.
"""
import argparse
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy import ndimage as nd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
STORE = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
SCANS = {
    "PHerc0139": "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
    "PHerc0814": "PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr",
    "PHerc1451": "PHerc1451/volumes/20250521151225-8.640um-1.2m-116keV-masked.zarr",
}


def auc(score, ink):
    r, n = rankdata(score), int(ink.sum())
    return (r[ink].sum() - n * (n + 1) / 2) / (n * (len(ink) - n))


def letters(archive, folder):
    """One dictionary per letter: the piece of sheet round it, its labelled pixels and their place in the scan."""
    import tifffile

    folder.mkdir(parents=True, exist_ok=True)
    if not any(folder.iterdir()):
        zipfile.ZipFile(archive).extractall(folder)
    root = next(p for p in folder.iterdir() if p.is_dir())
    name = root.name
    G = [tifffile.imread(root / f"{c}.tif") for c in "zyx"]
    ink = tifffile.imread(root / f"{name}_complete_inklabels.tif")
    known = tifffile.imread(root / f"{name}_complete_supervision.tif")
    boxes = [b for b in json.loads((root / "boxes.json").read_text())["boxes"] if b["cls"] == "char"]
    cubes, out = set(), []
    for k in np.random.default_rng(0).permutation(len(boxes)):
        x0, y0, x1, y1 = boxes[k]["strip_box"]
        ends = ((y0, y1), (x0, x1))
        n = [max(512, -(-(e - a + 128) // 128) * 128) // 4 for a, e in ends]  # window in nodes, 4 pixels each
        o = [((a + e) // 2) // 4 - m // 2 for (a, e), m in zip(ends, n)]
        lo = [max(v, 0) for v in o]
        hi = [min(v + m + 1, G[0].shape[i]) for i, (v, m) in enumerate(zip(o, n))]
        P = np.full((n[0] + 1, n[1] + 1, 3), -1, "f4")
        P[tuple(slice(a - v, e - v) for a, e, v in zip(lo, hi, o))] = np.stack([g[lo[0] : hi[0], lo[1] : hi[1]] for g in G], -1)
        v = (P > 0).all(-1)
        e0, e1 = (np.linalg.norm(np.diff(P, axis=i), axis=-1) for i in (0, 1))
        cell = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
        cell &= (np.maximum(e0[:, :-1], e0[:, 1:]) < 12) & (np.maximum(e1[:-1], e1[1:]) < 12)
        yy, xx = np.mgrid[y0:y1:2, x0:x1:2]
        s = known[y0:y1, x0:x1][::2, ::2] > 0
        t = ink[y0:y1, x0:x1][::2, ::2][s] > 0
        gy, gx = yy[s] - 4 * o[0], xx[s] - 4 * o[1]
        ok = cell[gy // 4, gx // 4]
        gy, gx, t = gy[ok], gx[ok], t[ok]
        if t.sum() < 200 or (~t).sum() < 200:
            continue
        Q, N = surface(P, cell)
        new = np.unique(np.floor(Q[gy, gx] / 128).astype(int), axis=0)
        new = {tuple(int(i) for i in (c - np.array(f)) * 128) for c in new for f in np.ndindex(2, 2, 2)}
        if len(cubes | new) > 3000:
            break
        cubes |= new
        out.append(dict(name=boxes[k]["name"], id=int(boxes[k]["id"]), Q=Q, N=N, whole=np.repeat(np.repeat(cell, 4, 0), 4, 1), gy=gy, gx=gx, ink=t))
    return out


def surface(P, cell):
    """Position and normal of every pixel of the window, 4 pixels to a node."""
    H, W = (4 * n for n in cell.shape)
    grid = np.meshgrid(np.arange(H) / 4, np.arange(W) / 4, indexing="ij")
    q = np.stack([nd.map_coordinates(P[..., k], grid, order=1, mode="nearest") for k in range(3)], -1)
    d = lambda a: np.roll(q, -8, a) - np.roll(q, 8, a)
    n = np.cross(d(0), d(1))
    whole = np.repeat(np.repeat(cell, 4, 0), 4, 1).astype("f4")
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    n *= nd.minimum_filter(whole, 25, mode="constant", cval=1)[..., None]
    n = np.stack([nd.uniform_filter(n[..., k], 33, mode="constant") for k in range(3)], -1)
    return q, n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("labels")
    p.add_argument("scroll", choices=SCANS)
    p.add_argument("out", type=Path)
    p.add_argument("--umbilicus", help="centre line of the scroll")
    p.add_argument("--weights", nargs="+", default=[str(HERE.parent / "reader-v3.pth"), str(HERE.parent / "argus-v3.pth")])
    p.add_argument("--theirs", help="results_letters.json of vesuvius-3d-ink, to compare letter by letter")
    p.add_argument("--sheet", action="store_true", help="also read the letters the way read_sheet.py does")
    p.add_argument("--device")
    a = p.parse_args()
    import torch

    from ink3d import flat, points
    from ink3d.volume import Scan, level_zero
    from ink3d.reader import Reader

    device = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    line = None
    if a.umbilicus:
        line = np.array([[q["z"], q["y"], q["x"]] for q in json.load(open(a.umbilicus))["control_points"]], "d")
        line = line[np.argsort(line[:, 0])]
    L = letters(a.labels, a.out / "labels")
    P = np.concatenate([l["Q"][l["gy"], l["gx"]] for l in L])
    N = np.concatenate([l["N"][l["gy"], l["gx"]] for l in L])
    ink = np.concatenate([l["ink"] for l in L])
    which = np.repeat(np.arange(len(L)), [len(l["ink"]) for l in L])
    print(a.scroll, len(L), "letters", len(ink), "pixels", flush=True)
    scan, cache, net = STORE + SCANS[a.scroll], str(a.out / "scan"), Reader(a.weights, device)
    known = {q["id"]: q for q in json.load(open(a.theirs))[a.scroll[5:]]["per_letter"]} if a.theirs else None
    rows = [dict(name=str(l["name"]), id=l["id"]) for l in L]

    def score(name, values, other):
        """One value per letter, the mean over letters, and the difference to a published column."""
        ok = np.isfinite(values)
        each = np.array([auc(values[ok & (which == i)], ink[ok & (which == i)]) for i in range(len(L))])
        print(f"{name}: mean AUC of the letters {each.mean():.3f}, all pixels {auc(values[ok], ink[ok]):.3f}, read {ok.mean():.4f}")
        for w, e in zip(rows, each):
            w[name] = round(float(e), 3)
        if known:
            d = each - np.array([known[w["id"]][other] for w in rows])
            rng = np.random.default_rng(0)
            lo, hi = np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)], (2.5, 97.5))
            what = {"lift": "vesuvius-3d-ink", "mesh": "Argus V3 on the traced sheet"}[other]
            print(f"  against {what}: {d.mean():+.3f} (95% {lo:+.3f} to {hi:+.3f}), higher on {(d > 0).sum()} of {len(d)}", flush=True)

    r, up = points.read(scan, P, N, np.arange(-4, 5), net, line, cache=cache, one_face="both" if a.sheet else False)
    r, one = r if a.sheet else (r, None)
    score("no sheet", r[4], "lift")
    parts = dict(no_sheet=r)
    if a.sheet:
        path, shape, sep = level_zero(scan)
        plain, store = np.full(len(P), np.nan, "f4"), points.Cache(path, sep, cache)
        with flat.workers(Scan(cache, shape, ".")) as pool:
            for i, l in enumerate(L):
                store.all(flat.chunks(l["Q"], l["N"], l["whole"], 1))
                plain[which == i] = np.pad(flat.read(pool, l["Q"], l["N"], l["whole"], 1, up, net, pixel=1), (0, 1), mode="edge")[l["gy"], l["gx"]]
        score("3D, one written side", one[4], "lift")
        score("ordinary reading", plain, "mesh")
        score("read_sheet.py", flat.together(plain, one.mean(0)), "mesh")
        parts.update(one_side=one, ordinary=plain)
    if known:
        for w in rows:
            w.update(vesuvius_3d_ink=known[w["id"]]["lift"], argus_on_the_sheet=known[w["id"]]["mesh"])
    np.savez_compressed(a.out / f"{a.scroll}.npz", ink=ink, which=which, **{k: v.astype("f2") for k, v in parts.items()})
    os.makedirs(a.out, exist_ok=True)
    (a.out / f"{a.scroll}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
