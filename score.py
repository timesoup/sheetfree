"""Score a sampled ink volume against ink labels.

    python score.py labels.npz sampled.npy

labels.npz   ink and mask, 2 pixels per surface grid step; mask marks where the labels are trusted
sampled.npy  output of sample_sheet.py

The depth is fixed in advance: the mean of the nine voxels centred on the surface. Other depths are
printed to show that the signal belongs to this sheet. 95% ranges resample blocks of about 1 cm.
"""
import sys

import numpy as np
from scipy.stats import rankdata


def auc(score, ink):
    r, n = rankdata(np.asarray(score, np.float64)), int(ink.sum())
    return (r[ink].sum() - n * (n + 1) / 2) / (n * (len(ink) - n))


def main(labels, sampled, block=290, draws=1000):
    z, K = np.load(labels), np.load(sampled)
    mid = K.shape[0] // 2
    double = lambda a: np.repeat(np.repeat(a, 2, 0), 2, 1)
    ink, mask = double(z["ink"]).astype(bool), double(z["mask"]).astype(bool)
    h, w = min(ink.shape[0], K.shape[1]), min(ink.shape[1], K.shape[2])
    use = mask[:h, :w] & np.isfinite(K[:, :h, :w]).all(0)
    every4 = np.zeros_like(use)
    every4[::4, ::4] = True
    use &= every4
    y = ink[:h, :w][use]
    at = lambda d: K[mid + d - 4 : mid + d + 5, :h, :w].mean(0)[use].astype(np.float64)
    print("labelled points", len(y), "ink share", round(float(y.mean()), 3))
    print("AUC by depth", {d: round(float(auc(at(d), y)), 3) for d in range(-mid + 4, mid - 3, 4)})
    r, c = np.nonzero(use)
    blocks, ids = np.unique((r // block) * 1000 + c // block, return_inverse=True)
    rng, s = np.random.default_rng(0), at(0)
    values, rank = np.unique(s, return_inverse=True)
    bins = 2 * rank + y
    n = len(blocks)
    boot = []
    for _ in range(draws):
        freq = np.bincount(rng.integers(0, n, n), minlength=n)
        counts = np.bincount(bins, weights=freq[ids], minlength=2 * len(values))
        neg, pos = counts[::2], counts[1::2]
        pairs = pos.sum() * neg.sum()
        boot.append((pos * (neg.cumsum() - 0.5 * neg)).sum() / pairs if pairs else np.nan)
    cut = np.quantile(s[y], 0.2)
    hit = np.mean(s[y] >= cut)
    print(f"depth 0: AUC {auc(s, y):.3f}, 95% range {np.nanquantile(boot, 0.025):.3f} to {np.nanquantile(boot, 0.975):.3f}, blank called ink when {hit:.1%} of ink is found {np.mean(s[~y] >= cut):.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(*sys.argv[1:3])
