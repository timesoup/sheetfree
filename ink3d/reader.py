"""A flat ink reader applied along the fitted sheets of one cube, then turned back into a score for every voxel (GPU).

windows   17-voxel-deep slabs centred on each of the 57 levels, sampled straight from the cube
score     two readings of each slab at opposed rotations, averaged: one by Reader V3 and one by Argus V3,
          or both by the same network when only one is given
blend     contrast against nearby depths, then back to the cube's own voxels with smooth weights
"""
import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch.nn import functional as F

GAIN = 0.85  # how strongly nearby depths are subtracted
KNOWN = {  # SHA-256 of the two public files this was tested with; both hold the same kind of network
    "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a": "Reader V3",
    "2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3": "Argus V3",
}


def digest(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def network(s, x):
    a = F.leaky_relu

    def layer(v, conv, norm, stride=1):
        w = s[conv + ".weight"]
        f = F.conv3d if v.ndim == 5 else F.conv2d
        v = f(v, w, s.get(conv + ".bias"), stride=stride, padding=w.shape[-1] // 2)
        return F.instance_norm(v, weight=s[norm + ".weight"], bias=s[norm + ".bias"])

    def block(v, p, stride=1):
        return layer(v, p + ".conv", p + ".norm", stride)

    for i in (0, 3):
        x = a(layer(x, f"depth_fusion.features.{i}", f"depth_fusion.features.{i+1}"))
    p = "depth_fusion.attention_logits"
    attn = F.conv3d(x, s[p + ".weight"], s[p + ".bias"]).softmax(2)
    x = torch.cat(((attn * x).sum(2), x.amax(2)), 1)
    enc = "network.shared_encoder."
    x = a(block(x, enc + "stem.convs.0"))
    skips = []
    for stage, n in enumerate([1, 3, 4, 6, 6, 6]):
        for j in range(n):
            p = enc + f"stages.{stage}.blocks.{j}"
            down = stage > 0 and j == 0
            residual = F.avg_pool2d(x, 2) if down else x
            if p + ".skip.1.conv.weight" in s:
                residual = block(residual, p + ".skip.1")
            x = a(block(x, p + ".conv1", 2 if down else 1))
            x = a(block(x, p + ".conv2") + residual)
        skips.append(x)
    for i, skip in enumerate(reversed(skips[:-1])):
        pre = "network.shared_decoder."
        p = pre + "transpconvs." + str(i)
        x = F.conv_transpose2d(x, s[p + ".weight"], s[p + ".bias"], stride=2)
        x = a(block(torch.cat((x, skip), 1), pre + f"stages.{i}.convs.0"))
    p = "network.task_heads.ink"
    return F.conv2d(x, s[p + ".weight"], s[p + ".bias"]).sigmoid()[:, 0]


def trilinear(vol, z, y, x, pad="border"):
    """Values of a (D, H, W) tensor at fractional voxel positions. "reflection" mirrors about the outer voxel edges."""
    D, H, W = vol.shape
    q = torch.stack(((2 * x + 1) / W - 1, (2 * y + 1) / H - 1, (2 * z + 1) / D - 1), -1)
    shape = q.shape[:-1]
    q = q.reshape(1, shape[0], -1, shape[-1], 3)
    v = F.grid_sample(vol[None, None], q, mode="bilinear", padding_mode=pad, align_corners=False)
    return v[0, 0].reshape(shape)


def normalisation(hist):
    """Reader V3's own scaling (clip to the 1st and 99th percentile, median, MAD) as a 256-entry table per slab."""
    out = np.empty((len(hist), 256), "f4")
    n = int(hist[0].sum())
    rank = (n - 1) * np.array([0.01, 0.99])
    below, above = np.floor(rank).astype(int), np.ceil(rank).astype(int)
    middle = [(n - 1) // 2, n // 2]
    for k, h in enumerate(hist):
        c = np.cumsum(h)
        lo, hi = np.searchsorted(c, below, side="right"), np.searchsorted(c, above, side="right")
        clip = (lo + (hi - lo) * (rank - below)).astype("f4")
        v = np.arange(256, dtype="f4").clip(*clip)
        median = v[np.searchsorted(c, middle, side="right")].mean()
        d = abs(v - median)
        order = np.argsort(d)
        mad = d[order[np.searchsorted(np.cumsum(h[order]), middle, side="right")]].mean()
        scale = 1.4826 * mad
        if scale < 1e-6:
            level = np.arange(256.0)
            mean = (h * level).sum() / n
            scale = float(np.sqrt((h * (level - mean) ** 2).sum() / n)) or float(np.ptp(clip) / 2) or 1.0
        out[k] = (v - median) / scale
    return out


def gaussian(n, sigma):
    """A Gaussian filter of length n with mirrored ends, as a matrix."""
    r = int(3 * sigma + 0.5)
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    w /= w.sum()
    M = np.zeros((n, n))
    for i in range(n):
        for j, q in zip(range(i - r, i + r + 1), w):
            j %= 2 * n
            M[i, j if j < n else 2 * n - 1 - j] += q
    return M.astype("f4")


class Reader:
    def __init__(self, weights, device, batch=19):
        """weights: one or two checkpoint files. Other checkpoints of the same network work too, but are untested."""
        self.device, self.batch = torch.device(device), batch
        gpu = self.device.type in ("cuda", "mps")
        kind = torch.float16 if gpu else torch.float32
        files = [weights] if isinstance(weights, (str, bytes)) or hasattr(weights, "read_bytes") else list(weights)
        load = lambda f: torch.load(f, map_location="cpu", weights_only=True)["model"]
        self.models = [{k: v.to(self.device).to(kind) for k, v in load(f).items()} for f in files]
        self.kind = kind
        self.net = torch.compile(network) if self.device.type == "mps" else network
        self.pool = ThreadPoolExecutor(8)
        T = lambda a: torch.tensor(a, device=self.device, dtype=torch.float32)
        self.uv = torch.arange(256, device=self.device, dtype=torch.float32) - 127.5
        self.across_depth, self.across_sheet = T(gaussian(57, 6.0)), T(gaussian(32, 1.0))
        self.edge = T(0.5 - 0.5 * np.cos(np.pi * np.clip((127.5 - abs(np.arange(256) - 127.5)) / 64, 0, 1)))
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

    @torch.inference_mode()
    def windows(self, ct, R, shift):
        """(57, 17, 256, 256) bytes, sampled once from the original cube along the fitted levels."""
        d, uv = self.device, self.uv
        cube = torch.from_numpy(ct).to(d, non_blocking=True).float()
        height = F.interpolate(shift[None], size=(256, 256), mode="bilinear", align_corners=False)[0]
        flat = 127.5 + R[:, 1, None, None] * uv[None, :, None] + R[:, 2, None, None] * uv[None, None, :]
        planes = torch.arange(-8, 9, device=d, dtype=torch.float32)[None, :, None, None]
        level = torch.arange(57, device=d)
        out = torch.empty((57, 17, 256, 256), dtype=torch.uint8, device=d)
        for a in range(0, 57, 8):
            h = height[level[a : a + 8]] + (level[a : a + 8, None, None] - 28) * 4.0
            t = h[:, None] + planes
            v = trilinear(cube, *[flat[k] + R[k, 0] * t for k in range(3)], pad="reflection")
            out[a : a + 8] = (v + 0.5).floor_().clamp_(0, 255).to(torch.uint8)
        return out

    def histograms(self, w, shifted):
        if self.device.type != "mps":
            return torch.bincount(shifted.reshape(-1), minlength=len(w) * 256).reshape(len(w), 256).cpu().numpy()
        c = w.cpu()  # counting is very slow on MPS
        return np.stack(list(self.pool.map(lambda x: torch.bincount(x.reshape(-1), minlength=256).numpy(), c)))

    def forward(self, X, which):
        n = len(X)
        if n < self.batch and self.device.type == "mps":  # one fixed size, so it compiles once
            X = torch.cat([X, X.new_zeros((self.batch - n,) + X.shape[1:])])
        return self.net(self.models[which], X.to(self.kind)[:, None])[:n].float()

    @torch.inference_mode()
    def score(self, w, side):
        """(57, 256, 256) ink probabilities. Two opposed rotations are averaged, which pair alternates with depth.
        With two networks each takes one of the two rotations, and they swap every other pair of levels.

        side is +1 or -1, or 0 for an unknown written side, when both faces are averaged."""
        n = len(w)
        shifted = w.reshape(n, -1).int() + torch.arange(n, device=self.device, dtype=torch.int32)[:, None] * 256
        table = torch.from_numpy(normalisation(self.histograms(w, shifted))).to(self.device).to(self.kind).reshape(-1)
        sides = (side,) if side else (1, -1)
        m = len(self.models)
        jobs = [(i, s, (i % 2 + 2 * half) % 4, (half + i // 2) % m) for i in range(n) for s in sides for half in (0, 1)]
        batches = []
        for which in range(m):
            own = [j for j in jobs if j[3] == which]
            batches += [own[a : a + self.batch] for a in range(0, len(own), self.batch)]
        P = torch.zeros((n, 256, 256), device=self.device)
        for some in batches:
            X = torch.empty((len(some), 17, 256, 256), device=self.device, dtype=self.kind)
            first, last = some[0][0], some[-1][0] + 1
            W = table[shifted[first:last]].reshape(last - first, 17, 256, 256)
            for k, (i, s, turn, _) in enumerate(some):
                x = W[i - first]
                x = x.flip(0) if s < 0 else x
                X[k] = torch.rot90(x, turn, (-2, -1)) if turn else x
            y = self.forward(X, some[0][3])
            for k, (i, s, turn, _) in enumerate(some):
                P[i] += (torch.rot90(y[k], -turn, (-2, -1)) if turn else y[k]) / (2 * len(sides))
        return (P * 255).round_().div_(255)

    @torch.inference_mode()
    def blend(self, P, R, shift):
        """Contrast against nearby depths, then a value and a weight for each voxel of the cube."""
        d, uv = self.device, self.uv
        low = P.reshape(57, 32, 8, 32, 8).mean((2, 4))
        low = torch.einsum("ai,ijk->ajk", self.across_depth, low)
        low = torch.einsum("bj,ajk->abk", self.across_sheet, low)
        low = torch.einsum("ck,abk->abc", self.across_sheet, low)
        low = F.interpolate(low[None], size=(256, 256), mode="bilinear", align_corners=False)[0]
        contrast = P + GAIN * (P - low)

        # which level lies at each height, for every knot of the fitted surfaces
        heights = (torch.arange(57, device=d)[:, None, None] - 28) * 4.0 + shift
        columns = heights.permute(1, 2, 0).reshape(1024, 57).contiguous()
        z = torch.arange(-112, 113, device=d, dtype=torch.float32).expand(1024, 225).contiguous()
        i = (torch.searchsorted(columns, z, right=True) - 1).clamp_(0, 55)
        a, b = columns.gather(1, i), columns.gather(1, i + 1)
        level = (i + ((z - a) / (b - a)).clamp_(0, 1)).reshape(32, 32, 225).permute(2, 0, 1).contiguous()

        num = torch.empty((256, 256, 256), device=d)
        den = torch.empty_like(num)
        for k in range(0, 256, 32):
            s = slice(k, k + 32)
            q = [
                uv[s, None, None] * R[0, j] + uv[None, :, None] * R[1, j] + uv[None, None, :] * R[2, j]
                for j in range(3)
            ]
            w = torch.ones_like(q[0])
            for reach, x in zip((112.0, 127.5, 127.5), q):  # fade out at the edges of the fitted frame
                w *= 0.5 - 0.5 * torch.cos(torch.pi * ((reach - x.abs()) / 36).clamp_(0, 1))
            ky, kx = (q[1] / 8 + 15.5).clamp_(0, 31), (q[2] / 8 + 15.5).clamp_(0, 31)
            at = trilinear(level, (q[0] + 112).clamp_(0, 224), ky, kx).clamp_(0, 56)
            v = trilinear(contrast, at, (q[1] + 127.5).clamp_(0, 255), (q[2] + 127.5).clamp_(0, 255))
            w *= (self.edge[s, None, None] * self.edge[None, :, None] * self.edge[None, None, :]).clamp_min_(1e-3)
            num[s], den[s] = v * w, w
        return num.half(), den.half()

    def __call__(self, item):
        ct, R, shift, side = item
        R, shift = torch.from_numpy(R).to(self.device), torch.from_numpy(shift).to(self.device)
        return self.blend(self.score(self.windows(ct, R, shift), side), R, shift)
