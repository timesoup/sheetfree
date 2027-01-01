"""Read a scan in its original layout (raw 128-voxel zarr chunks), from disk or over HTTP, and write scores in the same layout."""
import itertools
import json
import os
import shutil
import threading
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

B = 128  # chunk edge
SIZE, PAD = 256, 64  # a cube at position p covers p-64 .. p+192 on every axis


def remote(path):
    return path.startswith(("http://", "https://"))


def public(path):
    """s3://bucket/key as a plain HTTPS address."""
    if path.startswith("s3://"):
        bucket, _, key = path[5:].partition("/")
        path = f"https://{bucket}.s3.amazonaws.com/{key}"
    return path.rstrip("/")


def get(url, tries=8):
    """Bytes at an address, or None where the store has no such chunk."""
    for t in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if t == tries - 1:
                raise
        except OSError:
            if t == tries - 1:
                raise
        time.sleep(min(20, 0.5 * 2 ** t))


def level_zero(path):
    """The full-resolution array of a scan (the zarr itself or its level 0) and its description."""
    for p in (path + "/0", path):
        if remote(path):
            meta = get(p + "/.zarray")
        else:
            meta = open(p + "/.zarray").read() if os.path.exists(p + "/.zarray") else None
        if meta:
            m = json.loads(meta)
            ok = m["chunks"] == [B] * 3 and m["dtype"] in ("|u1", "u1") and m["order"] == "C"
            if not ok or m["compressor"] or m.get("filters") or m.get("fill_value") not in (0, None):
                raise SystemExit(f"{p}: expected raw 8-bit chunks of 128 voxels, as in the original volumes")
            return p, tuple(m["shape"]), m.get("dimension_separator", ".")
    raise SystemExit(f"no .zarray found in {path} or {path}/0")


class Scan:
    """Random access to a scan on disk. Absent chunks are empty air, as the zarr format defines."""

    def __init__(self, path, shape, sep):
        self.path, self.shape, self.sep = path, shape, sep

    def chunk(self, k):
        try:
            v = np.fromfile(f"{self.path}/{self.sep.join(map(str, k))}", "u1")
        except FileNotFoundError:
            return None
        if v.size != B ** 3:
            raise ValueError(f"chunk {k} is damaged: {v.size} bytes")
        return v.reshape(B, B, B)

    def cube(self, pos):
        """The 256-voxel cube at a position. Past the scan's own edge the last voxels repeat."""
        lo = [max(p - PAD, 0) for p in pos]
        hi = [min(p - PAD + SIZE, n) for p, n in zip(pos, self.shape)]
        out = np.zeros([b - a for a, b in zip(lo, hi)], "u1")
        for k in itertools.product(*[range(a // B, (b - 1) // B + 1) for a, b in zip(lo, hi)]):
            v = self.chunk(k)
            if v is None:
                continue
            a = [max(i, q * B) for i, q in zip(lo, k)]
            b = [min(j, q * B + B) for j, q in zip(hi, k)]
            here = tuple(slice(i - o, j - o) for i, j, o in zip(a, b, lo))
            out[here] = v[tuple(slice(i - q * B, j - q * B) for i, j, q in zip(a, b, k))]
        if out.shape == (SIZE,) * 3:
            return out
        return np.pad(out, [(a - (p - PAD), p - PAD + SIZE - b) for a, b, p in zip(lo, hi, pos)], mode="edge")


class Download:
    """Fetch chunk layers of a remote scan just ahead of the reader and delete them once used."""

    def __init__(self, url, shape, sep, folder, first, end, around, ahead=4, threads=64):
        self.url, self.sep, self.folder, self.ahead, self.around = url, sep, folder, ahead, around
        self.first, self.end, self.at, self.ready, self.error = first, end, first, set(), None
        self.wake = threading.Condition()
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder)
        self.pool = ThreadPoolExecutor(threads)
        threading.Thread(target=self.run, daemon=True).start()

    def one(self, k):
        d = get(f"{self.url}/{self.sep.join(map(str, k))}")
        if d is None:
            return
        if len(d) != B ** 3:
            raise OSError(f"chunk {k}: {len(d)} bytes arrived")
        if any(d):
            p = f"{self.folder}/{'.'.join(map(str, k))}"
            with open(p + ".part", "wb") as f:
                f.write(d)
            os.replace(p + ".part", p)

    def run(self):
        try:
            for z in range(self.first, self.end):
                with self.wake:
                    self.wake.wait_for(lambda: z - self.at <= self.ahead)
                for _ in self.pool.map(self.one, [(z, y, x) for y in self.around[0] for x in self.around[1]]):
                    pass
                with self.wake:
                    self.ready.add(z)
                    self.wake.notify_all()
        except BaseException as e:
            with self.wake:
                self.error = e
                self.wake.notify_all()

    def wait(self, layers):
        with self.wake:
            self.wake.wait_for(lambda: self.error or all(z in self.ready for z in layers))
        if self.error:
            raise RuntimeError("the scan could not be downloaded") from self.error

    def has(self, layers):
        return self.error is not None or all(z in self.ready for z in layers)

    def used(self, below):
        """Chunk layers under this one are finished with."""
        with self.wake:
            old, self.at = self.at, max(self.at, below)
            self.wake.notify_all()
        if self.at > old:
            for f in os.listdir(self.folder):
                if f[0].isdigit() and int(f.split(".")[0]) < self.at:
                    os.remove(f"{self.folder}/{f}")


def encode(x):
    """Score to byte. 0 is kept for 'not read'."""
    return np.clip(np.rint((x + 0.5) * 127.5), 0, 254).astype("u1") + 1


class Scores:
    """Add up overlapping cubes and write finished layers of 128 voxels, aligned with the scan.

    Cubes overlap on a grid shifted by 64 voxels, so each output layer is joined from two shifted ones.
    A layer is marked done once it is complete on disk; an interrupted run starts again from the first
    layer without a mark and gives the same bytes.
    """

    def __init__(self, out, shape, settings, first, end, box=None):
        self.out, self.shape, self.n = out, shape, [-(-s // B) for s in shape]
        self.box = box or ((0, self.n[1]), (0, self.n[2]))  # chunks of each layer to write
        self.array, self.tmp, self.marks = f"{out}/0", f"{out}/work", f"{out}/done"
        text = json.dumps(settings, indent=1)
        if os.path.exists(f"{out}/settings.json"):
            if open(f"{out}/settings.json").read() != text:
                raise SystemExit(f"{out} holds a run with other settings. Use a new folder.")
        else:
            if os.path.exists(out) and os.listdir(out):
                raise SystemExit(f"{out} is not empty")
            os.makedirs(self.array)
            os.makedirs(self.marks)
            meta = dict(
                zarr_format=2,
                shape=list(shape),
                chunks=[B] * 3,
                dtype="|u1",
                order="C",
                fill_value=0,
                compressor=dict(id="zlib", level=1),
                filters=None,
                dimension_separator="/",
            )
            note = dict(score="(value - 1) / 127.5 - 0.5, and 0 means not read", suggested_display=[0.4, 1.0])
            json.dump(meta, open(f"{self.array}/.zarray", "w"))
            json.dump(note, open(f"{self.array}/.zattrs", "w"))
            json.dump(dict(zarr_format=2), open(f"{out}/.zgroup", "w"))
            axes = [dict(name=a, type="space") for a in "zyx"]
            sets = [dict(path="0", coordinateTransformations=[dict(type="scale", scale=[1.0] * 3)])]
            json.dump(dict(multiscales=[dict(version="0.4", axes=axes, datasets=sets)]), open(f"{out}/.zattrs", "w"))
            open(f"{out}/settings.json", "w").write(text)
        self.layers = [z for z in range(first, end) if not os.path.exists(f"{self.marks}/{z}")]
        shutil.rmtree(self.tmp, ignore_errors=True)
        if self.layers:
            os.makedirs(self.tmp)

    def around(self, k):
        """Chunk rows and columns within k of the box."""
        return [range(max(a - k, 0), min(b + k, n)) for (a, b), n in zip(self.box, self.n[1:])]

    def cubes(self):
        """Cube positions this run still needs, bottom to top."""
        shifted = sorted({z + i for z in self.layers for i in (0, 1)})
        rows = sorted({k - i for k in shifted for i in (0, 1) if 0 <= k - i < self.n[0]})
        C = [(z * B, y * B, x * B) for z in rows for y in self.around(1)[0] for x in self.around(1)[1]]
        self.keep, self.want, self.left, self.sums = set(shifted), {}, {}, {}
        for c in C:
            for k in self.touched(c):
                if k not in self.want:
                    self.want[k] = 0
                    self.left[k[0]] = self.left.get(k[0], 0) + 1
                self.want[k] += 1
        self.queue, self.lock = sorted(self.layers), threading.Lock()
        self.pool, self.joiner, self.jobs = ThreadPoolExecutor(4), ThreadPoolExecutor(1), []
        return C

    def touched(self, pos):
        k = [p // B for p in pos]
        return [q for q in itertools.product(*[(i, i + 1) for i in k]) if q[0] in self.keep]

    def add(self, pos, num, den):
        for k in self.touched(pos):
            q = tuple(slice((i - p // B) * B, (i - p // B) * B + B) for i, p in zip(k, pos))
            a = self.sums.setdefault(k, np.zeros((2, B, B, B), "f4"))
            a[0] += num[q]
            a[1] += den[q]

    def finished(self, pos):
        """This cube has been added, or was empty."""
        for k in self.touched(pos):
            self.want[k] -= 1
            if not self.want[k]:
                del self.want[k]
                self.jobs.append(self.pool.submit(self.write, k, self.sums.pop(k, None)))
        while self.jobs and (self.jobs[0].done() or len(self.jobs) > 64):
            self.jobs.pop(0).result()  # a failed write stops the run

    def write(self, k, a):
        if a is not None:
            v = np.where(a[1] > 1e-6, encode(a[0] / np.maximum(a[1], 1e-9)), 0).astype("u1")
            v.tofile(f"{self.tmp}/{'.'.join(map(str, k))}")
        with self.lock:
            self.left[k[0]] -= 1
            while self.queue and not self.left[self.queue[0]] and not self.left[self.queue[0] + 1]:
                self.jobs.append(self.joiner.submit(self.join, self.queue.pop(0)))

    def join(self, z):
        list(self.pool.map(lambda c: self.chunk(z, *c), itertools.product(*self.around(0))))
        open(f"{self.marks}/{z}", "w").close()
        for f in os.listdir(self.tmp):
            if int(f.split(".")[0]) <= z:
                os.remove(f"{self.tmp}/{f}")
        print(f"finished z {z * B} to {min(z * B + B, self.shape[0])}", flush=True)

    def chunk(self, z, y, x):
        H = B // 2
        out = np.zeros((B, B, B), "u1")
        for c in itertools.product((0, 1), repeat=3):
            try:
                v = np.fromfile(f"{self.tmp}/{z + c[0]}.{y + c[1]}.{x + c[2]}", "u1").reshape(B, B, B)
            except FileNotFoundError:
                continue
            out[tuple(slice(H * i, H * i + H) for i in c)] = v[tuple(slice(H * (1 - i), H * (1 - i) + H) for i in c)]
        # nothing is scored outside the scan itself
        for ax, (k, n) in enumerate(zip((z, y, x), self.shape)):
            out[(slice(None),) * ax + (slice(max(n - k * B, 0), None),)] = 0
        if out.any():
            p = f"{self.array}/{z}/{y}/{x}"
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p + ".part", "wb") as f:
                f.write(zlib.compress(out.tobytes(), 1))
            os.replace(p + ".part", p)

    def close(self):
        while self.jobs:
            self.jobs.pop(0).result()
        self.pool.shutdown()
        self.joiner.shutdown()
        if self.want or self.queue:
            raise RuntimeError("some layers were left unfinished")
        shutil.rmtree(self.tmp)
