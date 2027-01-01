"""Sheet geometry of one cube, estimated from that cube alone (CPU).

axes      the dominant sheet direction, from a structure tensor at the cube's centre
levels    57 curved, ordered depth levels that follow the local sheets
side      which face is the recto, from the papyrus fibres, else from the centre line
"""
import numpy as np
from scipy import fft
from scipy import ndimage as ndi

SHAPE = (57, 32, 32)  # depth levels four voxels apart, knots eight voxels apart
MIN_EVIDENCE = 0.20
MAX_AXIAL = 0.92


def axes(ct):
    # Structure tensor over local CT only, expressed in z,y,x array order.
    a = ct[55:137, 55:137, 55:137].astype("f")
    q = np.arange(80) - 39.5
    w = np.exp(-0.5 * (q / 16.0) ** 2).astype("f")
    weight = (w[:, None, None] * w[None, :, None] * w[None, None, :]).ravel()
    slices = (slice(1, -1),) * 3
    grad = []
    for i in range(3):
        u = list(slices)
        v = list(slices)
        u[i] = slice(2, None)
        v[i] = slice(None, -2)
        grad.append((a[tuple(u)] - a[tuple(v)]).ravel())
    g = np.array(grad)
    energy = (g * weight[None, :]) @ g.T
    eigen, mat = np.linalg.eigh(energy)
    normal = mat[:, -1].astype(float)
    if normal[np.argmax(abs(normal))] < 0:
        normal = -normal
    up = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.92 else np.array([0.0, 1.0, 0.0])
    up -= normal * np.dot(up, normal)
    up /= np.linalg.norm(up)
    across = np.cross(normal, up)
    return np.column_stack([normal, up, across]), float(eigen[-1] / max(1.0, float(eigen.sum())))


def _slopes(ct, r):
    # At 2x2x2 native voxel pitch, tensors measure the component of the local
    # surface normal relative to the dominant orientation of this one crop.
    x = ct.reshape(128, 2, 128, 2, 128, 2).mean((1, 3, 5), dtype="f")
    frame = ndi.affine_transform(
        x, r, 63.5 - r @ np.array([60.0, 63.5, 63.5]), output_shape=(121, 128, 128), order=1, mode="reflect",
    )
    z, y, x = np.gradient(ndi.gaussian_filter(frame, 0.85, truncate=3))

    def tensor(u):
        k = ndi.gaussian_filter((z * u).reshape(121, 32, 4, 32, 4).mean((2, 4)), (3, 1.45, 1.45), truncate=3)
        return k[4:-4:2]

    # Pull low-contrast blocks back toward the crop normal.
    zz = tensor(z)
    return (
        (tensor(y) / (zz + 6.0)).clip(-0.75, 0.75),
        (tensor(x) / (zz + 6.0)).clip(-0.75, 0.75),
    )


def _sample(a, q):
    return ndi.map_coordinates(a, q, order=1, mode="nearest", prefilter=False)


def _eigenvalues(n):
    return (4 * np.sin(np.arange(n) * np.pi / (2 * n)) ** 2).astype("f")


def _integrate(dy, dx):
    # A measured gradient points across the sheet. The height slope has the
    # opposite sign. Use the mean slope at the endpoints of each 8-voxel edge.
    rhs = np.zeros_like(dy)
    y = -4 * (dy[:, 1:] + dy[:, :-1])
    x = -4 * (dx[:, :, 1:] + dx[:, :, :-1])
    rhs[:, 1:] += y
    rhs[:, :-1] -= y
    rhs[:, :, 1:] += x
    rhs[:, :, :-1] -= x

    # Neumann Poisson solve. A weak depth penalty couples nearby levels.
    # The ratio of squared lateral to depth pitch is four.
    lateral = _eigenvalues(32)
    den = 4 * 0.05 * _eigenvalues(57)[:, None, None] + np.add.outer(lateral, lateral)[None]
    spectrum = fft.dctn(rhs, norm="ortho", workers=1) / np.maximum(den, 1e-7)
    spectrum[:, 0, 0] = 0
    shift = fft.idctn(spectrum, norm="ortho", workers=1)

    # Adjacent physical heights must stay two to six voxels apart. Restore
    # the mean of each depth column after bounding its increments.
    result = np.zeros_like(shift)
    np.cumsum(np.diff(shift, axis=0).clip(-2, 2), axis=0, out=result[1:])
    return result + (shift - result).mean(0)


def levels(ct, rotation):
    dy, dx = _slopes(ct, rotation)
    shift = _integrate(dy, dx)
    grid = np.indices(SHAPE, dtype="f")
    for _ in range(3):
        # Re-evaluate slopes where each level now lies in the original crop.
        q = grid.copy()
        q[0] += shift * 0.25
        correction = _integrate(_sample(dy, q), _sample(dx, q))
        shift = shift * (1 - 0.65) + correction * 0.65
    if not (np.isfinite(shift).all() and np.max(abs(np.diff(shift, axis=0))) < 2.0001):
        raise ValueError("unordered depth levels")
    return shift


def evidence(ct, normal):
    """Signed fiber-density asymmetry relative to a unit normal in ZYX order.

    The scan Z axis approximates the scroll axis. A positive result favors
    the supplied normal. Zero denotes insufficient directional information.
    No score from another crop, network, or surface is needed.
    """
    n = np.asarray(normal).astype(float)
    if abs(n[0]) >= MAX_AXIAL:
        return 0.0
    n /= np.linalg.norm(n)
    up = np.array([1.0, 0.0, 0.0]) - n[0] * n
    up /= np.linalg.norm(up)
    matrix = 2 * np.column_stack([n, up, np.cross(n, up)])
    # Everything comes from this cube. Reflect at the outer corners of
    # the rotated working grid and discard margins before scoring.
    a = ndi.affine_transform(
        ct,
        matrix,
        127.5 - matrix @ np.array([50.0, 34.5, 34.5]),
        output_shape=(101, 70, 70),
        order=1,
        output="f",
        mode="reflect",
    )

    def smooth(x):
        return ndi.gaussian_filter(x, (1.25, 2, 2), truncate=2.7)

    depth, row, column = np.gradient(ndi.gaussian_filter(a, 0.65, truncate=2.7))
    power = smooth(depth * depth) + 1

    def residual(u):
        # Remove the part of a lateral gradient explained by local tilt.
        return np.maximum(smooth(u * u) - smooth(u * depth) ** 2 / power, 0)

    vertical = residual(row)
    lateral = residual(column)
    fibers = (vertical - lateral) / (vertical + lateral + 5)

    def center(x):
        v = x[16:-16, 5:-5, 5:-5].copy()
        v -= v.mean(axis=0, keepdims=True)
        return v / max(0.001, float(v.std()))

    p, b = center(fibers), center(smooth(a))
    # The recto tends to have transverse fibers. Compare density four
    # native voxels to either side of the same transverse-fiber response.
    return float(np.mean(p[2:] * b[:-2] - p[:-2] * b[2:]))


def side(ct, normal, fallback):
    """+1 or -1. Fibres decide when they are clear, otherwise the side facing the centre line (0 = unknown)."""
    score = evidence(ct, normal)
    return int(np.sign(score)) if abs(score) >= MIN_EVIDENCE else int(fallback)


def facing(centre, rotation, line):
    """The side of the sheet that faces the scroll's centre line. line: rows of z, y, x."""
    if line is None or not line[0, 0] <= centre[0] <= line[-1, 0]:
        return 0
    middle = np.array([np.interp(centre[0], line[:, 0], c) for c in line[:, 1:].T])
    return -int(np.sign((centre[1:] - middle) @ rotation[1:, 0]))


def fit(ct, centre, line):
    """Everything the reader needs to know about one 256-voxel cube: axes, level heights, written side."""
    rotation, _ = axes(ct[32:224, 32:224, 32:224])
    if not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-5) or np.linalg.det(rotation) <= 0:
        raise ValueError("need a proper rotation")
    shift = levels(ct, rotation)
    return rotation.astype("f4"), shift.astype("f4"), side(ct, rotation[:, 0], facing(centre, rotation, line))
