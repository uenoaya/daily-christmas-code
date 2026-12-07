import math

import numpy as np
from PIL import Image

from particle_tree import H, W


def disc(radius):
    r = int(math.ceil(radius + 0.5))
    out = []
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            w = min(1.0, max(0.0, radius + 0.5 - math.hypot(dx, dy)))
            if w > 0.05:
                out.append((dx, dy, w))
    return out


KERNELS = [disc(r) for r in (0.55, 0.95, 1.45, 2.1, 3.0)]


class Splat:
    """Collects dots for one frame and sums them in a single pass."""

    def __init__(self):
        self.index, self.color = [], []

    def add(self, x, y, color, size):
        xi, yi = np.rint(x).astype(np.int64), np.rint(y).astype(np.int64)
        for s, offsets in enumerate(KERNELS):
            pick = size == s
            if not pick.any():
                continue
            px0, py0, c = xi[pick], yi[pick], color[pick]
            for dx, dy, w in offsets:
                px, py = px0 + dx, py0 + dy
                keep = (px >= 0) & (px < W) & (py >= 0) & (py < H)
                self.index.append(py[keep] * W + px[keep])
                self.color.append(c[keep] * w)

    def image(self):
        index = np.concatenate(self.index)
        color = np.concatenate(self.color)
        out = np.empty((H, W, 3), np.float32)
        for k in range(3):
            out[..., k] = np.bincount(index, weights=color[:, k], minlength=W * H).reshape(H, W)
        return out


def box(a, r, axis):
    """Running mean of width 2r+1 along one axis (float, no banding)."""
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r + 1, r)
    total = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis, dtype=np.float64)
    n, width = a.shape[axis], 2 * r + 1
    upper = [slice(None)] * a.ndim
    lower = [slice(None)] * a.ndim
    upper[axis], lower[axis] = slice(width, width + n), slice(0, n)
    return ((total[tuple(upper)] - total[tuple(lower)]) / width).astype(np.float32)


def gauss(light, factor, radius):
    """Blur a float RGB layer cheaply: shrink, blur (three box passes), enlarge."""
    small = light.reshape(H // factor, factor, W // factor, factor, 3).mean(axis=(1, 3))
    r = max(1, int(round(radius / factor)))
    for _ in range(3):
        small = box(box(small, r, 0), r, 1)
    out = np.empty_like(light)
    for k in range(3):
        band = Image.fromarray(np.ascontiguousarray(small[..., k], np.float32))
        out[..., k] = np.asarray(band.resize((W, H), Image.BILINEAR))
    return out
