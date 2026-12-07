#!/usr/bin/env python3
"""虚焦光圈 → 对焦成树的粒子圣诞树，竖屏 1080×1920，首尾相接可循环。

  python3 -B bokeh_tree.py                     导出 bokeh_tree.mp4
  python3 -B bokeh_tree.py --shot a.png --time 5
  python3 -B bokeh_tree.py --text "圣诞快乐"
"""
import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from splat_helpers import Splat, box, gauss
from particle_tree import FPS, H, W, composite, save_video, script_text, smooth

SECONDS = 12.0
TAU = 2 * math.pi
CX = W * 0.5
BASE_Y = 1430
SCALE = 1010
CAMERA = 3.6
TILT = 0.27


def crown(y):
    """Radius of the crown at height y."""
    return 0.012 + 0.350 * np.clip((1.0 - y) / 0.86, 0, 1) ** 0.95


def blur_amount(t):
    """1 = fully out of focus, 0 = sharp. Equal at both ends, so the video loops."""
    t %= SECONDS
    if t < 3.4:
        return float(1 - smooth((t - 0.25) / 3.0))
    return float(smooth((t - 10.7) / 1.3))


def ring_mask(radius):
    """The look of one out-of-focus light: soft disc with a brighter, slightly toothed rim."""
    size = int(radius * 2 + 5)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) - (size - 1) / 2
    d = np.hypot(xx, yy) / radius
    teeth = 1 + 0.055 * np.cos(np.arctan2(yy, xx) * 9)
    d = d / teeth
    body = np.clip((1 - d) * radius * 0.7 + 0.5, 0, 1)
    rim = np.exp(-((d - 0.74) / 0.17) ** 2)
    return body * (0.30 + 0.70 * rim)


RINGS = {r: ring_mask(r) for r in range(2, 41)}


def add_ring(light, x, y, radius, color):
    mask = RINGS[int(min(max(radius, 2), 40))]
    h = mask.shape[0]
    x0, y0 = int(x) - h // 2, int(y) - h // 2
    left, top = max(0, -x0), max(0, -y0)
    right, bottom = min(h, W - x0), min(h, H - y0)
    if right > left and bottom > top:
        light[y0 + top:y0 + bottom, x0 + left:x0 + right] += mask[top:bottom, left:right, None] * color


class Scene:
    def __init__(self, text="Merry Christmas 2026"):
        rng = np.random.default_rng(12)
        self._make_tree(rng)
        self._make_ground(rng)
        self._make_snow(rng)
        self._make_ribbon(rng)
        self._make_backdrop()
        self.star = self._make_star()
        self.text = script_text(text, 112) if text else None


    def _make_tree(self, rng):
        pos, col, size = [], [], []
        greens = np.array([[8, 82, 24], [16, 138, 34], [40, 190, 48], [128, 226, 78], [20, 150, 96]], np.float32)

        def push(p, c, s):
            pos.append(p)
            col.append(c)
            size.append(s)

        branches = 150
        for b in range(branches):
            f = (b + rng.random() * 0.7) / branches
            y0 = 0.160 + 0.785 * f ** 1.10
            az = b * math.pi * (3 - math.sqrt(5)) + rng.uniform(-0.2, 0.2)
            length = float(crown(y0)) * rng.uniform(0.72, 1.13)
            n = int(130 + 1050 * length)
            s = rng.random(n) ** 0.7
            droop = -0.27 * length * s + 0.21 * length * s ** 3
            spread = length * 0.19 * (1 - s * 0.72)
            side = rng.normal(0, 0.45, n) * spread
            along = s * length
            x = np.cos(az) * along - np.sin(az) * side
            z = np.sin(az) * along + np.cos(az) * side
            y = y0 + droop + rng.normal(0, 0.0045, n) - np.abs(side) * 0.16
            c = greens[rng.integers(0, len(greens), n)] * rng.uniform(0.75, 1.15, (n, 1))
            c *= 1.55 if rng.random() < 0.22 else 1.0
            c *= (0.36 + 1.20 * s ** 1.5)[:, None]
            frost = (s > 0.80) & (rng.random(n) < 0.10)
            c[frost] = (200, 232, 255)
            push(np.column_stack([x, y, z]), c, rng.choice([0, 1, 2, 3], n, p=[0.38, 0.46, 0.14, 0.02]))

        n = 2600
        y = rng.uniform(0.20, 0.985, n)
        r = crown(y) * rng.random(n) ** 0.7 * 0.6
        a = rng.uniform(0, TAU, n)
        push(np.column_stack([np.cos(a) * r, y, np.sin(a) * r]),
             greens[rng.integers(0, 3, n)] * 0.5, np.zeros(n, int))

        n = 900
        y = rng.uniform(0.0, 0.24, n)
        a = rng.uniform(0, TAU, n)
        push(np.column_stack([np.cos(a) * 0.030, y, np.sin(a) * 0.030]),
             np.tile(np.array([40, 24, 20], np.float32), (n, 1)), np.ones(n, int))

        self.pos = np.concatenate(pos)
        self.col = np.concatenate(col).astype(np.float32)
        self.size = np.concatenate(size)
        count = len(self.pos)
        self.phase = rng.uniform(0, TAU, count)
        self.speed = rng.integers(8, 30, count)
        self.bokeh = rng.choice(np.where(self.col[:, 1] > 90)[0], 520, replace=False)

        n = 80
        y = rng.uniform(0.22, 0.82, n)
        a = np.arange(n) * 2.39996
        r = crown(y) * rng.uniform(0.80, 0.97, n)
        self.bauble = np.column_stack([np.cos(a) * r, y - 0.035, np.sin(a) * r])
        self.bauble_col = np.where((np.arange(n) % 4 == 0)[:, None],
                                   np.array([255, 176, 40], np.float32), np.array([255, 34, 40], np.float32))

    def _make_ground(self, rng):
        n = 2200
        r = 0.08 + 0.82 * rng.random(n) ** 1.25
        a = rng.uniform(0, TAU, n)
        self.ground = np.column_stack([np.cos(a) * r, rng.uniform(-0.012, 0.006, n), np.sin(a) * r])
        tint = np.array([[40, 90, 255], [90, 160, 255], [190, 225, 255]], np.float32)
        self.ground_col = tint[rng.choice(3, n, p=[0.6, 0.3, 0.1])] * (1.6 - r * 0.9)[:, None]
        self.ground_size = rng.choice([1, 2, 3], n, p=[0.64, 0.28, 0.08])
        self.ground_phase = rng.uniform(0, TAU, n)
        self.ground_speed = rng.integers(6, 24, n)
        self.ground_bokeh = rng.choice(n, 120, replace=False)

    def _make_snow(self, rng):
        n = 330
        depth = rng.random(n) ** 2.0
        self.snow_x = rng.uniform(-80, W + 80, n)
        self.snow_y = rng.uniform(0, H, n)
        self.snow_depth = depth
        self.snow_laps = np.where(depth > 0.55, 2, 1)
        self.snow_sway = rng.uniform(0, TAU, n)
        self.snow_col = (np.array([60, 120, 255], np.float32)
                         + rng.random(n)[:, None] ** 2 * np.array([150, 120, 0], np.float32))

    def _make_ribbon(self, rng):
        n = 9000
        self.rib_lag = rng.random(n) ** 1.5
        self.rib_jit = rng.normal(0, 1, (n, 3))
        self.rib_phase = rng.uniform(0, TAU, n)
        self.rib_size = rng.choice([0, 1, 2, 3], n, p=[0.42, 0.38, 0.16, 0.04])

    def _make_backdrop(self):
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        sky = np.zeros((H, W, 3), np.float32) + np.array([1, 2, 10], np.float32)
        sky[..., 2] += 10 * np.exp(-((yy - 820) / 520) ** 2)
        band = np.exp(-((yy - (BASE_Y - 235 + 0.00016 * (xx - CX) ** 2)) / 62) ** 2)
        sky += band[..., None] * np.array([2, 10, 46], np.float32)
        sky *= (1 - 0.55 * np.exp(-((yy - (BASE_Y - 95)) / 62) ** 2))[..., None]
        pool = np.exp(-(((xx - CX) / 300) ** 2 + ((yy - BASE_Y - 22) / 62) ** 2))
        core = np.exp(-(((xx - CX) / 150) ** 2 + ((yy - BASE_Y - 14) / 30) ** 2))
        self.pool = pool[..., None] * np.array([0, 28, 165], np.float32) \
            + core[..., None] * np.array([14, 50, 90], np.float32)
        self.sky = sky

    def _make_star(self):
        rng = np.random.default_rng(31)
        tips = [(math.cos(-math.pi / 2 + i * math.pi / 5) * (1.0 if i % 2 == 0 else 0.44),
                 math.sin(-math.pi / 2 + i * math.pi / 5) * (1.0 if i % 2 == 0 else 0.44)) for i in range(10)]
        pts, col, size = [], [], []

        def push(p, c, sz):
            pts.append(p)
            col.append(c)
            size.append(sz)

        for i in range(10):
            (x0, y0), (x1, y1) = tips[i], tips[(i + 1) % 10]
            n = 85
            u = rng.random(n)
            edge = np.column_stack([x0 + (x1 - x0) * u, y0 + (y1 - y0) * u]) + rng.normal(0, 0.014, (n, 2))
            hue = np.array([255, 226, 150], np.float32) * rng.uniform(0.55, 1.0, (n, 1))
            push(edge, hue, rng.choice([0, 1, 2], n, p=[0.55, 0.35, 0.10]))

        for i in range(0, 10, 2):
            x1, y1 = tips[i]
            n = 34
            u = rng.random(n) ** 1.3
            spoke = np.column_stack([x1 * u, y1 * u]) + rng.normal(0, 0.010, (n, 2))
            push(spoke, np.array([255, 214, 120], np.float32) * (0.35 + 0.35 * (1 - u))[:, None], np.zeros(n, int))

        poly = Image.new("L", (400, 400), 0)
        ImageDraw.Draw(poly).polygon([(200 + x * 190, 200 + y * 190) for x, y in tips], fill=255)
        mask = np.asarray(poly) > 0
        n = 520
        cand = rng.uniform(-1, 1, (n * 3, 2))
        ix = np.clip((cand[:, 0] * 190 + 200).astype(int), 0, 399)
        iy = np.clip((cand[:, 1] * 190 + 200).astype(int), 0, 399)
        inside = cand[mask[iy, ix]][:n]
        r = np.hypot(inside[:, 0], inside[:, 1])
        fill = np.array([255, 196, 90], np.float32) * (0.22 + 0.30 * (1 - r))[:, None]
        push(inside, fill, rng.choice([0, 1], len(inside), p=[0.75, 0.25]))

        for ang, length, gain in ((-math.pi / 2, 2.5, 0.9), (math.pi / 2, 1.5, 0.7),
                                  (0.0, 2.6, 0.85), (math.pi, 2.6, 0.85),
                                  (-math.pi / 4, 1.3, 0.5), (-3 * math.pi / 4, 1.3, 0.5),
                                  (math.pi / 4, 1.1, 0.4), (3 * math.pi / 4, 1.1, 0.4)):
            n = int(60 + 70 * length)
            u = rng.random(n) ** 1.35
            d = u * length
            width = 0.010 + 0.075 * (1 - u) ** 2
            ray = np.column_stack([np.cos(ang) * d - np.sin(ang) * rng.normal(0, width),
                                   np.sin(ang) * d + np.cos(ang) * rng.normal(0, width)])
            push(ray, np.array([255, 238, 190], np.float32) * (gain * (1 - u) ** 1.2 * 1.1 + 0.05)[:, None],
                 rng.choice([0, 1, 2], n, p=[0.6, 0.3, 0.1]))

        n = 90
        d = rng.random(n) ** 2.2 * 0.30
        a = rng.uniform(0, TAU, n)
        push(np.column_stack([np.cos(a) * d, np.sin(a) * d]), np.full((n, 3), 1.0, np.float32) * np.array([255, 246, 215], np.float32) * 0.8,
             rng.choice([1, 2], n, p=[0.6, 0.4]))

        n = 60
        a = rng.uniform(0, TAU, n)
        d = np.sqrt(rng.random(n)) * 1.05
        push(np.column_stack([np.cos(a) * d, np.sin(a) * d]), np.tile(np.array([255, 190, 80], np.float32) * 0.16, (n, 1)),
             np.full(n, 4))

        count = sum(len(p) for p in pts)
        return {"pos": np.concatenate(pts).astype(np.float32), "col": np.concatenate(col).astype(np.float32),
                "size": np.concatenate(size), "phase": rng.uniform(0, TAU, count),
                "speed": rng.integers(6, 22, count)}


    def _project(self, p, angle, zoom):
        c, s = math.cos(angle), math.sin(angle)
        x = p[:, 0] * c + p[:, 2] * s
        z = p[:, 2] * c - p[:, 0] * s
        f = CAMERA / (CAMERA - z) * SCALE
        sx = CX + x * f * zoom
        sy = BASE_Y - p[:, 1] * f + z * f * TILT
        sy = 950 + (sy - 950) * zoom
        return sx, sy, z

    def _ribbon(self, t):
        """Two comets of white sparks winding up the tree, clockwise."""
        out = []
        for k in range(2):
            head = (t / (SECONDS / 2) + k * 0.5) % 1.0
            u = head * 1.55 - self.rib_lag * 0.58
            keep = (u > 0.0) & (u < 1.0)
            u, lag, jit = u[keep], self.rib_lag[keep], self.rib_jit[keep]
            y = 0.10 + 0.82 * u
            a = u * 3.0 * TAU + k * math.pi
            r = crown(y) * 1.10 + 0.015
            width = 0.006 + 0.022 * lag
            p = np.column_stack([np.cos(a) * r + jit[:, 0] * width,
                                 y + jit[:, 1] * width * 0.75,
                                 np.sin(a) * r + jit[:, 2] * width])
            glow = 1.35 * (1 - lag) ** 0.30 * (0.55 + 0.45 * np.sin(self.rib_phase[keep] + t * TAU * 18 / SECONDS))
            color = np.array([225, 238, 255], np.float32) * glow[:, None]
            color[::7] = np.array([255, 214, 140], np.float32) * glow[::7, None]
            out.append((p, color, self.rib_size[keep]))
        return out

    def render(self, t):
        t %= SECONDS
        b = blur_amount(t)
        zoom = 1 + 0.16 * b
        angle = t / SECONDS * TAU
        splat = Splat()
        rings = []
        bulb_rings = []
        ring_strength = float(smooth(b * 1.7))

        sx, sy, z = self._project(self.pos, angle, zoom)
        depth = np.clip(0.80 + z * 1.15, 0.26, 1.22)
        tw = 0.80 + 0.34 * np.sin(self.phase + t * TAU * self.speed / SECONDS)
        color = self.col * (depth * tw)[:, None]
        spark = np.sin(self.phase * 7 + t * TAU * self.speed / SECONDS * 0.5) > 0.992
        color[spark] = (190, 255, 215)
        splat.add(sx, sy, color, self.size)
        if ring_strength > 0.01:
            for i in self.bokeh:
                rings.append((sx[i], sy[i], color[i] * 0.44, 0.65 + 0.55 * (i % 7) / 6))

        bx, by, bz = self._project(self.bauble, angle, zoom)
        front = np.clip(0.7 + bz * 1.6, 0.12, 1.15)
        count = len(bx)
        sharp = float(1 - smooth(b * 1.8))
        if sharp > 0.01:
            for ox, oy in ((-3, 0), (3, 0), (0, -3), (0, 3), (-2, -2), (2, 2), (-2, 2), (2, -2), (0, 0)):
                splat.add(bx + ox, by + oy, self.bauble_col * (front * 0.75 * sharp)[:, None], np.full(count, 4))
            splat.add(bx - 2, by - 2, np.full((count, 3), 170, np.float32) * (front * sharp)[:, None], np.full(count, 1))
        bulb_alpha = float(smooth((1 - b) * 1.6))
        if b > 0.02 and bulb_alpha > 0.01:
            for i in range(count):
                bulb_rings.append((bx[i], by[i], self.bauble_col[i] * front[i] * 1.15 * bulb_alpha,
                                   0.55 + 0.35 * (i % 3) / 2))

        gx, gy, _ = self._project(self.ground, angle, zoom)
        gtw = 0.55 + 0.75 * np.clip(np.sin(self.ground_phase + t * TAU * self.ground_speed / SECONDS), 0, 1)
        gcol = self.ground_col * gtw[:, None]
        splat.add(gx, gy, gcol, self.ground_size)
        if ring_strength > 0.01:
            for i in self.ground_bokeh:
                rings.append((gx[i], gy[i], gcol[i] * 0.55, 0.55 + 0.5 * (i % 5) / 4))

        for p, color, size in self._ribbon(t):
            rx, ry, rz = self._project(p, 0.0, zoom)
            color = color * np.clip(0.75 + rz * 1.3, 0.18, 1.15)[:, None]
            splat.add(rx, ry, color, size)
            if ring_strength > 0.01:
                for i in range(0, len(rx), 150):
                    rings.append((rx[i], ry[i], color[i] * 0.7, 0.8))

        self._star_particles(t, zoom, splat, rings if ring_strength > 0.01 else None, b)
        light = splat.image()

        if b > 0.02:
            mix = float(smooth(b * 2.4))
            soft = gauss(light, 4, 3 + 22 * b)
            light = light * (1 - mix) + soft * (mix * (1.0 - 0.30 * b))
        glow = gauss(light, 4, 15)
        light += glow * 0.55

        fall = (self.snow_y + self.snow_laps * H * t / SECONDS) % H
        drift = np.sin(self.snow_sway + angle * self.snow_laps) * 26
        for i in range(len(self.snow_x)):
            d = self.snow_depth[i]
            x, y = self.snow_x[i] + drift[i] - (fall[i] - H / 2) * 0.10, fall[i]
            color = self.snow_col[i] * (0.35 + 0.65 * d)
            if b > 0.15 and i % 2 == 0:
                add_ring(light, x, y, 3 + 17 * b * (0.4 + d), color * 0.6 * ring_strength)
                continue
            radius = 1.2 + 6.5 * d ** 2.2
            steps = 1 + int(d > 0.55) * 11
            for j in range(steps):
                add_ring(light, x - j * radius * 0.03, y - j * radius * 0.27, radius,
                         color * (1.15 if steps == 1 else 0.17))

        for x, y, color, k in bulb_rings:
            add_ring(light, x, y, (3 + 22 * b) * k, color)
        if ring_strength > 0.01:
            for x, y, color, k in rings:
                add_ring(light, x, y, (4 + 25 * b) * k, color * ring_strength * 0.82)

        frame = self.sky + self.pool * (0.92 + 0.08 * math.sin(angle * 3))
        knee = 170.0
        over = np.maximum(light - knee, 0)
        light = np.minimum(light, knee) + (255 - knee) * (1 - np.exp(-over / (255 - knee)))
        frame = frame + light * (1 - frame / 255.0)

        if self.text is not None:
            composite(frame, self.text, CX, 1590, alpha=float(smooth((0.35 - b) / 0.35)))
        np.clip(frame, 0, 255, out=frame)
        return frame.astype(np.uint8)

    def _star_particles(self, t, zoom, splat, rings, b):
        star = self.star
        radius = 50 * zoom
        cx, cy = CX, 950 + (BASE_Y - 1.0 * SCALE + 30 - 950) * zoom
        pulse = 0.88 + 0.12 * math.sin(t * TAU * 6 / SECONDS)
        tw = 0.65 + 0.55 * np.clip(np.sin(star["phase"] + t * TAU * star["speed"] / SECONDS), -0.4, 1)
        dim = 1.0 - 0.93 * float(smooth(b * 2.0))
        color = star["col"] * (tw * pulse * dim)[:, None]
        x = cx + star["pos"][:, 0] * radius
        y = cy + star["pos"][:, 1] * radius
        splat.add(x, y, color, star["size"])
        if rings is not None:
            for i in range(0, len(x), 26):
                rings.append((x[i], y[i], star["col"][i] * (tw[i] * 0.42), 0.55 + 0.45 * (i % 5) / 4))


def main():
    parser = argparse.ArgumentParser(description="虚焦对焦粒子圣诞树（竖屏）")
    parser.add_argument("--shot", help="只导出一张 PNG")
    parser.add_argument("--time", type=float, default=5.0)
    parser.add_argument("--text", default="Merry Christmas 2026", help="树下的祝福语，--text \"\" 则不加")
    parser.add_argument("--out", default=str(Path(__file__).with_name("bokeh_tree.mp4")))
    args = parser.parse_args()
    scene = Scene(text=args.text)
    if args.shot:
        Image.fromarray(scene.render(args.time)).save(args.shot)
    else:
        save_video(scene, args.out, SECONDS)


if __name__ == "__main__":
    main()
