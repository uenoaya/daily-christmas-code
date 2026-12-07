#!/usr/bin/env python3
"""雪夜圣诞树：慢慢旋转的立体松树、闪灯、光带、飘雪，左边滚动自己的源码。

  python3 christmas_tree.py --web           生成网页并用浏览器打开（需要 ffmpeg）
  python3 christmas_tree.py                 打开实时窗口（需要 pygame-ce）
  python3 christmas_tree.py --video a.mp4   导出视频（需要 ffmpeg）
  python3 christmas_tree.py --shot a.png    导出一张图
  加上 --tiktok                             竖屏高清 1080×1920（发 TikTok / 抖音）

窗口里：空格暂停，F 全屏，C 开关代码，S 存图，Esc 退出。
"""
import argparse
import math
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

GREETING = ""
SHOW_CODE = True
TURN_SECONDS = 24.0
SNOW_COUNT = 750

W, H = 1280, 720
FPS = 30
CENTER_X = W * 0.58
BASE_Y = H * 0.855
SCALE = H * 0.69
CAMERA = 3.2
TILT = 0.10
GOLDEN = math.pi * (3 - math.sqrt(5))
K = 1
DENSITY = 1
CODE_BOX = (28, 40, 360, 640)


def use_portrait():
    """Switch to a native 1080×1920 picture."""
    global W, H, K, DENSITY, CENTER_X, BASE_Y, SCALE, CODE_BOX
    W, H, K, DENSITY = 1080, 1920, 2, 4
    CENTER_X, BASE_Y, SCALE = W * 0.5, 1475.0, 1000.0
    CODE_BOX = (70, 90, 820, 320)


def beat(rate):
    """The speed nearest `rate` (rad/s) that repeats exactly once per turn."""
    unit = math.tau / TURN_SECONDS
    return np.maximum(1, np.round(np.asarray(rate) / unit)) * unit


def crown_radius(y):
    """Widest near the bottom, a thin spire at the top."""
    depth = np.clip((0.98 - y) / 0.85, 0.0, 1.0)
    return 0.012 + 0.365 * depth ** 0.92


def rotate(points, angle):
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    return x * c + z * s, y, z * c - x * s


def project(x, y, z):
    f = CAMERA / (CAMERA - z)
    return CENTER_X + x * SCALE * f, BASE_Y - y * SCALE * f + z * SCALE * TILT, f



def needles_along(rng, start, end, count, spread):
    """Short strokes leaving one twig, three samples per needle."""
    t = rng.random(count)[:, None]
    roots = start + (end - start) * t
    axis = (end - start) / (np.linalg.norm(end - start) + 1e-9)
    direction = rng.normal(0, 1, (count, 3)) + axis * 0.9
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    length = spread * rng.uniform(0.5, 1.25, count)[:, None]
    steps = np.array([0.15, 0.55, 1.0])[None, :, None]
    points = roots[:, None, :] + (direction * length)[:, None, :] * steps
    return points.reshape(-1, 3), np.repeat(t[:, 0], 3)


def grow_tree(seed=1225, boughs=165):
    rng = np.random.default_rng(seed)
    clouds, colors, tips = [], [], []
    dark = np.array([6, 34, 30], float)
    light = np.array([96, 172, 94], float)
    frost = np.array([206, 240, 206], float)

    def add(points, outer):
        n = len(points)
        mix = np.clip(outer ** 1.6 + rng.normal(0, 0.16, n), 0, 1)[:, None]
        color = dark + (light - dark) * mix
        icy = (rng.random(n) < 0.07 * outer)[:, None]
        color = np.where(icy, frost, color) * rng.uniform(0.82, 1.15, (n, 1))
        clouds.append(points)
        colors.append(np.clip(color, 0, 255))

    for i in range(boughs):
        level = (i + rng.random()) / boughs
        y = 0.95 - 0.80 * level ** 0.86
        y += (round(y * 13) / 13 - y) * 0.28
        angle = i * GOLDEN + rng.uniform(-0.3, 0.3)
        reach = float(crown_radius(y)) * rng.uniform(0.78, 1.14)
        out = np.array([math.cos(angle), 0.0, math.sin(angle)])
        side = np.array([-out[2], 0.0, out[0]])

        def spine(s, y=y, reach=reach, out=out):
            sag = 0.36 * reach * s - 0.24 * reach * s ** 3
            return out * reach * s + np.array([0.0, y + 0.05 * reach - sag, 0.0])

        tips.append((spine(1.0), level, angle))
        joints = 4 + int(reach * 24)
        for j in range(joints):
            s = 0.12 + 0.88 * (j + 0.5) / joints
            root = spine(s)
            add(*_twig(rng, root, spine(min(1.0, s + 1 / joints)), 7, s))
            width = reach * 0.34 * (1 - s) + 0.016
            for hand in (-1, 1):
                end = root + (side * hand * 0.8 + out * 0.6) * width
                end[1] -= 0.22 * width
                add(*_twig(rng, root, end, 4 + int(width * 170), s))

    for k in range(26):
        y = 0.88 + 0.11 * k / 26
        a = k * GOLDEN
        r = 0.045 * (1 - k / 30)
        end = np.array([math.cos(a) * r, y - 0.012, math.sin(a) * r])
        add(*_twig(rng, np.array([0.0, y + 0.012, 0.0]), end, 26, 0.9))

    n = 5200 * DENSITY
    a = rng.uniform(0, math.tau, n)
    h = rng.uniform(0.0, 0.34, n)
    r = 0.031 * (1.15 - h) + rng.uniform(-0.004, 0.002, n)
    clouds.append(np.stack([r * np.cos(a), h, r * np.sin(a)], axis=1))
    colors.append(np.array([82, 50, 34], float) * rng.uniform(0.6, 1.2, (n, 1)))

    return (np.concatenate(clouds).astype(np.float32),
            np.concatenate(colors).astype(np.float32), tips)


def _twig(rng, start, end, count, s):
    points, along = needles_along(rng, start, end, count * DENSITY, 0.019)
    return points, np.clip(s * 0.7 + along * 0.4, 0, 1)


def bauble(radius, color):
    """A shaded glass ball with a little cap, as an RGBA array."""
    big = radius * 4
    size = big * 2 + 8
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    cx, cy = size / 2, size / 2 + 4
    nx, ny = (xx - cx) / big, (yy - cy) / big
    d2 = nx * nx + ny * ny
    nz = np.sqrt(np.clip(1 - d2, 0, 1))
    lit = np.clip(-0.45 * nx - 0.55 * ny + 0.70 * nz, 0, 1)
    spec = np.clip(-0.38 * nx - 0.46 * ny + 0.80 * nz, 0, 1) ** 28
    rgb = np.array(color, float) * (0.28 + 0.85 * lit)[..., None] + (255 * spec)[..., None]
    alpha = (d2 <= 1) * 255.0
    cap = (np.abs(nx) < 0.22) & (ny < -0.88) & (ny > -1.2)
    rgb[cap] = (205, 170, 90)
    alpha[cap] = 255
    image = Image.fromarray(np.dstack([np.clip(rgb, 0, 255), alpha]).astype(np.uint8), "RGBA")
    small = size // 4
    return np.asarray(image.resize((small, small), Image.LANCZOS)).astype(np.float32)


def paste(frame, sprite, cx, cy, strength=1.0):
    """Alpha-blend an RGBA sprite into the frame, centred on (cx, cy)."""
    h, w = sprite.shape[:2]
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    if x0 < 0 or y0 < 0 or x0 + w > W or y0 + h > H:
        return
    area = frame[y0:y0 + h, x0:x0 + w]
    alpha = sprite[..., 3:] / 255.0
    area[:] = area * (1 - alpha) + sprite[..., :3] * strength * alpha


def splat(light, x, y, color, offsets=((0, 0, 1.0),), scale=True):
    """Add glowing dots into the light buffer; overlapping dots add up."""
    xi, yi = x.astype(np.int32), y.astype(np.int32)
    if scale and K > 1:
        offsets = [(dx * K + i, dy * K + j, w) for dx, dy, w in offsets
                   for i in range(K) for j in range(K)]
    for dx, dy, weight in offsets:
        px, py = xi + dx, yi + dy
        keep = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        np.add.at(light, py[keep] * W + px[keep], color[keep] * weight)


DOT = ((0, 0, 1.0), (1, 0, 0.8), (0, 1, 0.8), (1, 1, 0.65))
SPARK = DOT + ((-1, 0, 0.5), (0, -1, 0.5), (2, 0, 0.35), (0, 2, 0.35))


def disc(radius):
    r = int(math.ceil(radius))
    return [(dx, dy, min(1.0, radius + 0.5 - math.hypot(dx, dy)))
            for dy in range(-r, r + 1) for dx in range(-r, r + 1)
            if radius + 0.5 - math.hypot(dx, dy) > 0.05]



class Scene:
    def __init__(self, show_code=SHOW_CODE, greeting=GREETING):
        rng = np.random.default_rng(7)
        self.show_code = show_code
        self.points, self.colors, tips = grow_tree()
        radial = self.points[:, [0, 2]]
        norm = np.linalg.norm(radial, axis=1)[:, None] + 1e-6
        self.outward = (radial / norm).astype(np.float32)
        self.background = self._paint_background(rng)
        self._make_ornaments(rng, tips)
        self._make_lights(rng)
        self._make_ribbon(rng)
        self._make_snow(rng)
        self.code = self._render_code()
        self.greeting = self._render_greeting(greeting)


    def _paint_background(self, rng):
        base = BASE_Y / H
        stops_y = [0.0, base - 0.455, base - 0.195, base - 0.125, 1.0]
        stops = np.array([[7, 13, 38], [18, 31, 74], [40, 60, 112], [14, 24, 56], [11, 19, 45]])
        v = np.linspace(0, 1, H)
        column = np.stack([np.interp(v, stops_y, stops[:, c]) for c in range(3)], axis=1)
        bg = np.repeat(column[:, None, :], W, axis=1)
        yy, xx = np.mgrid[0:H, 0:W].astype(float)
        pool = np.exp(-(((xx - CENTER_X) / (300 * K)) ** 2 + ((yy - BASE_Y - 6 * K) / (62 * K)) ** 2))
        bg += pool[..., None] * np.array([36, 48, 82])
        shade = np.exp(-(((xx - CENTER_X) / (70 * K)) ** 2 + ((yy - BASE_Y - 3 * K) / (11 * K)) ** 2))
        bg *= 1 - 0.68 * shade[..., None]
        for _ in range(170):
            x, y = int(rng.integers(0, W - 2)), int(rng.integers(0, int(H * 0.58)))
            side = K * (1 + int(rng.random() < 0.15 / K))
            bg[y:y + side, x:x + K] += rng.uniform(30, 150)
        bg += rng.uniform(-1.2, 1.2, (H, W, 1))
        return np.clip(bg, 0, 255).astype(np.float32)

    def _make_ornaments(self, rng, tips):
        picks, used = [], []
        for index in rng.permutation(len(tips)):
            point, level, angle = tips[index]
            if level < 0.06 or any(np.linalg.norm(point - other) < 0.17 for other in used):
                continue
            used.append(point)
            picks.append(point * np.array([0.98, 1.0, 0.98]) - np.array([0, 0.022, 0]))
        self.ornaments = np.array(picks[:30], np.float32)
        palette = [(196, 28, 42), (196, 28, 42), (222, 156, 46)]
        self.balls = [bauble(int(rng.integers(6, 9)) * K, palette[i % 3])
                      for i in range(len(self.ornaments))]

    def _make_lights(self, rng):
        n = 700
        y = 0.16 + 0.78 * (1 - np.sqrt(rng.random(n)))
        a = np.arange(n) * GOLDEN
        r = crown_radius(y) * rng.uniform(0.55, 1.02, n)
        self.lights = np.stack([r * np.cos(a), y, r * np.sin(a)], axis=1)
        tone = np.array([[255, 244, 214], [255, 214, 130], [205, 232, 255]], float)
        self.light_color = tone[rng.choice(3, n, p=[0.6, 0.28, 0.12])]
        self.light_phase = rng.uniform(0, math.tau, n)
        self.light_speed = beat(rng.uniform(1.2, 4.2, n))

    def _make_ribbon(self, rng):
        n = 14000 * min(DENSITY, 2)
        self.ribbon_seed = rng.random(n)
        self.ribbon_jitter = rng.normal(0, 1, (n, 3)) * rng.random((n, 1)) ** 2 * 0.040
        self.ribbon_flicker = rng.uniform(0, math.tau, n)
        m = 2600 * min(DENSITY, 2)
        a, r = rng.uniform(0, math.tau, m), 0.12 + 0.95 * rng.random(m) ** 1.4
        self.ground = np.stack([r * np.cos(a), rng.uniform(-0.01, 0.008, m), r * np.sin(a) * 0.62], axis=1)
        self.ground_glow = rng.random(m) ** 2 * np.exp(-r * 1.6)

    def _make_snow(self, rng):
        n = SNOW_COUNT
        self.snow_x = rng.uniform(0, W, n)
        self.snow_y = rng.uniform(0, H, n)
        self.snow_depth = rng.random(n) ** 1.8
        self.snow_phase = rng.uniform(0, math.tau, n)

    def _render_code(self):
        """The program's own source, as one tall translucent strip."""
        font = _font(["/System/Library/Fonts/Menlo.ttc", "DejaVuSansMono.ttf"], 11 * K)
        lines = [line for line in Path(__file__).read_text(encoding="utf-8").splitlines()
                 if line.isascii()]
        strip = Image.new("L", (CODE_BOX[2], 16 * K * len(lines)), 0)
        draw = ImageDraw.Draw(strip)
        for i, line in enumerate(lines):
            draw.text((0, i * 16 * K), f"{i + 1:>3}  {line}"[:62 if K > 1 else 56], fill=255, font=font)
        return np.asarray(strip).astype(np.float32) / 255.0

    def _render_greeting(self, text):
        if not text:
            return None
        font = _font(["/System/Library/Fonts/Supplemental/Songti.ttc",
                      "/System/Library/Fonts/Hiragino Sans GB.ttc"], 38 * K)
        box = font.getbbox(text)
        size = (box[2] - box[0] + 60, box[3] - box[1] + 50)
        mask = Image.new("L", size, 0)
        ImageDraw.Draw(mask).text((30 - box[0], 25 - box[1]), text, fill=255, font=font)
        glow = np.asarray(mask.filter(ImageFilter.GaussianBlur(7)), np.float32)
        core = np.asarray(mask, np.float32)
        alpha = np.clip(glow * 0.8 + core, 0, 255)
        rgb = np.zeros((size[1], size[0], 3), np.float32) + (255, 224, 160)
        return np.dstack([rgb, alpha]).astype(np.float32)


    def render(self, t):
        angle = t * math.tau / TURN_SECONDS
        frame = self.background.copy()
        light = np.zeros((H * W, 3), np.float32)
        self._draw_tree(frame, angle)
        self._draw_ground(light, angle)
        self._draw_lights(light, angle, t)
        self._draw_ribbon(light, angle, t)
        self._draw_snow(light, t)
        self._draw_star(frame, light, angle, t)

        glow = light.reshape(H, W, 3)
        small = Image.fromarray(np.clip(glow, 0, 255).astype(np.uint8)).reduce(4 * K)
        near = np.asarray(small.filter(ImageFilter.GaussianBlur(1.2)), np.float32)
        wide = np.asarray(small.filter(ImageFilter.BoxBlur(9)), np.float32)
        bloom = np.clip(near * 0.95 + wide * 0.8, 0, 255).astype(np.uint8)
        frame += np.asarray(Image.fromarray(bloom).resize((W, H), Image.BILINEAR))
        frame += glow
        if self.show_code:
            self._draw_code(frame, t)
        if self.greeting is not None:
            paste(frame, self.greeting, CENTER_X, H * (0.822 if K > 1 else 0.945))
        return np.minimum(frame, 255, out=frame).astype(np.uint8)

    def _draw_tree(self, frame, angle):
        x, y, z = rotate(self.points, angle)
        sx, sy, _ = project(x, y, z)
        c, s = math.cos(angle), math.sin(angle)
        nx = self.outward[:, 0] * c + self.outward[:, 1] * s
        nz = self.outward[:, 1] * c - self.outward[:, 0] * s
        shade = np.clip(0.70 - 0.26 * nx + 0.24 * nz + z * 0.80, 0.24, 1.22)

        key = np.clip((z + 0.5) * 255, 0, 255).astype(np.uint8)
        order = np.argsort(key, kind="stable")
        xi = np.clip(sx[order].astype(np.int32), 0, W - 3)
        yi = np.clip(sy[order].astype(np.int32), 0, H - 3)
        color = self.colors[order] * shade[order, None]
        index = yi * W + xi
        flat = frame.reshape(-1, 3)

        ox, oy, oz = rotate(self.ornaments, angle)
        bx, by, bf = project(ox, oy, oz)
        sorted_key = key[order]
        drawn = 0
        near_last = list(np.argsort(oz)) + [None]
        for ball in near_last:
            stop = len(order) if ball is None else int(np.searchsorted(
                sorted_key, np.uint8(np.clip((oz[ball] + 0.53) * 255, 0, 255))))
            if stop > drawn:
                part, tint = index[drawn:stop], color[drawn:stop]
                flat[part] = tint
                flat[part + 1] = tint * 0.88
                flat[part + W] = tint * 0.80
                if K > 1:
                    flat[part + W + 1] = tint * 0.84
                drawn = stop
            if ball is not None:
                paste(frame, self.balls[ball], bx[ball], by[ball], 0.62 + 0.38 * min(1, oz[ball] * 2 + 0.7))

    def _draw_ground(self, light, angle):
        x, y, z = rotate(self.ground, angle)
        sx, sy, _ = project(x, y, z)
        color = np.array([150, 176, 232], np.float32) * (self.ground_glow * 1.5)[:, None]
        splat(light, sx, sy, color.astype(np.float32))

    def _draw_lights(self, light, angle, t):
        x, y, z = rotate(self.lights, angle)
        sx, sy, _ = project(x, y, z)
        twinkle = 0.5 + 0.5 * np.sin(t * self.light_speed + self.light_phase)
        front = np.clip(0.62 + z * 2.4, 0.12, 1.0)
        power = (0.18 + 0.82 * twinkle ** 3) * front
        color = (self.light_color * power[:, None] * 0.95).astype(np.float32)
        splat(light, sx, sy, color, DOT)
        bright = (twinkle > 0.66) & (z > -0.02)
        splat(light, sx[bright], sy[bright], color[bright] * 0.7, SPARK)
        flash = np.nonzero((twinkle > 0.985) & (z > 0.04))[0][:22]
        for reach in range(2, 7):
            fade = color[flash] * (1 - reach / 7)
            for dx, dy in ((reach, 0), (-reach, 0), (0, reach), (0, -reach)):
                splat(light, sx[flash] + dx * K, sy[flash] + dy * K, fade)

    def _draw_ribbon(self, light, angle, t):
        p = (self.ribbon_seed + t / TURN_SECONDS) % 1.0
        y = 0.15 + 0.78 * p
        r = crown_radius(y) * 1.10 + 0.020
        a = p * 3.4 * math.tau - angle * 2
        pts = np.stack([r * np.cos(a), y + 0.018 * np.sin(a * 2), r * np.sin(a)], axis=1)
        pts += self.ribbon_jitter
        x, y, z = rotate(pts, angle)
        sx, sy, _ = project(x, y, z)
        clump = np.clip(np.sin(p * 29 - t * beat(1.7)), 0, 1) ** 2 * 0.65 + 0.35
        flicker = 0.55 + 0.45 * np.sin(t * beat(7) + self.ribbon_flicker)
        front = np.clip(0.55 + z * 2.2, 0.08, 1.0)
        power = clump * flicker * front * np.clip(p * 8, 0, 1) * np.clip((1 - p) * 5, 0, 1)
        color = np.array([255, 216, 140], np.float32) * (power * 0.92)[:, None].astype(np.float32)
        splat(light, sx, sy, color, ((0, 0, 1.0), (1, 0, 0.6), (0, 1, 0.35)))

    def _draw_snow(self, light, t):
        depth = self.snow_depth
        falls = np.maximum(1, np.round((16 + 52 * depth) * TURN_SECONDS / H))
        y = (self.snow_y + t / TURN_SECONDS * falls * H) % H
        x = (self.snow_x + np.sin(t * beat(0.8) + self.snow_phase) * (6 + 14 * depth)) % W
        color = (np.array([214, 228, 255], np.float32) * (0.22 + 0.62 * depth)[:, None]).astype(np.float32)
        near = depth > 0.55
        if K > 1:
            splat(light, x[near], y[near], color[near], disc(2.6), scale=False)
            splat(light, x[~near], y[~near], color[~near], disc(1.2), scale=False)
        else:
            splat(light, x[near], y[near], color[near], SPARK)
            splat(light, x[~near], y[~near], color[~near])

    def _draw_star(self, frame, light, angle, t):
        spin = 0.62 * math.sin(t * float(beat(0.9)))
        size, depth = 0.062, 0.018
        ring = []
        for i in range(10):
            a = math.pi / 2 + i * math.pi / 5
            r = size if i % 2 == 0 else size * 0.43
            ring.append((r * math.cos(a), r * math.sin(a), 0.0))
        verts = np.array(ring + [(0, 0, depth), (0, 0, -depth)])
        x, y, z = rotate(verts, spin)
        sx, sy, _ = project(x, y + 1.03, z)
        cx, cy, _ = project(0.0, 1.03, 0.0)

        faces = []
        for hub in (10, 11):
            for i in range(10):
                tri = (hub, i, (i + 1) % 10)
                faces.append((sum(z[v] for v in tri), tri, i, hub))
        box, zoom = 64 * K, 4
        tile = Image.new("RGBA", (box * 2 * zoom, box * 2 * zoom), (255, 214, 110, 0))
        draw = ImageDraw.Draw(tile)
        for _, tri, i, hub in sorted(faces):
            bright = 0.78 + 0.22 * ((i + (hub == 11)) % 2)
            fill = (int(255 * bright), int(222 * bright), int(124 * bright), 255)
            draw.polygon([((sx[v] - cx + box) * zoom, (sy[v] - cy + box) * zoom) for v in tri], fill=fill)
        sprite = np.asarray(tile.resize((box * 2, box * 2), Image.LANCZOS), np.float32)
        paste(frame, sprite, cx, cy)

        pulse = 0.85 + 0.15 * math.sin(t * float(beat(2.6)))
        halo = sprite[..., 3:] / 255.0 * np.array([120, 92, 36], np.float32) * pulse
        x0, y0 = int(cx) - box, int(cy) - box
        light.reshape(H, W, 3)[y0:y0 + box * 2, x0:x0 + box * 2] += halo

    def _draw_code(self, frame, t):
        left, top, width, height = CODE_BOX
        total = self.code.shape[0]
        start = int(t * 28 * K) % total
        rows = (np.arange(height) + start) % total
        fade = np.clip(np.minimum(np.arange(height), height - np.arange(height)) / (70 if K > 1 else 90), 0, 1)
        into = t % TURN_SECONDS
        ink = self.code[rows] * (fade * min(1.0, into / 0.8, (TURN_SECONDS - into) / 0.8))[:, None].astype(np.float32)
        area = frame[top:top + height, left:left + width]
        for channel, strength in enumerate((84, 102, 124)):
            area[..., channel] += ink * strength


def _font(paths, size):
    for path in paths:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()



def save_video(scene, path, seconds):
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
               "-preset", "slow", "-crf", "17", "-vf",
               "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
               "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
               "-movflags", "+faststart", path]
    pipe = subprocess.Popen(command, stdin=subprocess.PIPE)
    total = int(seconds * FPS)
    started = time.time()
    for i in range(total):
        pipe.stdin.write(scene.render(i / FPS).tobytes())
        if i % FPS == 0:
            print(f"\r渲染中 {i * 100 // total}%", end="", flush=True)
    pipe.stdin.close()
    if pipe.wait() != 0:
        sys.exit("ffmpeg 导出失败")
    print(f"\r已导出 {path}（每帧平均 {(time.time() - started) / total * 1000:.0f} 毫秒）")


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>圣诞树</title>
<style>
html,body{margin:0;height:100%;background:#0a1230;overflow:hidden}
video{width:100%;height:100%;object-fit:cover;object-position:58% 50%;cursor:pointer;display:block}
p{position:fixed;right:16px;bottom:10px;margin:0;color:#aac4f0;
  font:13px system-ui,sans-serif;animation:gone 1s 4s forwards;pointer-events:none}
@keyframes gone{to{opacity:0}}
</style>
<video id="v" src="__VIDEO__" autoplay muted loop playsinline aria-label="雪夜里旋转的圣诞树"></video>
<p>点一下全屏，空格暂停</p>
<script>
const v = document.getElementById("v");
v.onclick = () => document.fullscreenElement ? document.exitFullscreen() : v.requestFullscreen();
addEventListener("keydown", e => {
  if (e.code === "Space") { e.preventDefault(); v.paused ? v.play() : v.pause(); }
});
</script>
</html>
"""


def make_web(scene):
    folder = Path(__file__).resolve().parent
    save_video(scene, str(folder / "tree.mp4"), TURN_SECONDS)
    page = folder / "tree.html"
    page.write_text(PAGE.replace("__VIDEO__", "tree.mp4"), encoding="utf-8")
    return page


def open_window(scene):
    try:
        import pygame
    except ImportError:
        sys.exit("打开动画窗口需要 pygame-ce：pip install pygame-ce\n"
                 "不想装的话可以导出视频：python3 christmas_tree.py --video tree.mp4")
    pygame.init()
    screen = pygame.display.set_mode((W, H), pygame.SCALED | pygame.RESIZABLE)
    pygame.display.set_caption("圣诞树")
    clock = pygame.time.Clock()
    t, paused = 0.0, False
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_ESCAPE:
                return
            if event.key == pygame.K_SPACE:
                paused = not paused
            elif event.key == pygame.K_f:
                pygame.display.toggle_fullscreen()
            elif event.key == pygame.K_c:
                scene.show_code = not scene.show_code
            elif event.key == pygame.K_s:
                name = Path(__file__).with_name(f"tree-{int(time.time())}.png")
                pygame.image.save(screen, str(name))
        step = clock.tick(FPS) / 1000
        if not paused:
            t += min(step, 0.1)
        picture = scene.render(t)
        screen.blit(pygame.image.frombuffer(picture.tobytes(), (W, H), "RGB"), (0, 0))
        pygame.display.flip()


def main():
    parser = argparse.ArgumentParser(description="雪夜圣诞树")
    parser.add_argument("--web", action="store_true", help="生成网页并打开")
    parser.add_argument("--shot", help="导出一张 PNG")
    parser.add_argument("--video", help="导出 MP4")
    parser.add_argument("--time", type=float, default=3.0, help="--shot 取第几秒")
    parser.add_argument("--seconds", type=float, default=TURN_SECONDS, help="视频长度")
    parser.add_argument("--text", default=GREETING, help="树下的祝福语")
    parser.add_argument("--no-code", action="store_true", help="不显示左边的代码")
    parser.add_argument("--tiktok", action="store_true", help="竖屏高清 1080×1920")
    args = parser.parse_args()
    if args.tiktok:
        use_portrait()
    scene = Scene(show_code=SHOW_CODE and not args.no_code, greeting=args.text)
    if args.web:
        page = make_web(scene)
        print(f"网页：{page}")
        webbrowser.open(page.as_uri())
    elif args.shot:
        Image.fromarray(scene.render(args.time)).save(args.shot)
    elif args.video:
        save_video(scene, args.video, args.seconds)
    else:
        open_window(scene)


if __name__ == "__main__":
    main()
