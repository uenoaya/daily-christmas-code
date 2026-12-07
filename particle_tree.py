#!/usr/bin/env python3
"""极光粒子圣诞树，竖屏 1080×1920（TikTok / 抖音直接发）。

  python3 particle_tree.py                    导出 particle_tree.mp4 并打开
  python3 particle_tree.py --shot a.png --time 8
  python3 particle_tree.py --text "圣诞快乐" --year 2027
"""
import argparse
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS, SECONDS = 1080, 1920, 30, 15.0
CX = W * 0.5
BASE_Y = 1390
HORIZON = 1215
SCALE = 850
CAMERA = 3.4
TILT = 0.24
GOLDEN = math.pi * (3 - math.sqrt(5))

ICE = np.array([[255, 255, 255], [205, 225, 255], [170, 196, 240], [255, 238, 205]], np.float32)


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def crown_radius(y):
    return 0.008 + 0.335 * np.clip((1.0 - y) / 0.93, 0, 1) ** 0.95


def project(x, y, z):
    f = CAMERA / (CAMERA - z)
    return CX + x * SCALE * f, BASE_Y - y * SCALE * f + z * SCALE * TILT * f


def turn(p, angle):
    c, s = math.cos(angle), math.sin(angle)
    return p[:, 0] * c + p[:, 2] * s, p[:, 1], p[:, 2] * c - p[:, 0] * s



def kernel(radius):
    """Pixel offsets and weights of an anti-aliased disc."""
    r = int(math.ceil(radius + 0.5))
    out = []
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            w = min(1.0, max(0.0, radius + 0.5 - math.hypot(dx, dy)))
            if w > 0.05:
                out.append((dx, dy, w))
    return out


KERNELS = [kernel(r) for r in (0.7, 1.15, 1.7, 2.4, 3.2)]


def dots(light, x, y, color, size):
    """size is an index into KERNELS, per dot."""
    xi, yi = np.rint(x).astype(np.int32), np.rint(y).astype(np.int32)
    for s, offsets in enumerate(KERNELS):
        pick = size == s
        if not pick.any():
            continue
        px0, py0, c = xi[pick], yi[pick], color[pick]
        for dx, dy, w in offsets:
            px, py = px0 + dx, py0 + dy
            keep = (px >= 0) & (px < W) & (py >= 0) & (py < H)
            np.add.at(light, py[keep] * W + px[keep], c[keep] * w)


def composite(frame, sprite, cx, cy, alpha=1.0, additive=False):
    """Blend an RGBA float sprite centred on (cx, cy), clipped to the frame."""
    if alpha <= 0.003:
        return
    h, w = sprite.shape[:2]
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    left, top = max(0, -x0), max(0, -y0)
    right, bottom = min(w, W - x0), min(h, H - y0)
    if right <= left or bottom <= top:
        return
    part = sprite[top:bottom, left:right]
    area = frame[y0 + top:y0 + bottom, x0 + left:x0 + right]
    a = part[..., 3:] * (alpha / 255.0)
    if additive:
        area += part[..., :3] * a
    else:
        area += (part[..., :3] - area) * a


def rgba(mask, color, glow=0.0, blur=8):
    """Colour a greyscale PIL mask, with an optional soft halo around it."""
    a = np.asarray(mask, np.float32)
    if glow:
        halo = np.asarray(mask.filter(ImageFilter.GaussianBlur(blur)), np.float32)
        a = np.clip(a + halo * glow, 0, 255)
    rgb = np.zeros(a.shape + (3,), np.float32) + np.array(color, np.float32)
    return np.dstack([rgb, a])



def snowflake(radius, angle, squash, branches):
    big = radius * 4
    size = big * 2 + 16
    img = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(img)
    c, wide = size / 2, max(3, big // 11)
    for k in range(6):
        a = angle + k * math.pi / 3
        tip = (c + math.cos(a) * big, c + math.sin(a) * big)
        d.line([(c, c), tip], fill=255, width=wide)
        for at, length in branches:
            root = (c + math.cos(a) * big * at, c + math.sin(a) * big * at)
            for side in (-0.9, 0.9):
                end = (root[0] + math.cos(a + side) * big * length,
                       root[1] + math.sin(a + side) * big * length)
                d.line([root, end], fill=255, width=max(2, wide * 2 // 3))
    img = img.resize((size // 4, max(2, int(size // 4 * squash))), Image.LANCZOS)
    return rgba(img, (232, 242, 255))


def orb(radius, color):
    size = radius * 6
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) - (size - 1) / 2
    d = np.hypot(xx, yy) / radius
    body = np.clip((1.0 - d) * radius + 0.5, 0, 1)
    shine = np.exp(-(((xx + radius * 0.3) ** 2 + (yy + radius * 0.35) ** 2) / (radius * 0.42) ** 2))
    rgb = np.array(color, np.float32) * (0.62 + 0.38 * np.clip(1 - d, 0, 1))[..., None]
    rgb = np.clip(rgb + shine[..., None] * 200, 0, 255)
    halo = np.exp(-np.clip(d - 1, 0, None) * 2.2) * 0.42
    return np.dstack([rgb, np.maximum(body, halo * (d > 1)) * 255])


def bell():
    img = Image.new("L", (260, 260), 0)
    d = ImageDraw.Draw(img)
    d.pieslice([74, 56, 186, 190], 180, 360, fill=255)
    d.polygon([(74, 122), (186, 122), (208, 180), (52, 180)], fill=255)
    d.rounded_rectangle([46, 174, 214, 192], 9, fill=255)
    d.ellipse([112, 186, 148, 218], fill=255)
    d.ellipse([116, 34, 144, 62], outline=255, width=9)
    for y in (134, 156):
        d.line([(66, y), (194, y)], fill=120, width=7)
    return rgba(img.resize((74, 74), Image.LANCZOS), (255, 226, 160), glow=0.9, blur=7)


def star(radius):
    big = radius * 4
    size = big * 4
    img = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(img)
    c = size / 2
    d.polygon([(c + math.cos(-math.pi / 2 + i * math.pi / 5) * (big if i % 2 == 0 else big * 0.44),
                c + math.sin(-math.pi / 2 + i * math.pi / 5) * (big if i % 2 == 0 else big * 0.44))
               for i in range(10)], fill=255)
    small = img.resize((radius * 4, radius * 4), Image.LANCZOS)
    return rgba(small, (255, 252, 236), glow=1.3, blur=radius * 0.55)


def glint(radius):
    """A four-point sparkle."""
    size = radius * 2 + 1
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) - radius
    arm = (np.exp(-np.abs(yy) * 1.4) * np.clip(1 - np.abs(xx) / radius, 0, 1) ** 2 +
           np.exp(-np.abs(xx) * 1.4) * np.clip(1 - np.abs(yy) / radius, 0, 1) ** 2)
    core = np.exp(-(xx * xx + yy * yy) / (radius * 0.16) ** 2)
    a = np.clip(arm + core, 0, 1) * 255
    return np.dstack([np.full((size, size, 3), 255, np.float32), a])


def script_text(text, size):
    paths = ["/System/Library/Fonts/Supplemental/SnellRoundhand.ttc"] if text.isascii() else []
    paths += ["/System/Library/Fonts/Supplemental/Songti.ttc",
              "/System/Library/Fonts/Hiragino Sans GB.ttc", "DejaVuSerif.ttf"]
    for path in paths:
        try:
            font = ImageFont.truetype(path, size)
            break
        except OSError:
            font = ImageFont.load_default()
    while font.getbbox(text)[2] > W - 180 and size > 40:
        size -= 4
        font = font.font_variant(size=size)
    box = font.getbbox(text)
    img = Image.new("L", (box[2] - box[0] + 90, box[3] - box[1] + 90), 0)
    ImageDraw.Draw(img).text((45 - box[0], 45 - box[1]), text, fill=255, font=font,
                             stroke_width=1, stroke_fill=255)
    return rgba(img, (255, 250, 240), glow=1.2, blur=13)


DIGITS = {
    "0": "01110 10001 10011 10101 11001 10001 01110", "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111", "3": "11110 00001 00001 01110 00001 00001 11110",
    "4": "00010 00110 01010 10010 11111 00010 00010", "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110", "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110", "9": "01110 10001 10001 01111 00001 00010 01100",
}



class Scene:
    def __init__(self, greeting="Merry Christmas", year="2026"):
        rng = np.random.default_rng(1224)
        self._make_tree(rng)
        self._make_ribbon(rng)
        self._make_rings(rng)
        self._make_landscape(rng)
        self._make_aurora(rng)
        self._make_snow(rng)
        self._make_decorations(rng)
        self._make_fireworks(rng)
        self._make_dot_art(year)
        self.greeting = script_text(greeting, 140) if greeting else None
        self.star = star(34)
        self.glint = glint(30)
        self.glint_small = glint(15)

    def _make_tree(self, rng):
        pts = []
        boughs = 170
        for i in range(boughs):
            level = (i + rng.random()) / boughs
            y = 0.93 - 0.87 * level ** 0.80
            y += (round(y * 12) / 12 - y) * 0.30
            a = i * GOLDEN
            reach = float(crown_radius(y)) * rng.uniform(0.8, 1.12)
            n = 70 + int(reach * 900)
            s = rng.random(n) ** 0.7
            fan = rng.normal(0, 0.20, n) * (1.15 - s)
            r = reach * s
            drop = 0.30 * reach * s - 0.20 * reach * s ** 3
            pts.append(np.stack([np.cos(a + fan) * r, y + 0.04 * reach - drop + rng.normal(0, 0.009, n),
                                 np.sin(a + fan) * r], axis=1))
        n = 1500
        y = rng.uniform(0.86, 1.0, n)
        r = (1.0 - y) * 0.30 * np.sqrt(rng.random(n))
        a = rng.uniform(0, math.tau, n)
        pts.append(np.stack([r * np.cos(a), y, r * np.sin(a)], axis=1))
        self.tree = np.concatenate(pts).astype(np.float32)
        n = len(self.tree)
        self.tree_color = ICE[rng.choice(4, n, p=[0.34, 0.38, 0.21, 0.07])] * \
            (rng.random(n) ** 2 * 0.80 + 0.14)[:, None].astype(np.float32)
        self.tree_size = rng.choice(4, n, p=[0.62, 0.27, 0.09, 0.02]).astype(np.int8)
        self.tree_phase = rng.uniform(0, math.tau, n)
        self.tree_speed = rng.uniform(2.0, 7.0, n)
        self.tree_birth = 0.9 + self.tree[:, 1] * 2.5 + rng.uniform(-0.12, 0.18, n)
        self.tree_swirl = rng.uniform(0.8, 2.4, n)

    def _make_ribbon(self, rng):
        n = 16000
        p = np.linspace(0, 1, n)
        y = 0.04 + 0.95 * p
        r = (crown_radius(y) * 1.13 + 0.030) * np.clip((1 - p) * 7, 0.12, 1)
        a = p * 5.2 * math.tau
        self.ribbon = np.stack([r * np.cos(a), y, r * np.sin(a)], axis=1)
        self.ribbon_p = p
        m = 1400
        self.dust_index = rng.integers(0, n, m)
        self.dust_offset = rng.normal(0, 0.014, (m, 3))
        self.dust_phase = rng.uniform(0, math.tau, m)

    def _make_rings(self, rng):
        pts, level = [], []
        for k in range(15):
            radius = 0.30 + k * 0.105 + (k * k) * 0.0022
            n = int(380 + radius * 640)
            a = rng.uniform(0, math.tau, n)
            r = radius + rng.normal(0, 0.011 + k * 0.0012, n)
            keep = r * np.sin(a) < 1.75
            pts.append(np.stack([r * np.cos(a), np.zeros(n), r * np.sin(a)], axis=1)[keep])
            level.append(np.full(keep.sum(), k))
        self.rings = np.concatenate(pts)
        self.ring_level = np.concatenate(level)
        n = len(self.rings)
        self.ring_color = ICE[rng.choice(4, n, p=[0.3, 0.3, 0.2, 0.2])] * \
            (rng.random(n) ** 2.0 * 1.25 + 0.16)[:, None].astype(np.float32)
        self.ring_size = rng.choice(3, n, p=[0.66, 0.27, 0.07]).astype(np.int8)
        self.ring_phase = rng.uniform(0, math.tau, n)

    def _make_landscape(self, rng):
        v = np.arange(H, dtype=np.float32)
        stops = [0, 520, HORIZON - 160, HORIZON, HORIZON + 6, 1500, H]
        colors = np.array([[2, 4, 14], [3, 7, 24], [6, 14, 40], [14, 30, 70],
                           [8, 18, 46], [3, 7, 20], [1, 2, 8]], np.float32)
        column = np.stack([np.interp(v, stops, colors[:, c]) for c in range(3)], axis=1)
        sky = np.repeat(column[:, None, :], W, axis=1).astype(np.float32)
        for _ in range(420):
            x, y = int(rng.integers(1, W - 2)), int(rng.integers(1, HORIZON - 90))
            sky[y:y + 2, x:x + 2] += rng.uniform(15, 120)
        self.sky = sky

        art = np.zeros((260, W, 4), np.float32)
        rows = np.arange(260, dtype=np.float32)[:, None]
        xs = np.linspace(0, 1, W)
        for height, seed, face, snow in ((205, 3, (13, 26, 62), (70, 108, 180)),
                                         (130, 8, (7, 15, 40), (42, 70, 132))):
            r = np.random.default_rng(seed)
            ridge = np.zeros(W)
            for octave, gain in ((7, 1.0), (19, 0.40), (55, 0.13), (150, 0.04)):
                knots = r.random(octave)
                ridge += np.interp(xs, np.linspace(0, 1, octave), knots) * gain
            ridge = (ridge - ridge.min()) / np.ptp(ridge)
            ridge = ridge ** 1.6 * (0.22 + 0.78 * np.abs(2 * xs - 1)) * height + 12
            top = (260 - ridge).astype(np.float32)
            slope = np.convolve(np.gradient(ridge), np.ones(9) / 9, mode="same")
            grain = np.interp(xs, np.linspace(0, 1, 260), r.random(260))
            below = rows - top
            cover = np.clip(below + 0.5, 0, 1)
            lit = np.exp(-np.clip(below, 0, None) / (16 + 40 * grain)) * np.clip(0.55 + slope * 0.9, 0.08, 1)
            color = np.array(face, np.float32) + (np.array(snow, np.float32) - face) * lit[..., None]
            art[..., :3] += (color - art[..., :3]) * cover[..., None]
            art[..., 3] = np.maximum(art[..., 3], cover * 255)
        self.mountains = art

    def _make_aurora(self, rng):
        self.au_w, self.au_h = 270, 480
        self.au_noise = [np.interp(np.linspace(0, 1, 1024), np.linspace(0, 1, k), rng.random(k))
                         for k in (14, 90, 230)]

    def _aurora(self, t):
        """Curtains of light, computed small and scaled up."""
        w, h = self.au_w, self.au_h
        x = np.linspace(0, 1, w)
        y = np.arange(h, dtype=np.float32)[:, None] * 4
        out = np.zeros((h, w, 3), np.float32)
        broad, fine, hair = self.au_noise
        for base, amp, phase, gain in ((560, 110, 0.0, 1.0), (390, 80, 2.4, 0.6)):
            edge = (base + amp * np.sin(x * 5.1 + phase + t * 0.35) +
                    55 * np.sin(x * 11.3 - t * 0.5 + phase))
            shift = ((x * 520 + t * 14 + phase * 97).astype(int)) % 1024
            rays = 0.30 + 0.45 * broad[shift] + 0.42 * fine[(shift * 2) % 1024] + 0.22 * hair[(shift * 3) % 1024]
            above = edge[None, :] - y
            green = np.where(above > 0, np.exp(-above / 130), np.exp(above / 18))
            violet = np.exp(-((above - 250) / 150) ** 2)
            out += gain * rays[None, :, None] * (green[..., None] * np.array([18, 150, 108], np.float32) +
                                                 violet[..., None] * np.array([84, 34, 132], np.float32))
        small = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
        return np.asarray(small.resize((W, H), Image.BILINEAR), np.float32)

    def _make_snow(self, rng):
        shapes = [((0.55, 0.26),), ((0.38, 0.22), (0.70, 0.18)), ((0.62, 0.32),)]
        self.flakes = [snowflake(r, rng.uniform(0, 1.05), float(rng.choice([1.0, 1.0, 0.75, 0.45])),
                                 shapes[int(rng.integers(3))])
                       for r in (8, 10, 11, 13, 15, 18, 22, 28, 38) for _ in range(4)]
        n = 105
        order = np.sort(rng.random(n) ** 2.2)
        self.flake_kind = np.clip((order * 36).astype(int) + rng.integers(-3, 4, n), 0, 35)
        self.flake_alpha = rng.uniform(0.32, 0.85, n)
        self.flake_x = rng.uniform(0, W, n)
        self.flake_y = rng.uniform(0, H + 100, n)
        self.flake_speed = 55 + 130 * order + rng.uniform(-10, 25, n)
        self.flake_phase = rng.uniform(0, math.tau, n)
        m = 420
        self.fine = np.stack([rng.uniform(0, W, m), rng.uniform(0, H, m), rng.random(m)], axis=1)

    def _make_decorations(self, rng):
        orbs = [orb(15, c) for c in ((255, 250, 235), (120, 220, 170), (232, 70, 84), (255, 214, 150))]
        flakes = [snowflake(24, 0.0, 1.0, ((0.5, 0.28), (0.76, 0.16)))]
        flakes[0][..., 3] *= 0.92
        hanging = [bell()]
        self.decor = []
        count = 27
        for i in range(count):
            y = 0.10 + 0.76 * ((i * 0.618) % 1.0)
            a = i * GOLDEN * 1.7 + 0.4
            r = float(crown_radius(y)) * rng.uniform(0.82, 0.98)
            sprite = hanging[0] if i % 7 == 3 else flakes[0] if i % 5 == 1 else orbs[i % 4]
            when = 4.6 + (i * 0.37) % 2.4
            self.decor.append((r * math.cos(a), y, r * math.sin(a), sprite, when))
        n = 70
        pick = rng.integers(0, len(self.tree), n)
        self.sparkles = self.tree[pick]
        self.sparkle_phase = rng.uniform(0, math.tau, n)

    def _make_fireworks(self, rng):
        palette = [(255, 206, 120), (255, 150, 170), (150, 230, 255), (190, 255, 190), (255, 240, 220)]
        shows = [(5.8, 860, 620, 0), (6.9, 215, 520, 2), (8.1, 880, 360, 1), (9.2, 190, 760, 4),
                 (10.1, 850, 700, 3), (11.4, 540, 230, 0), (12.9, 900, 480, 2), (13.4, 180, 640, 1)]
        self.fireworks = []
        for when, x, y, color in shows:
            n = 170
            a = rng.uniform(0, math.tau, n)
            speed = np.where(np.arange(n) < 110, rng.uniform(0.92, 1.0, n), rng.uniform(0.35, 0.75, n))
            self.fireworks.append((when, x, y, np.array(palette[color], np.float32),
                                   np.cos(a) * speed, np.sin(a) * speed, rng.uniform(0, math.tau, n)))

    def _make_dot_art(self, year):
        digits = [c for c in year if c in DIGITS]
        pitch, pts = 17, []
        width = len(digits) * 6 * pitch - pitch
        for i, ch in enumerate(digits):
            for row, bits in enumerate(DIGITS[ch].split()):
                for col, bit in enumerate(bits):
                    if bit == "1":
                        pts.append((CX - width / 2 + (i * 6 + col) * pitch, 215 + row * pitch))
        self.year_dots = np.array(pts, np.float32).reshape(-1, 2)
        hearts = []
        for scale, n in ((5.6, 70), (4.0, 48)):
            u = np.linspace(0, math.tau, n, endpoint=False)
            hx = 16 * np.sin(u) ** 3
            hy = 13 * np.cos(u) - 5 * np.cos(2 * u) - 2 * np.cos(3 * u) - np.cos(4 * u)
            hearts.append(np.stack([hx * scale, -hy * scale], axis=1))
        self.heart = np.concatenate(hearts).astype(np.float32)


    def render(self, t):
        frame = self.sky.copy()
        light = np.zeros((H * W, 3), np.float32)
        angle = t * 0.42
        dawn = float(smooth((t - 2.6) / 1.8))
        if dawn > 0:
            aurora = self._aurora(t) * dawn
            aurora *= 0.74
            high = np.clip(0.35 + (np.arange(H) - 60) / 520, 0.35, 1)
            frame += aurora * (np.clip((HORIZON - np.arange(H)) / 260, 0, 1) * high)[:, None, None].astype(np.float32)
            mirror = aurora[np.clip(2 * HORIZON - np.arange(H), 0, H - 1)]
            ripple = 0.65 + 0.35 * np.sin(np.arange(H) * 0.19 + t * 2.2)
            frame += mirror * (np.where(np.arange(H) > HORIZON, 0.13, 0) * ripple)[:, None, None].astype(np.float32)
        composite(frame, self.mountains, CX, HORIZON - 128)

        self._draw_fireworks(light, t)
        self._draw_rings(light, angle, t)
        self._draw_tree(light, angle, t)
        self._draw_ribbon(light, angle, t)
        self._draw_fine_snow(light, t)
        self._draw_dot_art(light, t)

        glow = light.reshape(H, W, 3)
        small = Image.fromarray(np.minimum(glow, 255).astype(np.uint8)).reduce(4)
        near = np.asarray(small.filter(ImageFilter.GaussianBlur(1.6)), np.float32)
        wide = np.asarray(small.filter(ImageFilter.GaussianBlur(9)), np.float32)
        bloom = np.minimum(near * 0.55 + wide * 0.75, 255).astype(np.uint8)
        frame += np.asarray(Image.fromarray(bloom).resize((W, H), Image.BILINEAR))
        frame += glow

        self._draw_decorations(frame, angle, t)
        self._draw_star(frame, t)
        self._draw_flakes(frame, t)
        if self.greeting is not None:
            show = float(smooth((t - 5.2) / 1.4))
            composite(frame, self.greeting, CX, 1515 + (1 - show) * 26, show)
        np.clip(frame, 0, 255, out=frame)
        frame *= min(1.0, t / 0.35 + 0.15)
        return frame.astype(np.uint8)

    def _draw_rings(self, light, angle, t):
        x, y, z = turn(self.rings, -angle * 0.45)
        sx, sy = project(x, y, z)
        wave = 0.72 + 0.55 * np.clip(np.sin(self.ring_level * 0.85 - t * 3.0), 0, 1) ** 3
        twinkle = 0.72 + 0.28 * np.sin(t * 5 + self.ring_phase)
        reach = smooth(t * 1.7 - self.ring_level * 0.07)
        power = (wave * twinkle * reach).astype(np.float32)
        dots(light, sx, sy, self.ring_color * power[:, None], self.ring_size)

    def _draw_tree(self, light, angle, t):
        age = (t - self.tree_birth) / 0.75
        alive = age > 0
        if not alive.any():
            return
        p, e = self.tree[alive], smooth(age[alive])
        loose = 1 - e
        a = loose * self.tree_swirl[alive]
        grow = 1 + loose * 1.3
        c, s = np.cos(a + angle), np.sin(a + angle)
        x = (p[:, 0] * c + p[:, 2] * s) * grow
        z = (p[:, 2] * c - p[:, 0] * s) * grow
        sx, sy = project(x, p[:, 1] - loose * 0.07, z)
        twinkle = 0.62 + 0.55 * np.clip(np.sin(t * self.tree_speed[alive] + self.tree_phase[alive]), 0, 1) ** 4
        front = np.clip(0.76 + z * 1.7, 0.24, 1.3)
        flash = 1 + loose * 1.6
        power = (twinkle * front * flash * np.clip(age[alive] * 3, 0, 1)).astype(np.float32)
        dots(light, sx, sy, self.tree_color[alive] * power[:, None], self.tree_size[alive])

    def _head(self, t):
        """How far up the ribbon has been drawn."""
        return float(smooth((t - 0.7) / 3.1))

    def _draw_ribbon(self, light, angle, t):
        head = self._head(t)
        shown = self.ribbon_p <= head
        if shown.sum() < 2:
            return
        x, y, z = turn(self.ribbon[shown], angle + t * 0.25)
        sx, sy = project(x, y, z)
        p = self.ribbon_p[shown]
        shimmer = 0.72 + 0.60 * np.clip(np.sin(p * 21 - t * 4.2), 0, 1) ** 6
        front = np.clip(0.60 + z * 2.2, 0.16, 1.0)
        color = np.array([214, 230, 255], np.float32) * (0.34 * shimmer * front)[:, None].astype(np.float32)
        dots(light, sx, sy, color, np.where(z > 0.06, 1, 0).astype(np.int8))

        idx = self.dust_index[self.dust_index < shown.sum()]
        keep = self.dust_index < shown.sum()
        offset = self.dust_offset[keep]
        flick = np.clip(np.sin(t * 6 + self.dust_phase[keep]), 0, 1) ** 3
        color = np.array([255, 244, 224], np.float32) * (flick * front[idx] * 0.85)[:, None].astype(np.float32)
        dots(light, sx[idx] + offset[:, 0] * SCALE, sy[idx] + offset[:, 1] * SCALE, color,
             np.zeros(len(idx), np.int8))

    def _draw_star(self, frame, t):
        head = self._head(t)
        if head <= 0:
            return
        if head < 0.999:
            i = int(head * (len(self.ribbon) - 1))
            x, y, z = turn(self.ribbon[i:i + 1], t * 0.42 + t * 0.25)
            sx, sy = project(x, y, z)
            composite(frame, self.glint, sx[0], sy[0], 1.0, additive=True)
            composite(frame, self.star, sx[0], sy[0], 0.35)
            return
        sx, sy = project(0.0, 1.035, 0.0)
        pulse = 0.5 + 0.5 * math.sin(t * 3.1)
        composite(frame, self.star, sx, sy, 1.0)
        composite(frame, glint(int(74 + 20 * pulse)), sx, sy, 0.45 + 0.3 * pulse, additive=True)

    def _draw_decorations(self, frame, angle, t):
        pts = np.array([d[:3] for d in self.decor])
        x, y, z = turn(pts, angle)
        sx, sy = project(x, y, z)
        for i in np.argsort(z):
            sprite, when = self.decor[i][3], self.decor[i][4]
            age = t - when
            if age <= 0:
                continue
            front = float(np.clip(0.60 + z[i] * 2.4, 0.18, 1.0))
            composite(frame, sprite, sx[i], sy[i], front * float(smooth(age / 0.4)))
            if age < 0.5:
                composite(frame, self.glint, sx[i], sy[i], (0.5 - age) * 2, additive=True)

        if t < 3.4:
            return
        x, y, z = turn(self.sparkles, angle)
        sx, sy = project(x, y, z)
        pulse = np.clip(np.sin(t * 3.3 + self.sparkle_phase), 0, 1) ** 8
        for i in np.nonzero((pulse > 0.04) & (z > -0.03))[0]:
            composite(frame, self.glint_small, sx[i], sy[i], float(pulse[i]), additive=True)

    def _draw_flakes(self, frame, t):
        appear = float(smooth((t - 0.5) / 1.2))
        ys = (self.flake_y + t * self.flake_speed) % (H + 100) - 50
        xs = (self.flake_x + np.sin(t * 0.9 + self.flake_phase) * 34) % W
        for i in range(len(xs)):
            composite(frame, self.flakes[self.flake_kind[i]], xs[i], ys[i], self.flake_alpha[i] * appear)

    def _draw_fine_snow(self, light, t):
        x0, y0, depth = self.fine[:, 0], self.fine[:, 1], self.fine[:, 2]
        y = (y0 + t * (40 + 90 * depth)) % H
        x = (x0 + np.sin(t * 1.1 + y0) * 16) % W
        color = (ICE[1] * (0.18 + 0.5 * depth)[:, None]).astype(np.float32)
        dots(light, x, y, color, np.digitize(depth, [0.6, 0.9]).astype(np.int8))

    def _draw_fireworks(self, light, t):
        for when, x, y, color, vx, vy, phase in self.fireworks:
            age = t - when
            if not 0 < age < 2.2:
                continue
            fade = (1 - age / 2.2) ** 1.4
            for lag, gain, size in ((0.0, 1.0, 2), (0.05, 0.5, 1), (0.11, 0.28, 0), (0.18, 0.14, 0)):
                a = max(0.0, age - lag)
                spread = 205 * (1 - math.exp(-a * 3.2))
                px = x + vx * spread
                py = y + vy * spread + 34 * a * a
                flicker = 0.7 + 0.3 * np.sin(t * 22 + phase)
                c = (color * (1.35 * fade * gain * flicker)[:, None]).astype(np.float32)
                dots(light, px, py, c, np.full(len(px), size, np.int8))

    def _draw_dot_art(self, light, t):
        n = len(self.year_dots)
        if n and t > 10.2:
            born = np.clip((t - 10.2 - self.year_dots[:, 0] / W * 0.9) * 3, 0, 1)
            pulse = 0.8 + 0.2 * np.sin(t * 5 + self.year_dots[:, 0] * 0.03)
            color = np.array([255, 214, 150], np.float32) * (born * pulse)[:, None].astype(np.float32)
            dots(light, self.year_dots[:, 0], self.year_dots[:, 1], color, np.full(n, 4, np.int8))
            dots(light, self.year_dots[:, 0], self.year_dots[:, 1], color * 0.8, np.full(n, 3, np.int8))
        for start, cx, cy in ((11.3, 180, 480), (12.1, 900, 800)):
            if t <= start:
                continue
            m = len(self.heart)
            grow = float(smooth((t - start) / 0.9))
            beat = 1 + 0.05 * math.sin((t - start) * 6)
            color = np.tile(np.array([255, 128, 150], np.float32) * grow, (m, 1))
            dots(light, cx + self.heart[:, 0] * grow * beat, cy + self.heart[:, 1] * grow * beat,
                 color, np.full(m, 1, np.int8))


def save_video(scene, path, seconds=SECONDS):
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
               "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
               "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-profile:v", "high",
               "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
               "-movflags", "+faststart", str(path)]
    pipe = subprocess.Popen(command, stdin=subprocess.PIPE)
    total = int(seconds * FPS)
    for i in range(total):
        pipe.stdin.write(scene.render(i / FPS).tobytes())
        if i % FPS == 0:
            print(f"渲染中 {i * 100 // total}%", flush=True)
    pipe.stdin.close()
    if pipe.wait() != 0:
        sys.exit("ffmpeg 导出失败")
    print(f"已导出 {path}")


def main():
    parser = argparse.ArgumentParser(description="极光粒子圣诞树（竖屏）")
    parser.add_argument("--shot", help="只导出一张 PNG")
    parser.add_argument("--time", type=float, default=11.8)
    parser.add_argument("--text", default="Merry Christmas", help="树下的祝福语")
    parser.add_argument("--year", default="2026", help="天上的点阵数字")
    parser.add_argument("--out", default=str(Path(__file__).with_name("particle_tree.mp4")))
    args = parser.parse_args()
    scene = Scene(greeting=args.text, year=args.year)
    if args.shot:
        Image.fromarray(scene.render(args.time)).save(args.shot)
    else:
        save_video(scene, args.out)


if __name__ == "__main__":
    main()
