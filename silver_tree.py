#!/usr/bin/env python3
"""银色光带圣诞树：烟花 → 光带盘旋 → 收拢长成一棵树，竖屏 1080×1920，19 秒。

  python3 -B silver_tree.py                      导出 silver_tree.mp4（树下写英文 Merry Christmas）
  python3 -B silver_tree.py --text "圣诞快乐 2026"   换贺词；--text "" 则不写字
  python3 -B silver_tree.py --shot a.png --time 12
"""
import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

from splat_helpers import Splat, box, gauss
from particle_tree import FPS, H, W, composite, glint, rgba, save_video, script_text, smooth

SECONDS = 19.0
TAU = 2 * math.pi
CX = W * 0.5
SCALE = 940
CAMERA = 3.6
STRANDS = 3
SILVER = np.array([236, 241, 250], np.float32)
COLD = np.array([150, 182, 235], np.float32)
WARM = np.array([255, 244, 228], np.float32)


def hash01(a):
    return np.mod(np.sin(a * 12.9898) * 43758.5453, 1.0)


def comet_sprite(w=300, h=60):
    """A bright head with a sideways lens streak."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx, yy = xx - w / 2, yy - h / 2
    core = np.exp(-((xx / 8) ** 2 + (yy / 8) ** 2))
    halo = np.exp(-np.hypot(xx / 1.8, yy) / 16) * 0.45
    streak = np.exp(-np.abs(yy) / 2.6) * np.exp(-np.abs(xx) / 62) * 0.85
    a = np.clip(core + halo + streak, 0, 1.3) * 255
    return np.dstack([np.broadcast_to(np.array([226, 238, 255], np.float32), (h, w, 3)), a])


class Lines:
    """Anti-aliased strokes: every sample is spread over four pixels (sub-pixel exact),
    weighted by the length it covers, so a line is even and moves without stair-stepping."""

    def __init__(self):
        self.index, self.weight = [], []

    def add(self, x, y, w):
        x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        fx, fy = x - x0, y - y0
        for dx, dy, k in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                          (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            px, py = x0 + dx, y0 + dy
            keep = (px >= 0) & (px < W) & (py >= 0) & (py < H)
            self.index.append(py[keep] * W + px[keep])
            self.weight.append((w * k)[keep])

    def image(self, radius=1, passes=3):
        if not self.index:
            return np.zeros((H, W), np.float32)
        out = np.bincount(np.concatenate(self.index), weights=np.concatenate(self.weight),
                          minlength=W * H).reshape(H, W).astype(np.float32)
        for _ in range(passes):
            out = box(box(out, radius, 0), radius, 1)
        return out


def segment_lengths(x, y):
    return np.minimum(np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0])), 4.0)


def greeting_sprite(text):
    """Latin text keeps the script face; Chinese uses a light serif with a soft glow."""
    if text.isascii():
        return script_text(text, 128)
    font = None
    for path, index in (("/System/Library/Fonts/Supplemental/Songti.ttc", 6),
                        ("/System/Library/Fonts/Hiragino Sans GB.ttc", 0),
                        ("DejaVuSerif.ttf", 0)):
        try:
            font = ImageFont.truetype(path, 104, index=index)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default(104)
    box = font.getbbox(text)
    img = Image.new("L", (box[2] - box[0] + 120, box[3] - box[1] + 120), 0)
    ImageDraw.Draw(img).text((60 - box[0], 60 - box[1]), text, fill=255, font=font)
    return rgba(img, (255, 250, 240), glow=1.0, blur=12)


def ease(t, a, b):
    return float(smooth((t - a) / (b - a)))


def radius_at(y):
    return 0.015 + 0.315 * np.clip(1.0 - y, 0, 1) ** 0.95


def flare_sprite(size=1000):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) - size / 2
    d = np.hypot(xx, yy)
    core = np.exp(-(d / 9) ** 2)
    halo = np.exp(-d / 48) * 0.15
    streak = np.exp(-np.abs(yy) / 3.5) * np.exp(-np.abs(xx) / 130) * 0.7
    spike = np.exp(-np.abs(xx) / 3.0) * np.exp(-np.abs(yy) / 80) * 0.25
    a = np.clip(core + halo + streak + spike, 0, 1.4) * 255
    return np.dstack([np.broadcast_to(np.array([232, 240, 255], np.float32), (size, size, 3)), a])


def pool_sprite(w=1100, h=220):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx, yy = xx - w / 2, yy - h / 2
    wide = np.exp(-((xx / 330) ** 2 + (yy / 46) ** 2))
    line = np.exp(-np.abs(yy) / 4.0) * np.exp(-(xx / 190) ** 2)
    a = np.clip(wide * 0.5 + line * 1.0, 0, 1.3) * 255
    return np.dstack([np.broadcast_to(np.array([196, 214, 250], np.float32), (h, w, 3)), a])


class Scene:
    def __init__(self, text="Merry Christmas"):
        rng = np.random.default_rng(7)
        self.text = greeting_sprite(text) if text else None
        self.flare = flare_sprite()
        self.pool = pool_sprite()
        self.glint = {r: glint(r) for r in (14, 22, 34, 52)}
        m = 21000
        self.s = np.sort(rng.random(m))
        grid = np.linspace(0, SECONDS, 16001)
        looseness = 1 - smooth((grid - 2.0) / 3.8)
        area = np.concatenate([[0], np.cumsum((looseness[1:] + looseness[:-1]) / 2 * np.diff(grid))])
        self.spin_t, self.spin_v = grid, 1.8 * grid + 1.5 * area
        self.n_rings = 12
        self.ring_y = 0.025 + 0.0825 * np.arange(self.n_rings)
        self.ring_ph = rng.uniform(0, TAU, (self.n_rings, 4))
        self.ring_dots = rng.uniform(0, 1, (self.n_rings, 320))
        self.ring_dot_ph = rng.uniform(0, TAU, (self.n_rings, 320))
        self.ring_dot_sp = rng.integers(6, 30, (self.n_rings, 320))
        self.streak = rng.uniform(0, 1, (110, 4))
        n_amb = 1500
        self.amb_th = rng.uniform(0, TAU, n_amb)
        self.amb_y = 0.03 + 0.92 * rng.random(n_amb) ** 0.9
        self.amb_r = 1.18 * np.sqrt(rng.random(n_amb))
        self.amb_ph = rng.uniform(0, TAU, n_amb)
        self.amb_sp = rng.integers(4, 22, n_amb)
        self.amb_sz = rng.choice([0, 1, 2, 3, 4], n_amb, p=[0.34, 0.30, 0.20, 0.11, 0.05])
        self.comet = comet_sprite()
        self.n_dust = 9000
        self.dust_s = rng.random(self.n_dust)
        self.dust_off = rng.normal(0, 1, (self.n_dust, 3))
        self.dust_phase = rng.uniform(0, TAU, self.n_dust)
        self.dust_speed = rng.integers(6, 30, self.n_dust)
        n = 340
        self.fx = rng.uniform(0, W, n)
        self.fy = rng.uniform(0, H, n)
        self.fphase = rng.uniform(0, TAU, n)
        self.fspeed = rng.integers(6, 26, n)
        self.fsize = rng.choice([0, 1, 2], n, p=[0.7, 0.24, 0.06])
        self.shows = [
            (0.10, 540, 930, 360, 200), (0.65, 190, 640, 250, 150), (0.95, 880, 520, 300, 170),
            (1.45, 330, 1230, 210, 120), (1.65, 930, 1130, 230, 130),
            (9.55, 140, 760, 250, 150), (9.85, 950, 640, 290, 170), (10.15, 310, 420, 230, 140),
            (10.4, 790, 360, 250, 150), (10.75, 90, 1150, 220, 130), (10.95, 990, 960, 240, 140),
            (11.7, 220, 560, 230, 130), (11.95, 860, 790, 260, 150),
        ]
        self._make_finale(rng)
        self.show_rays = []
        for _, _, _, _, rays in self.shows:
            a = rng.uniform(0, TAU, rays)
            v = 0.55 + 0.45 * rng.random(rays) ** 0.6
            self.show_rays.append((a, v, rng.random(rays)))


    def _make_finale(self, rng):
        self.tF = 12.8
        self.centre = np.array([540.0, 360.0])
        n = 190
        self.f_ang = (np.arange(n) + rng.uniform(-0.45, 0.45, n)) * TAU / n
        self.f_spd = 0.60 + 0.40 * rng.random(n) ** 0.5
        self.n_sec, m = 170, 48
        self.s_ray = rng.choice(n, self.n_sec, replace=True)
        self.s_t = 0.30 + 0.80 * rng.random(self.n_sec)
        self.s_ang = (np.arange(m)[None, :] + rng.uniform(-0.4, 0.4, (self.n_sec, m))) * TAU / m \
            + rng.uniform(0, TAU, (self.n_sec, 1))
        self.s_spd = 0.5 + 0.5 * rng.random((self.n_sec, m))
        self.s_rad = rng.uniform(130, 250, self.n_sec)
        self.s_pal = rng.choice(3, self.n_sec, p=[0.30, 0.42, 0.28])
        g = 11000
        self.g_src = rng.integers(0, self.n_sec, g)
        self.g_ray = rng.integers(0, m, g)
        self.g_t = 0.15 + 1.9 * rng.random(g)
        self.g_vx = rng.normal(0, 24, g)
        self.g_vy = 55 + 170 * rng.random(g) ** 1.2
        self.g_life = 3.0 + 2.6 * rng.random(g)
        self.g_ph = rng.uniform(0, TAU, g)
        self.g_sz = rng.choice([0, 1, 2], g, p=[0.55, 0.33, 0.12])
        self.pal = np.array([SILVER, [255, 226, 168], [168, 204, 255]], np.float32)

    def _primary(self, i, u):
        reach = 760.0 * self.f_spd[i] * (1 - np.exp(-2.4 * u))
        return (self.centre[0] + np.cos(self.f_ang[i]) * reach,
                self.centre[1] + np.sin(self.f_ang[i]) * reach + 90 * u * u)

    def _secondary(self, b, r, a):
        px, py = self._primary(self.s_ray[b], self.s_t[b])
        reach = self.s_rad[b] * self.s_spd[b, r] * (1 - np.exp(-3.0 * a))
        return (px + np.cos(self.s_ang[b, r]) * reach,
                py + np.sin(self.s_ang[b, r]) * reach + 110 * a * a)

    def _finale_draw(self, t, lines, splat, tips):
        u = t - self.tF
        if -0.40 < u < 0.0:
            k = (u + 0.40) / 0.40
            y_head = 437 - (437 - self.centre[1]) * (1 - (1 - k) ** 2)
            ys = y_head + np.linspace(0, 70, 24) * (0.4 + 0.6 * k)
            lines.add(np.full(24, self.centre[0]) + 2 * np.sin(ys * 0.1), ys,
                      (1 - np.linspace(0, 1, 24)) ** 1.4 * 150)
            tips.append((float(self.centre[0]), float(y_head), 34, 0.9))
        if u < 0.0 or u > 7.0:
            return
        if u < 0.3:
            tips.append((float(self.centre[0]), float(self.centre[1]), 52, (1 - u / 0.3) ** 0.8 if u > 0 else 1.0))
        if 0 <= u < 3.0:
            i = np.arange(len(self.f_ang))
            life = np.clip(1 - u / 3.0, 0, 1) ** 1.2
            steps = 26
            xs, ys = [], []
            for j in range(steps):
                x, y = self._primary(i, max(u - j * 0.0095, 0.0))
                xs.append(x)
                ys.append(y)
            for j in range(1, steps):
                seg = np.minimum(np.hypot(xs[j] - xs[j - 1], ys[j] - ys[j - 1]), 8.0)
                lines.add(xs[j], ys[j], seg * life * (1 - j / steps) ** 1.1 * 1100)
            splat.add(xs[0], ys[0], np.tile(np.array([255, 240, 205], np.float32) * life * 2.2, (len(i), 1)),
                      np.full(len(i), 4))
        if u > 0.25:
            b, r = np.meshgrid(np.arange(self.n_sec), np.arange(self.s_ang.shape[1]), indexing="ij")
            b, r = b.ravel(), r.ravel()
            a = u - self.s_t[b]
            alive = (a > 0) & (a < 2.3)
            if alive.any():
                b, r, a = b[alive], r[alive], a[alive]
                life = np.clip(1 - a / 2.3, 0, 1) ** 1.2 * smooth(a / 0.03)
                col = self.pal[self.s_pal[b]]
                steps = 12
                xs, ys = [], []
                for j in range(steps):
                    x, y = self._secondary(b, r, np.maximum(a - j * 0.011, 0.0))
                    xs.append(x)
                    ys.append(y)
                for j in range(1, steps):
                    seg = np.minimum(np.hypot(xs[j] - xs[j - 1], ys[j] - ys[j - 1]), 6.0)
                    lines.add(xs[j], ys[j], seg * life * (1 - j / steps) ** 1.2 * 900)
                splat.add(xs[0], ys[0], col * (life * 2.4)[:, None], np.full(len(b), 3))
                for k_b in np.unique(b[a < 0.12]):
                    tips.append((float(xs[0][b == k_b][0]), float(ys[0][b == k_b][0]), 22, 0.7))
        ta = u - self.s_t[self.g_src] - self.g_t
        live = (ta > 0) & (ta < self.g_life)
        if live.any():
            idx = np.nonzero(live)[0]
            ta = ta[idx]
            b, r = self.g_src[idx], self.g_ray[idx]
            ex, ey = self._secondary(b, r, self.g_t[idx])
            x = ex + self.g_vx[idx] * ta + 12 * np.sin(ta * 1.6 + self.g_ph[idx])
            y = ey + self.g_vy[idx] * ta + 20 * ta * ta
            glow = smooth(ta / 0.12) * np.clip(1 - ta / self.g_life[idx], 0, 1) ** 1.1 \
                * (0.55 + 0.45 * np.sin(self.g_ph[idx] + ta * 11))
            col = self.pal[self.s_pal[b]]
            splat.add(x, y, col * (glow * 2.3)[:, None], self.g_sz[idx] + 1)
            for j in range(1, 6):
                lines.add(x - self.g_vx[idx] * 0.016 * j, y - (self.g_vy[idx] + 40 * ta) * 0.016 * j,
                          glow * (1 - j / 6) * 5.0 * (2 + self.g_sz[idx]) ** 1.2 * 4)


    def _strands(self, t):
        e = 1 - ease(t, 2.0, 5.8)
        lin = float(np.clip((t - 2.2) / 6.6, 0, 1))
        h = 0.03 + 0.93 * (0.5 * lin + 0.5 * float(smooth(lin)))
        tilt = 0.34 + 0.55 * e
        base_y = 1340 - 330 * e
        spread = 1 + 0.95 * e ** 1.2
        wobble = 0.05 + 0.20 * e
        spin = 0.40 * t + 3.0 * (1 - ease(t, 1.5, 6.5))
        return e, h, tilt, base_y, spread, wobble, spin

    def _project(self, x, y, z, tilt, base_y):
        f = CAMERA / (CAMERA - z) * SCALE
        return CX + x * f, base_y - y * f + z * f * tilt

    def render(self, t):
        t %= SECONDS
        e, h, tilt, base_y, spread, wobble, spin = self._strands(t)
        splat = Splat()
        fade = ease(t, 0.0, 0.35) * ease(SECONDS - t, 0.0, 2.6)
        tips = []

        lines = Lines()
        heads = []

        for (t0, fx, fy, rad, rays), (ang, speed, rnd) in zip(self.shows, self.show_rays):
            tau = t - t0
            if tau < 0 or tau > 2.1:
                continue
            steps = 30
            xs, ys = [], []
            for j in range(steps):
                u = tau - j * 0.0065
                u = max(u, 0.0)
                reach = speed * rad * (1 - np.exp(-3.1 * u))
                xs.append(fx + np.cos(ang) * reach)
                ys.append(fy + np.sin(ang) * reach + 38 * u * u)
            life = np.clip(1 - tau / 2.1, 0, 1) ** 1.3
            bright = 0.55 + 0.45 * rnd
            for j in range(steps):
                if j == 0:
                    continue
                seg = np.minimum(np.hypot(xs[j] - xs[j - 1], ys[j] - ys[j - 1]), 6.0)
                lines.add(xs[j], ys[j], seg * life * bright * (1 - j / steps) ** 1.5 * 600)
            splat.add(xs[0], ys[0], np.outer(bright * life * 2.0, SILVER), np.full(rays, 2))
            if tau < 0.25:
                tips.append((fx, fy, 52, (1 - tau / 0.25) ** 0.7))

        self._finale_draw(t, lines, splat, tips)

        rain = ease(t, 1.2, 2.0) * (1 - ease(t, 13.0, 15.0)) * 0.5
        if rain > 0.01:
            for x0, y0, v, ln in self.streak:
                length = 70 + 120 * ln
                top = ((y0 * (H + 400) + t * (1500 + 900 * v)) % (H + 400)) - 200
                ys = top + np.linspace(0, 1, 14) * length
                xs = x0 * W - 0.27 * (ys - top)
                lines.add(xs, ys, (np.linspace(0, 1, 14) ** 1.6) * rain * 120 * (0.4 + v))

        phi = float(np.interp(t, self.spin_t, self.spin_v))
        alpha = ease(t, 1.1, 2.0)
        coil_len = 0.17 * (1 - ease(t, 8.7, 9.6)) + 0.001
        if alpha > 0:
            gain = alpha
            for i in range(self.n_rings):
                shown = ease(h - self.ring_y[i], 0.0, 0.05)
                if shown <= 0.01:
                    continue
                ph = self.ring_ph[i]
                n = 3600
                u = np.linspace(0, 1, n)
                th = u * TAU

                def ring(off, th=th, i=i, ph=ph):
                    wob = 1 + 0.055 * np.sin(2 * th + ph[0] + 0.12 * t) + 0.04 * np.sin(3 * th + ph[1] - 0.10 * t) \
                        + 0.02 * np.sin(5 * th + ph[2] + 0.07 * t)
                    r = radius_at(self.ring_y[i]) * spread * wob * (1 + 0.011 * off)
                    yv = self.ring_y[i] + 0.012 * np.sin(2 * th + ph[3]) + 0.0035 * off
                    return r * np.cos(th), yv, r * np.sin(th), r

                for off in (-1, 1):
                    x, yv, z, r = ring(off)
                    px, py = self._project(x, yv, z, tilt, base_y)
                    front = 0.38 + 0.62 * (z / (r + 1e-4) + 1) / 2
                    lines.add(px, py, segment_lengths(px, py) * front * shown * 560)
                th_d = self.ring_dots[i] * TAU
                wob = 1 + 0.055 * np.sin(2 * th_d + ph[0] + 0.12 * t) + 0.04 * np.sin(3 * th_d + ph[1] - 0.10 * t) \
                    + 0.02 * np.sin(5 * th_d + ph[2] + 0.07 * t)
                r = radius_at(self.ring_y[i]) * spread * wob
                yv = self.ring_y[i] + 0.012 * np.sin(2 * th_d + ph[3])
                px, py = self._project(r * np.cos(th_d), yv, r * np.sin(th_d), tilt, base_y)
                zf = 0.4 + 0.6 * (np.sin(th_d) + 1) / 2
                tw = np.clip(np.sin(self.ring_dot_ph[i] + t * TAU * self.ring_dot_sp[i] / SECONDS), -0.3, 1) * 0.6 + 0.45
                sz = np.where(tw > 1.0, 4, np.where(tw > 0.9, 3, np.where(tw > 0.75, 2, np.where(tw > 0.5, 1, 0))))
                splat.add(px, py, SILVER * (zf * tw * shown * 1.25)[:, None], sz)

            turns = 0.62 + 0.80 * e

            def coil(u, k, ph=None):
                yv = np.maximum(h - coil_len, 0.0) + u * coil_len
                th = (phi if ph is None else ph) - turns * TAU * u + k * TAU / STRANDS
                w = 1 + wobble * np.sin(2 * th + 1.1 * t + k * 2.1) + wobble * 0.65 * np.sin(3 * th - 0.8 * t + k)
                r = radius_at(yv) * spread * w
                rise = 0.012 * (1 + 4 * e) * np.sin(2 * th + 1.1 * t + k * 2.1 + 1.2)
                return r * np.cos(th), yv + rise, r * np.sin(th), r

            if h < 0.985:
                for k in range(STRANDS):
                    n = 16000
                    u = np.linspace(0, 1, n)
                    x, yv, z, r = coil(u, k)
                    px, py = self._project(x, yv, z, tilt, base_y)
                    front = 0.5 + 0.5 * (z / (r + 1e-4) + 1) / 2
                    ends = smooth(u / 0.25) * (1 + 1.2 * np.exp(-(1 - u) / 0.04))
                    lines.add(px, py, segment_lengths(px, py) * front * ends * gain * 300)
                    nd = 3600
                    us = self.dust_s[:nd]
                    xd, yd, zd, rd = coil(us, k)
                    off = self.dust_off[:nd]
                    scatter = (0.006 + 0.034 * np.abs(off[:, 2]) ** 1.3) * np.clip(rd / 0.16, 0.30, 1.0)
                    pxd, pyd = self._project(xd + off[:, 0] * scatter, yd + off[:, 1] * scatter * 0.8,
                                             zd + off[:, 2] * scatter, tilt, base_y)
                    frontd = 0.35 + 0.65 * (zd / (rd + 1e-4) + 1) / 2
                    twd = np.clip(np.sin(self.dust_phase[:nd] + t * TAU * self.dust_speed[:nd] / SECONDS), -0.2, 1) * 0.6 + 0.5
                    cold = np.where((np.arange(nd) % 5 == 0)[:, None], COLD, SILVER)
                    sz = np.where(twd > 1.02, 4, np.where(twd > 0.95, 3, np.where(twd > 0.8, 2, np.where(twd > 0.55, 1, 0))))
                    splat.add(pxd, pyd, cold * (frontd * twd * gain * smooth(us / 0.3) * 0.62 * (0.55 + 0.45 * (1 - h)))[:, None], sz)
                    births = np.floor(t * 60).astype(np.int64) - np.arange(72)
                    tb = births / 60.0
                    age = t - tb
                    ok = tb > 1.2
                    phb = np.interp(tb, self.spin_t, self.spin_v)
                    trail_fade = np.clip(1 - age / 1.2, 0, 1) ** 1.5 * ok
                    for q in ((0.97, 0.62, 0.28) if k != 1 else (0.97, 0.7, 0.4, 0.15)):
                        hx, hy, hz, hr = coil(np.array([q]), k)
                        sx, sy = self._project(hx, hy, hz, tilt, base_y)
                        heads.append((float(sx[0]), float(sy[0]), alpha * (0.6 + 0.4 * (hz[0] / (hr[0] + 1e-4) + 1) / 2)))
                        tx, ty, tz, tr = coil(np.full(72, q), k, phb)
                        for j in range(4):
                            seed = births * 7.31 + j * 3.7 + k * 11.1 + q * 5.3
                            ox, oy, oz = (hash01(seed) - 0.5, hash01(seed + 1.7) - 0.5, hash01(seed + 3.1) - 0.5)
                            drift = 0.012 + 0.07 * age
                            qx, qy = self._project(tx + ox * drift, ty + oy * drift * 1.2 + 0.03 * age,
                                                   tz + oz * drift, tilt, base_y)
                            sz2 = np.where(trail_fade > 0.55, 2, np.where(trail_fade > 0.25, 1, 0))
                            splat.add(qx, qy, np.outer(trail_fade * gain * (0.45 + 0.4 * hash01(seed + 9.9)), SILVER), sz2)

            vis = smooth((h - self.amb_y + 0.02) / 0.10) * gain
            rot = 0.13 * t
            ya = self.amb_y + 0.012 * np.sin(0.9 * t + self.amb_ph)
            ra = self.amb_r * radius_at(self.amb_y) * spread * (1 + 0.04 * np.sin(0.7 * t + self.amb_ph * 2))
            tha = self.amb_th + rot
            pxa, pya = self._project(ra * np.cos(tha), ya, ra * np.sin(tha), tilt, base_y)
            depth = 0.45 + 0.55 * (np.sin(tha) + 1) / 2
            twa = np.clip(np.sin(self.amb_ph * 3 + t * TAU * self.amb_sp / SECONDS), -0.35, 1) * 0.6 + 0.5
            sza = np.where(twa > 1.0, np.minimum(self.amb_sz + 1, 4), self.amb_sz)
            splat.add(pxa, pya, np.where((np.arange(len(pxa)) % 6 == 0)[:, None], COLD, SILVER) *
                      (vis * depth * twa * 1.5)[:, None], sza)

        rise = (self.fy - (t / SECONDS) * H * 1.0) % H
        tw = np.clip(np.sin(self.fphase + t * TAU * self.fspeed / SECONDS), 0, 1)
        spark = SILVER * (0.15 + 0.65 * tw)[:, None] * ease(t, 0.8, 2.0)
        splat.add(self.fx + 14 * np.sin(self.fphase + t * 0.7), rise, spark, self.fsize)

        light = splat.image()
        stroke = lines.image(1, 3)
        light += stroke[..., None] * (SILVER / 255.0)
        light += gauss(light, 4, 12) * 0.55
        light += gauss(light, 4, 46) * 0.30

        bg_y = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
        frame = np.zeros((H, W, 3), np.float32) + np.array([3, 4, 9], np.float32)
        frame *= 1 + 0.9 * np.exp(-((bg_y - 0.52) / 0.32) ** 2)
        frame += (np.array([14, 18, 30], np.float32) * (1 - ease(t, 0, 6) * 0.4)
                  * np.exp(-((bg_y - 0.42) / 0.5) ** 2)) * 0.5
        knee = 175.0
        over = np.maximum(light - knee, 0)
        light = np.minimum(light, knee) + (255 - knee) * (1 - np.exp(-over / (255 - knee)))
        frame = frame + light * (1 - frame / 255.0)

        for x, y, a in heads:
            composite(frame, self.comet, x, y, alpha=min(1.0, a), additive=True)
        for x, y, r, a in tips:
            if a > 0.02:
                composite(frame, self.glint[r], x, y, alpha=min(1.0, a), additive=True)
        top_y = base_y - h * SCALE
        burst = ease(t, 9.0, 10.3)
        if burst > 0:
            pulse = 1 + 0.07 * math.sin(t * 5.5)
            composite(frame, self.flare, CX, top_y + 4, alpha=min(1.0, burst * 0.8) * pulse, additive=True)
        pool_a = ease(t, 9.8, 11.2)
        if pool_a > 0:
            composite(frame, self.pool, CX, 1336 + 14, alpha=pool_a * (0.9 + 0.1 * math.sin(t * 3)), additive=True)

        if self.text is not None:
            composite(frame, self.text, CX, 1500, alpha=ease(t, 9.0, 10.2))

        frame *= fade
        np.clip(frame, 0, 255, out=frame)
        return frame.astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="银色光带圣诞树（竖屏）")
    parser.add_argument("--shot", help="只导出一张 PNG")
    parser.add_argument("--time", type=float, default=12.0)
    parser.add_argument("--text", default="Merry Christmas", help="树下的贺词；--text \"\" 则不写")
    parser.add_argument("--out", default=str(Path(__file__).with_name("silver_tree.mp4")))
    args = parser.parse_args()
    scene = Scene(text=args.text)
    if args.shot:
        Image.fromarray(scene.render(args.time)).save(args.shot)
    else:
        save_video(scene, args.out, SECONDS)


if __name__ == "__main__":
    main()
