"""Cinematic real-time visual effects engine for Hand Effects."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

import cv2
import numpy as np

from gestures import FrameGestureAnalysis


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def _blend_sprite_rgba(
    frame: np.ndarray,
    sprite_bgra: np.ndarray,
    cx: float,
    cy: float,
    alpha_scale: float = 1.0,
) -> None:
    """Alpha-blend a BGRA sprite centered at (cx, cy) into frame in-place."""
    if alpha_scale <= 0.01:
        return

    fh, fw = frame.shape[:2]
    sh, sw = sprite_bgra.shape[:2]
    x0 = int(round(cx - sw * 0.5))
    y0 = int(round(cy - sh * 0.5))
    x1 = x0 + sw
    y1 = y0 + sh

    if x1 <= 0 or y1 <= 0 or x0 >= fw or y0 >= fh:
        return

    src_x0 = max(0, -x0)
    src_y0 = max(0, -y0)
    src_x1 = sw - max(0, x1 - fw)
    src_y1 = sh - max(0, y1 - fh)

    dst_x0 = max(0, x0)
    dst_y0 = max(0, y0)
    dst_x1 = min(fw, x1)
    dst_y1 = min(fh, y1)

    if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
        return

    patch = sprite_bgra[src_y0:src_y1, src_x0:src_x1]
    alpha = patch[:, :, 3:4].astype(np.uint16)
    if alpha_scale < 0.999:
        alpha = (alpha * int(round(alpha_scale * 256.0))) >> 8
    alpha = alpha + (alpha >> 7)  # map [0..255] -> [0..256] for exact shift
    inv_alpha = 256 - alpha
    roi = frame[dst_y0:dst_y1, dst_x0:dst_x1].astype(np.uint16)
    fg = patch[:, :, :3].astype(np.uint16)
    blended = (fg * alpha + roi * inv_alpha) >> 8
    frame[dst_y0:dst_y1, dst_x0:dst_x1] = blended.astype(np.uint8)


# ---------------------------------------------------------------------------
# 1. Rain + Lightning Effect (Hujan+Petir)
# ---------------------------------------------------------------------------


@dataclass
class _RainDrop:
    x: float
    y: float
    speed: float
    length: float
    layer: int  # 0=far, 1=mid, 2=near


@dataclass
class _SplashRipple:
    x: float
    y: float
    age: float
    duration: float
    max_radius: float


class RainLightningEffect:
    """Layered parallax rain, moody storm tint, branching lightning, and flash."""

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)
        self.intensity = 0.0
        self._drops: list[_RainDrop] = []
        self._splashes: list[_SplashRipple] = []
        self._frame_size: tuple[int, int] = (0, 0)

        self._bolt_segments: list[tuple[tuple[int, int], tuple[int, int], int]] = []
        self._bolt_age = 0.0
        self._bolt_duration = 0.42
        self._next_strike_in = 0.25
        self._flash_alpha = 0.0
        self._was_active = False
        self._vignette_cache: tuple[tuple[int, int], np.ndarray] | None = None
        self._work_size: tuple[int, int] = (0, 0)
        self._storm_buf: np.ndarray | None = None
        self._rain_buf: np.ndarray | None = None
        self._flash_buf: np.ndarray | None = None
        self._glow_buf: np.ndarray | None = None

    def _ensure_drops(self, w: int, h: int) -> None:
        if self._frame_size == (w, h) and self._drops:
            return
        self._frame_size = (w, h)
        self._drops.clear()
        total_drops = 165
        for i in range(total_drops):
            layer = 0 if i < 65 else (1 if i < 125 else 2)
            speed = (480.0, 760.0, 1080.0)[layer] * self._rng.uniform(0.88, 1.15)
            length = (14.0, 24.0, 38.0)[layer] * self._rng.uniform(0.85, 1.2)
            self._drops.append(
                _RainDrop(
                    x=self._rng.uniform(-0.15 * w, 1.15 * w),
                    y=self._rng.uniform(0, h),
                    speed=speed,
                    length=length,
                    layer=layer,
                )
            )

    def _ensure_buffers(self, w: int, h: int) -> None:
        if self._work_size == (w, h):
            return
        self._work_size = (w, h)
        # Bake radial storm vignette into _storm_buf once per resolution
        xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
        ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)
        xv, yv = np.meshgrid(xs, ys)
        dist = np.sqrt(xv * xv + yv * yv)
        vig = np.clip(1.0 - 0.55 * np.maximum(dist - 0.35, 0.0), 0.18, 1.0)[:, :, None]
        base_storm = np.array([[[75.0, 52.0, 38.0]]], dtype=np.float32)
        self._storm_buf = np.clip(base_storm * vig, 0, 255).astype(np.uint8)
        self._rain_buf = np.zeros((h, w, 3), dtype=np.uint8)
        self._flash_buf = np.empty((h, w, 3), dtype=np.uint8)
        self._flash_buf[:, :] = (255, 248, 240)
        gw, gh = max(1, w // 4), max(1, h // 4)
        self._glow_buf = np.zeros((gh, gw, 3), dtype=np.uint8)
        self._glow_full_buf = np.empty((h, w, 3), dtype=np.uint8)

    def _subdivide_bolt(
        self,
        p0: tuple[float, float],
        p1: tuple[float, float],
        displace: float,
        depth: int,
    ) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        if depth <= 0:
            return [(p0, p1)]
        mx = (p0[0] + p1[0]) * 0.5 + self._rng.uniform(-displace, displace)
        my = (p0[1] + p1[1]) * 0.5 + self._rng.uniform(-displace * 0.25, displace * 0.25)
        mid = (mx, my)
        return self._subdivide_bolt(p0, mid, displace * 0.54, depth - 1) + self._subdivide_bolt(
            mid, p1, displace * 0.54, depth - 1
        )

    def _spawn_lightning(self, w: int, h: int) -> None:
        start_x = self._rng.uniform(0.15 * w, 0.85 * w)
        end_x = _clamp(start_x + self._rng.uniform(-0.22 * w, 0.22 * w), 0.08 * w, 0.92 * w)
        end_y = self._rng.uniform(0.60 * h, 0.94 * h)

        main_segs = self._subdivide_bolt((start_x, 0.0), (end_x, end_y), displace=w * 0.09, depth=4)
        segments: list[tuple[tuple[int, int], tuple[int, int], int]] = [
            ((int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 0) for a, b in main_segs
        ]

        # Add 2-4 branching sub-bolts from intermediate vertices
        branch_count = self._rng.randint(2, 4)
        candidate_indices = list(range(2, max(3, len(main_segs) - 2)))
        self._rng.shuffle(candidate_indices)
        for idx in candidate_indices[:branch_count]:
            origin = main_segs[idx][0]
            angle_dir = self._rng.choice([-1.0, 1.0])
            bx = _clamp(origin[0] + angle_dir * self._rng.uniform(0.08 * w, 0.22 * w), 0.0, float(w))
            by = _clamp(origin[1] + self._rng.uniform(0.14 * h, 0.34 * h), 0.0, float(h))
            sub_segs = self._subdivide_bolt(origin, (bx, by), displace=w * 0.045, depth=3)
            for a, b in sub_segs:
                segments.append(((int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 1))

        self._bolt_segments = segments
        self._bolt_age = 0.0
        self._bolt_duration = self._rng.uniform(0.36, 0.48)
        self._flash_alpha = self._rng.uniform(0.34, 0.44)
        self._next_strike_in = self._rng.uniform(0.75, 1.75)

    def update(self, active: bool, dt: float, w: int, h: int) -> None:
        self._ensure_drops(w, h)
        if active:
            self.intensity = min(1.0, self.intensity + dt * 4.5)
            if not self._was_active:
                self._next_strike_in = min(self._next_strike_in, 0.22)
        else:
            self.intensity = max(0.0, self.intensity - dt * 2.8)
        self._was_active = active

        if self.intensity <= 0.005 and not self._bolt_segments and self._flash_alpha <= 0.005:
            return

        wind_ratio = -0.22  # slanted right-to-left rain
        for drop in self._drops:
            dy = drop.speed * dt
            dx = dy * wind_ratio
            drop.x += dx
            drop.y += dy
            if drop.y - drop.length > h:
                if active and drop.layer >= 1 and len(self._splashes) < 28 and self._rng.random() < 0.35:
                    self._splashes.append(
                        _SplashRipple(
                            x=_clamp(drop.x, 10.0, w - 10.0),
                            y=self._rng.uniform(h * 0.88, h * 0.98),
                            age=0.0,
                            duration=self._rng.uniform(0.18, 0.32),
                            max_radius=self._rng.uniform(7.0, 14.0),
                        )
                    )
                drop.y = self._rng.uniform(-0.18 * h, -10.0)
                drop.x = self._rng.uniform(-0.1 * w, 1.2 * w)

        kept_splashes: list[_SplashRipple] = []
        for sp in self._splashes:
            sp.age += dt
            if sp.age < sp.duration:
                kept_splashes.append(sp)
        self._splashes = kept_splashes

        if active:
            self._next_strike_in -= dt
            if self._next_strike_in <= 0.0:
                self._spawn_lightning(w, h)

        if self._bolt_segments:
            self._bolt_age += dt
            if self._bolt_age >= self._bolt_duration:
                self._bolt_segments = []

        self._flash_alpha = max(0.0, self._flash_alpha * math.exp(-7.5 * dt))

    def render(self, frame: np.ndarray, in_place: bool = False) -> np.ndarray:
        if self.intensity <= 0.005 and not self._bolt_segments and self._flash_alpha <= 0.005:
            return frame if in_place else frame.copy()

        h, w = frame.shape[:2]
        self._ensure_buffers(w, h)
        out = frame if in_place else frame.copy()

        # 1. Moody overcast blue-slate tint + storm vignette in one OpenCV SIMD pass
        if self.intensity > 0.01:
            tint_alpha = 0.30 * self.intensity
            cv2.addWeighted(out, 1.0 - tint_alpha, self._storm_buf, tint_alpha, 0.0, dst=out)

        # 2. 3-layer slanted rain streaks + bottom splashes
        if self.intensity > 0.02:
            rain_layer = self._rain_buf
            rain_layer.fill(0)
            gain = 0.72 * self.intensity
            layer_colors = (
                (int(170 * gain), int(155 * gain), int(140 * gain)),
                (int(220 * gain), int(205 * gain), int(185 * gain)),
                (int(255 * gain), int(245 * gain), int(230 * gain)),
            )
            layer_thick = (1, 1, 2)
            for drop in self._drops:
                x1 = int(drop.x)
                y1 = int(drop.y)
                x2 = int(drop.x + drop.length * 0.22)
                y2 = int(drop.y - drop.length)
                cv2.line(
                    rain_layer,
                    (x1, y1),
                    (x2, y2),
                    layer_colors[drop.layer],
                    layer_thick[drop.layer],
                    cv2.LINE_AA if drop.layer == 2 else cv2.LINE_8,
                )
            for sp in self._splashes:
                t = sp.age / sp.duration
                rx = max(2, int(sp.max_radius * t))
                ry = max(1, int(rx * 0.35))
                fade = int(200 * gain * (1.0 - t))
                cv2.ellipse(
                    rain_layer,
                    (int(sp.x), int(sp.y)),
                    (rx, ry),
                    0,
                    0,
                    360,
                    (fade, fade, int(fade * 0.9)),
                    1,
                    cv2.LINE_AA,
                )
            cv2.add(out, rain_layer, dst=out)

        # 3. Procedural branching lightning with quarter-res electric cyan-blue glow
        if self._bolt_segments:
            t_norm = _clamp(self._bolt_age / max(self._bolt_duration, 1e-4), 0.0, 1.0)
            flicker = 1.0 - t_norm
            if 0.16 < t_norm < 0.28:
                flicker *= 0.45
            elif 0.28 <= t_norm < 0.42:
                flicker *= 1.15
            flicker = _clamp(flicker, 0.0, 1.0)

            if flicker > 0.03:
                glow = self._glow_buf
                glow.fill(0)
                glow_col = (
                    int(255 * flicker),
                    int(205 * flicker),
                    int(120 * flicker),
                )
                for p0, p1, depth in self._bolt_segments:
                    thick = 3 if depth == 0 else 2
                    cv2.line(
                        glow,
                        (p0[0] >> 2, p0[1] >> 2),
                        (p1[0] >> 2, p1[1] >> 2),
                        glow_col,
                        thick,
                        cv2.LINE_AA,
                    )
                glow = cv2.GaussianBlur(glow, (19, 19), 0)
                cv2.resize(glow, (w, h), dst=self._glow_full_buf, interpolation=cv2.INTER_LINEAR)
                cv2.add(out, self._glow_full_buf, dst=out)

                core_val = int(255 * min(1.0, flicker * 1.3))
                core_col = (core_val, core_val, core_val)
                for p0, p1, depth in self._bolt_segments:
                    thick = 3 if depth == 0 else 2
                    cv2.line(out, p0, p1, core_col, thick, cv2.LINE_AA)

        # 4. Lightning screen flash
        if self._flash_alpha > 0.01:
            cv2.addWeighted(
                out, 1.0 - self._flash_alpha, self._flash_buf, self._flash_alpha, 0.0, dst=out
            )

        return out


# ---------------------------------------------------------------------------
# 2. Spam Love Effect (Love 1 tangan & Love 2 tangan)
# ---------------------------------------------------------------------------


class _HeartSpriteCache:
    """Generates glossy shaded heart sprites + sparkle sprite once at init."""

    def __init__(self, base_size: int = 128) -> None:
        self.base_size = base_size
        # Rich BGR palettes: crimson, rose-pink, ruby, coral-red
        palettes = (
            (55, 35, 235),
            (115, 65, 250),
            (40, 20, 195),
            (85, 85, 255),
        )
        self.heart_variants: list[np.ndarray] = [
            self._build_heart_rgba(base_size, color) for color in palettes
        ]
        self.sparkle = self._build_sparkle_rgba(48)
        self._scaled_cache: dict[tuple[int, int], np.ndarray] = {}

    @staticmethod
    def _build_heart_rgba(size: int, bgr: tuple[int, int, int]) -> np.ndarray:
        canvas = np.zeros((size, size, 4), dtype=np.uint8)
        t = np.linspace(0, 2.0 * math.pi, 240)
        hx = 16.0 * np.power(np.sin(t), 3)
        hy = -(
            13.0 * np.cos(t)
            - 5.0 * np.cos(2.0 * t)
            - 2.0 * np.cos(3.0 * t)
            - np.cos(4.0 * t)
        )
        # Normalize into [0.16*size, 0.84*size] leaving margin for outer glow
        hx = (hx - hx.min()) / (hx.max() - hx.min())
        hy = (hy - hy.min()) / (hy.max() - hy.min())
        pad = size * 0.16
        span = size * 0.68
        pts = np.stack([pad + hx * span, pad + hy * span], axis=1).astype(np.int32)

        mask = np.zeros((size, size), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 255)

        # Outer soft glow
        glow_alpha = cv2.GaussianBlur(mask, (21, 21), 0).astype(np.float32) * 0.55

        # Distance-from-edge shading inside the heart
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        dist_norm = dist / max(float(dist.max()), 1.0)

        ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
        # Highlight centered on upper-left lobe
        hi_dist = np.hypot((xs - size * 0.36) / (size * 0.18), (ys - size * 0.36) / (size * 0.14))
        highlight = np.exp(-hi_dist * hi_dist * 1.9) * 0.65

        inside = mask > 0
        b_ch = np.full((size, size), min(255.0, bgr[0] + 65.0), dtype=np.float32)
        g_ch = np.full((size, size), min(255.0, bgr[1] + 55.0), dtype=np.float32)
        r_ch = np.full((size, size), min(255.0, bgr[2] + 20.0), dtype=np.float32)

        shade = 0.72 + 0.38 * dist_norm
        b_ch[inside] = np.clip(bgr[0] * shade[inside] + 195.0 * highlight[inside], 0, 255)
        g_ch[inside] = np.clip(bgr[1] * shade[inside] + 195.0 * highlight[inside], 0, 255)
        r_ch[inside] = np.clip(bgr[2] * shade[inside] + 255.0 * highlight[inside], 0, 255)

        alpha = np.maximum(glow_alpha, mask.astype(np.float32))
        canvas[:, :, 0] = np.clip(b_ch, 0, 255).astype(np.uint8)
        canvas[:, :, 1] = np.clip(g_ch, 0, 255).astype(np.uint8)
        canvas[:, :, 2] = np.clip(r_ch, 0, 255).astype(np.uint8)
        canvas[:, :, 3] = np.clip(alpha, 0, 255).astype(np.uint8)
        return canvas

    @staticmethod
    def _build_sparkle_rgba(size: int) -> np.ndarray:
        canvas = np.zeros((size, size, 4), dtype=np.uint8)
        c = size // 2
        arm = int(size * 0.42)
        w = max(2, size // 12)
        pts = np.array(
            [
                [c, c - arm],
                [c + w, c - w],
                [c + arm, c],
                [c + w, c + w],
                [c, c + arm],
                [c - w, c + w],
                [c - arm, c],
                [c - w, c - w],
            ],
            dtype=np.int32,
        )
        mask = np.zeros((size, size), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 255)
        glow = cv2.GaussianBlur(mask, (9, 9), 0)
        alpha = np.maximum(mask, (glow * 0.7).astype(np.uint8))
        canvas[:, :, 0] = 215
        canvas[:, :, 1] = 230
        canvas[:, :, 2] = 255
        canvas[:, :, 3] = alpha
        return canvas

    def get_heart(self, variant: int, px_size: int) -> np.ndarray:
        bucket = max(16, min(144, ((px_size + 3) // 4) * 4))
        key = (variant, bucket)
        cached = self._scaled_cache.get(key)
        if cached is not None:
            return cached
        resized = cv2.resize(
            self.heart_variants[variant],
            (bucket, bucket),
            interpolation=cv2.INTER_AREA if bucket < self.base_size else cv2.INTER_LINEAR,
        )
        self._scaled_cache[key] = resized
        return resized

    def get_sparkle(self, px_size: int) -> np.ndarray:
        bucket = max(10, min(48, ((px_size + 1) // 2) * 2))
        key = (-1, bucket)
        cached = self._scaled_cache.get(key)
        if cached is not None:
            return cached
        resized = cv2.resize(self.sparkle, (bucket, bucket), interpolation=cv2.INTER_AREA)
        self._scaled_cache[key] = resized
        return resized


@dataclass
class _HeartParticle:
    x: float
    y: float
    vx: float
    vy: float
    size: float
    variant: int
    age: float
    lifetime: float
    sway_amp: float
    sway_freq: float
    sway_phase: float
    is_sparkle: bool = False


class HeartSpamEffect:
    """Glossy floating heart particle emitter for 1-hand and 2-hand love."""

    def __init__(self, max_particles: int = 85, seed: int | None = None) -> None:
        self._rng = random.Random(seed)
        self._sprites = _HeartSpriteCache()
        self._particles: list[_HeartParticle] = []
        self._max_particles = max_particles
        self._emit_accum_1h = 0.0
        self._emit_accum_2h = 0.0
        self._center_glow_alpha = 0.0
        self._last_two_hand_center: tuple[float, float] | None = None
        self._elapsed = 0.0
        self._glow_size: tuple[int, int] = (0, 0)
        self._center_glow_buf: np.ndarray | None = None
        self._center_glow_full: np.ndarray | None = None

    def _spawn_heart(self, x: float, y: float, big_burst: bool) -> None:
        if len(self._particles) >= self._max_particles:
            self._particles.pop(0)

        if big_burst:
            angle = self._rng.uniform(-math.pi, math.pi)
            speed = self._rng.uniform(45.0, 175.0)
            vx = math.cos(angle) * speed
            vy = math.sin(angle) * speed * 0.55 - self._rng.uniform(75.0, 155.0)
            size = self._rng.uniform(34.0, 82.0)
            lifetime = self._rng.uniform(1.3, 2.2)
            ox = x + self._rng.uniform(-26.0, 26.0)
            oy = y + self._rng.uniform(-22.0, 22.0)
        else:
            vx = self._rng.uniform(-45.0, 45.0)
            vy = -self._rng.uniform(85.0, 165.0)
            size = self._rng.uniform(26.0, 58.0)
            lifetime = self._rng.uniform(1.1, 1.9)
            ox = x + self._rng.uniform(-14.0, 14.0)
            oy = y + self._rng.uniform(-10.0, 10.0)

        self._particles.append(
            _HeartParticle(
                x=ox,
                y=oy,
                vx=vx,
                vy=vy,
                size=size,
                variant=self._rng.randrange(len(self._sprites.heart_variants)),
                age=0.0,
                lifetime=lifetime,
                sway_amp=self._rng.uniform(14.0, 36.0),
                sway_freq=self._rng.uniform(2.0, 4.2),
                sway_phase=self._rng.uniform(0.0, math.tau),
                is_sparkle=False,
            )
        )

        if self._rng.random() < (0.38 if big_burst else 0.22):
            if len(self._particles) >= self._max_particles:
                self._particles.pop(0)
            self._particles.append(
                _HeartParticle(
                    x=ox + self._rng.uniform(-24.0, 24.0),
                    y=oy + self._rng.uniform(-24.0, 24.0),
                    vx=vx * 0.7,
                    vy=vy * 0.85,
                    size=self._rng.uniform(14.0, 26.0),
                    variant=0,
                    age=0.0,
                    lifetime=self._rng.uniform(0.55, 0.95),
                    sway_amp=8.0,
                    sway_freq=3.0,
                    sway_phase=0.0,
                    is_sparkle=True,
                )
            )

    def update(
        self,
        one_hand_points: list[tuple[float, float]],
        two_hand_center: tuple[float, float] | None,
        dt: float,
    ) -> None:
        self._elapsed += dt

        if two_hand_center is not None:
            self._last_two_hand_center = two_hand_center
            self._center_glow_alpha = min(1.0, self._center_glow_alpha + dt * 5.0)
            self._emit_accum_2h += dt * 44.0
            while self._emit_accum_2h >= 1.0:
                self._emit_accum_2h -= 1.0
                self._spawn_heart(two_hand_center[0], two_hand_center[1], big_burst=True)
        else:
            self._center_glow_alpha = max(0.0, self._center_glow_alpha - dt * 3.5)
            self._emit_accum_2h = 0.0

        if one_hand_points:
            self._emit_accum_1h += dt * 22.0
            while self._emit_accum_1h >= 1.0:
                self._emit_accum_1h -= 1.0
                for pt in one_hand_points:
                    self._spawn_heart(pt[0], pt[1], big_burst=False)
        else:
            self._emit_accum_1h = 0.0

        alive: list[_HeartParticle] = []
        for p in self._particles:
            p.age += dt
            if p.age >= p.lifetime:
                continue
            p.vx *= math.exp(-1.4 * dt)
            p.x += p.vx * dt
            p.y += p.vy * dt
            alive.append(p)
        self._particles = alive

    def render(self, frame: np.ndarray, in_place: bool = False) -> np.ndarray:
        if not self._particles and self._center_glow_alpha <= 0.01:
            return frame if in_place else frame.copy()

        out = frame if in_place else frame.copy()
        h, w = out.shape[:2]

        # Subtle warm pink heart-center aura for 2-hand love
        if self._center_glow_alpha > 0.01 and self._last_two_hand_center is not None:
            cx, cy = self._last_two_hand_center
            pulse = 0.85 + 0.15 * math.sin(self._elapsed * 6.0)
            if self._glow_size != (w, h):
                self._glow_size = (w, h)
                self._center_glow_buf = np.zeros((max(1, h // 4), max(1, w // 4), 3), dtype=np.uint8)
                self._center_glow_full = np.empty((h, w, 3), dtype=np.uint8)
            glow = self._center_glow_buf
            glow.fill(0)
            radius = max(12, int(min(w, h) * 0.06 * pulse))
            cv2.circle(
                glow,
                (int(cx) >> 2, int(cy) >> 2),
                radius,
                (
                    int(42 * self._center_glow_alpha),
                    int(16 * self._center_glow_alpha),
                    int(88 * self._center_glow_alpha),
                ),
                -1,
            )
            glow = cv2.GaussianBlur(glow, (35, 35), 0)
            cv2.resize(glow, (w, h), dst=self._center_glow_full, interpolation=cv2.INTER_LINEAR)
            cv2.add(out, self._center_glow_full, dst=out)

        # Render hearts and sparkles sorted oldest-first so newer ones sit on top
        for p in self._particles:
            progress = p.age / p.lifetime
            # Elastic pop-in scale
            if progress < 0.16:
                t = progress / 0.16
                pop_scale = 0.25 + 0.90 * math.sin(t * math.pi * 0.65)
            else:
                pop_scale = 1.0 - 0.12 * max(0.0, progress - 0.5)

            # Fade out over final 30% of lifetime
            alpha = 1.0 if progress < 0.70 else max(0.0, (1.0 - progress) / 0.30)
            px_size = max(10, int(round(p.size * pop_scale)))
            draw_x = p.x + math.sin(p.age * p.sway_freq + p.sway_phase) * p.sway_amp
            draw_y = p.y

            sprite = (
                self._sprites.get_sparkle(px_size)
                if p.is_sparkle
                else self._sprites.get_heart(p.variant, px_size)
            )
            _blend_sprite_rgba(out, sprite, draw_x, draw_y, alpha_scale=alpha)

        return out


# ---------------------------------------------------------------------------
# 3. Disco + Volumetric Neon Laser Effect (Disko+Laser)
# ---------------------------------------------------------------------------


@dataclass
class _BokehOrb:
    x_norm: float
    y_norm: float
    vx_norm: float
    vy_norm: float
    radius_norm: float
    color_idx: int
    phase: float


class DiscoLaserEffect:
    """Beat-synced volumetric neon laser beams, bokeh orbs, and club color wash."""

    # Vibrant club neon palette in BGR (hot red-pink, magenta, cyan, electric violet)
    _PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
        (90, 30, 255),
        (190, 40, 255),
        (255, 210, 40),
        (255, 70, 175),
    )

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)
        self.intensity = 0.0
        self._elapsed = 0.0
        self._buf_size: tuple[int, int] = (0, 0)
        self._wash_buf: np.ndarray | None = None
        self._glow_buf: np.ndarray | None = None
        self._glow_full_buf: np.ndarray | None = None
        self._orbs: list[_BokehOrb] = [
            _BokehOrb(
                x_norm=self._rng.uniform(0.05, 0.95),
                y_norm=self._rng.uniform(0.08, 0.90),
                vx_norm=self._rng.uniform(-0.04, 0.04),
                vy_norm=self._rng.uniform(-0.03, 0.03),
                radius_norm=self._rng.uniform(0.018, 0.048),
                color_idx=i % len(self._PALETTE_BGR),
                phase=self._rng.uniform(0.0, math.tau),
            )
            for i in range(18)
        ]

    def update(self, active: bool, dt: float) -> None:
        if active:
            self.intensity = min(1.0, self.intensity + dt * 4.8)
        else:
            self.intensity = max(0.0, self.intensity - dt * 2.5)

        if self.intensity <= 0.005:
            return

        self._elapsed += dt
        for orb in self._orbs:
            orb.x_norm = (orb.x_norm + orb.vx_norm * dt) % 1.0
            orb.y_norm = (orb.y_norm + orb.vy_norm * dt) % 1.0

    def render(self, frame: np.ndarray, in_place: bool = False) -> np.ndarray:
        if self.intensity <= 0.005:
            return frame if in_place else frame.copy()

        h, w = frame.shape[:2]
        if self._buf_size != (w, h):
            self._buf_size = (w, h)
            self._wash_buf = np.empty((h, w, 3), dtype=np.uint8)
            self._glow_buf = np.zeros((max(1, h // 4), max(1, w // 4), 3), dtype=np.uint8)
            self._glow_full_buf = np.empty((h, w, 3), dtype=np.uint8)

        out = frame if in_place else frame.copy()

        # 124 BPM beat pulse (2.067 Hz)
        beat_sin = max(0.0, math.sin(self._elapsed * math.pi * 2.067))
        beat_pulse = beat_sin ** 4

        # 1. Subtle rhythmic disco color wash (keeps user face crisp)
        color_idx = int(self._elapsed * 1.1) % len(self._PALETTE_BGR)
        next_idx = (color_idx + 1) % len(self._PALETTE_BGR)
        blend_t = (self._elapsed * 1.1) % 1.0
        c0 = self._PALETTE_BGR[color_idx]
        c1 = self._PALETTE_BGR[next_idx]
        wash_color = (
            c0[0] * (1.0 - blend_t) + c1[0] * blend_t,
            c0[1] * (1.0 - blend_t) + c1[1] * blend_t,
            c0[2] * (1.0 - blend_t) + c1[2] * blend_t,
        )
        wash_alpha = (0.11 + 0.07 * beat_pulse) * self.intensity
        cv2.rectangle(
            self._wash_buf,
            (0, 0),
            (w, h),
            (int(wash_color[0]), int(wash_color[1]), int(wash_color[2])),
            -1,
        )
        cv2.addWeighted(out, 1.0 - wash_alpha, self._wash_buf, wash_alpha, 0.0, dst=out)

        # 2. Quarter-resolution volumetric laser glow + bokeh buffer
        glow_buf = self._glow_buf
        gh, gw = glow_buf.shape[:2]
        glow_buf.fill(0)

        # Floating bokeh orbs
        for orb in self._orbs:
            ox = int(orb.x_norm * gw)
            oy = int(orb.y_norm * gh)
            pulse = 0.55 + 0.45 * math.sin(self._elapsed * 3.5 + orb.phase)
            rad = max(3, int(min(gw, gh) * orb.radius_norm * (0.85 + 0.25 * beat_pulse)))
            col = self._PALETTE_BGR[orb.color_idx]
            scaled = (
                int(col[0] * 0.45 * pulse * self.intensity),
                int(col[1] * 0.45 * pulse * self.intensity),
                int(col[2] * 0.45 * pulse * self.intensity),
            )
            cv2.circle(glow_buf, (ox, oy), rad, scaled, -1, cv2.LINE_AA)

        # 9 sweeping laser beams from 3 top emitter banks
        emitters = (
            (int(w * 0.04), 0),
            (int(w * 0.50), 0),
            (int(w * 0.96), 0),
        )
        beam_specs = (
            (0, 0.58, 1.7, 0.2, 0),
            (0, 0.72, 2.3, 1.4, 3),
            (0, 0.45, 1.3, 2.6, 1),
            (1, 0.50, 2.1, 0.7, 0),
            (1, 0.65, 2.7, 2.1, 2),
            (1, 0.42, 1.5, 3.8, 3),
            (2, 0.60, 1.8, 0.9, 0),
            (2, 0.74, 2.4, 2.5, 1),
            (2, 0.48, 1.4, 4.1, 2),
        )

        core_lines: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = []
        beam_gain = (0.78 + 0.30 * beat_pulse) * self.intensity
        diag = math.hypot(w, h) * 1.15

        for idx, (em_idx, base_angle_frac, speed, phase, col_idx) in enumerate(beam_specs):
            ox, oy = emitters[em_idx]
            if em_idx == 0:
                center_angle = 0.28 * math.pi
            elif em_idx == 2:
                center_angle = 0.72 * math.pi
            else:
                center_angle = 0.50 * math.pi

            sweep = math.sin(self._elapsed * speed + phase) * 0.34
            angle = center_angle + sweep
            ex = int(ox + math.cos(angle) * diag)
            ey = int(oy + math.sin(angle) * diag)

            col = self._PALETTE_BGR[(col_idx + (1 if idx % 3 == 0 else 0)) % len(self._PALETTE_BGR)]
            glow_col = (
                int(min(255, col[0] * beam_gain)),
                int(min(255, col[1] * beam_gain)),
                int(min(255, col[2] * beam_gain)),
            )
            cv2.line(glow_buf, (ox >> 2, oy >> 2), (ex >> 2, ey >> 2), glow_col, 4, cv2.LINE_AA)
            core_lines.append(((ox, oy), (ex, ey), col))

        # Emitter flares on quarter-res buffer
        for ox, oy in emitters:
            cv2.circle(
                glow_buf,
                (ox >> 2, oy >> 2),
                max(6, int((9 + 4 * beat_pulse) * self.intensity)),
                (
                    int(210 * self.intensity),
                    int(160 * self.intensity),
                    int(255 * self.intensity),
                ),
                -1,
            )

        glow_buf = cv2.GaussianBlur(glow_buf, (11, 11), 0)
        cv2.resize(glow_buf, (w, h), dst=self._glow_full_buf, interpolation=cv2.INTER_LINEAR)
        cv2.add(out, self._glow_full_buf, dst=out)

        # Crisp white-hot laser cores at full resolution
        for p0, p1, col in core_lines:
            core_col = (
                int(min(255, (180 + col[0] * 0.35) * self.intensity)),
                int(min(255, (180 + col[1] * 0.35) * self.intensity)),
                int(min(255, (215 + col[2] * 0.25) * self.intensity)),
            )
            cv2.line(out, p0, p1, core_col, 2, cv2.LINE_AA)

        return out


# ---------------------------------------------------------------------------
# Unified Effect Manager
# ---------------------------------------------------------------------------


class EffectManager:
    """Coordinates updates and compositing for all visual effects."""

    def __init__(self, seed: int | None = None) -> None:
        self.rain = RainLightningEffect(seed=seed)
        self.hearts = HeartSpamEffect(seed=seed)
        self.disco = DiscoLaserEffect(seed=seed)

    def update_and_render(
        self,
        frame: np.ndarray,
        analysis: FrameGestureAnalysis,
        dt: float,
    ) -> np.ndarray:
        clamped_dt = _clamp(dt, 0.001, 0.1)
        h, w = frame.shape[:2]

        self.rain.update(analysis.rain_active, clamped_dt, w, h)
        self.hearts.update(analysis.love_one_hand_points, analysis.love_two_hand_center, clamped_dt)
        self.disco.update(analysis.disco_active, clamped_dt)

        out = frame.copy()
        self.rain.render(out, in_place=True)
        self.disco.render(out, in_place=True)
        self.hearts.render(out, in_place=True)
        return out
