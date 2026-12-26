"""30fps procedural scientific animations, animated anatomical spotlights, and unique motion-graded crops."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from common import ASSETS_DIR, get_logger

logger = get_logger("procedural_scene_effects")


@lru_cache(maxsize=32)
def _load_rgb_array(img_path: str) -> np.ndarray:
    with Image.open(img_path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _crop_and_zoom_frame(
    arr: np.ndarray,
    out_w: int,
    out_h: int,
    progress: float,
    region_box: tuple[float, float, float, float],
    motion: str,
    zoom_span: float = 0.16,
) -> np.ndarray:
    """Extract a regional 16:9 crop and apply smooth cubic-eased push-in, pull-out, or pan."""
    sh, sw = arr.shape[:2]
    # Ease in-out progress
    eased = 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, progress)))

    rx0, ry0, rx1, ry1 = region_box
    base_w = max(160.0, (rx1 - rx0) * sw)
    base_h = max(90.0, (ry1 - ry0) * sh)
    target_ratio = out_w / out_h
    if base_w / base_h > target_ratio:
        base_w = base_h * target_ratio
    else:
        base_h = base_w / target_ratio

    cx = ((rx0 + rx1) * 0.5) * sw
    cy = ((ry0 + ry1) * 0.5) * sh

    if motion == "cinematic_push_in":
        scale = 1.0 - zoom_span * eased
    elif motion == "cinematic_pull_out":
        scale = (1.0 - zoom_span) + zoom_span * eased
    elif motion == "dolly_pan_left":
        scale = 1.0 - zoom_span * 0.7
        cx += sw * 0.06 * (0.5 - eased)
    elif motion == "dolly_pan_right":
        scale = 1.0 - zoom_span * 0.7
        cx += sw * 0.06 * (eased - 0.5)
    elif motion == "dolly_pan_up":
        scale = 1.0 - zoom_span * 0.7
        cy += sh * 0.06 * (0.5 - eased)
    else:  # dolly_pan_down
        scale = 1.0 - zoom_span * 0.7
        cy += sh * 0.06 * (eased - 0.5)

    cw = max(120, min(sw, int(round(base_w * scale))))
    ch = max(68, min(sh, int(round(base_h * scale))))
    x0 = max(0, min(sw - cw, int(round(cx - cw / 2.0))))
    y0 = max(0, min(sh - ch, int(round(cy - ch / 2.0))))

    crop = arr[y0 : y0 + ch, x0 : x0 + cw]
    return cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LINEAR)


@lru_cache(maxsize=8)
def _vignette_mask(out_w: int, out_h: int, strength: float = 0.38) -> np.ndarray:
    yy, xx = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    nx = (xx - out_w * 0.5) / (out_w * 0.5)
    ny = (yy - out_h * 0.5) / (out_h * 0.5)
    dist2 = nx * nx + ny * ny
    vig = np.clip(1.0 - strength * (dist2 ** 1.15), 0.35, 1.0)
    return vig[:, :, None]


def _fast_blur(img: np.ndarray, sigma: float, downscale: int = 6) -> np.ndarray:
    """Fast multi-resolution Gaussian glow blur (~100x faster than full-HD large-kernel blur)."""
    h, w = img.shape[:2]
    ds = max(1, downscale) if min(h, w) >= 240 and sigma >= 8 else 1
    if ds == 1:
        return cv2.GaussianBlur(img, (0, 0), sigmaX=max(1.0, sigma))
    sw = max(16, w // ds)
    sh = max(16, h // ds)
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (0, 0), sigmaX=max(1.0, sigma / ds))
    return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)


@lru_cache(maxsize=32)
def _graded_vignette_mul(out_w: int, out_h: int, tint: tuple[float, float, float], strength: float) -> np.ndarray:
    vig = _vignette_mask(out_w, out_h, strength)
    t_arr = np.array(tint, dtype=np.float32).reshape((1, 1, 3))
    return vig * t_arr


def _apply_grade_and_vignette(frame: np.ndarray, tint: tuple[float, float, float], vig_strength: float = 0.35) -> np.ndarray:
    out_h, out_w = frame.shape[:2]
    mul = _graded_vignette_mul(out_w, out_h, tint, vig_strength)
    f = frame.astype(np.float32)
    f *= mul
    return np.clip(f, 0, 255).astype(np.uint8)


def _overlay_spotlight_sweep(frame: np.ndarray, progress: float, seed: int, warm: bool = True) -> np.ndarray:
    """Draw a smooth moving warm spotlight beam and subtle neural shimmer over anatomical footage."""
    out_h, out_w = frame.shape[:2]
    eased = 0.5 - 0.5 * math.cos(math.pi * progress)
    # Sweep direction varies per seed
    if seed % 2 == 0:
        sx = int(out_w * (0.28 + 0.44 * eased))
        sy = int(out_h * (0.35 + 0.25 * math.sin(math.pi * progress)))
    else:
        sx = int(out_w * 0.5)
        sy = int(out_h * (0.25 + 0.45 * eased))

    overlay = np.zeros_like(frame)
    rad = int(out_w * 0.22)
    cv2.circle(overlay, (sx, sy), rad, (255, 200, 95) if warm else (90, 200, 255), -1, lineType=cv2.LINE_AA)
    overlay = _fast_blur(overlay, float(max(15, out_w // 18)), downscale=8)
    blended = cv2.addWeighted(frame, 0.85, overlay, 0.22, 0.0)

    # Subtle traveling synaptic glow particles (seeded uniquely)
    rng = np.random.default_rng(seed + 100)
    for _ in range(14):
        bx = rng.uniform(0.15, 0.85) * out_w
        by = rng.uniform(0.15, 0.80) * out_h
        vx = rng.uniform(-0.08, 0.08) * out_w
        vy = rng.uniform(-0.08, 0.08) * out_h
        px = int(bx + vx * progress)
        py = int(by + vy * progress)
        alpha_p = math.sin(math.pi * progress)
        r_dot = max(2, int(out_w * 0.0035 * (0.6 + 0.6 * alpha_p)))
        col = (245, 190, 80) if warm else (85, 200, 255)
        cv2.circle(blended, (px, py), r_dot, col, -1, lineType=cv2.LINE_AA)
    return blended


def _render_procedural_animation_frame(
    visual_kind: str,
    out_w: int,
    out_h: int,
    progress: float,
    seed: int,
) -> np.ndarray:
    """Render a crisp, high-motion 16:9 scientific visualization frame using OpenCV + NumPy."""
    # Deep gradient background varying subtly by seed
    hue_shift = (seed % 5) * 3
    frame = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    frame[:, :, 0] = 8 + hue_shift
    frame[:, :, 1] = 13 + (seed % 3) * 2
    frame[:, :, 2] = 26 + (seed % 4) * 3

    rng = np.random.default_rng(seed)
    cx, cy = out_w // 2, out_h // 2

    if visual_kind == "neural_network_anim":
        # 3D-projected rotating neural network with traveling action-potential sparks
        n_nodes = 26
        pts3d = rng.uniform(-1.0, 1.0, size=(n_nodes, 3))
        angle = (progress - 0.5) * 0.55 + (seed % 7) * 0.4
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        proj: list[tuple[int, int, float]] = []
        for x, y, z in pts3d:
            rx = x * cos_a - z * sin_a
            rz = x * sin_a + z * cos_a + 2.3
            scale = out_h * 0.65 / max(0.8, rz)
            px = int(cx + rx * scale * 1.35)
            py = int(cy + y * scale * 0.72)
            proj.append((px, py, rz))

        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                dx = pts3d[i, 0] - pts3d[j, 0]
                dy = pts3d[i, 1] - pts3d[j, 1]
                dz = pts3d[i, 2] - pts3d[j, 2]
                if dx * dx + dy * dy + dz * dz < 0.85:
                    cv2.line(frame, proj[i][:2], proj[j][:2], (45, 135, 195), max(1, out_w // 640), lineType=cv2.LINE_AA)
                    if (i + j + seed) % 4 == 0:
                        t_sp = (progress * 1.4 + (i * 0.17)) % 1.0
                        sx = int(proj[i][0] + (proj[j][0] - proj[i][0]) * t_sp)
                        sy = int(proj[i][1] + (proj[j][1] - proj[i][1]) * t_sp)
                        cv2.circle(frame, (sx, sy), max(3, out_w // 260), (255, 200, 70), -1, lineType=cv2.LINE_AA)

        for px, py, rz in proj:
            rad = max(3, int((out_w / 180) * (2.5 / max(1.0, rz))))
            cv2.circle(frame, (px, py), rad + 3, (70, 140, 210), -1, lineType=cv2.LINE_AA)
            cv2.circle(frame, (px, py), rad, (250, 185, 65), -1, lineType=cv2.LINE_AA)

    elif visual_kind == "breath_wave_anim":
        # Expanding & contracting luminous respiratory orb + traveling airflow waves
        inhale_cycle = 0.5 - 0.5 * math.cos(2 * math.pi * progress + (seed % 3))
        orb_r = int(out_h * (0.14 + 0.11 * inhale_cycle))
        glow_layer = np.zeros_like(frame)
        cv2.circle(glow_layer, (cx, cy), int(orb_r * 1.6), (50, 175, 240), -1, lineType=cv2.LINE_AA)
        glow_layer = _fast_blur(glow_layer, float(max(12, out_w // 24)), downscale=6)
        frame = cv2.addWeighted(frame, 0.72, glow_layer, 0.50, 0.0)
        cv2.circle(frame, (cx, cy), orb_r, (250, 190, 70), max(2, out_w // 320), lineType=cv2.LINE_AA)

        xs = np.linspace(int(out_w * 0.08), int(out_w * 0.92), 220)
        for k, (amp, freq, col) in enumerate([
            (0.14, 2.0, (70, 195, 250)),
            (0.10, 2.5, (250, 190, 70)),
            (0.06, 3.0, (165, 145, 250)),
        ]):
            ys = cy + out_h * amp * np.sin(2 * math.pi * (freq * (xs / out_w) - progress * (1.2 + 0.2 * k))) * np.sin(np.pi * (xs / out_w))
            pts = np.stack([xs, ys], axis=1).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [pts], False, col, max(2, out_w // 320), lineType=cv2.LINE_AA)

    elif visual_kind == "brainwave_harmonics_anim":
        # Flowing multi-band cortical waves progressing smoothly
        xs = np.linspace(int(out_w * 0.05), int(out_w * 0.95), 260)
        bands = [
            (6.5, 0.08, -0.22, (70, 195, 250)),
            (3.5, 0.11, 0.0, (250, 190, 70)),
            (1.8, 0.09, 0.22, (175, 145, 250)),
        ]
        for freq, amp, yoff, col in bands:
            ys = (
                cy
                + out_h * yoff
                + out_h * amp * np.sin(2 * math.pi * (freq * (xs / out_w) - progress * 0.9 + (seed % 5) * 0.2))
            )
            pts = np.stack([xs, ys], axis=1).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [pts], False, col, max(2, out_w // 280), lineType=cv2.LINE_AA)

    elif visual_kind == "dna_helix_neuroplasticity_anim":
        # Rotating 3D double helix with glowing warm amber base pairs
        xs = np.linspace(int(out_w * 0.10), int(out_w * 0.90), 56)
        phase_shift = progress * 2 * math.pi + (seed % 5) * 0.6
        p1_list, p2_list = [], []
        for idx_x, xi in enumerate(xs):
            t_x = (idx_x / len(xs)) * 3.2 * math.pi + phase_shift
            y1 = cy + int(out_h * 0.22 * math.sin(t_x))
            y2 = cy - int(out_h * 0.22 * math.sin(t_x))
            p1_list.append((int(xi), int(y1)))
            p2_list.append((int(xi), int(y2)))
            if idx_x % 2 == 0:
                cv2.line(frame, (int(xi), int(y1)), (int(xi), int(y2)), (90, 155, 220), max(1, out_w // 640), lineType=cv2.LINE_AA)
                cv2.circle(frame, (int(xi), int(y1)), max(3, out_w // 240), (250, 190, 70), -1, lineType=cv2.LINE_AA)
                cv2.circle(frame, (int(xi), int(y2)), max(3, out_w // 240), (70, 200, 250), -1, lineType=cv2.LINE_AA)
        cv2.polylines(frame, [np.array(p1_list, dtype=np.int32).reshape((-1, 1, 2))], False, (250, 190, 70), max(2, out_w // 320), lineType=cv2.LINE_AA)
        cv2.polylines(frame, [np.array(p2_list, dtype=np.int32).reshape((-1, 1, 2))], False, (70, 200, 250), max(2, out_w // 320), lineType=cv2.LINE_AA)

    elif visual_kind == "vagal_pulse_ecg_anim":
        # Clinical cardiorespiratory autonomic rhythm slowing into calm parasympathetic coherence
        xs = np.linspace(int(out_w * 0.06), int(out_w * 0.94), 320)
        ys = []
        for xi in xs:
            nx = ((xi / out_w) - progress * 0.45 + (seed % 4) * 0.15) % 0.36
            val = 0.0
            if 0.12 < nx < 0.16:
                val = -0.05 * math.sin(math.pi * (nx - 0.12) / 0.04)
            elif 0.16 <= nx < 0.19:
                val = -0.28 * math.sin(math.pi * (nx - 0.16) / 0.03)
            elif 0.19 <= nx < 0.22:
                val = 0.08 * math.sin(math.pi * (nx - 0.19) / 0.03)
            elif 0.25 <= nx < 0.32:
                val = -0.09 * math.sin(math.pi * (nx - 0.25) / 0.07)
            ys.append((int(xi), int(cy + val * out_h)))
        cv2.line(frame, (int(out_w * 0.06), cy), (int(out_w * 0.94), cy), (24, 38, 60), 1, lineType=cv2.LINE_AA)
        cv2.polylines(frame, [np.array(ys, dtype=np.int32).reshape((-1, 1, 2))], False, (250, 185, 65), max(2, out_w // 300), lineType=cv2.LINE_AA)
        head_x = int(out_w * (0.15 + 0.72 * progress))
        cv2.circle(frame, (head_x, cy), max(5, out_w // 180), (80, 210, 255), -1, lineType=cv2.LINE_AA)

    elif visual_kind == "axon_myelin_conduction_anim":
        # Longitudinal myelinated axon sheath segments with leaping saltatory neural impulse
        y_ax = cy + int(out_h * 0.04 * math.sin(seed))
        cv2.line(frame, (0, y_ax), (out_w, y_ax), (55, 130, 195), max(3, out_w // 220), lineType=cv2.LINE_AA)
        seg_w = out_w // 7
        for s_i in range(7):
            x0 = int(s_i * seg_w + seg_w * 0.12)
            x1 = int((s_i + 1) * seg_w - seg_w * 0.12)
            cv2.rectangle(frame, (x0, y_ax - int(out_h * 0.07)), (x1, y_ax + int(out_h * 0.07)), (38, 68, 108), -1)
            cv2.rectangle(frame, (x0, y_ax - int(out_h * 0.07)), (x1, y_ax + int(out_h * 0.07)), (90, 175, 235), 2)
        pulse_x = int(out_w * ((progress * 1.1) % 1.0))
        glow_f = np.zeros_like(frame)
        cv2.circle(glow_f, (pulse_x, y_ax), int(out_h * 0.14), (255, 200, 75), -1, lineType=cv2.LINE_AA)
        glow_f = _fast_blur(glow_f, float(max(10, out_w // 30)), downscale=6)
        frame = cv2.addWeighted(frame, 0.82, glow_f, 0.55, 0.0)
        cv2.circle(frame, (pulse_x, y_ax), max(6, out_w // 120), (255, 230, 130), -1, lineType=cv2.LINE_AA)

    elif visual_kind == "synapse_cleft_release_anim":
        # Synaptic cleft with warm golden neurotransmitter vesicles drifting across
        cv2.ellipse(frame, (int(out_w * 0.22), cy), (int(out_w * 0.24), int(out_h * 0.34)), 0, -90, 90, (55, 130, 195), max(3, out_w // 260), lineType=cv2.LINE_AA)
        cv2.ellipse(frame, (int(out_w * 0.78), cy), (int(out_w * 0.24), int(out_h * 0.34)), 0, 90, 270, (245, 176, 65), max(3, out_w // 260), lineType=cv2.LINE_AA)
        for v_i in range(22):
            px = int(out_w * (0.34 + 0.32 * ((progress * 0.9 + v_i * 0.13) % 1.0)))
            py = int(cy + out_h * 0.26 * math.sin(v_i * 2.1 + progress * 3.0))
            col = (250, 195, 70) if v_i % 2 == 0 else (85, 200, 255)
            cv2.circle(frame, (px, py), max(4, out_w // 190), col, -1, lineType=cv2.LINE_AA)

    elif visual_kind == "horizon_dawn_gradient_anim":
        # Smooth atmospheric dawn horizon glow expanding gently
        yy = np.linspace(0.0, 1.0, out_h, dtype=np.float32)[:, None]
        warmth = 0.4 + 0.6 * progress
        h_line = 0.58 - 0.05 * progress
        band = np.exp(-((yy - h_line) ** 2) / 0.025)
        r_ch = np.clip(14 + 210 * warmth * band + 35 * (1.0 - yy), 0, 255)
        g_ch = np.clip(18 + 135 * warmth * band + 22 * (1.0 - yy), 0, 255)
        b_ch = np.clip(36 + 65 * band + 55 * (1.0 - yy), 0, 255)
        frame = np.repeat(np.stack([r_ch, g_ch, b_ch], axis=2).astype(np.uint8), out_w, axis=1)

    elif visual_kind == "starfield_deep_rest_anim":
        # Slow calm depth-of-field light bokeh spheres drifting peacefully
        for b_i in range(26):
            bx = int(out_w * ((rng.uniform(0.05, 0.95) + progress * rng.uniform(-0.04, 0.04)) % 1.0))
            by = int(out_h * ((rng.uniform(0.08, 0.92) + progress * rng.uniform(-0.05, 0.05)) % 1.0))
            rad = int(out_h * rng.uniform(0.015, 0.055))
            col = (245, 185, 75) if b_i % 3 == 0 else (70, 175, 240)
            cv2.circle(frame, (bx, by), rad, col, -1, lineType=cv2.LINE_AA)
        frame = _fast_blur(frame, float(max(5, out_w // 90)), downscale=4)

    elif visual_kind == "body_silhouette_scanner_anim":
        # Clean translucent human standing silhouette with focused warm scanner zone
        zones = [0.85, 0.72, 0.56, 0.44, 0.34, 0.22, 0.14]
        target_y = int(out_h * zones[seed % len(zones)])
        scan_y = int(target_y + out_h * 0.05 * math.sin(math.pi * progress))
        # Simple clean human proportions silhouette
        cv2.circle(frame, (cx, int(out_h * 0.15)), int(out_h * 0.055), (55, 95, 145), 2, lineType=cv2.LINE_AA)
        cv2.ellipse(frame, (cx, int(out_h * 0.40)), (int(out_w * 0.065), int(out_h * 0.18)), 0, 0, 360, (55, 95, 145), 2, lineType=cv2.LINE_AA)
        cv2.line(frame, (cx - int(out_w * 0.03), int(out_h * 0.58)), (cx - int(out_w * 0.035), int(out_h * 0.90)), (55, 95, 145), 3, lineType=cv2.LINE_AA)
        cv2.line(frame, (cx + int(out_w * 0.03), int(out_h * 0.58)), (cx + int(out_w * 0.035), int(out_h * 0.90)), (55, 95, 145), 3, lineType=cv2.LINE_AA)
        glow_s = np.zeros_like(frame)
        cv2.ellipse(glow_s, (cx, scan_y), (int(out_w * 0.22), int(out_h * 0.05)), 0, 0, 360, (250, 190, 70), -1, lineType=cv2.LINE_AA)
        glow_s = _fast_blur(glow_s, float(max(10, out_w // 35)), downscale=6)
        frame = cv2.addWeighted(frame, 0.80, glow_s, 0.50, 0.0)
        cv2.line(frame, (int(out_w * 0.24), scan_y), (int(out_w * 0.76), scan_y), (255, 214, 90), 2, lineType=cv2.LINE_AA)

    elif visual_kind == "cardiorespiratory_coherence_anim":
        # Dual harmonic phase-coherence rings breathing in sync
        phase = 0.5 - 0.5 * math.cos(2 * math.pi * progress)
        r1 = int(out_h * (0.18 + 0.14 * phase))
        r2 = int(out_h * (0.30 - 0.10 * phase))
        cv2.circle(frame, (cx, cy), r1, (250, 190, 70), max(2, out_w // 300), lineType=cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), r2, (70, 195, 250), max(2, out_w // 300), lineType=cv2.LINE_AA)
        cv2.ellipse(frame, (cx, cy), (r1 + 40, r2), int(progress * 90), 0, 360, (165, 145, 250), max(1, out_w // 480), lineType=cv2.LINE_AA)

    else:  # sensory_gating_anim
        # Concentric calming thalamocortical ripples expanding/damping
        for ring_i in range(7):
            phase_r = ((ring_i / 7.0) + progress * 0.45) % 1.0
            rad = max(8, int(out_h * 0.62 * phase_r))
            fade = max(0.15, 1.0 - phase_r)
            col = (int(245 * fade), int(180 * fade), int(65 * fade)) if ring_i % 2 == 0 else (int(65 * fade), int(190 * fade), int(245 * fade))
            cv2.circle(frame, (cx, cy), rad, col, max(2, out_w // 380), lineType=cv2.LINE_AA)

    return _apply_grade_and_vignette(frame, (1.0, 1.0, 1.0), vig_strength=0.32)


def render_scene_frame(scene: dict[str, Any], out_w: int, out_h: int, progress: float) -> np.ndarray:
    """Render one RGB frame (H, W, 3) at normalized clip progress [0..1] for any scene visual spec."""
    spec = scene.get("procedural_spec") or {}
    v_kind = spec.get("visual_kind", "anatomical_animated")
    seed = int(spec.get("seed", scene.get("scene_number", 1)))

    if v_kind in (
        "neural_network_anim",
        "breath_wave_anim",
        "brainwave_harmonics_anim",
        "sensory_gating_anim",
        "dna_helix_neuroplasticity_anim",
        "vagal_pulse_ecg_anim",
        "axon_myelin_conduction_anim",
        "synapse_cleft_release_anim",
        "horizon_dawn_gradient_anim",
        "starfield_deep_rest_anim",
        "body_silhouette_scanner_anim",
        "cardiorespiratory_coherence_anim",
    ):
        return _render_procedural_animation_frame(v_kind, out_w, out_h, progress, seed)

    # Anatomical animated / body scan / split comparison backed by unique plate & region crop
    img_path = scene.get("main_visual_path", "")
    if v_kind == "split_comparison_anim" and spec.get("secondary_image_path"):
        arr_l = _load_rgb_array(img_path)
        arr_r = _load_rgb_array(spec["secondary_image_path"])
        left_f = _crop_and_zoom_frame(arr_l, out_w // 2, out_h, progress, tuple(spec.get("region_box", (0.1, 0.1, 0.9, 0.9))), "cinematic_push_in", 0.14)
        right_f = _crop_and_zoom_frame(arr_r, out_w - out_w // 2, out_h, progress, tuple(spec.get("region_box_right", (0.1, 0.1, 0.9, 0.9))), "cinematic_pull_out", 0.14)
        combined = np.concatenate([left_f, right_f], axis=1)
        div_x = int(out_w * (0.48 + 0.04 * math.sin(math.pi * progress)))
        cv2.line(combined, (div_x, int(out_h * 0.08)), (div_x, int(out_h * 0.92)), (250, 190, 70), max(2, out_w // 480), lineType=cv2.LINE_AA)
        return _apply_grade_and_vignette(combined, tuple(spec.get("tint", (1.0, 1.0, 1.0))), 0.32)

    arr = _load_rgb_array(img_path)
    region_box = tuple(spec.get("region_box", (0.0, 0.0, 1.0, 1.0)))
    motion = spec.get("motion", "cinematic_push_in")
    frame = _crop_and_zoom_frame(arr, out_w, out_h, progress, region_box, motion, zoom_span=0.18)
    tint = tuple(spec.get("tint", (1.0, 1.0, 1.0)))
    frame = _apply_grade_and_vignette(frame, tint, vig_strength=0.35)
    if spec.get("spotlight_sweep", False):
        frame = _overlay_spotlight_sweep(frame, progress, seed, warm=bool(spec.get("warm_glow", True)))
    return frame


def iter_scene_rgb_frames(scene: dict[str, Any], out_w: int, out_h: int, total_frames: int) -> Iterator[bytes]:
    """Yield raw RGB24 bytes frame-by-frame for piping straight into FFmpeg."""
    denom = max(1, total_frames - 1)
    for i in range(total_frames):
        frame = render_scene_frame(scene, out_w, out_h, i / denom)
        yield frame.tobytes()
