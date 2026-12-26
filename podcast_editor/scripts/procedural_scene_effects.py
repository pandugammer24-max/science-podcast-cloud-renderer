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


def _apply_grade_and_vignette(frame: np.ndarray, tint: tuple[float, float, float], vig_strength: float = 0.35) -> np.ndarray:
    out_h, out_w = frame.shape[:2]
    vig = _vignette_mask(out_w, out_h, vig_strength)
    f = frame.astype(np.float32)
    f[:, :, 0] *= tint[0]
    f[:, :, 1] *= tint[1]
    f[:, :, 2] *= tint[2]
    f *= vig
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

    overlay = frame.copy()
    rad = int(out_w * 0.22)
    cv2.circle(overlay, (sx, sy), rad, (255, 200, 95) if warm else (90, 200, 255), -1, lineType=cv2.LINE_AA)
    overlay = cv2.GaussianBlur(overlay, (0, 0), sigmaX=max(15, out_w // 18))
    blended = cv2.addWeighted(frame, 0.80, overlay, 0.20, 0.0)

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
        glow_layer = frame.copy()
        cv2.circle(glow_layer, (cx, cy), int(orb_r * 1.6), (50, 175, 240), -1, lineType=cv2.LINE_AA)
        glow_layer = cv2.GaussianBlur(glow_layer, (0, 0), sigmaX=max(12, out_w // 24))
        frame = cv2.addWeighted(frame, 0.55, glow_layer, 0.45, 0.0)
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

    if v_kind in ("neural_network_anim", "breath_wave_anim", "brainwave_harmonics_anim", "sensory_gating_anim"):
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
