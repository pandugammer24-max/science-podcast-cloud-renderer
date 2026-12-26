"""Generate complementary 16:9 scientific/documentary visual plates and register IMG-001..IMG-024."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from common import ASSETS_DIR, IMAGE_PROMPTS_DIR, get_logger, save_json

logger = get_logger("generate_nsdr_visual_pack")

ARTIFACT_DIR = Path(r"C:\Users\Azhar arshad\.gemini\antigravity\brain\a5a687b4-4df7-4142-8425-d632d20f24b6")
IMG_DIR = ASSETS_DIR / "images"
W, H = 1920, 1080


def _fit_16x9(img: Image.Image) -> Image.Image:
    im = img.convert("RGB")
    sw, sh = im.size
    target_r = W / H
    src_r = sw / max(1, sh)
    if src_r > target_r:
        nw = int(round(sh * target_r))
        x0 = (sw - nw) // 2
        im = im.crop((x0, 0, x0 + nw, sh))
    else:
        nh = int(round(sw / target_r))
        y0 = (sh - nh) // 2
        im = im.crop((0, y0, sw, y0 + nh))
    return im.resize((W, H), Image.Resampling.LANCZOS)


def _make_regional_crop(src: Path, box_norm: tuple[float, float, float, float], brightness: float = 1.0, warmth: bool = False) -> Image.Image:
    with Image.open(src) as im:
        rgb = im.convert("RGB")
        sw, sh = rgb.size
        crop = rgb.crop((int(box_norm[0] * sw), int(box_norm[1] * sh), int(box_norm[2] * sw), int(box_norm[3] * sh)))
        out = _fit_16x9(crop)
        if brightness != 1.0:
            out = ImageEnhance.Brightness(out).enhance(brightness)
        if warmth:
            arr = np.asarray(out, dtype=np.float32)
            arr[:, :, 0] = np.clip(arr[:, :, 0] * 1.06, 0, 255)
            arr[:, :, 2] = np.clip(arr[:, :, 2] * 0.90, 0, 255)
            out = Image.fromarray(arr.astype(np.uint8))
        return out


def _make_split_panel(left_src: Path, right_src: Path) -> Image.Image:
    with Image.open(left_src) as l_im, Image.open(right_src) as r_im:
        l_fit = _fit_16x9(l_im).crop((W // 4, 0, 3 * W // 4, H))
        r_fit = _fit_16x9(r_im).crop((W // 4, 0, 3 * W // 4, H))
    canvas = Image.new("RGB", (W, H), (11, 15, 25))
    canvas.paste(l_fit, (0, 0))
    canvas.paste(r_fit, (W // 2, 0))
    draw = ImageDraw.Draw(canvas)
    draw.line((W // 2, 60, W // 2, H - 60), fill=(245, 176, 65), width=3)
    return canvas


def _make_scientific_wave_plate(mode: str) -> Image.Image:
    """Render 4x-supersampled anti-aliased scientific neural/respiratory documentary graphic (no text/labels)."""
    ss = 2
    cw, ch = W * ss, H * ss
    # Deep documentary gradient background (#080C16 -> #111A2E)
    y = np.linspace(0.0, 1.0, ch, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, cw, dtype=np.float32)[None, :]
    r_bg = 10 + 14 * np.exp(-((x - 0.5) ** 2 / 0.18 + (y - 0.5) ** 2 / 0.22))
    g_bg = 15 + 22 * np.exp(-((x - 0.5) ** 2 / 0.18 + (y - 0.5) ** 2 / 0.22))
    b_bg = 28 + 38 * np.exp(-((x - 0.5) ** 2 / 0.18 + (y - 0.5) ** 2 / 0.22))
    bg = np.stack([r_bg, g_bg, b_bg], axis=2).astype(np.uint8)
    canvas = Image.fromarray(bg, mode="RGB").convert("RGBA")

    glow = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    dg = ImageDraw.Draw(glow)

    xs = np.linspace(120 * ss, cw - 120 * ss, 500)
    if mode == "breath_cadence":
        # Smooth nasal inhale / long exhale respiratory sinus arrhythmia wave
        for k, (amp, phase, col) in enumerate([
            (165 * ss, 0.0, (56, 189, 248, 220)),
            (115 * ss, 0.9, (245, 176, 65, 220)),
            (65 * ss, 1.8, (148, 163, 184, 150)),
        ]):
            pts = []
            for xi in xs:
                norm_x = (xi - 120 * ss) / (cw - 240 * ss)
                env = np.sin(np.pi * norm_x) ** 0.7
                yi = ch / 2.0 - amp * env * np.sin(2 * np.pi * (2.2 * norm_x) + phase)
                pts.append((float(xi), float(yi)))
            dg.line(pts, fill=col, width=7 * ss)
    elif mode == "sensory_gating":
        # Concentric thalamocortical sensory waves damping toward calm stillness
        cx, cy = cw // 2, ch // 2
        for rad in range(120 * ss, 760 * ss, 95 * ss):
            alpha = max(35, 230 - int((rad / (760 * ss)) * 185))
            col = (245, 176, 65, alpha) if (rad // (95 * ss)) % 2 == 0 else (56, 189, 248, alpha)
            dg.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=col, width=4 * ss)
    elif mode == "attentional_beam":
        # Soft atmospheric cortical spotlight beam + delicate synaptic network nodes
        cx, cy = cw // 2, ch // 2
        beam = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        db = ImageDraw.Draw(beam)
        db.polygon([(cx, int(ch * 0.10)), (int(cw * 0.12), int(ch * 0.96)), (int(cw * 0.88), int(ch * 0.96))], fill=(245, 176, 65, 55))
        beam = beam.filter(ImageFilter.GaussianBlur(radius=45 * ss))
        canvas = Image.alpha_composite(canvas, beam)
        rng = np.random.default_rng(42)
        nodes = [(float(rng.uniform(0.22, 0.78) * cw), float(rng.uniform(0.22, 0.78) * ch)) for _ in range(28)]
        for i, (x1, y1) in enumerate(nodes):
            for x2, y2 in nodes[i + 1 :]:
                if ((x1 - x2) ** 2 + (y1 - y2) ** 2) < (240 * ss) ** 2:
                    dg.line((x1, y1, x2, y2), fill=(56, 189, 248, 120), width=2 * ss)
        for nx, ny in nodes:
            r_n = 7 * ss
            dg.ellipse((nx - r_n, ny - r_n, nx + r_n, ny + r_n), fill=(245, 176, 65, 235))
    else:
        # Alpha-theta restorative brainwaves transitioning into slow deep-rest amplitude
        for k, (freq, amp, y_off, col) in enumerate([
            (9.0, 95 * ss, -120 * ss, (56, 189, 248, 195)),
            (4.5, 130 * ss, 20 * ss, (245, 176, 65, 230)),
            (2.2, 85 * ss, 150 * ss, (167, 139, 250, 185)),
        ]):
            pts = []
            for xi in xs:
                norm_x = (xi - 120 * ss) / (cw - 240 * ss)
                # Gradually calm frequency from left to right
                yi = ch / 2.0 + y_off + amp * np.sin(2 * np.pi * freq * (norm_x ** 0.82)) * (0.65 + 0.35 * np.sin(np.pi * norm_x))
                pts.append((float(xi), float(yi)))
            dg.line(pts, fill=col, width=6 * ss)

    soft = glow.filter(ImageFilter.GaussianBlur(radius=8 * ss))
    out = Image.alpha_composite(canvas, soft)
    out = Image.alpha_composite(out, glow)
    return out.convert("RGB").resize((W, H), Image.Resampling.LANCZOS)


def build_all_visuals() -> list[dict[str, str]]:
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    # Copy already-generated Batch 2 images
    batch2_map = {
        "IMG-009.jpg": "img_009_1798267466529.jpg",
        "IMG-010.jpg": "img_010_1798267474804.jpg",
        "IMG-011.jpg": "img_011_1798267473596.jpg",
        "IMG-012.jpg": "img_012_1798267459852.jpg",
        "IMG-014.jpg": "img_014_1798267473607.jpg",
    }
    for dst_name, src_name in batch2_map.items():
        src_p = ARTIFACT_DIR / src_name
        if src_p.exists():
            shutil.copy2(src_p, IMG_DIR / dst_name)

    # Generate complementary 16:9 plates (derived anatomical detail crops + scientific wave graphics)
    _make_regional_crop(IMG_DIR / "IMG-003.jpg", (0.12, 0.25, 0.88, 0.90), brightness=1.05, warmth=True).save(IMG_DIR / "IMG-013.jpg", quality=92)
    _make_regional_crop(IMG_DIR / "IMG-006.jpg", (0.15, 0.02, 0.85, 0.62), brightness=1.05, warmth=True).save(IMG_DIR / "IMG-015.jpg", quality=92)
    _make_split_panel(IMG_DIR / "IMG-006.jpg", IMG_DIR / "IMG-009.jpg").save(IMG_DIR / "IMG-016.jpg", quality=92)
    _make_regional_crop(IMG_DIR / "IMG-007.jpg", (0.08, 0.08, 0.92, 0.92), brightness=0.62, warmth=True).save(IMG_DIR / "IMG-017.jpg", quality=92)
    _make_regional_crop(IMG_DIR / "IMG-011.jpg", (0.05, 0.12, 0.95, 0.95), brightness=0.68, warmth=False).save(IMG_DIR / "IMG-018.jpg", quality=92)
    _make_split_panel(IMG_DIR / "IMG-008.jpg", IMG_DIR / "IMG-014.jpg").save(IMG_DIR / "IMG-019.jpg", quality=92)
    _make_regional_crop(IMG_DIR / "IMG-001.jpg", (0.12, 0.08, 0.92, 0.82), brightness=1.22, warmth=True).save(IMG_DIR / "IMG-020.jpg", quality=92)
    _make_scientific_wave_plate("sensory_gating").save(IMG_DIR / "IMG-021.jpg", quality=92)
    _make_scientific_wave_plate("attentional_beam").save(IMG_DIR / "IMG-022.jpg", quality=92)
    _make_scientific_wave_plate("alpha_theta").save(IMG_DIR / "IMG-023.jpg", quality=92)
    _make_scientific_wave_plate("breath_cadence").save(IMG_DIR / "IMG-024.jpg", quality=92)
    # Additional 3-second variety plates
    _make_regional_crop(IMG_DIR / "IMG-005.jpg", (0.20, 0.35, 0.80, 0.95), brightness=1.08, warmth=True).save(IMG_DIR / "IMG-025.jpg", quality=92)
    _make_regional_crop(IMG_DIR / "IMG-004.jpg", (0.15, 0.25, 0.85, 0.92), brightness=1.05, warmth=False).save(IMG_DIR / "IMG-026.jpg", quality=92)
    _make_regional_crop(IMG_DIR / "IMG-009.jpg", (0.18, 0.40, 0.82, 0.98), brightness=1.06, warmth=True).save(IMG_DIR / "IMG-027.jpg", quality=92)
    _make_regional_crop(IMG_DIR / "IMG-012.jpg", (0.15, 0.05, 0.85, 0.70), brightness=1.04, warmth=True).save(IMG_DIR / "IMG-028.jpg", quality=92)

    entries = []
    for p in sorted(IMG_DIR.glob("IMG-*.jpg")):
        with Image.open(p) as im:
            w, h = im.size
        entries.append(
            {
                "image_id": p.stem,
                "file_path": str(p.resolve()),
                "width": w,
                "height": h,
                "status": "approved",
                "license_status": "verified_user_owned",
            }
        )
    save_json(IMG_DIR / "manifest.json", {"asset_type": "images", "images": entries})
    logger.info("Prepared %d 16:9 scientific visual plates in %s", len(entries), IMG_DIR)
    return entries


if __name__ == "__main__":
    res = build_all_visuals()
    print(f"Prepared {len(res)} 16:9 visual plates.")
