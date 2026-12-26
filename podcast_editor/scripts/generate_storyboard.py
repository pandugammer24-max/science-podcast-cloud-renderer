"""Generate complete timestamped storyboard with extracted frames, composed PiP/caption previews, HTML review report, and approval gate."""

from __future__ import annotations

import argparse
import base64
import html
import io
import re
import sys
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageDraw

from common import (
    ASSETS_DIR,
    EDITING_DECISIONS_DIR,
    IMAGE_PROMPTS_DIR,
    REPORTS_DIR,
    STORYBOARD_DIR,
    STORYBOARD_FRAMES_DIR,
    find_binary,
    format_timestamp,
    get_logger,
    load_caption_settings,
    load_editing_settings,
    load_json,
    run_subprocess,
    save_json,
    utc_now_iso,
)
from generate_captions import (
    CAPTION_STYLE_PRESETS,
    find_single_highlight_span,
    format_smart_title_case,
    load_caption_font,
)

logger = get_logger("generate_storyboard")


def _extract_frame(video_path: Path, timestamp_s: float, out_jpg: Path, width: int = 640) -> Optional[Path]:
    ffmpeg = find_binary("ffmpeg")
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-ss",
        f"{max(0.0, timestamp_s):.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-vf",
        f"scale={width}:-2",
        "-q:v",
        "3",
        str(out_jpg),
    ]
    proc = run_subprocess(cmd, check=False)
    return out_jpg if proc.returncode == 0 and out_jpg.exists() else None


def _hex_rgba(hex_color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)


def _wrap_two_lines(text: str, max_chars: int = 28) -> list[str]:
    """Keep single-line CapCut preview captions strictly to 1 crisp line (3-4 words)."""
    words = text.split()[:4]
    while len(words) > 2 and len(" ".join(words)) > max_chars:
        words.pop()
    full = " ".join(words)
    return [full] if full else []


def _draw_capcut_caption_on_rgba(
    bg: Image.Image,
    caption_text: str,
    font_px: int = 21,
    style_preset: Optional[str] = None,
) -> Image.Image:
    """Draw single-line CapCut-style caption in one of the 3 clean high-contrast presets."""
    if not caption_text:
        return bg
    W, H = bg.size
    cfg = load_caption_settings()
    preset_key = style_preset or cfg.get("preset_key", "capcut_cyan_pop")
    preset = CAPTION_STYLE_PRESETS.get(preset_key, CAPTION_STYLE_PRESETS["capcut_cyan_pop"])

    font = load_caption_font(font_px)
    lines = _wrap_two_lines(caption_text, max_chars=30)
    if not lines:
        return bg
    ln = lines[0]
    if cfg.get("title_case", True):
        ln = format_smart_title_case(ln)
    cap_ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dc = ImageDraw.Draw(cap_ov)
    kws = cfg.get("scientific_keywords", [])
    y_pos = H - int(H * 0.145)

    total_w = dc.textlength(ln, font=font)
    start_x = (W - total_w) / 2.0
    line_box = dc.textbbox((start_x, y_pos), ln, font=font, anchor="la")

    pr_col = _hex_rgba(preset["primary_color_hex"], 255)
    hi_col = _hex_rgba(preset["highlight_color_hex"], 255)
    stroke_col = _hex_rgba(preset["outline_color_hex"], 245)
    badge_hex = str(preset.get("badge_color_hex") or "").strip()

    if preset_key == "capcut_mint_glass" or float(preset.get("back_opacity", 0.0)) > 0:
        pad_x = max(12, int(font_px * 0.55))
        pad_y = max(6, int(font_px * 0.28))
        bg_col = _hex_rgba(preset["back_color_hex"], 205)
        dc.rounded_rectangle(
            (line_box[0] - pad_x, line_box[1] - pad_y, line_box[2] + pad_x, line_box[3] + pad_y),
            radius=max(8, int(font_px * 0.32)),
            fill=bg_col,
            outline=(148, 163, 184, 75),
            width=max(1, font_px // 26),
        )
        sw = max(1, font_px // 14)
    else:
        sw = max(2, int(round(font_px * 0.11)))

    span = find_single_highlight_span(ln, kws)
    if span is None:
        dc.text((start_x, y_pos), ln, font=font, fill=pr_col, anchor="la", stroke_width=sw, stroke_fill=stroke_col)
        return Image.alpha_composite(bg, cap_ov)

    prefix = ln[: span[0]]
    focus = ln[span[0] : span[1]]
    suffix = ln[span[1] :]
    prefix_w = dc.textlength(prefix, font=font) if prefix else 0.0
    focus_x = start_x + prefix_w
    focus_w = dc.textlength(focus, font=font)

    if badge_hex:
        space_w = dc.textlength(" ", font=font)
        pad_x_l = min(space_w * 0.52, max(6, int(font_px * 0.18))) if prefix else max(10, int(font_px * 0.28))
        pad_x_r = min(space_w * 0.52, max(6, int(font_px * 0.18))) if suffix else max(10, int(font_px * 0.28))
        pad_y = max(6, int(font_px * 0.24))
        dc.rounded_rectangle(
            (focus_x - pad_x_l, line_box[1] - pad_y, focus_x + focus_w + pad_x_r, line_box[3] + pad_y),
            radius=max(7, int(font_px * 0.26)),
            fill=_hex_rgba(badge_hex, 245),
        )

    if prefix:
        dc.text((start_x, y_pos), prefix, font=font, fill=pr_col, anchor="la", stroke_width=sw, stroke_fill=stroke_col)
    if badge_hex:
        # Clean bold white inside Cobalt Blue pill without heavy black stroke
        dc.text((focus_x, y_pos), focus, font=font, fill=hi_col, anchor="la")
    else:
        dc.text((focus_x, y_pos), focus, font=font, fill=hi_col, anchor="la", stroke_width=sw, stroke_fill=stroke_col)
    if suffix:
        suf_x = focus_x + focus_w
        dc.text((suf_x, y_pos), suffix, font=font, fill=pr_col, anchor="la", stroke_width=sw, stroke_fill=stroke_col)

    return Image.alpha_composite(bg, cap_ov)


def compose_animated_webp_preview(
    scene: dict[str, Any],
    caption_text: str,
    out_webp: Path,
    source_frame: Optional[Path] = None,
) -> Path:
    """Render a compact 7-frame animated WebP showing actual motion, effects, and CapCut 4-5 word caption."""
    from procedural_scene_effects import render_scene_frame

    W, H = 384, 216
    n_frames = 7
    frames: list[Image.Image] = []
    out_webp.parent.mkdir(parents=True, exist_ok=True)

    if scene.get("procedural_spec"):
        for i in range(n_frames):
            arr = render_scene_frame(scene, W, H, i / max(1, n_frames - 1))
            im = Image.fromarray(arr, mode="RGB").convert("RGBA")
            im = _draw_capcut_caption_on_rgba(im, caption_text, font_px=16)
            frames.append(im.convert("RGB"))
    else:
        assert source_frame and source_frame.exists()
        with Image.open(source_frame) as src:
            rgb = src.convert("RGB")
            sw, sh = rgb.size
            for i in range(n_frames):
                p = i / max(1, n_frames - 1)
                zoom = 1.0 + 0.14 * p if scene.get("video_effect", "").endswith("push_in") else 1.14 - 0.14 * p
                cw, ch = int(sw / zoom), int(sh / zoom)
                x0, y0 = (sw - cw) // 2, (sh - ch) // 2
                fr = rgb.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.Resampling.LANCZOS).convert("RGBA")
                fr = _draw_capcut_caption_on_rgba(fr, caption_text, font_px=16)
                frames.append(fr.convert("RGB"))

    frames[0].save(
        out_webp,
        format="WEBP",
        save_all=True,
        append_images=frames[1:],
        duration=220,
        loop=0,
        quality=72,
    )
    return out_webp


def _compose_preview_card(
    source_frame: Optional[Path],
    main_visual: Optional[Path],
    caption_text: str,
    pip_center_norm: list[float],
    out_path: Path,
    pip_visible: bool = True,
) -> Optional[Path]:
    """Create a real visual mockup of main visual + optional circular Dr. Huberman PiP + bottom-center documentary caption."""
    if not source_frame or not source_frame.exists():
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    W, H = 640, 360

    with Image.open(source_frame).convert("RGBA") as src_im:
        if main_visual and main_visual.exists():
            with Image.open(main_visual).convert("RGBA") as mv:
                bg = mv.resize((W, H), Image.Resampling.LANCZOS)
        else:
            bg = src_im.resize((W, H), Image.Resampling.LANCZOS)

        if pip_visible:
            d = int(round(W * 0.18))
            sw, sh = src_im.size
            cx = int(pip_center_norm[0] * sw)
            cy = int(pip_center_norm[1] * sh)
            side = min(sw, sh)
            half = side // 2
            left = max(0, min(sw - side, cx - half))
            top = max(0, min(sh - side, cy - half))
            pip_sq = src_im.crop((left, top, left + side, top + side)).resize((d, d), Image.Resampling.LANCZOS)

            mask = Image.new("L", (d, d), 0)
            draw_m = ImageDraw.Draw(mask)
            draw_m.ellipse((0, 0, d - 1, d - 1), fill=255)

            mx = int(round(W * 0.03))
            my = int(round(H * 0.04))
            px = W - d - mx
            py = my

            overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            d_ov = ImageDraw.Draw(overlay)
            d_ov.ellipse((px - 2, py + 2, px + d + 4, py + d + 6), fill=(0, 0, 0, 140))
            d_ov.ellipse((px - 2, py - 2, px + d + 2, py + d + 2), fill=(245, 158, 11, 240))
            bg = Image.alpha_composite(bg, overlay)
            bg.paste(pip_sq, (px, py), mask)

        # Crisp CapCut 4-5 word caption preview at bottom-center
        bg = _draw_capcut_caption_on_rgba(bg, caption_text, font_px=22)

        bg.convert("RGB").save(out_path, quality=90)
    return out_path


def _compute_kept_spans(duration_s: float, silences: list[dict[str, float]], min_silence_cut_s: float, pad_s: float) -> list[tuple[float, float]]:
    """Convert detected long pauses into kept source intervals, preserving natural speech."""
    cuts: list[tuple[float, float]] = []
    for s in silences:
        dur = float(s.get("duration_s", 0.0))
        if dur >= min_silence_cut_s:
            cs = float(s["start_s"]) + pad_s
            ce = float(s["end_s"]) - pad_s
            if ce > cs + 0.25:
                cuts.append((cs, ce))

    if not cuts:
        return [(0.0, round(duration_s, 3))]

    kept: list[tuple[float, float]] = []
    cursor = 0.0
    for cs, ce in sorted(cuts):
        if cs > cursor + 0.15:
            kept.append((round(cursor, 3), round(cs, 3)))
        cursor = max(cursor, ce)
    if duration_s > cursor + 0.15:
        kept.append((round(cursor, 3), round(duration_s, 3)))
    return kept or [(0.0, round(duration_s, 3))]


def _group_into_scenes(
    kept_spans: list[tuple[float, float]],
    segments: list[dict[str, Any]],
    min_scene_s: float,
    max_scene_s: float,
) -> list[dict[str, Any]]:
    """Build chronological scenes covering every kept span across the full podcast."""
    scenes: list[dict[str, Any]] = []
    out_cursor = 0.0

    for src_start, src_end in kept_spans:
        span_dur = src_end - src_start
        # Split long uninterrupted spans into documentary pacing scenes
        n_chunks = max(1, int(round(span_dur / max(min_scene_s, min(max_scene_s, 10.0)))))
        if span_dur <= max_scene_s:
            n_chunks = 1
        chunk_len = span_dur / n_chunks

        for k in range(n_chunks):
            c_start = round(src_start + k * chunk_len, 3)
            c_end = round(src_end if k == n_chunks - 1 else src_start + (k + 1) * chunk_len, 3)
            dur = round(c_end - c_start, 3)
            if dur <= 0.1:
                continue

            overlapping = [
                seg for seg in segments if seg["end_s"] > c_start and seg["start_s"] < c_end
            ]
            excerpt = " ".join((s.get("active_text") or s.get("text") or "") for s in overlapping).strip()
            mood = overlapping[0].get("recommended_music_mood", "minimal_ambient_science") if overlapping else "minimal_ambient_science"
            topic = overlapping[0].get("topic", "general_science") if overlapping else "general_science"

            scenes.append(
                {
                    "scene_number": len(scenes) + 1,
                    "src_start_s": c_start,
                    "src_end_s": c_end,
                    "out_start_s": round(out_cursor, 3),
                    "out_end_s": round(out_cursor + dur, 3),
                    "duration_s": dur,
                    "transcript_excerpt": excerpt,
                    "topic": topic,
                    "music_mood": mood,
                }
            )
            out_cursor += dur

    return scenes


def _img_to_data_uri(img_path: Path, max_w: int = 440) -> str:
    """Embed compact animated WebP or JPEG data URI so storyboard HTML renders reliably everywhere."""
    if img_path.suffix.lower() == ".webp":
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        return f"data:image/webp;base64,{b64}"
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        if rgb.width > max_w:
            nh = int(round(rgb.height * (max_w / rgb.width)))
            rgb = rgb.resize((max_w, nh), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=76)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def render_html_storyboard(storyboard: dict[str, Any], out_html: Optional[Path] = None) -> Path:
    """Create a dark documentary HTML review sheet with self-contained embedded preview thumbnails."""
    out_html = out_html or (STORYBOARD_DIR / "storyboard_review.html")
    scenes = storyboard.get("scenes", [])
    approved_count = sum(1 for s in scenes if s.get("approval_status") == "approved")
    cards_html = []
    for s in scenes:
        img_src = ""
        for p_key in ("composed_preview_path", "source_frame_path"):
            p_val = s.get(p_key, "")
            if p_val and Path(p_val).exists():
                img_src = _img_to_data_uri(Path(p_val))
                break

        status = s.get("approval_status", "pending")
        badge_color = {
            "approved": "#10B981",
            "rejected": "#EF4444",
            "needs_reapproval": "#F59E0B",
        }.get(status, "#64748B")

        pip_txt = (
            f"{s.get('pip_position', 'top-right')} ({int(s.get('pip_width_ratio', 0.18)*100)}% width, face_ok={s.get('pip_face_ok')})"
            if s.get("pip_visible", True)
            else "Disabled (voiceover clip has no on-camera Huberman feed)"
        )
        music_name = Path(s.get("music_file", "")).name if s.get("music_file") else "required before render"
        sfx_name = Path(s.get("sfx_file", "")).name if s.get("sfx_file") else "none"

        prompt_block = ""
        if s.get("image_prompt_id"):
            prompt_block = (
                f"<div class='meta'><strong>Visual Asset ({html.escape(s['image_prompt_id'])}):</strong> "
                f"{html.escape(s.get('image_prompt_text', '')[:220])}</div>"
            )

        cards_html.append(
            f"""
            <article class="card">
              <div class="card-head">
                <span class="scene-num">Scene {s['scene_number']:02d}</span>
                <span class="ts">{format_timestamp(s['src_start_s'])} → {format_timestamp(s['src_end_s'])} (Out: {format_timestamp(s['out_start_s'])}–{format_timestamp(s['out_end_s'])})</span>
                <span class="badge" style="background:{badge_color};">{html.escape(status.upper())}</span>
              </div>
              <div class="card-body">
                <div class="thumb">
                  {"<img src='" + img_src + "' alt='Scene preview' />" if img_src else "<div class='no-img'>Frame unavailable</div>"}
                </div>
                <div class="details">
                  <p class="excerpt">"{html.escape(s.get('transcript_excerpt') or '(Visual breathing pause)')}"</p>
                  <div class="grid">
                    <div><strong>Main Visual:</strong> {html.escape(s.get('main_visual_type', 'original_footage'))}</div>
                    <div><strong>Huberman PiP:</strong> {html.escape(pip_txt)}</div>
                    <div><strong>Effect:</strong> {html.escape(s.get('video_effect', 'none'))} (zoom {s.get('zoom_factor', 1.0)}x)</div>
                    <div><strong>Transition:</strong> {html.escape(s.get('transition_type', 'fade'))}</div>
                    <div><strong>Music:</strong> {html.escape(s.get('music_mood', ''))} ({html.escape(music_name)})</div>
                    <div><strong>SFX:</strong> {html.escape(sfx_name)}</div>
                    <div><strong>License:</strong> {html.escape(s.get('asset_license_status', 'unverified'))}</div>
                  </div>
                  {prompt_block}
                </div>
              </div>
            </article>
            """
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Podcast Storyboard Review (v{storyboard.get('version', 1)})</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background:#0B0F19; color:#E2E8F0; margin:0; padding:24px; }}
  header {{ max-width:1200px; margin:0 auto 24px; padding:20px; background:#111827; border:1px solid #1F2937; border-radius:12px; }}
  h1 {{ margin:0 0 8px; color:#F8FAFC; font-size:22px; }}
  .summary {{ color:#94A3B8; font-size:14px; display:flex; gap:20px; flex-wrap:wrap; }}
  .cards {{ max-width:1200px; margin:0 auto; display:flex; flex-direction:column; gap:16px; }}
  .card {{ background:#111827; border:1px solid #1F2937; border-radius:12px; overflow:hidden; }}
  .card-head {{ display:flex; justify-content:space-between; align-items:center; padding:12px 16px; background:#0F172A; border-bottom:1px solid #1F2937; gap:12px; flex-wrap:wrap; }}
  .scene-num {{ font-weight:700; color:#F59E0B; }}
  .ts {{ font-family:monospace; color:#CBD5E1; font-size:13px; }}
  .badge {{ padding:3px 10px; border-radius:999px; font-size:11px; font-weight:700; color:#fff; }}
  .card-body {{ display:grid; grid-template-columns: 340px 1fr; gap:16px; padding:16px; }}
  .thumb img {{ width:100%; border-radius:8px; border:1px solid #334155; display:block; }}
  .excerpt {{ margin:0 0 12px; font-style:italic; color:#F1F5F9; line-height:1.45; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:8px; font-size:13px; color:#CBD5E1; }}
  .meta {{ margin-top:10px; padding:10px; background:#0F172A; border-radius:8px; font-size:12px; color:#FDE68A; }}
  @media (max-width: 820px) {{ .card-body {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
  <header>
    <h1>Podcast Documentary Storyboard — Version {storyboard.get('version', 1)}</h1>
    <div class="summary">
      <span><strong>Source:</strong> {html.escape(Path(storyboard.get('source_file', '')).name)}</span>
      <span><strong>Scenes:</strong> {len(scenes)}</span>
      <span><strong>Approved:</strong> {approved_count}/{len(scenes)}</span>
      <span><strong>Render Gate:</strong> {"UNLOCKED (APPROVED)" if storyboard.get("approved") else "LOCKED (APPROVAL REQUIRED)"}</span>
    </div>
  </header>
  <main class="cards">
    {''.join(cards_html)}
  </main>
</body>
</html>"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")
    return out_html


def generate_storyboard(
    media_path: Path,
    inspection_path: Path = REPORTS_DIR / "media_inspection.json",
    analysis_path: Path = EDITING_DECISIONS_DIR / "analysis.json",
    prompts_path: Path = IMAGE_PROMPTS_DIR / "image_prompts.json",
    out_json: Path = STORYBOARD_DIR / "storyboard.json",
    extract_frames: bool = True,
    trim_start_s: float = 0.0,
    trim_end_s: Optional[float] = None,
    pip_visible_override: Optional[bool] = None,
    preserve_pauses: bool = False,
) -> dict[str, Any]:
    settings = load_editing_settings()
    ed_cfg = settings.get("editing", {})
    pip_cfg = settings.get("huberman_pip", {})

    inspection = load_json(inspection_path, {})
    analysis = load_json(analysis_path)
    if not analysis:
        raise FileNotFoundError(f"Analysis not found at {analysis_path}. Run analyze_transcript.py first.")

    prompts_data = load_json(prompts_path, {"prompts": []})
    prompts = prompts_data.get("prompts", [])

    music_manifest = load_json(ASSETS_DIR / "music" / "manifest.json", {"tracks": []})
    sfx_manifest = load_json(ASSETS_DIR / "sfx" / "manifest.json", {"effects": []})
    licensed_tracks = [t for t in music_manifest.get("tracks", []) if t.get("rights_confirmed")]
    licensed_sfx = [e for e in sfx_manifest.get("effects", []) if e.get("rights_confirmed")]

    media_meta = inspection.get("media", {})
    duration_s = float(media_meta.get("duration_s", 0.0))
    if duration_s <= 0.0 and analysis.get("segments"):
        duration_s = float(analysis["segments"][-1]["end_s"])
    effective_end_s = min(duration_s, trim_end_s) if trim_end_s else duration_s

    speaker_info = inspection.get("speaker_analysis", {})
    pip_center = speaker_info.get("recommended_crop_center_norm", [0.5, 0.38])
    face_ok = speaker_info.get("face_detected_ratio", 1.0) >= 0.5 or not speaker_info
    pip_enabled = bool(pip_cfg.get("enabled", True)) if pip_visible_override is None else pip_visible_override

    if preserve_pauses:
        kept_spans = [(round(trim_start_s, 3), round(effective_end_s, 3))]
    else:
        raw_spans = _compute_kept_spans(
            effective_end_s,
            analysis.get("silences", []),
            float(ed_cfg.get("min_silence_cut_s", 0.85)),
            float(ed_cfg.get("keep_silence_pad_s", 0.15)),
        )
        kept_spans = [
            (round(max(trim_start_s, s0), 3), round(min(effective_end_s, s1), 3))
            for s0, s1 in raw_spans
            if min(effective_end_s, s1) > max(trim_start_s, s0) + 0.2
        ]
    raw_scenes = _group_into_scenes(
        kept_spans,
        analysis.get("segments", []),
        float(ed_cfg.get("min_scene_duration_s", 4.0)),
        float(ed_cfg.get("max_scene_duration_s", 18.0)),
    )

    existing_sb = load_json(out_json, {})
    version = int(existing_sb.get("version", 0)) + 1

    scenes: list[dict[str, Any]] = []
    last_sfx_out_s = -999.0

    for idx, rs in enumerate(raw_scenes):
        s_num = rs["scene_number"]
        mid_t = (rs["src_start_s"] + rs["src_end_s"]) / 2.0

        # Match scientific image prompt falling inside or near this scene
        matched_prompt = None
        for p in prompts:
            if rs["src_start_s"] - 1.5 <= float(p["timestamp_s"]) <= rs["src_end_s"] + 1.5:
                matched_prompt = p
                break

        main_visual_type = "original_footage"
        main_visual_path = ""
        license_status = "verified_user_owned"
        if matched_prompt and matched_prompt.get("status") == "approved" and matched_prompt.get("imported_image_path"):
            img_p = Path(matched_prompt["imported_image_path"])
            if img_p.exists():
                main_visual_type = "approved_image"
                main_visual_path = str(img_p)

        # Pick licensed music track matching mood if available
        music_file = ""
        for tr in licensed_tracks:
            if tr.get("mood") == rs["music_mood"]:
                music_file = tr.get("file_path", "")
                break
        if not music_file and licensed_tracks:
            music_file = licensed_tracks[0].get("file_path", "")

        # Selective SFX only at topic transitions or visual changes, respecting min gap
        sfx_file = ""
        if licensed_sfx and idx > 0 and (rs["out_start_s"] - last_sfx_out_s) >= 6.0:
            if main_visual_type == "approved_image" or raw_scenes[idx - 1]["topic"] != rs["topic"]:
                sfx_file = licensed_sfx[0].get("file_path", "")
                last_sfx_out_s = rs["out_start_s"]

        frame_path = None
        preview_path = None
        if extract_frames and media_path.exists():
            frame_path = _extract_frame(
                media_path,
                mid_t,
                STORYBOARD_FRAMES_DIR / f"v{version}_scene_{s_num:04d}.jpg",
            )
            preview_path = _compose_preview_card(
                frame_path,
                Path(main_visual_path) if main_visual_path else None,
                rs["transcript_excerpt"],
                pip_center,
                STORYBOARD_FRAMES_DIR / f"v{version}_preview_{s_num:04d}.jpg",
                pip_visible=pip_enabled,
            )

        scenes.append(
            {
                "scene_number": s_num,
                "src_start_s": rs["src_start_s"],
                "src_end_s": rs["src_end_s"],
                "out_start_s": rs["out_start_s"],
                "out_end_s": rs["out_end_s"],
                "duration_s": rs["duration_s"],
                "source_frame_path": str(frame_path) if frame_path else "",
                "composed_preview_path": str(preview_path) if preview_path else "",
                "transcript_excerpt": rs["transcript_excerpt"],
                "topic": rs["topic"],
                "proposed_edit": "Approved scientific image + subtle motion"
                if main_visual_type == "approved_image"
                else ("Controlled documentary punch-in" if idx % 3 == 1 else "Original footage clean framing"),
                "main_visual_type": main_visual_type,
                "main_visual_path": main_visual_path,
                "image_prompt_id": matched_prompt["image_id"] if matched_prompt else "",
                "image_prompt_text": matched_prompt["english_prompt"] if matched_prompt else "",
                "pip_visible": pip_enabled,
                "pip_position": pip_cfg.get("position", "top-right"),
                "pip_width_ratio": float(pip_cfg.get("width_ratio", 0.18)),
                "pip_crop_center_norm": pip_center,
                "pip_face_ok": face_ok,
                "caption_preview": rs["transcript_excerpt"][:90],
                "music_mood": rs["music_mood"],
                "music_file": music_file,
                "sfx_file": sfx_file,
                "sfx_offset_s": 0.0,
                "transition_type": ed_cfg.get("default_transition", "fade") if idx > 0 else "cut",
                "transition_duration_s": float(ed_cfg.get("transition_duration_s", 0.35)) if idx > 0 else 0.0,
                "video_effect": "subtle_push_in" if main_visual_type == "approved_image" else ("punch_in" if idx % 3 == 1 else "none"),
                "zoom_factor": float(ed_cfg.get("zoom_factor_default", 1.06)) if main_visual_type == "approved_image" or idx % 3 == 1 else 1.0,
                "asset_license_status": license_status,
                "approval_status": "pending",
                "revision_notes": "",
            }
        )

    storyboard = {
        "version": version,
        "created_at": utc_now_iso(),
        "approved": False,
        "approved_at": "",
        "source_file": str(media_path),
        "media_metadata": media_meta,
        "scene_count": len(scenes),
        "scenes": scenes,
    }
    save_json(out_json, storyboard)
    html_path = render_html_storyboard(storyboard, out_html=out_json.parent / "storyboard_review.html")
    logger.info("Generated storyboard v%d (%d scenes) -> %s & %s", version, len(scenes), out_json, html_path)
    return storyboard


def update_scene_edit(
    scene_number: int,
    updates: dict[str, Any],
    sb_path: Path = STORYBOARD_DIR / "storyboard.json",
) -> dict[str, Any]:
    """Modify a scene and automatically invalidate storyboard approval if an approved scene changes."""
    sb = load_json(sb_path)
    if not sb:
        raise FileNotFoundError(f"Storyboard not found: {sb_path}")

    found = False
    for sc in sb["scenes"]:
        if int(sc["scene_number"]) == int(scene_number):
            was_approved = sc.get("approval_status") == "approved"
            for k, v in updates.items():
                if k in sc:
                    sc[k] = v
            if was_approved:
                sc["approval_status"] = "needs_reapproval"
                sb["approved"] = False
                sb["approved_at"] = ""
            found = True
            break
    if not found:
        raise KeyError(f"Scene {scene_number} not found.")

    save_json(sb_path, sb)
    render_html_storyboard(sb, out_html=sb_path.parent / "storyboard_review.html")
    return sb


def set_scene_approval(
    scene_number: Optional[int],
    status: str,
    sb_path: Path = STORYBOARD_DIR / "storyboard.json",
) -> dict[str, Any]:
    sb = load_json(sb_path)
    if not sb:
        raise FileNotFoundError(f"Storyboard not found: {sb_path}")

    for sc in sb["scenes"]:
        if scene_number is None or int(sc["scene_number"]) == int(scene_number):
            sc["approval_status"] = status

    all_approved = bool(sb["scenes"]) and all(s.get("approval_status") == "approved" for s in sb["scenes"])
    sb["approved"] = all_approved
    sb["approved_at"] = utc_now_iso() if all_approved else ""
    save_json(sb_path, sb)
    render_html_storyboard(sb, out_html=sb_path.parent / "storyboard_review.html")
    return sb


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate, review, and approve podcast storyboard.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Generate storyboard + HTML review file")
    p_gen.add_argument("media_path", type=Path)
    p_gen.add_argument("--no-frames", action="store_true")

    p_app = sub.add_parser("approve", help="Approve one scene or all scenes")
    p_app.add_argument("--scene", type=int, default=None, help="Scene number (omit with --all)")
    p_app.add_argument("--all", action="store_true", help="Explicitly approve all storyboard scenes")

    p_rej = sub.add_parser("reject", help="Reject a scene")
    p_rej.add_argument("scene", type=int)

    sub.add_parser("status", help="Show storyboard approval status")

    args = parser.parse_args()
    if args.cmd == "generate":
        sb = generate_storyboard(args.media_path, extract_frames=not args.no_frames)
        print(f"Generated Storyboard v{sb['version']} with {sb['scene_count']} scenes -> {STORYBOARD_DIR / 'storyboard_review.html'}")
    elif args.cmd == "approve":
        if not args.all and args.scene is None:
            raise ValueError("Specify --scene N or --all")
        sb = set_scene_approval(None if args.all else args.scene, "approved")
        print(f"Storyboard approved={sb['approved']} ({sum(1 for s in sb['scenes'] if s['approval_status']=='approved')}/{len(sb['scenes'])} scenes)")
    elif args.cmd == "reject":
        sb = set_scene_approval(args.scene, "rejected")
        print(f"Scene {args.scene} rejected; approved={sb['approved']}")
    elif args.cmd == "status":
        sb = load_json(STORYBOARD_DIR / "storyboard.json", {})
        scenes = sb.get("scenes", [])
        app = sum(1 for s in scenes if s.get("approval_status") == "approved")
        print(f"Version={sb.get('version')} | Approved={sb.get('approved')} | Scenes={app}/{len(scenes)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
