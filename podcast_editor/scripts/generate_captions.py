"""Generate synchronized SRT, VTT, and ASS captions in PREMIUM SCIENCE DOCUMENTARY style."""

from __future__ import annotations

import argparse
import difflib
import re
import sys
from pathlib import Path
from typing import Any, Optional

from PIL import ImageFont
import pysubs2

from common import (
    EDITING_DECISIONS_DIR,
    OUTPUT_DIR,
    TRANSCRIPT_DIR,
    get_logger,
    load_caption_settings,
    load_json,
)

logger = get_logger("generate_captions")


def _hex_to_ass_bgr(hex_color: str, alpha: int = 0) -> pysubs2.Color:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return pysubs2.Color(r=r, g=g, b=b, a=alpha)


def map_source_time_to_output(src_t: float, scenes: list[dict[str, Any]]) -> float | None:
    """Map an original podcast timestamp onto the jump-cut output timeline."""
    for sc in scenes:
        s0, s1 = float(sc["src_start_s"]), float(sc["src_end_s"])
        if s0 - 0.05 <= src_t <= s1 + 0.05:
            clamped = max(s0, min(s1, src_t))
            return float(sc["out_start_s"]) + (clamped - s0)
    return None


def compute_caption_safe_box(
    width: int,
    height: int,
    pip_position: str = "top-right",
    pip_width_ratio: float = 0.18,
    pip_margin_x_ratio: float = 0.03,
    pip_margin_y_ratio: float = 0.04,
) -> tuple[int, int, int, int]:
    """
    Return (x1, y1, x2, y2) bounding box of the circular PiP overlay so caption margins
    can be verified geometrically to never overlap Dr. Huberman's circle.
    """
    d = int(round(width * pip_width_ratio))
    mx = int(round(width * pip_margin_x_ratio))
    my = int(round(height * pip_margin_y_ratio))
    if pip_position == "top-right":
        return (width - d - mx, my, width - mx, my + d)
    if pip_position == "top-left":
        return (mx, my, mx + d, my + d)
    if pip_position == "bottom-right":
        return (width - d - mx, height - d - my, width - mx, height - my)
    return (mx, height - d - my, mx + d, height - my)


CAPTION_STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "capcut_cyan_pop": {
        "preset_key": "capcut_cyan_pop",
        "style_name": "CAPCUT_ELECTRIC_CYAN_POP",
        "font_name": "DejaVu Sans",
        "font_size_1080p": 64,
        "bold": True,
        "primary_color_hex": "#FFFFFF",
        "highlight_color_hex": "#00E5FF",
        "outline_color_hex": "#090E17",
        "back_color_hex": "#090E17",
        "back_opacity": 0.0,
        "borderstyle": 1,
        "outline_width": 4.0,
        "shadow_depth": 3.0,
        "badge_color_hex": "",
        "max_lines": 1,
        "max_words_per_cue": 4,
        "hard_max_words": 4,
        "max_chars_per_line": 28,
        "margin_v_1080p": 95,
        "title_case": True,
    },
    "capcut_mint_glass": {
        "preset_key": "capcut_mint_glass",
        "style_name": "CAPCUT_MINT_FROSTED_PILL",
        "font_name": "DejaVu Sans",
        "font_size_1080p": 56,
        "bold": True,
        "primary_color_hex": "#F8FAFC",
        "highlight_color_hex": "#34D399",
        "outline_color_hex": "#0B1220",
        "back_color_hex": "#0B1220",
        "back_opacity": 0.78,
        "borderstyle": 4,
        "outline_width": 1.5,
        "shadow_depth": 2.0,
        "badge_color_hex": "",
        "max_lines": 1,
        "max_words_per_cue": 4,
        "hard_max_words": 4,
        "max_chars_per_line": 28,
        "margin_v_1080p": 95,
        "title_case": True,
    },
    "capcut_cobalt_badge": {
        "preset_key": "capcut_cobalt_badge",
        "style_name": "CAPCUT_COBALT_ACTIVE_BADGE",
        "font_name": "DejaVu Sans",
        "font_size_1080p": 60,
        "bold": True,
        "primary_color_hex": "#FFFFFF",
        "highlight_color_hex": "#FFFFFF",
        "outline_color_hex": "#090E17",
        "back_color_hex": "#090E17",
        "back_opacity": 0.0,
        "borderstyle": 1,
        "outline_width": 3.5,
        "shadow_depth": 2.5,
        "badge_color_hex": "#2563EB",
        "max_lines": 1,
        "max_words_per_cue": 4,
        "hard_max_words": 4,
        "max_chars_per_line": 28,
        "margin_v_1080p": 95,
        "title_case": True,
    },
}


def format_smart_title_case(text: str) -> str:
    """Capitalize the first letter of each word (e.g. 'Relax Your Nervous System') while preserving apostrophes & acronyms."""
    out_words: list[str] = []
    for tok in text.split(" "):
        if not tok:
            out_words.append(tok)
            continue
        if len(tok) >= 2 and tok.isupper():
            out_words.append(tok)
            continue
        parts = tok.split("-")
        formatted_parts: list[str] = []
        for part in parts:
            chars = list(part)
            for idx, ch in enumerate(chars):
                if ch.isalpha():
                    chars[idx] = ch.upper()
                    for j in range(idx + 1, len(chars)):
                        if chars[j].isalpha():
                            chars[j] = chars[j].lower()
                    break
            formatted_parts.append("".join(chars))
        out_words.append("-".join(formatted_parts))
    return " ".join(out_words)


def load_caption_font(size_px: int = 24) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load crisp geometric bold sans-serif matching Ubuntu libass (DejaVu Sans) and Windows fallback."""
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size_px)
            except Exception:
                pass
    return ImageFont.load_default()


def find_single_highlight_span(text: str, keywords: list[str]) -> Optional[tuple[int, int]]:
    """
    Pick AT MOST ONE focal scientific phrase or content word per cue so captions remain
    clean pure white with one crisp accented highlight instead of multi-word visual noise.
    """
    clean_text = text.replace("\n", " ")
    matches: list[tuple[int, int, int]] = []
    for kw in keywords:
        kw_s = kw.strip()
        if not kw_s:
            continue
        pat = re.compile(r"\b" + re.escape(kw_s) + r"\b", re.IGNORECASE)
        for m in pat.finditer(clean_text):
            matches.append((m.end() - m.start(), m.start(), m.end()))
    if matches:
        # Longest compound scientific keyword wins (e.g. 'nervous system' over 'relax')
        matches.sort(key=lambda t: (-t[0], t[1]))
        _, s, e = matches[0]
        return (s, e)

    # Fallback: highlight the final substantial word (>= 4 letters)
    for m in reversed(list(re.finditer(r"\b[A-Za-z]{4,}\b", clean_text))):
        return (m.start(), m.end())
    return None


def _merge_hyphenated_whisper_words(raw_words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Combine subword tokens like ['non', '-sleep'] back into whole spoken words keeping exact bounds."""
    merged: list[dict[str, Any]] = []
    for w in raw_words:
        txt = str(w.get("word", "")).strip()
        if not txt:
            continue
        if merged and (txt.startswith("-") or merged[-1]["word"].endswith("-")):
            merged[-1]["word"] = merged[-1]["word"] + txt
            merged[-1]["end"] = max(float(merged[-1]["end"]), float(w["end"]))
            if "probability" in w:
                merged[-1]["probability"] = min(float(merged[-1].get("probability", 1.0)), float(w["probability"]))
        else:
            merged.append(
                {
                    "word": txt,
                    "start": float(w["start"]),
                    "end": float(w["end"]),
                    "probability": float(w.get("probability", 1.0)),
                }
            )
    return merged


def _align_edited_text_to_words(
    edited_text: str,
    raw_words: list[dict[str, Any]],
    seg_start_s: float,
    seg_end_s: float,
) -> list[dict[str, Any]]:
    """Preserve real Whisper word timestamps when only small typo edits exist in edited_text."""
    ed_tokens = [t.strip() for t in edited_text.split() if t.strip()]
    if not ed_tokens:
        return []
    orig = _merge_hyphenated_whisper_words(raw_words)
    if not orig:
        dur = max(0.2, seg_end_s - seg_start_s) / len(ed_tokens)
        return [
            {"word": tok, "start": seg_start_s + i * dur, "end": seg_start_s + (i + 1) * dur, "probability": 0.9}
            for i, tok in enumerate(ed_tokens)
        ]

    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    a = [norm(w["word"]) for w in orig]
    b = [norm(t) for t in ed_tokens]
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    aligned: list[dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for oi, ej in zip(range(i1, i2), range(j1, j2)):
                w = orig[oi]
                aligned.append(
                    {
                        "word": ed_tokens[ej],
                        "start": float(w["start"]),
                        "end": float(w["end"]),
                        "probability": float(w.get("probability", 1.0)),
                    }
                )
        elif tag == "replace":
            span_s = float(orig[i1]["start"])
            span_e = float(orig[max(i1, i2 - 1)]["end"])
            cnt = max(1, j2 - j1)
            step = max(0.05, (span_e - span_s) / cnt)
            for k, ej in enumerate(range(j1, j2)):
                aligned.append(
                    {
                        "word": ed_tokens[ej],
                        "start": span_s + k * step,
                        "end": span_s + (k + 1) * step,
                        "probability": 0.85,
                    }
                )
        elif tag == "insert":
            anchor_t = float(orig[i1 - 1]["end"]) if i1 > 0 else float(orig[0]["start"])
            next_t = float(orig[i1]["start"]) if i1 < len(orig) else anchor_t + 0.35
            span_e = max(anchor_t + 0.15, min(next_t, anchor_t + 0.45))
            cnt = max(1, j2 - j1)
            step = (span_e - anchor_t) / cnt
            for k, ej in enumerate(range(j1, j2)):
                aligned.append(
                    {
                        "word": ed_tokens[ej],
                        "start": anchor_t + k * step,
                        "end": anchor_t + (k + 1) * step,
                        "probability": 0.85,
                    }
                )
    return aligned


def _group_words_into_lines(
    words: list[dict[str, Any]],
    max_chars_per_line: int,
    max_lines: int = 1,
    max_words_per_cue: int = 4,
    hard_max_words: int = 4,
    max_pause_gap_s: float = 0.40,
) -> list[dict[str, Any]]:
    """Group word-timed items into punchy single-line CapCut captions without bridging speech pauses."""
    cues: list[dict[str, Any]] = []
    buf: list[dict[str, Any]] = []

    for w in words:
        txt = w["word"].strip()
        if not txt:
            continue
        gap_s = float(w["out_start_s"]) - float(buf[-1]["out_end_s"]) if buf else 0.0
        cand_len = len(" ".join(x["word"].strip() for x in buf + [w]))
        if buf and (
            gap_s >= max_pause_gap_s
            or len(buf) >= hard_max_words
            or (max_lines == 1 and cand_len > max_chars_per_line and len(buf) >= 2)
        ):
            cues.append(_finalize_cue(buf, max_chars_per_line, max_lines))
            buf = [w]
            if txt.endswith((".", "!", "?")):
                cues.append(_finalize_cue(buf, max_chars_per_line, max_lines))
                buf = []
            continue
        buf.append(w)
        ends_sentence = txt.endswith((".", "!", "?"))
        ends_clause = txt.endswith((",", ";", ":"))
        if (
            len(buf) >= hard_max_words
            or (len(buf) >= max_words_per_cue)
            or ends_sentence
            or (ends_clause and len(buf) >= 2)
        ):
            cues.append(_finalize_cue(buf, max_chars_per_line, max_lines))
            buf = []

    if buf:
        cues.append(_finalize_cue(buf, max_chars_per_line, max_lines))
    return cues


def _finalize_cue(buf: list[dict[str, Any]], max_chars_per_line: int, max_lines: int = 1) -> dict[str, Any]:
    tokens = [w["word"].strip() for w in buf if w["word"].strip()]
    full = " ".join(tokens)
    if max_lines == 1 or len(full) <= max_chars_per_line or len(tokens) <= 2:
        lines = [full]
    else:
        mid_tok = (len(tokens) + 1) // 2
        lines = [" ".join(tokens[:mid_tok]), " ".join(tokens[mid_tok:])]

    start_s = float(buf[0]["out_start_s"])
    end_s = float(buf[-1]["out_end_s"])
    # Trim Whisper leading silence bleed onto the first spoken word
    first_dur = float(buf[0]["out_end_s"]) - start_s
    if first_dur > 0.72 and (len(buf) >= 2 or len(tokens[0]) <= 4):
        start_s = max(start_s, float(buf[0]["out_end_s"]) - 0.50)

    return {
        "start_s": start_s,
        "end_s": max(end_s, start_s + 0.35),
        "plain_text": "\n".join(lines),
    }


def _ass_bgr_tag(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    return f"&H{h[4:6]}{h[2:4]}{h[0:2]}&"


def _ass_rounded_rect_path(x0: float, y0: float, x1: float, y1: float, radius: float) -> str:
    """Return ASS vector drawing commands (\\p1) for a smooth rounded rectangle."""
    r = min(radius, (x1 - x0) * 0.45, (y1 - y0) * 0.45)
    c = 0.55228475 * r
    return (
        f"m {x0 + r:.1f} {y0:.1f} "
        f"l {x1 - r:.1f} {y0:.1f} "
        f"b {x1 - r + c:.1f} {y0:.1f} {x1:.1f} {y0 + r - c:.1f} {x1:.1f} {y0 + r:.1f} "
        f"l {x1:.1f} {y1 - r:.1f} "
        f"b {x1:.1f} {y1 - r + c:.1f} {x1 - r + c:.1f} {y1:.1f} {x1 - r:.1f} {y1:.1f} "
        f"l {x0 + r:.1f} {y1:.1f} "
        f"b {x0 + r - c:.1f} {y1:.1f} {x0:.1f} {y1 - r + c:.1f} {x0:.1f} {y1 - r:.1f} "
        f"l {x0:.1f} {y0 + r:.1f} "
        f"b {x0:.1f} {y0 + r - c:.1f} {x0 + r - c:.1f} {y0:.1f} {x0 + r:.1f} {y0:.1f}"
    )


def _highlight_keywords_ass(text: str, keywords: list[str], highlight_hex: str, primary_hex: str) -> str:
    """Apply CapCut-style subtle pop-in and highlight ONLY the single focal scientific term."""
    hl_bgr = _ass_bgr_tag(highlight_hex)
    pr_bgr = _ass_bgr_tag(primary_hex)
    out = text.replace("\n", "\\N")
    span = find_single_highlight_span(out.replace("\\N", " "), keywords)
    if span is not None:
        s, e = span
        out = f"{out[:s]}{{\\c{hl_bgr}}}{out[s:e]}{{\\c{pr_bgr}}}{out[e:]}"
    return rf"{{\fscx108\fscy108\t(0,90,\fscx100\fscy100)}}{out}"


def generate_captions(
    transcript_path: Path = TRANSCRIPT_DIR / "transcript.json",
    timeline_path: Path = EDITING_DECISIONS_DIR / "timeline.json",
    out_dir: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    transcript = load_json(transcript_path)
    if not transcript:
        raise FileNotFoundError(f"Transcript not found: {transcript_path}")

    timeline = load_json(timeline_path, {})
    scenes = timeline.get("scenes", [])
    out_spec = timeline.get("output_spec", {"width": 1920, "height": 1080})
    pip_spec = timeline.get("pip_spec", {"position": "top-right", "width_ratio": 0.18})

    W = int(out_spec.get("width", 1920))
    H = int(out_spec.get("height", 1080))
    cfg = load_caption_settings()

    # Collect output-timeline-mapped words preserving exact word timestamps
    mapped_words: list[dict[str, Any]] = []
    for seg in transcript.get("segments", []):
        edited = (seg.get("edited_text") or "").strip()
        words = seg.get("words", [])
        if edited:
            word_items = _align_edited_text_to_words(edited, words, float(seg["start_s"]), float(seg["end_s"]))
        elif not words:
            text_val = seg.get("text", "").strip()
            word_items = _align_edited_text_to_words(text_val, [], float(seg["start_s"]), float(seg["end_s"]))
        else:
            word_items = _merge_hyphenated_whisper_words(words)

        for w in word_items:
            ot0 = map_source_time_to_output(float(w["start"]), scenes) if scenes else float(w["start"])
            ot1 = map_source_time_to_output(float(w["end"]), scenes) if scenes else float(w["end"])
            if ot0 is not None and ot1 is not None:
                mapped_words.append({"word": w["word"], "out_start_s": ot0, "out_end_s": ot1})

    cues = _group_words_into_lines(
        mapped_words,
        int(cfg.get("max_chars_per_line", 28)),
        int(cfg.get("max_lines", 1)),
        int(cfg.get("max_words_per_cue", 4)),
        int(cfg.get("hard_max_words", 4)),
    )

    # Ensure zero overlap with bottom-positioned PiP if user ever chooses bottom PiP
    pip_box = compute_caption_safe_box(
        W,
        H,
        pip_spec.get("position", "top-right"),
        float(pip_spec.get("width_ratio", 0.18)),
    )
    margin_v = int(round(int(cfg.get("margin_v_1080p", 70)) * (H / 1080.0)))
    if "bottom" in pip_spec.get("position", "top-right"):
        # Lift captions safely above bottom PiP circle
        margin_v = max(margin_v, (H - pip_box[1]) + 28)

    scale = H / 1080.0
    subs_plain = pysubs2.SSAFile()
    subs_ass = pysubs2.SSAFile()
    subs_ass.info["PlayResX"] = str(W)
    subs_ass.info["PlayResY"] = str(H)

    style = pysubs2.SSAStyle(
        fontname=cfg.get("font_name", "DejaVu Sans"),
        fontsize=int(round(int(cfg.get("font_size_1080p", 54)) * scale)),
        bold=bool(cfg.get("bold", True)),
        primarycolor=_hex_to_ass_bgr(cfg.get("primary_color_hex", "#FFFFFF"), 0),
        outlinecolor=_hex_to_ass_bgr(cfg.get("outline_color_hex", "#0B0F19"), 0),
        backcolor=_hex_to_ass_bgr(cfg.get("back_color_hex", "#0B0F19"), int(255 * (1.0 - float(cfg.get("back_opacity", 0.55))))),
        borderstyle=4 if float(cfg.get("back_opacity", 0.55)) > 0 else 1,
        outline=float(cfg.get("outline_width", 2)) * scale,
        shadow=float(cfg.get("shadow_depth", 2)) * scale,
        alignment=pysubs2.Alignment.BOTTOM_CENTER,
        marginv=margin_v,
        marginl=int(round(int(cfg.get("margin_lr_1080p", 140)) * (W / 1920.0))),
        marginr=int(round(int(cfg.get("margin_lr_1080p", 140)) * (W / 1920.0))),
    )
    subs_ass.styles["Default"] = style

    keywords = cfg.get("scientific_keywords", [])
    hl_hex = cfg.get("highlight_color_hex", "#00E5FF")
    pr_hex = cfg.get("primary_color_hex", "#FFFFFF")
    badge_hex = str(cfg.get("badge_color_hex") or "").strip()

    if badge_hex:
        badge_style = pysubs2.SSAStyle(
            fontname=style.fontname,
            fontsize=style.fontsize,
            bold=True,
            primarycolor=_hex_to_ass_bgr(badge_hex, 12),
            outlinecolor=_hex_to_ass_bgr(badge_hex, 12),
            backcolor=_hex_to_ass_bgr(badge_hex, 255),
            borderstyle=1,
            outline=0.0,
            shadow=0.0,
            alignment=pysubs2.Alignment.TOP_LEFT,
            marginv=0,
            marginl=0,
            marginr=0,
        )
        subs_ass.styles["Badge"] = badge_style
        badge_font = load_caption_font(int(style.fontsize))
        y_bottom = H - margin_v

    for cue in cues:
        start_ms = int(round(cue["start_s"] * 1000))
        end_ms = int(round(cue["end_s"] * 1000))
        plain = cue["plain_text"].replace("\n", " ")
        display_text = format_smart_title_case(plain) if cfg.get("title_case", True) else plain
        subs_plain.append(pysubs2.SSAEvent(start=start_ms, end=end_ms, text=cue["plain_text"].replace("\n", "\\N")))

        if badge_hex:
            span = find_single_highlight_span(display_text, keywords)
            if span is not None:
                from PIL import Image, ImageDraw
                tmp_d = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
                total_w = float(tmp_d.textlength(display_text, font=badge_font))
                prefix_w = float(tmp_d.textlength(display_text[:span[0]], font=badge_font))
                hi_w = float(tmp_d.textlength(display_text[span[0]:span[1]], font=badge_font))
                space_w = float(tmp_d.textlength(" ", font=badge_font))
                x_left = (W - total_w) * 0.5
                y_top = float(y_bottom) - float(style.fontsize) * 0.96
                pad_x = min(space_w * 0.58, max(8.0, float(style.fontsize) * 0.18)) if span[0] > 0 else max(12.0, float(style.fontsize) * 0.24)
                pad_y = max(8.0, float(style.fontsize) * 0.18)
                bx0 = x_left + prefix_w - pad_x
                bx1 = x_left + prefix_w + hi_w + max(12.0, float(style.fontsize) * 0.22)
                by0 = y_top - pad_y * 0.65
                by1 = float(y_bottom) + pad_y
                vec = _ass_rounded_rect_path(bx0, by0, bx1, by1, radius=max(10.0, float(style.fontsize) * 0.22))
                subs_ass.append(
                    pysubs2.SSAEvent(
                        start=start_ms,
                        end=end_ms,
                        layer=0,
                        style="Badge",
                        text=rf"{{\an7\pos(0,0)\p1\bord0\shad0\1c{_ass_bgr_tag(badge_hex)}}}{vec}",
                    )
                )
        styled_txt = _highlight_keywords_ass(display_text, keywords, hl_hex, pr_hex)
        subs_ass.append(pysubs2.SSAEvent(start=start_ms, end=end_ms, layer=1, style="Default", text=styled_txt))

    out_dir.mkdir(parents=True, exist_ok=True)
    srt_path = out_dir / "captions.srt"
    vtt_path = out_dir / "captions.vtt"
    ass_path = out_dir / "captions.ass"

    subs_plain.save(str(srt_path), format_="srt")
    subs_plain.save(str(vtt_path), format_="vtt")
    subs_ass.save(str(ass_path), format_="ass")

    logger.info("Generated %d documentary captions -> SRT, VTT, ASS in %s", len(cues), out_dir)
    return {
        "cue_count": len(cues),
        "srt_path": str(srt_path),
        "vtt_path": str(vtt_path),
        "ass_path": str(ass_path),
        "pip_box": pip_box,
        "caption_margin_v": margin_v,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate SRT, VTT, and styled ASS documentary captions.")
    parser.add_argument("--transcript", type=Path, default=TRANSCRIPT_DIR / "transcript.json")
    parser.add_argument("--timeline", type=Path, default=EDITING_DECISIONS_DIR / "timeline.json")
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    res = generate_captions(args.transcript, args.timeline, args.out_dir)
    print(f"Captions generated ({res['cue_count']} cues): {res['srt_path']}, {res['vtt_path']}, {res['ass_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
