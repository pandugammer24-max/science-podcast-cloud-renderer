"""Generate synchronized SRT, VTT, and ASS captions in PREMIUM SCIENCE DOCUMENTARY style."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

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
    "capcut_classic_yellow": {
        "style_name": "CAPCUT_CLASSIC_YELLOW_POP",
        "font_name": "DejaVu Sans",
        "font_size_1080p": 64,
        "bold": True,
        "primary_color_hex": "#FFFFFF",
        "highlight_color_hex": "#FFD60A",
        "outline_color_hex": "#000000",
        "back_color_hex": "#000000",
        "back_opacity": 0.0,
        "borderstyle": 1,
        "outline_width": 4.5,
        "shadow_depth": 3.0,
        "max_lines": 1,
        "max_words_per_cue": 4,
        "hard_max_words": 4,
        "max_chars_per_line": 28,
        "margin_v_1080p": 95,
    },
    "capcut_clean_pill": {
        "style_name": "CAPCUT_CLEAN_DOCUMENTARY_PILL",
        "font_name": "DejaVu Sans",
        "font_size_1080p": 56,
        "bold": True,
        "primary_color_hex": "#FFFFFF",
        "highlight_color_hex": "#F5B041",
        "outline_color_hex": "#0B0F19",
        "back_color_hex": "#0B0F19",
        "back_opacity": 0.65,
        "borderstyle": 4,
        "outline_width": 2.0,
        "shadow_depth": 2.0,
        "max_lines": 1,
        "max_words_per_cue": 4,
        "hard_max_words": 4,
        "max_chars_per_line": 28,
        "margin_v_1080p": 95,
    },
    "capcut_amber_glow": {
        "style_name": "CAPCUT_HIGHLIGHT_AMBER_GLOW",
        "font_name": "DejaVu Sans",
        "font_size_1080p": 64,
        "bold": True,
        "primary_color_hex": "#FFFFFF",
        "highlight_color_hex": "#FF9F1C",
        "outline_color_hex": "#0F172A",
        "back_color_hex": "#0F172A",
        "back_opacity": 0.0,
        "borderstyle": 1,
        "outline_width": 5.0,
        "shadow_depth": 5.0,
        "max_lines": 1,
        "max_words_per_cue": 4,
        "hard_max_words": 4,
        "max_chars_per_line": 28,
        "margin_v_1080p": 95,
    },
}


def _group_words_into_lines(
    words: list[dict[str, Any]],
    max_chars_per_line: int,
    max_lines: int = 1,
    max_words_per_cue: int = 4,
    hard_max_words: int = 4,
) -> list[dict[str, Any]]:
    """Group word-timed items into punchy single-line CapCut captions (max 4-5 words)."""
    cues: list[dict[str, Any]] = []
    buf: list[dict[str, Any]] = []

    for w in words:
        txt = w["word"].strip()
        if not txt:
            continue
        cand_len = len(" ".join(x["word"].strip() for x in buf + [w]))
        if buf and (len(buf) >= hard_max_words or (max_lines == 1 and cand_len > max_chars_per_line and len(buf) >= 2)):
            cues.append(_finalize_cue(buf, max_chars_per_line, max_lines))
            buf = [w]
            continue
        buf.append(w)
        ends_sentence = txt.endswith((".", "!", "?", ","))
        if len(buf) >= hard_max_words or (len(buf) >= max_words_per_cue) or (ends_sentence and len(buf) >= 2):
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

    return {
        "start_s": float(buf[0]["out_start_s"]),
        "end_s": max(float(buf[-1]["out_end_s"]), float(buf[0]["out_start_s"]) + 0.35),
        "plain_text": "\n".join(lines),
    }


def _highlight_keywords_ass(text: str, keywords: list[str], highlight_hex: str, primary_hex: str) -> str:
    """Apply CapCut-style subtle pop-in and warm yellow emphasis on key words."""
    h = highlight_hex.lstrip("#")
    p = primary_hex.lstrip("#")
    hl_bgr = f"&H{h[4:6]}{h[2:4]}{h[0:2]}&"
    pr_bgr = f"&H{p[4:6]}{p[2:4]}{p[0:2]}&"

    out = text.replace("\n", "\\N")
    matched = False
    for kw in sorted(keywords, key=len, reverse=True):
        pattern = re.compile(r"\b(" + re.escape(kw) + r")\b", re.IGNORECASE)
        if pattern.search(out):
            matched = True
            out = pattern.sub(rf"{{\\c{hl_bgr}}}\1{{\\c{pr_bgr}}}", out)
    # If no scientific keyword in this 4-word chunk, emphasize the final impactful word in warm yellow
    if not matched:
        parts = out.rsplit(" ", 1)
        if len(parts) == 2 and len(parts[1]) >= 3:
            out = f"{parts[0]} {{\\c{hl_bgr}}}{parts[1]}{{\\c{pr_bgr}}}"
    # Subtle smooth CapCut pop-in (108% -> 100% over 90ms)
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

    # Collect output-timeline-mapped words
    mapped_words: list[dict[str, Any]] = []
    for seg in transcript.get("segments", []):
        edited = (seg.get("edited_text") or "").strip()
        words = seg.get("words", [])
        if edited or not words:
            text_val = edited or seg.get("text", "").strip()
            toks = text_val.split()
            if not toks:
                continue
            s0, s1 = float(seg["start_s"]), float(seg["end_s"])
            dur = max(0.2, s1 - s0) / len(toks)
            for i, tok in enumerate(toks):
                wt0 = s0 + i * dur
                wt1 = s0 + (i + 1) * dur
                ot0 = map_source_time_to_output(wt0, scenes) if scenes else wt0
                ot1 = map_source_time_to_output(wt1, scenes) if scenes else wt1
                if ot0 is not None and ot1 is not None:
                    mapped_words.append({"word": tok, "out_start_s": ot0, "out_end_s": ot1})
        else:
            for w in words:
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
    hl_hex = cfg.get("highlight_color_hex", "#F5B041")
    pr_hex = cfg.get("primary_color_hex", "#FFFFFF")

    for cue in cues:
        start_ms = int(round(cue["start_s"] * 1000))
        end_ms = int(round(cue["end_s"] * 1000))
        subs_plain.append(pysubs2.SSAEvent(start=start_ms, end=end_ms, text=cue["plain_text"].replace("\n", "\\N")))
        styled_txt = _highlight_keywords_ass(cue["plain_text"], keywords, hl_hex, pr_hex)
        subs_ass.append(pysubs2.SSAEvent(start=start_ms, end=end_ms, text=styled_txt))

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
