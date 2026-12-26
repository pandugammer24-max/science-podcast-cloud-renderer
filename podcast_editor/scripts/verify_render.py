"""Automated QA verification of final exported MP4 using FFprobe, blackdetect, loudness, and PiP/caption geometry."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Optional

from common import EDITING_DECISIONS_DIR, OUTPUT_DIR, REPORTS_DIR, find_binary, get_logger, load_caption_settings, load_json, run_subprocess, save_json
from generate_captions import compute_caption_safe_box
from inspect_media import probe_media

logger = get_logger("verify_render")


def detect_black_frames(video_path: Path, min_black_dur_s: float = 0.5) -> list[dict[str, float]]:
    ffmpeg = find_binary("ffmpeg")
    cmd = [
        ffmpeg,
        "-i",
        str(video_path),
        "-vf",
        f"blackdetect=d={min_black_dur_s}:pix_th=0.05",
        "-an",
        "-f",
        "null",
        "-",
    ]
    proc = run_subprocess(cmd, check=False)
    blacks: list[dict[str, float]] = []
    for line in proc.stderr.splitlines():
        m = re.search(r"black_start:([0-9.]+)\s+black_end:([0-9.]+)\s+black_duration:([0-9.]+)", line)
        if m:
            blacks.append(
                {
                    "start_s": float(m.group(1)),
                    "end_s": float(m.group(2)),
                    "duration_s": float(m.group(3)),
                }
            )
    return blacks


def measure_audio_loudness(video_path: Path) -> dict[str, float]:
    ffmpeg = find_binary("ffmpeg")
    cmd = [
        ffmpeg,
        "-i",
        str(video_path),
        "-af",
        "ebur128=peak=true",
        "-vn",
        "-f",
        "null",
        "-",
    ]
    proc = run_subprocess(cmd, check=False)
    integrated = -99.0
    true_peak = -99.0
    m_i = re.findall(r"I:\s*(-?[0-9.]+)\s*LUFS", proc.stderr)
    m_tp = re.findall(r"Peak:\s*(-?[0-9.]+)\s*dBFS", proc.stderr)
    if m_i:
        integrated = float(m_i[-1])
    if m_tp:
        true_peak = float(m_tp[-1])
    return {"integrated_lufs": integrated, "true_peak_dbfs": true_peak}


def check_pip_caption_non_overlap(timeline: dict[str, Any], margin_v: int, font_size: int) -> dict[str, Any]:
    out_spec = timeline.get("output_spec", {"width": 1920, "height": 1080})
    pip_spec = timeline.get("pip_spec", {"position": "top-right", "width_ratio": 0.18})
    W = int(out_spec.get("width", 1920))
    H = int(out_spec.get("height", 1080))
    px1, py1, px2, py2 = compute_caption_safe_box(
        W,
        H,
        pip_spec.get("position", "top-right"),
        float(pip_spec.get("width_ratio", 0.18)),
    )
    # Bottom-center caption box occupies bottom strip [H - margin_v - 2.4*font_size, H - margin_v]
    cap_top = int(H - margin_v - 2.4 * font_size)
    cap_bottom = int(H - margin_v)
    cap_left = int(W * 0.12)
    cap_right = int(W * 0.88)

    horiz_overlap = not (cap_right <= px1 or cap_left >= px2)
    vert_overlap = not (cap_bottom <= py1 or cap_top >= py2)
    overlaps = horiz_overlap and vert_overlap
    return {
        "overlaps": overlaps,
        "pip_box": [px1, py1, px2, py2],
        "caption_box": [cap_left, cap_top, cap_right, cap_bottom],
    }


def verify_final_video(
    video_path: Optional[Path] = None,
    timeline_path: Optional[Path] = None,
    out_report: Optional[Path] = None,
) -> dict[str, Any]:
    video_path = Path(video_path or (OUTPUT_DIR / "final_podcast_documentary.mp4")).resolve()
    timeline_path = timeline_path or (EDITING_DECISIONS_DIR / "timeline.json")
    out_report = out_report or (REPORTS_DIR / "qa_report.json")
    failures: list[str] = []

    if not video_path.exists():
        raise FileNotFoundError(f"Exported MP4 not found: {video_path}")

    meta = probe_media(video_path)
    timeline = load_json(timeline_path, {})
    out_spec = timeline.get("output_spec", {})
    expected_w = int(out_spec.get("width", 1920))
    expected_h = int(out_spec.get("height", 1080))
    expected_dur = float(timeline.get("total_duration_s", meta["duration_s"]))

    if meta["video_stream_count"] < 1:
        failures.append("Missing video stream in exported MP4.")
    if meta["audio_stream_count"] < 1:
        failures.append("Missing audio stream in exported MP4.")
    if meta["width"] != expected_w or meta["height"] != expected_h:
        failures.append(f"Resolution mismatch: got {meta['width']}x{meta['height']}, expected {expected_w}x{expected_h}.")
    if meta["aspect_ratio"] != "16:9":
        failures.append(f"Aspect ratio mismatch: got {meta['aspect_ratio']}, expected 16:9.")
    if meta["video_codec"] != "h264":
        failures.append(f"Video codec mismatch: got {meta['video_codec']}, expected h264.")
    if meta["audio_codec"] != "aac":
        failures.append(f"Audio codec mismatch: got {meta['audio_codec']}, expected aac.")
    if abs(meta["duration_s"] - expected_dur) > 2.5:
        failures.append(f"Duration mismatch: got {meta['duration_s']:.2f}s, expected {expected_dur:.2f}s.")

    blacks = [
        b
        for b in detect_black_frames(video_path, min_black_dur_s=0.05)
        if b["start_s"] >= 0.4 and b["end_s"] <= max(0.5, expected_dur - 0.6)
    ]
    if blacks:
        failures.append(f"Detected {len(blacks)} unintended black-frame interval(s).")

    loudness = measure_audio_loudness(video_path)
    if loudness["integrated_lufs"] <= -50.0:
        failures.append(f"Audio appears silent or near-silent ({loudness['integrated_lufs']} LUFS).")

    cap_cfg = load_caption_settings()
    scale = expected_h / 1080.0
    margin_v = int(round(int(cap_cfg.get("margin_v_1080p", 70)) * scale))
    font_size = int(round(int(cap_cfg.get("font_size_1080p", 54)) * scale))
    geom = check_pip_caption_non_overlap(timeline, margin_v, font_size) if timeline else {"overlaps": False}
    if geom.get("overlaps"):
        failures.append("Geometric overlap detected between Dr. Huberman circular PiP and caption safe box.")

    report = {
        "passed": len(failures) == 0,
        "failures": failures,
        "media": meta,
        "black_frame_intervals": blacks,
        "loudness": loudness,
        "pip_caption_geometry": geom,
    }
    save_json(out_report, report)
    if failures:
        logger.error("QA verification FAILED: %s", failures)
    else:
        logger.info("QA verification PASSED: %s (%sx%s, %.2fs, %.1f LUFS)", video_path.name, meta["width"], meta["height"], meta["duration_s"], loudness["integrated_lufs"])
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify final rendered MP4 quality and sync.")
    parser.add_argument("video_path", nargs="?", type=Path, default=OUTPUT_DIR / "final_podcast_documentary.mp4")
    parser.add_argument("--timeline", type=Path, default=EDITING_DECISIONS_DIR / "timeline.json")
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / "qa_report.json")
    args = parser.parse_args()

    rep = verify_final_video(args.video_path, args.timeline, args.out)
    print(json.dumps(rep, indent=2))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
