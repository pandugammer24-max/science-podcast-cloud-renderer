"""Inspect media metadata via FFprobe and verify Dr. Huberman speaker face visibility via OpenCV."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2

from common import REPORTS_DIR, find_binary, get_logger, run_subprocess, save_json

logger = get_logger("inspect_media")

SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
SUPPORTED_AUDIO_EXTS = {".wav", ".mp3", ".aac", ".m4a", ".flac"}
SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def _parse_fps(rate_str: str) -> float:
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        d = float(den)
        return round(float(num) / d, 4) if d != 0 else 0.0
    return round(float(rate_str), 4)


def probe_media(file_path: Path) -> dict[str, Any]:
    """Run ffprobe and extract full stream, codec, fps, resolution, and audio metadata."""
    file_path = Path(file_path).resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"Media file does not exist: {file_path}")

    ffprobe = find_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(file_path),
    ]
    proc = run_subprocess(cmd)
    raw = json.loads(proc.stdout)

    fmt = raw.get("format", {})
    streams = raw.get("streams", [])
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]

    v0 = video_streams[0] if video_streams else {}
    a0 = audio_streams[0] if audio_streams else {}

    width = int(v0.get("width", 0) or 0)
    height = int(v0.get("height", 0) or 0)
    fps = _parse_fps(v0.get("avg_frame_rate") or v0.get("r_frame_rate") or "0/1")
    duration_s = float(fmt.get("duration") or v0.get("duration") or a0.get("duration") or 0.0)

    if width > 0 and height > 0:
        g = math.gcd(width, height)
        aspect_ratio = f"{width // g}:{height // g}"
    else:
        aspect_ratio = "audio-only"

    return {
        "file_path": str(file_path),
        "file_name": file_path.name,
        "file_size_bytes": file_path.stat().st_size,
        "format_name": fmt.get("format_name", ""),
        "duration_s": round(duration_s, 3),
        "bit_rate": int(fmt.get("bit_rate", 0) or 0),
        "width": width,
        "height": height,
        "fps": fps,
        "aspect_ratio": aspect_ratio,
        "video_codec": v0.get("codec_name", ""),
        "audio_codec": a0.get("codec_name", ""),
        "audio_sample_rate": int(a0.get("sample_rate", 0) or 0),
        "audio_channels": int(a0.get("channels", 0) or 0),
        "video_stream_count": len(video_streams),
        "audio_stream_count": len(audio_streams),
    }


def analyze_speaker_face_visibility(
    video_path: Path,
    sample_interval_s: float = 5.0,
    max_samples: int = 30,
) -> dict[str, Any]:
    """
    Sample frames from the original podcast footage and detect speaker face positions
    so the circular Dr. Huberman overlay preserves natural proportions and centers cleanly.
    Flags visibility gaps for storyboard review without ever fabricating footage.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"face_detected_ratio": 0.0, "samples": [], "warnings": ["Unable to open video with OpenCV."]}

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration_s = frame_count / fps if fps > 0 else 0.0

    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    face_cascade = None
    if cascade_cls is not None and hasattr(cv2, "data"):
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if cascade_path.exists():
            face_cascade = cascade_cls(str(cascade_path))

    step_s = max(sample_interval_s, duration_s / max_samples) if duration_s > 0 else sample_interval_s
    t = 0.0
    samples: list[dict[str, Any]] = []
    detected_centers_x: list[float] = []
    detected_centers_y: list[float] = []
    warnings: list[str] = []

    while t < max(duration_s, 0.1) and len(samples) < max_samples:
        frame_idx = min(max(0, int(t * fps)), max(0, frame_count - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            t += step_s
            continue

        faces = []
        if face_cascade is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
        else:
            # Fallback for OpenCV builds without CascadeClassifier: YCrCb skin-region contour detection
            ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
            mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            min_area = max(400, int(width * height * 0.004))
            for cnt in contours:
                if cv2.contourArea(cnt) >= min_area:
                    bx, by, bw, bh = cv2.boundingRect(cnt)
                    if 0.5 <= (bw / max(1, bh)) <= 1.6:
                        faces.append((bx, by, bw, bh))
        if len(faces) > 0:
            # Pick largest detected face (primary speaker)
            x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
            cx = (x + w / 2.0) / max(1, width)
            cy = (y + h / 2.0) / max(1, height)
            detected_centers_x.append(cx)
            detected_centers_y.append(cy)
            samples.append(
                {
                    "timestamp_s": round(t, 2),
                    "face_detected": True,
                    "center_norm": [round(cx, 4), round(cy, 4)],
                    "bbox_norm": [
                        round(x / max(1, width), 4),
                        round(y / max(1, height), 4),
                        round(w / max(1, width), 4),
                        round(h / max(1, height), 4),
                    ],
                }
            )
        else:
            samples.append({"timestamp_s": round(t, 2), "face_detected": False})
        t += step_s

    cap.release()
    ratio = len(detected_centers_x) / len(samples) if samples else 0.0
    if ratio < 0.5:
        warnings.append(
            "Speaker face detected in fewer than 50% of sampled frames; verify speaker framing in storyboard review."
        )

    median_cx = sorted(detected_centers_x)[len(detected_centers_x) // 2] if detected_centers_x else 0.5
    median_cy = sorted(detected_centers_y)[len(detected_centers_y) // 2] if detected_centers_y else 0.38

    return {
        "samples_checked": len(samples),
        "face_detected_ratio": round(ratio, 3),
        "recommended_crop_center_norm": [round(median_cx, 4), round(median_cy, 4)],
        "warnings": warnings,
        "samples": samples,
    }


def inspect_and_save(video_path: Path, output_path: Path | None = None, check_faces: bool = True) -> dict[str, Any]:
    meta = probe_media(video_path)
    face_info = analyze_speaker_face_visibility(video_path) if check_faces and meta["video_stream_count"] > 0 else {}
    report = {
        "media": meta,
        "speaker_analysis": face_info,
    }
    dest = output_path or (REPORTS_DIR / "media_inspection.json")
    save_json(dest, report)
    logger.info(
        "Inspected %s: %sx%s @ %.3ffps, %.2fs, video=%s, audio=%s (%sHz)",
        meta["file_name"],
        meta["width"],
        meta["height"],
        meta["fps"],
        meta["duration_s"],
        meta["video_codec"],
        meta["audio_codec"],
        meta["audio_sample_rate"],
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect podcast media metadata and speaker visibility.")
    parser.add_argument("media_path", type=Path, help="Path to source video or audio file")
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / "media_inspection.json", help="Output JSON path")
    parser.add_argument("--no-face", action="store_true", help="Skip OpenCV face visibility sampling")
    args = parser.parse_args()

    report = inspect_and_save(args.media_path, args.out, check_faces=not args.no_face)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
