"""Automatic speech transcription with word-level timestamps using faster-whisper."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from faster_whisper import WhisperModel

from common import (
    TRANSCRIPT_DIR,
    find_binary,
    get_logger,
    load_caption_settings,
    run_subprocess,
    save_json,
)

logger = get_logger("transcribe")


def extract_speech_wav(media_path: Path, wav_out: Path) -> Path:
    """Extract 16kHz mono PCM WAV for accurate Whisper transcription."""
    ffmpeg = find_binary("ffmpeg")
    wav_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(media_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(wav_out),
    ]
    run_subprocess(cmd)
    return wav_out


def transcribe_media(
    media_path: Path,
    model_size: str = "base",
    device: str = "cpu",
    compute_type: str = "int8",
    language: str = "en",
    out_path: Path = TRANSCRIPT_DIR / "transcript.json",
) -> dict[str, Any]:
    """
    Transcribe podcast audio faithfully with word-level timestamps.
    Flags low-confidence segments for manual review without inventing words.
    """
    media_path = Path(media_path).resolve()
    if not media_path.exists():
        raise FileNotFoundError(f"Media file not found: {media_path}")

    caption_cfg = load_caption_settings()
    low_conf_thresh = float(caption_cfg.get("low_confidence_threshold", 0.65))

    temp_wav = TRANSCRIPT_DIR / "_speech_16k.wav"
    extract_speech_wav(media_path, temp_wav)

    logger.info("Loading faster-whisper model=%s device=%s compute_type=%s", model_size, device, compute_type)
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments_iter, info = model.transcribe(
        str(temp_wav),
        language=language,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
    )

    segments: list[dict[str, Any]] = []
    for idx, seg in enumerate(segments_iter, start=1):
        words = []
        probs = []
        if seg.words:
            for w in seg.words:
                prob = float(getattr(w, "probability", 1.0) or 1.0)
                probs.append(prob)
                words.append(
                    {
                        "word": w.word,
                        "start": round(float(w.start), 3),
                        "end": round(float(w.end), 3),
                        "probability": round(prob, 4),
                    }
                )
        avg_conf = sum(probs) / len(probs) if probs else float(getattr(seg, "avg_logprob", -0.2) + 1.0)
        avg_conf = max(0.0, min(1.0, avg_conf))
        segments.append(
            {
                "segment_index": idx,
                "start_s": round(float(seg.start), 3),
                "end_s": round(float(seg.end), 3),
                "text": seg.text.strip(),
                "edited_text": "",
                "confidence": round(avg_conf, 4),
                "low_confidence": avg_conf < low_conf_thresh,
                "words": words,
            }
        )

    if temp_wav.exists():
        temp_wav.unlink(missing_ok=True)

    payload = {
        "source_file": str(media_path),
        "language": getattr(info, "language", language),
        "language_probability": round(float(getattr(info, "language_probability", 1.0)), 4),
        "model_size": model_size,
        "segment_count": len(segments),
        "low_confidence_count": sum(1 for s in segments if s["low_confidence"]),
        "segments": segments,
    }
    save_json(out_path, payload)
    logger.info(
        "Transcription complete: %d segments (%d flagged low-confidence)",
        payload["segment_count"],
        payload["low_confidence_count"],
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Transcribe podcast audio with word-level timestamps.")
    parser.add_argument("media_path", type=Path, help="Path to source podcast video or audio")
    parser.add_argument("--model", default="base", help="Whisper model size (tiny, base, small, medium, large-v3)")
    parser.add_argument("--language", default="en")
    parser.add_argument("--out", type=Path, default=TRANSCRIPT_DIR / "transcript.json")
    args = parser.parse_args()

    res = transcribe_media(args.media_path, model_size=args.model, language=args.language, out_path=args.out)
    print(f"Transcribed {res['segment_count']} segments -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
