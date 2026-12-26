"""Analyze transcript & audio silences for topic shifts, pauses, repetitions, scientific concepts, and pacing."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

from common import (
    EDITING_DECISIONS_DIR,
    TRANSCRIPT_DIR,
    find_binary,
    get_logger,
    load_editing_settings,
    load_json,
    run_subprocess,
    save_json,
)

logger = get_logger("analyze_transcript")

TOPIC_TAXONOMY: dict[str, dict[str, Any]] = {
    "neuroscience": {
        "keywords": [
            "neuron", "neurons", "synapse", "synapses", "prefrontal cortex",
            "hippocampus", "amygdala", "neural", "brain", "plasticity",
            "neuroplasticity", "axon", "dendrite", "cortex", "circuit",
        ],
        "music_mood": "neuroscience_intellectual",
        "subject_label": "Neuroscience & Neural Circuitry",
    },
    "dopamine": {
        "keywords": [
            "dopamine", "reward", "motivation", "striatum", "nucleus accumbens",
            "ventral tegmental", "vta", "baseline", "craving", "pleasure",
        ],
        "music_mood": "neuroscience_intellectual",
        "subject_label": "Dopamine & Reward Pathways",
    },
    "sleep": {
        "keywords": [
            "sleep", "circadian", "melatonin", "adenosine", "rem", "deep sleep",
            "suprachiasmatic", "scn", "nsdr", "waking", "morning sunlight",
        ],
        "music_mood": "minimal_ambient_science",
        "subject_label": "Sleep Architecture & Circadian Biology",
    },
    "hormones": {
        "keywords": [
            "cortisol", "hormone", "hormones", "endocrine", "testosterone",
            "estrogen", "pituitary", "adrenal", "thyroid", "epinephrine",
            "adrenaline", "norepinephrine",
        ],
        "music_mood": "minimal_ambient_science",
        "subject_label": "Endocrine & Hormonal Regulation",
    },
    "vision": {
        "keywords": [
            "vision", "eye", "eyes", "retina", "optic nerve", "photoreceptor",
            "ganglion", "visual cortex", "panoramic", "fovea", "light",
        ],
        "music_mood": "neuroscience_intellectual",
        "subject_label": "Visual System & Photobiology",
    },
    "learning_memory": {
        "keywords": [
            "learning", "memory", "focus", "attention", "acetylcholine",
            "glutamate", "long-term potentiation", "ltp", "encoding", "recall",
        ],
        "music_mood": "psychology_atmospheric",
        "subject_label": "Learning, Focus & Synaptic Plasticity",
    },
    "psychology_stress": {
        "keywords": [
            "stress", "anxiety", "autonomic", "sympathetic", "parasympathetic",
            "vagus", "physiological sigh", "emotion", "trauma", "mindset",
        ],
        "music_mood": "emotional_underscore",
        "subject_label": "Psychology & Autonomic Nervous System",
    },
}


def detect_silences_ffmpeg(media_path: Path, min_silence_s: float = 0.85, noise_db: str = "-35dB") -> list[dict[str, float]]:
    """Use FFmpeg silencedetect to find actual pauses in the original audio."""
    ffmpeg = find_binary("ffmpeg")
    cmd = [
        ffmpeg,
        "-i",
        str(media_path),
        "-af",
        f"silencedetect=noise={noise_db}:d={min_silence_s}",
        "-f",
        "null",
        "-",
    ]
    proc = run_subprocess(cmd, check=False)
    silences: list[dict[str, float]] = []
    cur_start: float | None = None
    for line in proc.stderr.splitlines():
        m_start = re.search(r"silence_start:\s*([0-9.]+)", line)
        m_end = re.search(r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)", line)
        if m_start:
            cur_start = float(m_start.group(1))
        elif m_end and cur_start is not None:
            silences.append(
                {
                    "start_s": round(cur_start, 3),
                    "end_s": round(float(m_end.group(1)), 3),
                    "duration_s": round(float(m_end.group(2)), 3),
                }
            )
            cur_start = None
    return silences


def classify_segment_topic(text: str) -> tuple[str, list[str], str, str]:
    lower = text.lower()
    best_topic = "general_science"
    best_hits: list[str] = []
    best_mood = "minimal_ambient_science"
    best_label = "Science & Documentary Explanation"

    for topic, info in TOPIC_TAXONOMY.items():
        hits = [kw for kw in info["keywords"] if re.search(r"\b" + re.escape(kw) + r"\b", lower)]
        if len(hits) > len(best_hits):
            best_hits = hits
            best_topic = topic
            best_mood = info["music_mood"]
            best_label = info["subject_label"]

    return best_topic, best_hits, best_mood, best_label


def detect_repetitions(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Detect accidental immediate word/phrase stutters or duplicate consecutive segments."""
    flags: list[dict[str, Any]] = []
    prev_norm = ""
    for seg in segments:
        txt = (seg.get("edited_text") or seg.get("text") or "").strip()
        norm = re.sub(r"[^a-z0-9\s]", "", txt.lower()).strip()
        # Immediate repeated word like "the the" or "and and"
        m = re.search(r"\b(\w+)\s+\1\b", norm)
        if m:
            flags.append(
                {
                    "segment_index": seg["segment_index"],
                    "start_s": seg["start_s"],
                    "type": "word_stutter",
                    "detail": f"Repeated word '{m.group(1)}'",
                }
            )
        if prev_norm and norm and norm == prev_norm:
            flags.append(
                {
                    "segment_index": seg["segment_index"],
                    "start_s": seg["start_s"],
                    "type": "duplicate_phrase",
                    "detail": "Consecutive identical phrase",
                }
            )
        prev_norm = norm
    return flags


def analyze_project_transcript(
    media_path: Path,
    transcript_path: Path = TRANSCRIPT_DIR / "transcript.json",
    out_path: Path = EDITING_DECISIONS_DIR / "analysis.json",
) -> dict[str, Any]:
    settings = load_editing_settings()
    min_silence = float(settings.get("editing", {}).get("min_silence_cut_s", 0.85))

    transcript = load_json(transcript_path)
    if not transcript:
        raise FileNotFoundError(f"Transcript not found at {transcript_path}. Run transcribe.py first.")

    segments = transcript.get("segments", [])
    silences = detect_silences_ffmpeg(media_path, min_silence_s=min_silence) if media_path.exists() else []
    repetitions = detect_repetitions(segments)

    analyzed_segments: list[dict[str, Any]] = []
    topic_changes: list[dict[str, Any]] = []
    visual_opportunities: list[dict[str, Any]] = []
    important_statements: list[dict[str, Any]] = []
    prev_topic = None

    for seg in segments:
        txt = (seg.get("edited_text") or seg.get("text") or "").strip()
        topic, hits, mood, label = classify_segment_topic(txt)
        is_important = bool(hits) or any(
            cue in txt.lower()
            for cue in ("key takeaway", "remember", "importantly", "protocol", "mechanism", "research shows", "study")
        )
        needs_visual = len(hits) >= 1 and (seg["end_s"] - seg["start_s"]) >= 2.5

        entry = {
            **seg,
            "active_text": txt,
            "topic": topic,
            "subject_label": label,
            "matched_concepts": hits,
            "recommended_music_mood": mood,
            "is_important_statement": is_important,
            "visual_opportunity": needs_visual,
        }
        analyzed_segments.append(entry)

        if topic != prev_topic:
            topic_changes.append(
                {
                    "timestamp_s": seg["start_s"],
                    "from_topic": prev_topic,
                    "to_topic": topic,
                    "subject_label": label,
                    "music_mood": mood,
                }
            )
            prev_topic = topic

        if is_important:
            important_statements.append(
                {
                    "segment_index": seg["segment_index"],
                    "start_s": seg["start_s"],
                    "end_s": seg["end_s"],
                    "text": txt,
                    "concepts": hits,
                }
            )

        if needs_visual:
            visual_opportunities.append(
                {
                    "segment_index": seg["segment_index"],
                    "timestamp_s": seg["start_s"],
                    "duration_s": round(max(4.0, seg["end_s"] - seg["start_s"]), 2),
                    "spoken_sentence": txt,
                    "topic": topic,
                    "subject_label": label,
                    "concepts": hits,
                }
            )

    analysis = {
        "source_file": str(media_path),
        "segment_count": len(analyzed_segments),
        "silences": silences,
        "repetitions": repetitions,
        "topic_changes": topic_changes,
        "important_statements": important_statements,
        "visual_opportunities": visual_opportunities,
        "low_confidence_segments": [s for s in analyzed_segments if s.get("low_confidence")],
        "segments": analyzed_segments,
    }
    save_json(out_path, analysis)
    logger.info(
        "Analysis complete: %d segments, %d silences, %d topic shifts, %d visual opportunities",
        len(analyzed_segments),
        len(silences),
        len(topic_changes),
        len(visual_opportunities),
    )
    return analysis


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze podcast transcript and silence gaps.")
    parser.add_argument("media_path", type=Path)
    parser.add_argument("--transcript", type=Path, default=TRANSCRIPT_DIR / "transcript.json")
    parser.add_argument("--out", type=Path, default=EDITING_DECISIONS_DIR / "analysis.json")
    args = parser.parse_args()

    res = analyze_project_transcript(args.media_path, args.transcript, args.out)
    print(
        f"Analyzed {res['segment_count']} segments | "
        f"{len(res['silences'])} pauses | "
        f"{len(res['visual_opportunities'])} scientific visual opportunities -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
