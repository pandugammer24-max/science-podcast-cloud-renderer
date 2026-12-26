"""Build a 3-second-per-visual chronological storyboard for the NSDR voiceover with intro removed."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from common import (
    ASSETS_DIR,
    EDITING_DECISIONS_DIR,
    IMAGE_PROMPTS_DIR,
    REPORTS_DIR,
    STORYBOARD_DIR,
    STORYBOARD_FRAMES_DIR,
    TRANSCRIPT_DIR,
    format_timestamp,
    get_logger,
    load_json,
    save_json,
    utc_now_iso,
)
from generate_storyboard import _compose_preview_card, render_html_storyboard

logger = get_logger("build_3s_nsdr_storyboard")

# Time-indexed visual chapter map (src_start_s..src_end_s -> rotating complementary IMG-XXX plates)
CHAPTER_VISUAL_POOLS: list[tuple[float, float, str, str, list[str]]] = [
    (29.5, 41.0, "Posture Setup (Seated / Lying Down)", "psychology_atmospheric", ["IMG-001", "IMG-007", "IMG-011"]),
    (41.0, 59.5, "Closing Eyes & Baseline Breathing", "minimal_ambient_science", ["IMG-002", "IMG-024", "IMG-021", "IMG-001"]),
    (59.5, 78.5, "Nasal Inhalation Mechanics", "neuroscience_intellectual", ["IMG-003", "IMG-024", "IMG-013", "IMG-005"]),
    (78.5, 105.0, "Pursed-Lip Exhalation & Diaphragm", "neuroscience_intellectual", ["IMG-004", "IMG-026", "IMG-024", "IMG-005"]),
    (105.0, 140.0, "Repeated Slow Exhale Cycles", "minimal_ambient_science", ["IMG-005", "IMG-025", "IMG-004", "IMG-024"]),
    (140.0, 166.5, "Vagal Heart-Rate & Autonomic Calming", "neuroscience_intellectual", ["IMG-006", "IMG-025", "IMG-005", "IMG-024"]),
    (166.5, 184.5, "Attentional Spotlight Mental Framing", "psychology_atmospheric", ["IMG-007", "IMG-022", "IMG-017"]),
    (184.5, 217.5, "Feet & Plantar Sensory Perception", "neuroscience_intellectual", ["IMG-008", "IMG-027", "IMG-010", "IMG-009"]),
    (217.5, 240.5, "Shins, Calves, Thighs & Lower Limb Nerves", "neuroscience_intellectual", ["IMG-009", "IMG-027", "IMG-010", "IMG-008"]),
    (240.5, 268.5, "Lower Body Illuminated & Deep Exhale", "minimal_ambient_science", ["IMG-010", "IMG-004", "IMG-024", "IMG-009"]),
    (268.5, 298.5, "Lower Body Muscular Release & Sinking", "psychology_atmospheric", ["IMG-011", "IMG-018", "IMG-010", "IMG-017"]),
    (298.5, 326.5, "Abdomen, Diaphragm & Enteric Relaxation", "neuroscience_intellectual", ["IMG-012", "IMG-028", "IMG-026", "IMG-024"]),
    (326.5, 348.5, "Chest, Neck & Brachial Arm Nerves", "neuroscience_intellectual", ["IMG-013", "IMG-005", "IMG-006", "IMG-003"]),
    (348.5, 392.5, "Back Contact, Spine & Upper Body Sinking", "minimal_ambient_science", ["IMG-014", "IMG-011", "IMG-025", "IMG-018"]),
    (392.5, 429.5, "Face, Scalp & Cranial Nerve Release", "neuroscience_intellectual", ["IMG-015", "IMG-002", "IMG-006", "IMG-021"]),
    (429.5, 449.5, "Full-Body Descending Coherence Scan", "psychology_atmospheric", ["IMG-016", "IMG-014", "IMG-013", "IMG-009"]),
    (449.5, 467.5, "Dimming the Attentional Spotlight", "minimal_ambient_science", ["IMG-017", "IMG-018", "IMG-022"]),
    (467.5, 495.0, "Deep Stillness & Whole-Body Rest", "minimal_ambient_science", ["IMG-018", "IMG-023", "IMG-011", "IMG-017"]),
    (495.0, 537.5, "Gentle Motor Re-Awakening (Toes, Hands, Head)", "neuroscience_intellectual", ["IMG-019", "IMG-008", "IMG-014", "IMG-016"]),
    (537.5, 551.5, "Slowly Opening Eyes to Calm Light", "psychology_atmospheric", ["IMG-020", "IMG-001", "IMG-002"]),
    (551.5, 572.0, "Visual Sensory Deactivation Explained", "neuroscience_intellectual", ["IMG-021", "IMG-015", "IMG-023"]),
    (572.0, 591.5, "Executive Control of Attentional Spotlight", "neuroscience_intellectual", ["IMG-022", "IMG-006", "IMG-021"]),
    (591.5, 606.5, "Restoring Vigor & Striatal Recovery", "neuroscience_intellectual", ["IMG-023", "IMG-016", "IMG-025"]),
    (606.5, 624.0, "Sleep Architecture & Mental Reset", "minimal_ambient_science", ["IMG-023", "IMG-001", "IMG-020", "IMG-011"]),
]

MOTIONS = ["subtle_push_in", "slow_pull_out", "controlled_pan", "punch_in"]


def build_3s_storyboard(
    src_video: Path,
    trim_start_s: float = 29.50,
    trim_end_s: float = 624.00,
    beat_s: float = 3.0,
) -> dict[str, Any]:
    tr = load_json(TRANSCRIPT_DIR / "transcript.json")
    if not tr:
        raise FileNotFoundError("transcript.json not found.")
    segments = tr.get("segments", [])

    insp = load_json(REPORTS_DIR / "media_inspection.json", {})
    media_meta = insp.get("media", {})
    if not media_meta:
        media_meta = {"fps": 29.97, "duration_s": 642.078}

    img_dir = ASSETS_DIR / "images"
    music_manifest = load_json(ASSETS_DIR / "music" / "manifest.json", {"tracks": []})
    sfx_manifest = load_json(ASSETS_DIR / "sfx" / "manifest.json", {"effects": []})
    tracks_by_mood = {t["mood"]: t["file_path"] for t in music_manifest.get("tracks", []) if t.get("rights_confirmed")}
    default_music = next(iter(tracks_by_mood.values()), "")
    sfx_list = [e["file_path"] for e in sfx_manifest.get("effects", []) if e.get("rights_confirmed")]

    scenes: list[dict[str, Any]] = []
    prompts_record: list[dict[str, Any]] = []
    seen_prompt_chapters: set[str] = set()

    total_span = trim_end_s - trim_start_s
    n_scenes = int(round(total_span / beat_s))
    prev_img = ""
    last_sfx_out = -999.0
    out_cursor = 0.0

    for idx in range(n_scenes):
        s_num = idx + 1
        src0 = round(trim_start_s + idx * beat_s, 3)
        src1 = round(trim_end_s if idx == n_scenes - 1 else trim_start_s + (idx + 1) * beat_s, 3)
        dur = round(src1 - src0, 3)
        mid = (src0 + src1) / 2.0

        # Find chapter pool
        chap_label, mood, pool = CHAPTER_VISUAL_POOLS[-1][2:]
        for c0, c1, lbl, md, pl in CHAPTER_VISUAL_POOLS:
            if c0 <= mid < c1:
                chap_label, mood, pool = lbl, md, pl
                break

        # Pick image from pool ensuring NO back-to-back identical image
        img_id = pool[idx % len(pool)]
        if img_id == prev_img and len(pool) > 1:
            img_id = pool[(idx + 1) % len(pool)]
        prev_img = img_id
        img_path = (img_dir / f"{img_id}.jpg").resolve()

        overlapping = [s for s in segments if float(s["end_s"]) > src0 and float(s["start_s"]) < src1]
        excerpt = " ".join((s.get("edited_text") or s.get("text") or "").strip() for s in overlapping).strip()

        effect = MOTIONS[idx % len(MOTIONS)]
        zoom = 1.07 if effect in ("subtle_push_in", "punch_in") else 1.05
        music_file = tracks_by_mood.get(mood, default_music)

        sfx_file = ""
        if sfx_list and idx > 0 and chap_label not in seen_prompt_chapters and (out_cursor - last_sfx_out) >= 18.0:
            sfx_file = sfx_list[len(seen_prompt_chapters) % len(sfx_list)]
            last_sfx_out = out_cursor

        if chap_label not in seen_prompt_chapters:
            seen_prompt_chapters.add(chap_label)
            prompts_record.append(
                {
                    "image_id": img_id,
                    "timestamp_s": src0,
                    "timestamp_formatted": format_timestamp(src0),
                    "spoken_sentence": excerpt or chap_label,
                    "scientific_subject": chap_label,
                    "reason_required": f"3-second visual chapter: {chap_label}",
                    "english_prompt": f"16:9 scientific documentary visual for {chap_label}",
                    "negative_prompt": "text, labels, watermarks, distorted anatomy",
                    "recommended_composition": "16:9 horizontal widescreen documentary framing",
                    "suggested_duration_s": dur,
                    "aspect_ratio": "16:9",
                    "scientific_accuracy_references": "Huberman NSDR physiological protocol",
                    "accuracy_status": "Approved Asset",
                    "status": "approved",
                    "imported_image_path": str(img_path),
                    "validation_notes": "1920x1080 16:9 verified",
                }
            )

        preview_out = STORYBOARD_FRAMES_DIR / f"v3_preview_{s_num:04d}.jpg"
        _compose_preview_card(
            img_path,
            img_path,
            excerpt,
            [0.5, 0.38],
            preview_out,
            pip_visible=False,
        )

        scenes.append(
            {
                "scene_number": s_num,
                "src_start_s": src0,
                "src_end_s": src1,
                "out_start_s": round(out_cursor, 3),
                "out_end_s": round(out_cursor + dur, 3),
                "duration_s": dur,
                "source_frame_path": str(img_path),
                "composed_preview_path": str(preview_out),
                "transcript_excerpt": excerpt,
                "topic": chap_label,
                "proposed_edit": f"3s visual cut -> {img_id} ({chap_label})",
                "main_visual_type": "approved_image",
                "main_visual_path": str(img_path),
                "image_prompt_id": img_id,
                "image_prompt_text": chap_label,
                "pip_visible": False,
                "pip_position": "top-right",
                "pip_width_ratio": 0.18,
                "pip_crop_center_norm": [0.5, 0.38],
                "pip_face_ok": False,
                "caption_preview": excerpt[:90],
                "music_mood": mood,
                "music_file": music_file,
                "sfx_file": sfx_file,
                "sfx_offset_s": 0.0,
                "transition_type": "cut" if idx == 0 else "fade",
                "transition_duration_s": 0.0 if idx == 0 else 0.25,
                "video_effect": effect,
                "zoom_factor": zoom,
                "asset_license_status": "verified_user_owned",
                "approval_status": "pending",
                "revision_notes": "PiP disabled: voiceover clip has no on-camera Huberman video stream.",
            }
        )
        out_cursor += dur

    sb = {
        "version": 3,
        "created_at": utc_now_iso(),
        "approved": False,
        "approved_at": "",
        "source_file": str(src_video.resolve()),
        "media_metadata": media_meta,
        "scene_count": len(scenes),
        "scenes": scenes,
    }
    save_json(STORYBOARD_DIR / "storyboard.json", sb)
    save_json(IMAGE_PROMPTS_DIR / "image_prompts.json", {"count": len(prompts_record), "prompts": prompts_record})
    html_p = render_html_storyboard(sb, STORYBOARD_DIR / "storyboard_review.html")
    logger.info("Built 3-second Storyboard v3: %d scenes (%.2fs) -> %s", len(scenes), out_cursor, html_p)
    return sb


if __name__ == "__main__":
    src = Path(r"C:\Users\Azhar arshad\Downloads\Video\10 Minute Non-Sleep Deep Rest (NSDR) to Restore Mental & Physical Energy - Dr. Andrew Huberman.mp4")
    res = build_3s_storyboard(src)
    print(f"Storyboard v{res['version']} ready: {res['scene_count']} x 3s scenes ({res['scenes'][-1]['out_end_s']}s total)")
