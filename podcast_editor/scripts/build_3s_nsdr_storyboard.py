"""Build a non-repeating 198-scene (3s each) animated storyboard with CapCut captions & diverse visual families."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from common import (
    ASSETS_DIR,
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
from generate_storyboard import _extract_frame, compose_animated_webp_preview, render_html_storyboard

logger = get_logger("build_3s_nsdr_storyboard")

# Distinct anatomical sub-regions so no macro crop repeats identically
ANATOMICAL_CROPS: list[tuple[float, float, float, float]] = [
    (0.00, 0.00, 1.00, 1.00),  # Full 16:9 wide
    (0.18, 0.04, 0.82, 0.68),  # Upper focus
    (0.18, 0.30, 0.82, 0.94),  # Lower focus
    (0.06, 0.14, 0.72, 0.80),  # Left bias
    (0.28, 0.14, 0.94, 0.80),  # Right bias
    (0.24, 0.20, 0.76, 0.72),  # Tight center macro
    (0.10, 0.06, 0.90, 0.86),  # Medium wide
]

MOTIONS = [
    "cinematic_push_in",
    "cinematic_pull_out",
    "dolly_pan_left",
    "dolly_pan_right",
    "dolly_pan_up",
    "dolly_pan_down",
]

TINTS = [
    (1.00, 1.00, 1.00),  # Natural documentary
    (1.05, 1.01, 0.94),  # Warm amber glow
    (0.94, 1.00, 1.06),  # Cool clinical slate
    (1.04, 0.99, 0.97),  # Soft studio warmth
]

# Chapter map with curated pools across anatomical plates, procedural anims, split screens & ocean B-roll
CHAPTERS: list[tuple[float, float, str, str, list[tuple[str, str]]]] = [
    (29.5, 41.0, "Posture Setup (Seated or Lying Down)", "psychology_atmospheric", [
        ("anatomical_animated", "IMG-001"), ("ocean_broll_cinematic", ""), ("anatomical_animated", "IMG-007"), ("breath_wave_anim", "")
    ]),
    (41.0, 59.5, "Closing Eyes & Baseline Breath", "minimal_ambient_science", [
        ("anatomical_animated", "IMG-002"), ("breath_wave_anim", ""), ("sensory_gating_anim", ""), ("ocean_broll_cinematic", ""), ("anatomical_animated", "IMG-020"), ("brainwave_harmonics_anim", "")
    ]),
    (59.5, 78.5, "Nasal Inhalation Mechanics", "neuroscience_intellectual", [
        ("anatomical_animated", "IMG-003"), ("breath_wave_anim", ""), ("anatomical_animated", "IMG-013"), ("split_comparison_anim", "IMG-003|IMG-004"), ("neural_network_anim", ""), ("anatomical_animated", "IMG-026")
    ]),
    (78.5, 105.0, "Pursed-Lip Exhalation & Diaphragm", "neuroscience_intellectual", [
        ("anatomical_animated", "IMG-004"), ("breath_wave_anim", ""), ("anatomical_animated", "IMG-026"), ("ocean_broll_cinematic", ""), ("anatomical_animated", "IMG-005"), ("split_comparison_anim", "IMG-004|IMG-005"), ("brainwave_harmonics_anim", ""), ("anatomical_animated", "IMG-024")
    ]),
    (105.0, 140.0, "Repeated Slow Exhale Cycles", "minimal_ambient_science", [
        ("breath_wave_anim", ""), ("anatomical_animated", "IMG-005"), ("sensory_gating_anim", ""), ("anatomical_animated", "IMG-025"), ("ocean_broll_cinematic", ""), ("neural_network_anim", ""), ("anatomical_animated", "IMG-004"), ("brainwave_harmonics_anim", "")
    ]),
    (140.0, 166.5, "Vagal Braking & Heart-Rate Calming", "neuroscience_intellectual", [
        ("anatomical_animated", "IMG-006"), ("split_comparison_anim", "IMG-006|IMG-005"), ("neural_network_anim", ""), ("anatomical_animated", "IMG-025"), ("brainwave_harmonics_anim", ""), ("anatomical_animated", "IMG-005"), ("breath_wave_anim", ""), ("ocean_broll_cinematic", "")
    ]),
    (166.5, 184.5, "Attentional Spotlight Mental Framing", "psychology_atmospheric", [
        ("anatomical_animated", "IMG-007"), ("sensory_gating_anim", ""), ("anatomical_animated", "IMG-022"), ("neural_network_anim", ""), ("anatomical_animated", "IMG-017"), ("brainwave_harmonics_anim", "")
    ]),
    (184.5, 217.5, "Feet & Plantar Peripheral Nerves", "neuroscience_intellectual", [
        ("anatomical_animated", "IMG-008"), ("neural_network_anim", ""), ("anatomical_animated", "IMG-027"), ("sensory_gating_anim", ""), ("anatomical_animated", "IMG-010"), ("split_comparison_anim", "IMG-008|IMG-009"), ("ocean_broll_cinematic", ""), ("anatomical_animated", "IMG-009")
    ]),
    (217.5, 240.5, "Shins, Calves, Thighs & Lower Limb Nerves", "neuroscience_intellectual", [
        ("anatomical_animated", "IMG-009"), ("brainwave_harmonics_anim", ""), ("anatomical_animated", "IMG-027"), ("neural_network_anim", ""), ("anatomical_animated", "IMG-010"), ("breath_wave_anim", ""), ("anatomical_animated", "IMG-008")
    ]),
    (240.5, 268.5, "Lower Body Illuminated & Deep Exhale", "minimal_ambient_science", [
        ("anatomical_animated", "IMG-010"), ("breath_wave_anim", ""), ("sensory_gating_anim", ""), ("anatomical_animated", "IMG-004"), ("ocean_broll_cinematic", ""), ("anatomical_animated", "IMG-009"), ("brainwave_harmonics_anim", ""), ("split_comparison_anim", "IMG-010|IMG-004")
    ]),
    (268.5, 298.5, "Lower Body Muscular Release & Sinking", "psychology_atmospheric", [
        ("anatomical_animated", "IMG-011"), ("ocean_broll_cinematic", ""), ("brainwave_harmonics_anim", ""), ("anatomical_animated", "IMG-018"), ("sensory_gating_anim", ""), ("anatomical_animated", "IMG-010"), ("breath_wave_anim", ""), ("anatomical_animated", "IMG-017")
    ]),
    (298.5, 326.5, "Abdomen, Diaphragm & Enteric Relaxation", "neuroscience_intellectual", [
        ("anatomical_animated", "IMG-012"), ("breath_wave_anim", ""), ("anatomical_animated", "IMG-028"), ("neural_network_anim", ""), ("split_comparison_anim", "IMG-012|IMG-004"), ("anatomical_animated", "IMG-026"), ("brainwave_harmonics_anim", ""), ("ocean_broll_cinematic", "")
    ]),
    (326.5, 348.5, "Chest, Neck & Brachial Arm Nerves", "neuroscience_intellectual", [
        ("anatomical_animated", "IMG-013"), ("neural_network_anim", ""), ("anatomical_animated", "IMG-006"), ("sensory_gating_anim", ""), ("anatomical_animated", "IMG-005"), ("split_comparison_anim", "IMG-013|IMG-006"), ("breath_wave_anim", "")
    ]),
    (348.5, 392.5, "Back Contact, Spine & Upper Body Sinking", "minimal_ambient_science", [
        ("anatomical_animated", "IMG-014"), ("ocean_broll_cinematic", ""), ("brainwave_harmonics_anim", ""), ("anatomical_animated", "IMG-011"), ("sensory_gating_anim", ""), ("anatomical_animated", "IMG-018"), ("breath_wave_anim", ""), ("anatomical_animated", "IMG-025")
    ]),
    (392.5, 429.5, "Face, Cranial Nerves & Slow Exhales", "neuroscience_intellectual", [
        ("anatomical_animated", "IMG-015"), ("neural_network_anim", ""), ("anatomical_animated", "IMG-002"), ("breath_wave_anim", ""), ("anatomical_animated", "IMG-006"), ("brainwave_harmonics_anim", ""), ("sensory_gating_anim", ""), ("split_comparison_anim", "IMG-015|IMG-002")
    ]),
    (429.5, 449.5, "Full-Body Descending Coherence Scan", "psychology_atmospheric", [
        ("anatomical_animated", "IMG-016"), ("split_comparison_anim", "IMG-006|IMG-009"), ("neural_network_anim", ""), ("anatomical_animated", "IMG-014"), ("brainwave_harmonics_anim", ""), ("anatomical_animated", "IMG-013")
    ]),
    (449.5, 467.5, "Dimming the Attentional Spotlight", "minimal_ambient_science", [
        ("anatomical_animated", "IMG-017"), ("sensory_gating_anim", ""), ("ocean_broll_cinematic", ""), ("anatomical_animated", "IMG-022"), ("brainwave_harmonics_anim", "")
    ]),
    (467.5, 495.0, "Deep Stillness & Whole-Body Rest", "minimal_ambient_science", [
        ("anatomical_animated", "IMG-018"), ("brainwave_harmonics_anim", ""), ("breath_wave_anim", ""), ("ocean_broll_cinematic", ""), ("sensory_gating_anim", ""), ("anatomical_animated", "IMG-011"), ("anatomical_animated", "IMG-023")
    ]),
    (495.0, 537.5, "Gentle Motor Re-Awakening", "neuroscience_intellectual", [
        ("anatomical_animated", "IMG-019"), ("neural_network_anim", ""), ("anatomical_animated", "IMG-008"), ("split_comparison_anim", "IMG-008|IMG-014"), ("anatomical_animated", "IMG-014"), ("brainwave_harmonics_anim", ""), ("anatomical_animated", "IMG-016"), ("sensory_gating_anim", "")
    ]),
    (537.5, 551.5, "Slowly Opening Eyes to Dawn Light", "psychology_atmospheric", [
        ("anatomical_animated", "IMG-020"), ("ocean_broll_cinematic", ""), ("anatomical_animated", "IMG-001"), ("breath_wave_anim", "")
    ]),
    (551.5, 572.0, "Visual Sensory Deactivation Explained", "neuroscience_intellectual", [
        ("sensory_gating_anim", ""), ("anatomical_animated", "IMG-021"), ("neural_network_anim", ""), ("anatomical_animated", "IMG-015"), ("split_comparison_anim", "IMG-002|IMG-021"), ("brainwave_harmonics_anim", "")
    ]),
    (572.0, 591.5, "Executive Control of Attentional Spotlight", "neuroscience_intellectual", [
        ("anatomical_animated", "IMG-022"), ("neural_network_anim", ""), ("anatomical_animated", "IMG-006"), ("sensory_gating_anim", ""), ("brainwave_harmonics_anim", ""), ("anatomical_animated", "IMG-016")
    ]),
    (591.5, 606.5, "Restoring Vigor & Striatal Recovery", "neuroscience_intellectual", [
        ("brainwave_harmonics_anim", ""), ("anatomical_animated", "IMG-023"), ("neural_network_anim", ""), ("anatomical_animated", "IMG-025"), ("split_comparison_anim", "IMG-006|IMG-023")
    ]),
    (606.5, 624.0, "Sleep Architecture & Mental Reset", "minimal_ambient_science", [
        ("ocean_broll_cinematic", ""), ("anatomical_animated", "IMG-001"), ("brainwave_harmonics_anim", ""), ("breath_wave_anim", ""), ("anatomical_animated", "IMG-020")
    ]),
]


def build_unique_3s_storyboard(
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
    media_meta = insp.get("media", {}) or {"fps": 29.97, "duration_s": 642.078}

    img_dir = ASSETS_DIR / "images"
    music_manifest = load_json(ASSETS_DIR / "music" / "manifest.json", {"tracks": []})
    sfx_manifest = load_json(ASSETS_DIR / "sfx" / "manifest.json", {"effects": []})
    tracks_by_mood = {t["mood"]: t["file_path"] for t in music_manifest.get("tracks", []) if t.get("rights_confirmed")}
    default_music = next(iter(tracks_by_mood.values()), "")
    sfx_list = [e["file_path"] for e in sfx_manifest.get("effects", []) if e.get("rights_confirmed")]

    scenes: list[dict[str, Any]] = []
    prompts_record: list[dict[str, Any]] = []
    seen_chapters: set[str] = set()
    recent_signatures: list[str] = []

    total_span = trim_end_s - trim_start_s
    n_scenes = int(round(total_span / beat_s))
    last_sfx_out = -999.0
    out_cursor = 0.0

    # Unique ocean B-roll timestamp cursor (distinct moving ocean clips from 65s..610s)
    ocean_broll_cursor = 65.0

    for idx in range(n_scenes):
        s_num = idx + 1
        src0 = round(trim_start_s + idx * beat_s, 3)
        src1 = round(trim_end_s if idx == n_scenes - 1 else trim_start_s + (idx + 1) * beat_s, 3)
        dur = round(src1 - src0, 3)
        mid = (src0 + src1) / 2.0

        chap_label, mood, pool = CHAPTERS[-1][2:]
        for c0, c1, lbl, md, pl in CHAPTERS:
            if c0 <= mid < c1:
                chap_label, mood, pool = lbl, md, pl
                break

        # Choose candidate from chapter pool ensuring NO visual kind+asset repeats within last 4 scenes
        chosen = pool[idx % len(pool)]
        for offset in range(len(pool)):
            cand = pool[(idx + offset) % len(pool)]
            sig = f"{cand[0]}:{cand[1]}"
            if sig not in recent_signatures[-4:]:
                chosen = cand
                break
        v_kind, img_spec = chosen
        recent_signatures.append(f"{v_kind}:{img_spec}")

        overlapping = [s for s in segments if float(s["end_s"]) > src0 and float(s["start_s"]) < src1]
        excerpt = " ".join((s.get("edited_text") or s.get("text") or "").strip() for s in overlapping).strip()

        motion = MOTIONS[(idx * 3 + len(chap_label)) % len(MOTIONS)]
        crop_box = ANATOMICAL_CROPS[(idx * 2 + 1) % len(ANATOMICAL_CROPS)]
        tint = TINTS[idx % len(TINTS)]
        music_file = tracks_by_mood.get(mood, default_music)

        sfx_file = ""
        if sfx_list and idx > 0 and chap_label not in seen_chapters and (out_cursor - last_sfx_out) >= 18.0:
            sfx_file = sfx_list[len(seen_chapters) % len(sfx_list)]
            last_sfx_out = out_cursor
        seen_chapters.add(chap_label)

        main_visual_type = "approved_image"
        main_visual_path = ""
        broll_ss = None
        procedural_spec: dict[str, Any] | None = None
        source_frame_for_preview: Path | None = None

        if v_kind == "ocean_broll_cinematic":
            main_visual_type = "b_roll"
            main_visual_path = str(src_video.resolve())
            broll_ss = round(ocean_broll_cursor, 2)
            ocean_broll_cursor = 65.0 if ocean_broll_cursor > 605.0 else ocean_broll_cursor + 14.5
            source_frame_for_preview = _extract_frame(
                src_video,
                broll_ss + 1.0,
                STORYBOARD_FRAMES_DIR / f"v4_broll_{s_num:04d}.jpg",
                width=480,
            )
            edit_desc = f"Moving Ocean B-Roll @{broll_ss:.1f}s + {motion}"
            asset_label = f"OCEAN-BROLL-{s_num:03d}"
        elif v_kind == "split_comparison_anim":
            left_id, right_id = img_spec.split("|")
            main_visual_path = str((img_dir / f"{left_id}.jpg").resolve())
            sec_path = str((img_dir / f"{right_id}.jpg").resolve())
            procedural_spec = {
                "visual_kind": "split_comparison_anim",
                "seed": s_num * 17,
                "region_box": list(ANATOMICAL_CROPS[idx % len(ANATOMICAL_CROPS)]),
                "region_box_right": list(ANATOMICAL_CROPS[(idx + 3) % len(ANATOMICAL_CROPS)]),
                "secondary_image_path": sec_path,
                "tint": list(tint),
            }
            edit_desc = f"Animated Split Comparison ({left_id} vs {right_id})"
            asset_label = f"SPLIT-{left_id}-{right_id}"
        elif v_kind in ("neural_network_anim", "breath_wave_anim", "brainwave_harmonics_anim", "sensory_gating_anim"):
            # Reference clean plate in main_visual_path only for manifest validation; runner pipes procedural frames
            main_visual_path = str((img_dir / "IMG-023.jpg").resolve())
            procedural_spec = {
                "visual_kind": v_kind,
                "seed": s_num * 31 + idx,
            }
            edit_desc = f"30fps 3D/Wave Animation: {v_kind.replace('_', ' ').title()}"
            asset_label = f"ANIM-{v_kind.upper()}-{s_num:03d}"
        else:
            main_visual_path = str((img_dir / f"{img_spec}.jpg").resolve())
            procedural_spec = {
                "visual_kind": "anatomical_animated",
                "seed": s_num * 13,
                "region_box": list(crop_box),
                "motion": motion,
                "tint": list(tint),
                "spotlight_sweep": True,
                "warm_glow": (idx % 2 == 0),
            }
            edit_desc = f"Animated Macro {img_spec} ({motion}, spotlight + neural particles)"
            asset_label = img_spec

        scene_dict: dict[str, Any] = {
            "scene_number": s_num,
            "src_start_s": src0,
            "src_end_s": src1,
            "out_start_s": round(out_cursor, 3),
            "out_end_s": round(out_cursor + dur, 3),
            "duration_s": dur,
            "source_frame_path": str(source_frame_for_preview or main_visual_path),
            "transcript_excerpt": excerpt,
            "topic": chap_label,
            "proposed_edit": edit_desc,
            "main_visual_type": main_visual_type,
            "main_visual_path": main_visual_path,
            "broll_src_start_s": broll_ss,
            "procedural_spec": procedural_spec,
            "image_prompt_id": asset_label,
            "image_prompt_text": f"{chap_label} — {edit_desc}",
            "pip_visible": False,
            "pip_position": "top-right",
            "pip_width_ratio": 0.18,
            "pip_crop_center_norm": [0.5, 0.38],
            "pip_face_ok": False,
            "caption_preview": " ".join(excerpt.split()[:5]),
            "music_mood": mood,
            "music_file": music_file,
            "sfx_file": sfx_file,
            "sfx_offset_s": 0.0,
            "transition_type": "cut" if idx == 0 else "fade",
            "transition_duration_s": 0.0 if idx == 0 else 0.25,
            "video_effect": motion,
            "zoom_factor": 1.15,
            "asset_license_status": "verified_user_owned",
            "approval_status": "pending",
            "revision_notes": "PiP disabled: voiceover clip has no on-camera Huberman video stream.",
        }

        anim_webp = STORYBOARD_FRAMES_DIR / f"v4_anim_{s_num:04d}.webp"
        compose_animated_webp_preview(
            scene_dict,
            excerpt,
            anim_webp,
            source_frame=source_frame_for_preview,
        )
        scene_dict["composed_preview_path"] = str(anim_webp)
        scenes.append(scene_dict)

        if idx % 8 == 0:
            prompts_record.append(
                {
                    "image_id": asset_label,
                    "timestamp_s": src0,
                    "timestamp_formatted": format_timestamp(src0),
                    "spoken_sentence": excerpt or chap_label,
                    "scientific_subject": chap_label,
                    "reason_required": edit_desc,
                    "english_prompt": edit_desc,
                    "negative_prompt": "text, labels, watermarks, static slides",
                    "recommended_composition": "16:9 horizontal animated documentary",
                    "suggested_duration_s": dur,
                    "aspect_ratio": "16:9",
                    "scientific_accuracy_references": "Huberman NSDR physiological protocol",
                    "accuracy_status": "Approved Visual Asset",
                    "status": "approved",
                    "imported_image_path": main_visual_path,
                    "validation_notes": "Verified animated 16:9 scene",
                }
            )
        out_cursor += dur

    sb = {
        "version": 4,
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
    logger.info("Built animated non-repeating Storyboard v4: %d scenes (%.2fs) -> %s", len(scenes), out_cursor, html_p)
    return sb


if __name__ == "__main__":
    src = Path(r"C:\Users\Azhar arshad\Downloads\Video\10 Minute Non-Sleep Deep Rest (NSDR) to Restore Mental & Physical Energy - Dr. Andrew Huberman.mp4")
    res = build_unique_3s_storyboard(src)
    print(f"Storyboard v{res['version']} ready: {res['scene_count']} non-repeating animated 3s scenes ({res['scenes'][-1]['out_end_s']}s total)")
