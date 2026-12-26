"""Build deterministic editing timeline JSON strictly from an explicitly approved storyboard."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Optional

from common import (
    ASSETS_DIR,
    EDITING_DECISIONS_DIR,
    STORYBOARD_DIR,
    assert_storyboard_approved,
    get_logger,
    load_audio_settings,
    load_editing_settings,
    load_json,
    save_json,
    utc_now_iso,
)

logger = get_logger("build_timeline")


def _validate_licensed_audio_assets(scenes: list[dict[str, Any]]) -> None:
    audio_cfg = load_audio_settings()
    music_manifest = load_json(ASSETS_DIR / "music" / "manifest.json", {"tracks": []})
    sfx_manifest = load_json(ASSETS_DIR / "sfx" / "manifest.json", {"effects": []})

    licensed_music = {
        str(Path(t["file_path"]).resolve()): t
        for t in music_manifest.get("tracks", [])
        if t.get("rights_confirmed") and t.get("file_path")
    }
    licensed_sfx = {
        str(Path(e["file_path"]).resolve()): e
        for e in sfx_manifest.get("effects", [])
        if e.get("rights_confirmed") and e.get("file_path")
    }

    if audio_cfg.get("music", {}).get("mandatory", True):
        has_any_music = any(bool(sc.get("music_file")) for sc in scenes)
        if not has_any_music:
            raise PermissionError(
                "Mandatory background music is missing. Add at least one rights-confirmed track in assets/music/manifest.json."
            )

    for sc in scenes:
        m_file = sc.get("music_file", "")
        if m_file:
            p = str(Path(m_file).resolve())
            if not Path(p).exists():
                raise FileNotFoundError(f"Scene {sc['scene_number']} music file missing: {m_file}")
            if licensed_music and p not in licensed_music:
                raise PermissionError(f"Scene {sc['scene_number']} music lacks confirmed rights in manifest: {m_file}")

        s_file = sc.get("sfx_file", "")
        if s_file:
            p = str(Path(s_file).resolve())
            if not Path(p).exists():
                raise FileNotFoundError(f"Scene {sc['scene_number']} SFX file missing: {s_file}")
            if licensed_sfx and p not in licensed_sfx:
                raise PermissionError(f"Scene {sc['scene_number']} SFX lacks confirmed rights in manifest: {s_file}")

        if sc.get("main_visual_type") in ("approved_image", "b_roll"):
            vp = sc.get("main_visual_path", "")
            if not vp or not Path(vp).exists():
                raise FileNotFoundError(
                    f"Scene {sc['scene_number']} specifies {sc.get('main_visual_type')} but file is missing: {vp}"
                )


def build_timeline(
    storyboard_path: Optional[Path] = None,
    out_path: Path = EDITING_DECISIONS_DIR / "timeline.json",
    allow_4k: bool = False,
) -> dict[str, Any]:
    """
    Validate approval gate + asset licenses and compile the final non-destructive editing timeline.
    """
    sb = assert_storyboard_approved(storyboard_path)
    scenes = sb["scenes"]
    _validate_licensed_audio_assets(scenes)

    cfg = load_editing_settings()
    out_cfg = cfg.get("output", {})
    pip_cfg = cfg.get("huberman_pip", {})
    meta = sb.get("media_metadata", {})

    width = int(out_cfg.get("preset_4k_width", 3840) if allow_4k else out_cfg.get("width", 1920))
    height = int(out_cfg.get("preset_4k_height", 2160) if allow_4k else out_cfg.get("height", 1080))
    source_fps = float(meta.get("fps", 30.0) or 30.0)

    timeline_scenes: list[dict[str, Any]] = []
    out_cursor = 0.0
    for sc in scenes:
        dur = round(float(sc["src_end_s"]) - float(sc["src_start_s"]), 3)
        if dur <= 0:
            continue
        timeline_scenes.append(
            {
                "scene_number": sc["scene_number"],
                "src_start_s": round(float(sc["src_start_s"]), 3),
                "src_end_s": round(float(sc["src_end_s"]), 3),
                "out_start_s": round(out_cursor, 3),
                "out_end_s": round(out_cursor + dur, 3),
                "duration_s": dur,
                "main_visual_type": sc.get("main_visual_type", "original_footage"),
                "main_visual_path": sc.get("main_visual_path", ""),
                "broll_src_start_s": sc.get("broll_src_start_s"),
                "procedural_spec": sc.get("procedural_spec"),
                "pip_visible": bool(sc.get("pip_visible", True)),
                "pip_position": sc.get("pip_position", pip_cfg.get("position", "top-right")),
                "pip_width_ratio": float(sc.get("pip_width_ratio", pip_cfg.get("width_ratio", 0.18))),
                "pip_crop_center_norm": sc.get("pip_crop_center_norm", [0.5, 0.38]),
                "video_effect": sc.get("video_effect", "none"),
                "zoom_factor": float(sc.get("zoom_factor", 1.0)),
                "transition_type": sc.get("transition_type", "fade"),
                "transition_duration_s": float(sc.get("transition_duration_s", 0.35)),
                "music_file": sc.get("music_file", ""),
                "music_mood": sc.get("music_mood", "minimal_ambient_science"),
                "sfx_file": sc.get("sfx_file", ""),
                "sfx_offset_s": float(sc.get("sfx_offset_s", 0.0)),
            }
        )
        out_cursor += dur

    timeline = {
        "created_at": utc_now_iso(),
        "storyboard_version": sb["version"],
        "storyboard_approved_at": sb["approved_at"],
        "source_file": sb["source_file"],
        "output_spec": {
            "width": width,
            "height": height,
            "fps": source_fps,
            "video_codec": out_cfg.get("video_codec", "libx264"),
            "crf": int(out_cfg.get("crf", 18)),
            "x264_preset": out_cfg.get("x264_preset", "medium"),
            "audio_codec": out_cfg.get("audio_codec", "aac"),
            "audio_bitrate": out_cfg.get("audio_bitrate", "192k"),
            "audio_sample_rate": int(out_cfg.get("audio_sample_rate", 48000)),
        },
        "pip_spec": {
            "position": pip_cfg.get("position", "top-right"),
            "width_ratio": float(pip_cfg.get("width_ratio", 0.18)),
            "margin_x_ratio": float(pip_cfg.get("margin_x_ratio", 0.03)),
            "margin_y_ratio": float(pip_cfg.get("margin_y_ratio", 0.04)),
            "border_px": int(pip_cfg.get("border_px", 3)),
            "border_color": pip_cfg.get("border_color", "#F59E0B"),
        },
        "total_duration_s": round(out_cursor, 3),
        "scene_count": len(timeline_scenes),
        "scenes": timeline_scenes,
    }
    save_json(out_path, timeline)
    logger.info("Built approved timeline v%s (%d scenes, %.2fs) -> %s", sb["version"], len(timeline_scenes), out_cursor, out_path)
    return timeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Build editing timeline from approved storyboard.")
    parser.add_argument("--storyboard", type=Path, default=STORYBOARD_DIR / "storyboard.json")
    parser.add_argument("--out", type=Path, default=EDITING_DECISIONS_DIR / "timeline.json")
    parser.add_argument("--4k", dest="allow_4k", action="store_true")
    args = parser.parse_args()

    tl = build_timeline(args.storyboard, args.out, allow_4k=args.allow_4k)
    print(f"Timeline ready: {tl['scene_count']} scenes, {tl['total_duration_s']}s -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
