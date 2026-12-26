"""Actual Python + FFmpeg video editing engine with segmented rendering, checkpointing, and permanent circular Huberman PiP."""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageDraw, ImageFilter

from common import (
    EDITING_DECISIONS_DIR,
    OUTPUT_DIR,
    REPORTS_DIR,
    assert_storyboard_approved,
    find_binary,
    get_logger,
    load_json,
    run_subprocess,
    save_json,
    utc_now_iso,
)

logger = get_logger("edit_video")


def _create_pip_assets(
    diameter: int,
    border_px: int,
    border_color: str,
    shadow_offset: int,
    cache_dir: Path,
) -> tuple[Path, Path]:
    """
    Generate anti-aliased circular alpha mask PNG and RGBA border+shadow overlay PNG.
    Supersampled 4x for crisp edges and fast CPU compositing.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(f"{diameter}_{border_px}_{border_color}_{shadow_offset}".encode()).hexdigest()[:8]
    mask_path = cache_dir / f"pip_mask_{diameter}_{key}.png"
    ring_path = cache_dir / f"pip_ring_{diameter}_{key}.png"

    if mask_path.exists() and ring_path.exists():
        return mask_path, ring_path

    # 1. Anti-aliased circle mask (D x D, L mode)
    ss = 4
    m_big = Image.new("L", (diameter * ss, diameter * ss), 0)
    dm = ImageDraw.Draw(m_big)
    dm.ellipse((0, 0, diameter * ss - 1, diameter * ss - 1), fill=255)
    mask = m_big.resize((diameter, diameter), Image.Resampling.LANCZOS)
    mask.save(mask_path)

    # 2. Drop shadow + thin crisp ring (padded canvas)
    pad = max(12, border_px + shadow_offset + 8)
    cw = diameter + 2 * pad
    ch = diameter + 2 * pad
    canvas = Image.new("RGBA", (cw * ss, ch * ss), (0, 0, 0, 0))

    # Shadow ellipse
    sh_layer = Image.new("RGBA", (cw * ss, ch * ss), (0, 0, 0, 0))
    dsh = ImageDraw.Draw(sh_layer)
    sx0 = (pad + shadow_offset // 2) * ss
    sy0 = (pad + shadow_offset) * ss
    dsh.ellipse((sx0, sy0, sx0 + diameter * ss, sy0 + diameter * ss), fill=(0, 0, 0, 150))
    sh_layer = sh_layer.filter(ImageFilter.GaussianBlur(radius=6 * ss))
    canvas = Image.alpha_composite(canvas, sh_layer)

    # Thin border ring
    h = border_color.lstrip("#")
    rgb = (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 245)
    ring_layer = Image.new("RGBA", (cw * ss, ch * ss), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ring_layer)
    b_ss = max(1, border_px * ss)
    dr.ellipse(
        (pad * ss - b_ss, pad * ss - b_ss, (pad + diameter) * ss + b_ss, (pad + diameter) * ss + b_ss),
        outline=rgb,
        width=b_ss,
    )
    canvas = Image.alpha_composite(canvas, ring_layer)
    ring_img = canvas.resize((cw, ch), Image.Resampling.LANCZOS)
    ring_img.save(ring_path)
    return mask_path, ring_path


def _pip_coordinates(
    width: int,
    height: int,
    diameter: int,
    position: str,
    margin_x_ratio: float,
    margin_y_ratio: float,
) -> tuple[int, int]:
    mx = int(round(width * margin_x_ratio))
    my = int(round(height * margin_y_ratio))
    if position == "top-left":
        return mx, my
    if position == "bottom-right":
        return width - diameter - mx, height - diameter - my
    if position == "bottom-left":
        return mx, height - diameter - my
    return width - diameter - mx, my  # default top-right


def _build_main_visual_filter(
    input_label: str,
    visual_type: str,
    duration_s: float,
    width: int,
    height: int,
    fps: float,
    effect: str,
    zoom_factor: float,
    fade_in: bool = False,
    fade_out: bool = False,
) -> str:
    """Build smooth FFmpeg filter expression for main-screen footage, approved image, or B-roll."""
    z = max(1.0, min(1.25, zoom_factor))
    total_frames = max(1, int(round(duration_s * fps)))

    if visual_type == "approved_image":
        # Smooth Ken Burns using supersampled scale + animated crop (zero zoompan jitter)
        sw = int(round(width * max(1.12, z + 0.04)))
        sh = int(round(height * max(1.12, z + 0.04)))
        if sw % 2:
            sw += 1
        if sh % 2:
            sh += 1
        if effect == "slow_pull_out":
            scale_expr = f"scale={sw}:{sh}:force_original_aspect_ratio=increase,crop={sw}:{sh}"
            # Start tighter, pull out slightly
            crop_w = f"iw*(1 - 0.06*(1 - n/{total_frames}))"
            crop_h = f"ih*(1 - 0.06*(1 - n/{total_frames}))"
            return (
                f"[{input_label}]{scale_expr},"
                f"crop=w='{crop_w}':h='{crop_h}':x='(iw-ow)/2':y='(ih-oh)/2',"
                f"scale={width}:{height},setsar=1,fps={fps}[main_v]"
            )
        if effect == "controlled_pan":
            return (
                f"[{input_label}]scale={sw}:{sh}:force_original_aspect_ratio=increase,crop={sw}:{sh},"
                f"crop=w={width}:h={height}:x='(iw-{width})*n/{total_frames}':y='(ih-{height})/2',"
                f"setsar=1,fps={fps}[main_v]"
            )
        # Default subtle push-in
        crop_w = f"iw*(1 - 0.06*(n/{total_frames}))"
        crop_h = f"ih*(1 - 0.06*(n/{total_frames}))"
        return (
            f"[{input_label}]scale={sw}:{sh}:force_original_aspect_ratio=increase,crop={sw}:{sh},"
            f"crop=w='{crop_w}':h='{crop_h}':x='(iw-ow)/2':y='(ih-oh)/2',"
            f"scale={width}:{height},setsar=1,fps={fps}[main_v]"
        )

    # Original footage or moving B-roll with dynamic cinematic zoom + color vignette
    if effect in ("punch_in", "subtle_push_in", "cinematic_push_in", "cinematic_pull_out") and z > 1.01:
        zw = int(round(width * z))
        zh = int(round(height * z))
        if zw % 2:
            zw += 1
        if zh % 2:
            zh += 1
        sw = int(round(width * 1.18))
        sh = int(round(height * 1.18))
        if sw % 2:
            sw += 1
        if sh % 2:
            sh += 1
        if effect == "cinematic_pull_out":
            cw = f"iw*(1 - 0.14*(1 - n/{total_frames}))"
            ch = f"ih*(1 - 0.14*(1 - n/{total_frames}))"
        else:
            cw = f"iw*(1 - 0.14*(n/{total_frames}))"
            ch = f"ih*(1 - 0.14*(n/{total_frames}))"
        fades: list[str] = []
        if fade_in:
            fades.append(f"fade=t=in:st=0:d={min(0.35, duration_s * 0.15):.2f}")
        if fade_out:
            f_out = min(0.50, duration_s * 0.2)
            fades.append(f"fade=t=out:st={max(0.0, duration_s - f_out):.2f}:d={f_out:.2f}")
        fade_suffix = ("," + ",".join(fades)) if fades else ""
        return (
            f"[{input_label}]scale={sw}:{sh}:force_original_aspect_ratio=increase,crop={sw}:{sh},"
            f"crop=w='{cw}':h='{ch}':x='(iw-ow)/2':y='(ih-oh)/2',"
            f"scale={width}:{height},setsar=1,fps={fps},"
            f"eq=contrast=1.07:saturation=1.10,vignette=PI/5"
            f"{fade_suffix}[main_v]"
        )

    return (
        f"[{input_label}]scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},setsar=1,fps={fps}[main_v]"
    )


def render_segment(
    scene: dict[str, Any],
    source_video: Path,
    output_spec: dict[str, Any],
    pip_spec: dict[str, Any],
    mask_path: Path,
    ring_path: Path,
    seg_out: Path,
    exact_frames: Optional[int] = None,
    fade_in: bool = False,
    fade_out: bool = False,
) -> Path:
    """Render one timeline scene segment with exact frame count and optional circular Huberman PiP."""
    ffmpeg = find_binary("ffmpeg")
    W = int(output_spec["width"])
    H = int(output_spec["height"])
    fps = float(output_spec["fps"])
    src_start = float(scene["src_start_s"])
    src_end = float(scene["src_end_s"])
    dur = (exact_frames / fps) if exact_frames else max(0.2, src_end - src_start)

    pip_visible = bool(scene.get("pip_visible", True))
    v_type = scene.get("main_visual_type", "original_footage")
    v_path = scene.get("main_visual_path", "")
    proc_spec = scene.get("procedural_spec")

    # Fast, high-motion procedural 30fps rawvideo pipe for animated scientific scenes
    if proc_spec and not pip_visible and v_type != "b_roll":
        import subprocess
        from procedural_scene_effects import iter_scene_rgb_frames

        n_frames = exact_frames or max(6, int(round(dur * fps)))
        vf_parts: list[str] = []
        if fade_in:
            vf_parts.append(f"fade=t=in:st=0:d={min(0.35, dur * 0.15):.2f}")
        if fade_out:
            f_out = min(0.50, dur * 0.2)
            vf_parts.append(f"fade=t=out:st={max(0.0, dur - f_out):.2f}:d={f_out:.2f}")
        vf_parts.append("format=yuv420p")
        vf = ",".join(vf_parts)
        seg_out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            ffmpeg,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            f"{fps}",
            "-i",
            "-",
            "-vf",
            vf,
            "-an",
            "-c:v",
            output_spec.get("video_codec", "libx264"),
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-frames:v",
            str(n_frames),
            str(seg_out),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for raw_bytes in iter_scene_rgb_frames(scene, W, H, n_frames):
                proc.stdin.write(raw_bytes)
            proc.stdin.flush()
        except BrokenPipeError:
            pass
        finally:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
                # Python 3.11 communicate() calls self.stdin.flush() unless cleared
                proc.stdin = None
        _, err_b = proc.communicate(timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg rawvideo pipe failed (exit {proc.returncode}): {err_b.decode('utf-8', 'replace')[-1500:]}")
        return seg_out

    need_src_video = pip_visible or (v_type == "original_footage") or (not v_path) or (not Path(v_path).exists())
    broll_ss = float(scene.get("broll_src_start_s") or src_start)

    cmd = [ffmpeg, "-y"]
    if need_src_video:
        cmd.extend(["-ss", f"{src_start:.3f}", "-t", f"{dur:.3f}", "-i", str(source_video)])
        next_idx = 1
        main_in_label = "src_v"
    else:
        next_idx = 0
        main_in_label = "0:v"

    if v_type == "approved_image" and v_path and Path(v_path).exists():
        cmd.extend(["-loop", "1", "-t", f"{dur:.3f}", "-i", str(v_path)])
        main_in_label = f"{next_idx}:v"
        next_idx += 1
    elif v_type == "b_roll" and v_path and Path(v_path).exists():
        cmd.extend(["-ss", f"{broll_ss:.3f}", "-t", f"{dur:.3f}", "-i", str(v_path)])
        main_in_label = f"{next_idx}:v"
        next_idx += 1

    filter_parts: list[str] = []
    if need_src_video:
        if main_in_label == "src_v":
            filter_parts.append("[0:v]setpts=PTS-STARTPTS,split=2[src_v][pip_raw]")
        else:
            filter_parts.append("[0:v]setpts=PTS-STARTPTS[pip_raw]")

    filter_parts.append(
        _build_main_visual_filter(
            main_in_label,
            v_type,
            dur,
            W,
            H,
            fps,
            scene.get("video_effect", "none"),
            float(scene.get("zoom_factor", 1.0)),
            fade_in=fade_in,
            fade_out=fade_out,
        )
    )

    if pip_visible:
        diameter = int(round(W * float(scene.get("pip_width_ratio", pip_spec.get("width_ratio", 0.18)))))
        if diameter % 2:
            diameter += 1
        px, py = _pip_coordinates(
            W,
            H,
            diameter,
            scene.get("pip_position", pip_spec.get("position", "top-right")),
            float(pip_spec.get("margin_x_ratio", 0.03)),
            float(pip_spec.get("margin_y_ratio", 0.04)),
        )
        with Image.open(ring_path) as r_im:
            pad = (r_im.width - diameter) // 2
        cx_norm, cy_norm = scene.get("pip_crop_center_norm", [0.5, 0.38])

        mask_idx = next_idx
        ring_idx = next_idx + 1
        cmd.extend(["-loop", "1", "-t", f"{dur:.3f}", "-i", str(mask_path)])
        cmd.extend(["-loop", "1", "-t", f"{dur:.3f}", "-i", str(ring_path)])

        crop_side = "min(iw\\,ih)"
        crop_x = f"max(0\\,min(iw-{crop_side}\\,iw*{cx_norm:.4f}-{crop_side}/2))"
        crop_y = f"max(0\\,min(ih-{crop_side}\\,ih*{cy_norm:.4f}-{crop_side}/2))"
        filter_parts.append(
            f"[pip_raw]fps={fps},crop=w='{crop_side}':h='{crop_side}':x='{crop_x}':y='{crop_y}',"
            f"scale={diameter}:{diameter},setsar=1,format=rgba[pip_sq]"
        )
        filter_parts.append(f"[{mask_idx}:v]format=gray[pip_alpha]")
        filter_parts.append("[pip_sq][pip_alpha]alphamerge[pip_circ]")
        filter_parts.append(f"[main_v][{ring_idx}:v]overlay=x={px - pad}:y={py - pad}:shortest=1[with_ring]")
        filter_parts.append(f"[with_ring][pip_circ]overlay=x={px}:y={py}:shortest=1,format=yuv420p[vout]")
    else:
        filter_parts.append("[main_v]format=yuv420p[vout]")

    filter_complex = ";".join(filter_parts)
    seg_out.parent.mkdir(parents=True, exist_ok=True)
    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            "[vout]",
            "-an",
            "-c:v",
            output_spec.get("video_codec", "libx264"),
            "-preset",
            "veryfast",
            "-crf",
            "16",
        ]
    )
    if exact_frames:
        cmd.extend(["-frames:v", str(exact_frames)])
    else:
        cmd.extend(["-t", f"{dur:.3f}"])
    cmd.append(str(seg_out))
    run_subprocess(cmd)
    return seg_out


def _extract_contiguous_voice_wav(
    source_video: Path,
    scenes: list[dict[str, Any]],
    sample_rate: int,
    wav_out: Path,
) -> Path:
    """
    Extract continuous voice PCM WAV across contiguous kept source spans so multi-scene
    visual cuts never introduce AAC boundary clicks or audio drift.
    """
    ffmpeg = find_binary("ffmpeg")
    spans: list[tuple[float, float]] = []
    for sc in scenes:
        s0, s1 = float(sc["src_start_s"]), float(sc["src_end_s"])
        if spans and abs(s0 - spans[-1][1]) <= 0.05:
            spans[-1] = (spans[-1][0], s1)
        else:
            spans.append((s0, s1))

    wav_out.parent.mkdir(parents=True, exist_ok=True)
    if len(spans) == 1:
        s0, s1 = spans[0]
        run_subprocess(
            [
                ffmpeg,
                "-y",
                "-ss",
                f"{s0:.3f}",
                "-to",
                f"{s1:.3f}",
                "-i",
                str(source_video),
                "-vn",
                "-ac",
                "2",
                "-ar",
                str(sample_rate),
                "-c:a",
                "pcm_s16le",
                str(wav_out),
            ]
        )
        return wav_out

    parts = []
    labels = []
    for idx, (s0, s1) in enumerate(spans):
        lbl = f"[a{idx}]"
        parts.append(
            f"[0:a]atrim=start={s0:.3f}:end={s1:.3f},asetpts=PTS-STARTPTS,"
            f"aresample={sample_rate},aformat=sample_rates={sample_rate}:channel_layouts=stereo{lbl}"
        )
        labels.append(lbl)
    parts.append(f"{''.join(labels)}concat=n={len(spans)}:v=0:a=1[aout]")
    run_subprocess(
        [
            ffmpeg,
            "-y",
            "-i",
            str(source_video),
            "-filter_complex",
            ";".join(parts),
            "-map",
            "[aout]",
            "-c:a",
            "pcm_s16le",
            str(wav_out),
        ]
    )
    return wav_out


def execute_timeline_edits(
    timeline_path: Optional[Path] = None,
    work_dir: Optional[Path] = None,
    resume_checkpoint: bool = True,
    storyboard_path: Optional[Path] = None,
) -> dict[str, Any]:
    """
    Execute segmented video editing from an approved timeline with checkpoint/resume support.
    Concatenates rendered segments and extracts raw edited voice track for audio mixing.
    """
    timeline_path = timeline_path or (EDITING_DECISIONS_DIR / "timeline.json")
    work_dir = work_dir or (OUTPUT_DIR / "_work")
    assert_storyboard_approved(storyboard_path)
    timeline = load_json(timeline_path)
    if not timeline:
        raise FileNotFoundError(f"Timeline not found: {timeline_path}. Run build_timeline.py first.")

    source_video = Path(timeline["source_file"]).resolve()
    if not source_video.exists():
        raise FileNotFoundError(f"Source video missing: {source_video}")

    output_spec = timeline["output_spec"]
    pip_spec = timeline["pip_spec"]
    scenes = timeline["scenes"]
    W = int(output_spec["width"])
    diameter = int(round(W * float(pip_spec.get("width_ratio", 0.18))))
    if diameter % 2:
        diameter += 1

    work_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = work_dir / "checkpoint.json"
    checkpoint = load_json(checkpoint_path, {"completed_scenes": []}) if resume_checkpoint else {"completed_scenes": []}
    done_set = set(checkpoint.get("completed_scenes", []))

    mask_path, ring_path = _create_pip_assets(
        diameter=diameter,
        border_px=int(pip_spec.get("border_px", 3)),
        border_color=str(pip_spec.get("border_color", "#F59E0B")),
        shadow_offset=6,
        cache_dir=work_dir / "pip_cache",
    )

    fps = float(output_spec["fps"])
    cum_frames = 0
    segment_files: list[Path] = []
    for idx, sc in enumerate(scenes):
        s_num = int(sc["scene_number"])
        target_cum = max(cum_frames + 1, int(round(float(sc["out_end_s"]) * fps)))
        exact_frames = target_cum - cum_frames
        cum_frames = target_cum

        seg_file = work_dir / "segments" / f"seg_{s_num:04d}.mp4"
        if s_num in done_set and seg_file.exists() and seg_file.stat().st_size > 0:
            logger.info("Resuming from checkpoint: skipping already rendered scene %d", s_num)
            segment_files.append(seg_file)
            continue

        logger.info("Rendering edited segment %d/%d (%.2fs–%.2fs, %df)", s_num, len(scenes), sc["src_start_s"], sc["src_end_s"], exact_frames)
        render_segment(
            sc,
            source_video,
            output_spec,
            pip_spec,
            mask_path,
            ring_path,
            seg_file,
            exact_frames=exact_frames,
            fade_in=(idx == 0),
            fade_out=(idx == len(scenes) - 1),
        )
        done_set.add(s_num)
        save_json(checkpoint_path, {"completed_scenes": sorted(done_set), "updated_at": utc_now_iso()})
        segment_files.append(seg_file)

    # Concatenate video-only segments cleanly & extract continuous PCM voice WAV
    ffmpeg = find_binary("ffmpeg")
    concat_list = work_dir / "concat_list.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in segment_files),
        encoding="utf-8",
    )

    edited_video = work_dir / "edited_video_no_mix.mp4"
    edited_voice_wav = work_dir / "edited_voice_raw.wav"

    run_subprocess(
        [
            ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            str(edited_video),
        ]
    )
    _extract_contiguous_voice_wav(
        source_video,
        scenes,
        int(output_spec.get("audio_sample_rate", 48000)),
        edited_voice_wav,
    )

    result = {
        "segment_count": len(segment_files),
        "edited_video_path": str(edited_video),
        "edited_voice_wav": str(edited_voice_wav),
        "checkpoint_path": str(checkpoint_path),
    }
    save_json(REPORTS_DIR / "edit_stage_report.json", result)
    logger.info("Edited %d segments -> %s", len(segment_files), edited_video)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute Python + FFmpeg segmented podcast video edits.")
    parser.add_argument("--timeline", type=Path, default=EDITING_DECISIONS_DIR / "timeline.json")
    parser.add_argument("--work-dir", type=Path, default=OUTPUT_DIR / "_work")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    res = execute_timeline_edits(args.timeline, args.work_dir, resume_checkpoint=not args.no_resume)
    print(f"Edited {res['segment_count']} segments -> {res['edited_video_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
