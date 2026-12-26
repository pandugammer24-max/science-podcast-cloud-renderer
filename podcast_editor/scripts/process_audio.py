"""Professional audio engineering pipeline: voice clarity, hum/noise reduction, loudness norm, ducked licensed BGM & SFX mixing."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Optional

from common import (
    ASSETS_DIR,
    EDITING_DECISIONS_DIR,
    OUTPUT_DIR,
    find_binary,
    get_logger,
    load_audio_settings,
    load_json,
    run_subprocess,
    save_json,
)

logger = get_logger("process_audio")


def process_voice_track(raw_voice_wav: Path, processed_voice_wav: Path) -> Path:
    """Apply highpass, 50/60Hz hum notch, FFT noise reduction, EQ, compression, limiter, and LUFS normalization."""
    ffmpeg = find_binary("ffmpeg")
    cfg = load_audio_settings().get("voice", {})

    hp = int(cfg.get("highpass_hz", 75))
    notches = cfg.get("hum_notch_hz", [50, 60])
    nr_db = float(cfg.get("noise_reduction_db", 10))
    warmth_hz = int(cfg.get("warmth_eq_hz", 180))
    warmth_gain = float(cfg.get("warmth_eq_gain_db", 1.5))
    pres_hz = int(cfg.get("presence_eq_hz", 3200))
    pres_gain = float(cfg.get("presence_eq_gain_db", 2.5))
    comp_thresh = float(cfg.get("compressor_threshold_db", -18.0))
    comp_ratio = float(cfg.get("compressor_ratio", 3.0))
    lim_db = float(cfg.get("limiter_limit_db", -1.5))
    lufs = float(cfg.get("target_lufs", -14.0))
    tp = float(cfg.get("true_peak_db", -1.5))
    lra = float(cfg.get("lra", 9.0))

    filters = [f"highpass=f={hp}"]
    for hz in notches:
        filters.append(f"bandreject=f={int(hz)}:w=4")
    filters.extend(
        [
            f"afftdn=nr={nr_db}:nf=-30",
            f"equalizer=f={warmth_hz}:t=q:w=1.2:g={warmth_gain}",
            f"equalizer=f={pres_hz}:t=q:w=1.4:g={pres_gain}",
            f"acompressor=threshold={comp_thresh}dB:ratio={comp_ratio}:attack=12:release=140:makeup=2",
            f"alimiter=limit={10 ** (lim_db / 20):.4f}",
            f"loudnorm=I={lufs}:TP={tp}:LRA={lra}",
        ]
    )

    processed_voice_wav.parent.mkdir(parents=True, exist_ok=True)
    run_subprocess(
        [
            ffmpeg,
            "-y",
            "-i",
            str(raw_voice_wav),
            "-af",
            ",".join(filters),
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(processed_voice_wav),
        ]
    )
    return processed_voice_wav


def _collect_licensed_cues(timeline: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    music_manifest = load_json(ASSETS_DIR / "music" / "manifest.json", {"tracks": []})
    sfx_manifest = load_json(ASSETS_DIR / "sfx" / "manifest.json", {"effects": []})
    ok_music = {str(Path(t["file_path"]).resolve()) for t in music_manifest.get("tracks", []) if t.get("rights_confirmed")}
    ok_sfx = {str(Path(e["file_path"]).resolve()) for e in sfx_manifest.get("effects", []) if e.get("rights_confirmed")}

    music_spans: list[dict[str, Any]] = []
    sfx_cues: list[dict[str, Any]] = []

    for sc in timeline.get("scenes", []):
        m_file = sc.get("music_file", "")
        if m_file:
            resolved = str(Path(m_file).resolve())
            if ok_music and resolved not in ok_music:
                raise PermissionError(f"Unlicensed music track blocked: {m_file}")
            if music_spans and music_spans[-1]["file_path"] == resolved:
                music_spans[-1]["end_s"] = float(sc["out_end_s"])
            else:
                music_spans.append(
                    {
                        "file_path": resolved,
                        "start_s": float(sc["out_start_s"]),
                        "end_s": float(sc["out_end_s"]),
                    }
                )
        s_file = sc.get("sfx_file", "")
        if s_file:
            resolved_s = str(Path(s_file).resolve())
            if ok_sfx and resolved_s not in ok_sfx:
                raise PermissionError(f"Unlicensed SFX blocked: {s_file}")
            sfx_cues.append(
                {
                    "file_path": resolved_s,
                    "timestamp_s": max(0.0, float(sc["out_start_s"]) + float(sc.get("sfx_offset_s", 0.0))),
                }
            )
    return music_spans, sfx_cues


def mix_final_audio(
    raw_voice_wav: Path,
    timeline_path: Optional[Path] = None,
    work_dir: Optional[Path] = None,
    mixed_out: Optional[Path] = None,
) -> dict[str, Any]:
    """Process voice, build continuous crossfaded licensed BGM bed with voice-priority ducking, and mix selective SFX."""
    timeline_path = timeline_path or (EDITING_DECISIONS_DIR / "timeline.json")
    work_dir = work_dir or (OUTPUT_DIR / "_work")
    mixed_out = mixed_out or (work_dir / "mixed_audio.wav")
    ffmpeg = find_binary("ffmpeg")
    timeline = load_json(timeline_path)
    if not timeline:
        raise FileNotFoundError(f"Timeline not found: {timeline_path}")

    audio_cfg = load_audio_settings()
    music_cfg = audio_cfg.get("music", {})
    sfx_cfg = audio_cfg.get("sfx", {})

    total_dur = max(0.5, float(timeline["total_duration_s"]))
    processed_voice = work_dir / "processed_voice.wav"
    process_voice_track(raw_voice_wav, processed_voice)

    music_spans, sfx_cues = _collect_licensed_cues(timeline)
    if music_cfg.get("mandatory", True) and not music_spans:
        raise PermissionError("Mandatory licensed background music missing from timeline.")

    # Build continuous BGM bed across spans
    bgm_bed = work_dir / "bgm_bed.wav"
    if len(music_spans) == 1:
        sp = music_spans[0]
        run_subprocess(
            [
                ffmpeg,
                "-y",
                "-stream_loop",
                "-1",
                "-i",
                sp["file_path"],
                "-t",
                f"{total_dur:.3f}",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-af",
                f"afade=t=in:st=0:d=1.2,afade=t=out:st={max(0.0, total_dur - 1.5):.3f}:d=1.5",
                "-c:a",
                "pcm_s16le",
                str(bgm_bed),
            ]
        )
    else:
        # Render each music section and join with smooth acrossfade
        section_wavs: list[Path] = []
        cf = min(1.0, float(music_cfg.get("crossfade_s", 1.5)))
        for i, sp in enumerate(music_spans):
            dur_sp = max(1.5, sp["end_s"] - sp["start_s"] + (cf if i < len(music_spans) - 1 else 0.0))
            sec_w = work_dir / f"bgm_sec_{i:03d}.wav"
            run_subprocess(
                [
                    ffmpeg,
                    "-y",
                    "-stream_loop",
                    "-1",
                    "-i",
                    sp["file_path"],
                    "-t",
                    f"{dur_sp:.3f}",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "-c:a",
                    "pcm_s16le",
                    str(sec_w),
                ]
            )
            section_wavs.append(sec_w)

        cmd = [ffmpeg, "-y"]
        for sw in section_wavs:
            cmd.extend(["-i", str(sw)])
        fc = []
        prev = "[0:a]"
        for i in range(1, len(section_wavs)):
            out_lbl = f"[m{i}]" if i < len(section_wavs) - 1 else "[bgm_cat]"
            fc.append(f"{prev}[{i}:a]acrossfade=d={cf:.2f}:c1=tri:c2=tri{out_lbl}")
            prev = out_lbl
        fc.append(f"{prev}afade=t=in:st=0:d=1.2,afade=t=out:st={max(0.0, total_dur - 1.5):.3f}:d=1.5[bgm_out]")
        cmd.extend(
            [
                "-filter_complex",
                ";".join(fc),
                "-map",
                "[bgm_out]",
                "-t",
                f"{total_dur:.3f}",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(bgm_bed),
            ]
        )
        run_subprocess(cmd)

    # Mix voice + sidechain-ducked BGM + timed SFX
    cmd_mix: list[str] = [ffmpeg, "-y", "-i", str(processed_voice), "-i", str(bgm_bed)]
    for cue in sfx_cues:
        cmd_mix.extend(["-i", cue["file_path"]])

    base_bgm_db = float(music_cfg.get("base_volume_db", -20.0))
    duck_thresh = float(music_cfg.get("duck_threshold", 0.025))
    duck_ratio = float(music_cfg.get("duck_ratio", 8.0))
    duck_atk = int(music_cfg.get("duck_attack_ms", 40))
    duck_rel = int(music_cfg.get("duck_release_ms", 350))
    sfx_vol_db = float(sfx_cfg.get("max_volume_db", -14.0))

    fc_mix = [
        "[0:a]asplit=2[voice_main][voice_sc]",
        f"[1:a]volume={base_bgm_db}dB[bgm_lvl]",
        f"[bgm_lvl][voice_sc]sidechaincompress=threshold={duck_thresh}:ratio={duck_ratio}:attack={duck_atk}:release={duck_rel}[bgm_ducked]",
    ]
    mix_inputs = ["[voice_main]", "[bgm_ducked]"]

    for i, cue in enumerate(sfx_cues):
        in_idx = 2 + i
        delay_ms = int(round(cue["timestamp_s"] * 1000))
        lbl = f"[sfx_{i}]"
        fc_mix.append(
            f"[{in_idx}:a]aresample=48000,aformat=channel_layouts=stereo,volume={sfx_vol_db}dB,adelay={delay_ms}|{delay_ms}{lbl}"
        )
        mix_inputs.append(lbl)

    fc_mix.append(
        f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:normalize=0,"
        "alimiter=limit=0.891,loudnorm=I=-14.0:TP=-1.5:LRA=9.0[final_a]"
    )

    mixed_out.parent.mkdir(parents=True, exist_ok=True)
    cmd_mix.extend(
        [
            "-filter_complex",
            ";".join(fc_mix),
            "-map",
            "[final_a]",
            "-t",
            f"{total_dur:.3f}",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(mixed_out),
        ]
    )
    run_subprocess(cmd_mix)

    summary = {
        "processed_voice_wav": str(processed_voice),
        "bgm_bed_wav": str(bgm_bed),
        "mixed_audio_wav": str(mixed_out),
        "music_sections": len(music_spans),
        "sfx_cues_mixed": len(sfx_cues),
    }
    save_json(work_dir / "audio_mix_report.json", summary)
    logger.info("Audio mixed: %d music section(s), %d SFX cue(s) -> %s", len(music_spans), len(sfx_cues), mixed_out)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Process voice and mix ducked licensed music & SFX.")
    parser.add_argument("raw_voice_wav", type=Path)
    parser.add_argument("--timeline", type=Path, default=EDITING_DECISIONS_DIR / "timeline.json")
    parser.add_argument("--work-dir", type=Path, default=OUTPUT_DIR / "_work")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "_work" / "mixed_audio.wav")
    args = parser.parse_args()

    res = mix_final_audio(args.raw_voice_wav, args.timeline, args.work_dir, args.out)
    print(f"Audio mixed -> {res['mixed_audio_wav']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
