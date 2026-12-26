"""Final video rendering orchestrator: enforces storyboard approval gate, runs FFmpeg final composite or dispatches GitHub Actions cloud render."""

from __future__ import annotations

import argparse
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any

from build_timeline import build_timeline
from common import (
    EDITING_DECISIONS_DIR,
    OUTPUT_DIR,
    REPORTS_DIR,
    STORYBOARD_DIR,
    TRANSCRIPT_DIR,
    assert_storyboard_approved,
    find_binary,
    get_logger,
    load_caption_settings,
    load_editing_settings,
    load_json,
    run_subprocess,
    save_json,
    utc_now_iso,
)
from edit_video import execute_timeline_edits
from generate_captions import generate_captions
from process_audio import mix_final_audio
from verify_render import verify_final_video

logger = get_logger("render_video")


def _escape_ass_filter_path(path: Path) -> str:
    """Escape path for FFmpeg libass filter on both Windows and Linux."""
    s = str(path.resolve()).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        s = s[0] + "\\:" + s[2:]
    return s.replace("'", "\\'")


def encode_final_mp4(
    edited_video_path: Path,
    mixed_audio_wav: Path,
    ass_path: Path,
    srt_path: Path,
    timeline: dict[str, Any],
    final_mp4_path: Path,
) -> Path:
    """Burn in documentary captions, mux mixed audio + selectable SRT track, and produce YouTube-ready H.264 MP4."""
    ffmpeg = find_binary("ffmpeg")
    out_spec = timeline["output_spec"]
    cap_cfg = load_caption_settings()

    burn_in = bool(cap_cfg.get("burn_in", True))
    vcodec = out_spec.get("video_codec", "libx264")
    crf = str(out_spec.get("crf", 18))
    preset = out_spec.get("x264_preset", "medium")
    acodec = out_spec.get("audio_codec", "aac")
    abitrate = out_spec.get("audio_bitrate", "192k")
    sr = str(out_spec.get("audio_sample_rate", 48000))

    final_mp4_path.parent.mkdir(parents=True, exist_ok=True)

    cmd: list[str] = [
        ffmpeg,
        "-y",
        "-i",
        str(edited_video_path),
        "-i",
        str(mixed_audio_wav),
        "-i",
        str(srt_path),
    ]
    if burn_in and ass_path.exists():
        escaped_ass = _escape_ass_filter_path(ass_path)
        cmd.extend(["-vf", f"ass='{escaped_ass}'"])
    else:
        cmd.extend(["-c:v", "copy"])

    if burn_in:
        cmd.extend(["-c:v", vcodec, "-crf", crf, "-preset", preset, "-pix_fmt", "yuv420p"])

    cmd.extend(
        [
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map",
            "2:s:0",
            "-c:a",
            acodec,
            "-b:a",
            abitrate,
            "-ar",
            sr,
            "-c:s",
            "mov_text",
            "-metadata:s:s:0",
            "language=eng",
            "-movflags",
            "+faststart",
            "-t",
            f"{float(timeline.get('total_duration_s', 0.0)):.3f}",
            str(final_mp4_path),
        ]
    )
    run_subprocess(cmd)
    return final_mp4_path


def run_local_pipeline(
    storyboard_path: Path = STORYBOARD_DIR / "storyboard.json",
    transcript_path: Path = TRANSCRIPT_DIR / "transcript.json",
    output_mp4: Path = OUTPUT_DIR / "final_podcast_documentary.mp4",
    allow_4k: bool = False,
    cleanup_work: bool = False,
) -> dict[str, Any]:
    """
    Execute the complete approved editing + caption + audio + final render + QA pipeline.
    Runs inside GitHub Actions Ubuntu cloud runners (and synthetic Phase 5 tests).
    """
    assert_storyboard_approved(storyboard_path)

    timeline_path = EDITING_DECISIONS_DIR / "timeline.json"
    timeline = build_timeline(storyboard_path, timeline_path, allow_4k=allow_4k)

    work_dir = output_mp4.parent / "_work"
    edit_res = execute_timeline_edits(timeline_path, work_dir=work_dir, resume_checkpoint=True, storyboard_path=storyboard_path)
    audio_res = mix_final_audio(Path(edit_res["edited_voice_wav"]), timeline_path, work_dir=work_dir)
    cap_res = generate_captions(transcript_path, timeline_path, out_dir=OUTPUT_DIR)

    encode_final_mp4(
        edited_video_path=Path(edit_res["edited_video_path"]),
        mixed_audio_wav=Path(audio_res["mixed_audio_wav"]),
        ass_path=Path(cap_res["ass_path"]),
        srt_path=Path(cap_res["srt_path"]),
        timeline=timeline,
        final_mp4_path=output_mp4,
    )

    qa_report = verify_final_video(output_mp4, timeline_path=timeline_path)
    if not qa_report.get("passed", False):
        raise RuntimeError(f"Final export failed QA verification: {qa_report.get('failures')}")

    editing_report = {
        "completed_at": utc_now_iso(),
        "storyboard_version": timeline["storyboard_version"],
        "output_mp4": str(output_mp4),
        "captions_srt": cap_res["srt_path"],
        "captions_vtt": cap_res["vtt_path"],
        "edit_summary": edit_res,
        "audio_summary": audio_res,
        "qa_report": qa_report,
    }
    save_json(REPORTS_DIR / "editing_report.json", editing_report)

    if cleanup_work and work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)

    logger.info("Pipeline completed & verified -> %s", output_mp4)
    return editing_report


def _r2_is_configured() -> bool:
    from common import get_secret

    cfg = load_editing_settings().get("cloud", {})
    return bool(
        cfg.get("endpoint_url")
        and cfg.get("bucket_name")
        and get_secret("r2_access_key_id", "R2_ACCESS_KEY_ID")
        and get_secret("r2_secret_access_key", "R2_SECRET_ACCESS_KEY")
    )


def dispatch_cloud_render(
    storyboard_path: Path = STORYBOARD_DIR / "storyboard.json",
    transcript_path: Path = TRANSCRIPT_DIR / "transcript.json",
    allow_4k: bool = False,
) -> dict[str, Any]:
    """
    Validate storyboard approval gate, upload all approved assets & timeline to R2/S3
    (or private GitHub draft-release staging if R2/S3 is skipped),
    and trigger GitHub Actions workflow_dispatch on the private repository.
    Never silently falls back to local rendering if cloud dispatch fails.
    """
    from github_cloud import GitHubCloudClient

    sb = assert_storyboard_approved(storyboard_path)
    timeline_path = EDITING_DECISIONS_DIR / "timeline.json"
    timeline = build_timeline(storyboard_path, timeline_path, allow_4k=allow_4k)

    job_id = f"job-{uuid.uuid4().hex[:10]}"
    cfg = load_editing_settings().get("cloud", {})
    prefix = cfg.get("prefix", "podcast-editor").strip("/")
    job_prefix = f"{prefix}/jobs/{job_id}"

    gh = GitHubCloudClient()
    use_r2 = _r2_is_configured()
    source_local = Path(timeline["source_file"]).resolve()

    if use_r2:
        from upload_media import CloudStorageClient

        r2 = CloudStorageClient()
        source_key = f"{job_prefix}/inputs/source_{source_local.name}"
        r2.upload_file(source_local, source_key)

        asset_map: dict[str, str] = {str(source_local): source_key, timeline["source_file"]: source_key}
        for sc in timeline["scenes"]:
            for key_field in ("main_visual_path", "music_file", "sfx_file"):
                val = sc.get(key_field, "")
                if val:
                    lp = str(Path(val).resolve())
                    if lp not in asset_map:
                        rkey = f"{job_prefix}/inputs/assets/{Path(lp).name}"
                        r2.upload_file(Path(lp), rkey)
                        asset_map[lp] = rkey
                    asset_map[val] = asset_map[lp]
            sec_img = (sc.get("procedural_spec") or {}).get("secondary_image_path", "")
            if sec_img:
                lp = str(Path(sec_img).resolve())
                if lp not in asset_map:
                    rkey = f"{job_prefix}/inputs/assets/{Path(lp).name}"
                    r2.upload_file(Path(lp), rkey)
                    asset_map[lp] = rkey
                asset_map[sec_img] = asset_map[lp]

        bundle_manifest = {
            "job_id": job_id,
            "created_at": utc_now_iso(),
            "source_key": source_key,
            "asset_map": asset_map,
            "allow_4k": allow_4k,
        }
        manifest_local = EDITING_DECISIONS_DIR / f"_cloud_bundle_{job_id}.json"
        save_json(manifest_local, bundle_manifest)
        r2.upload_file(manifest_local, f"{job_prefix}/bundle_manifest.json")
        r2.upload_file(storyboard_path, f"{job_prefix}/storyboard.json")
        r2.upload_file(timeline_path, f"{job_prefix}/timeline.json")
        r2.upload_file(transcript_path, f"{job_prefix}/transcript.json")
        manifest_local.unlink(missing_ok=True)

        dispatch_res = gh.trigger_render_workflow(
            job_id=job_id,
            job_prefix=job_prefix,
            storyboard_version=str(sb["version"]),
            allow_4k=allow_4k,
            storage_backend="r2",
        )
        staging_id = ""
    else:
        import re as _re

        rel = gh.create_staging_release(job_id)
        staging_id = str(rel["id"])
        safe_src = _re.sub(r"[^A-Za-z0-9._-]+", "_", source_local.name)
        src_asset_name = f"source_{safe_src}"
        gh.upload_staging_file_resumable(rel["id"], source_local, src_asset_name)
        asset_map = {str(source_local): src_asset_name, timeline["source_file"]: src_asset_name}
        for sc in timeline["scenes"]:
            for key_field in ("main_visual_path", "music_file", "sfx_file"):
                val = sc.get(key_field, "")
                if val:
                    lp = str(Path(val).resolve())
                    if lp not in asset_map:
                        safe_a = _re.sub(r"[^A-Za-z0-9._-]+", "_", Path(lp).name)
                        aname = f"asset_{len(asset_map)}_{safe_a}"
                        gh.upload_staging_file_resumable(rel["id"], Path(lp), aname)
                        asset_map[lp] = aname
                    asset_map[val] = asset_map[lp]
            sec_img = (sc.get("procedural_spec") or {}).get("secondary_image_path", "")
            if sec_img:
                lp = str(Path(sec_img).resolve())
                if lp not in asset_map:
                    safe_a = _re.sub(r"[^A-Za-z0-9._-]+", "_", Path(lp).name)
                    aname = f"asset_{len(asset_map)}_{safe_a}"
                    gh.upload_staging_file_resumable(rel["id"], Path(lp), aname)
                    asset_map[lp] = aname
                asset_map[sec_img] = asset_map[lp]

        bundle_manifest = {
            "job_id": job_id,
            "created_at": utc_now_iso(),
            "source_key": src_asset_name,
            "asset_map": asset_map,
            "allow_4k": allow_4k,
        }
        manifest_local = EDITING_DECISIONS_DIR / f"_cloud_bundle_{job_id}.json"
        save_json(manifest_local, bundle_manifest)
        gh.upload_staging_asset(rel["id"], manifest_local, "bundle_manifest.json")
        gh.upload_staging_asset(rel["id"], storyboard_path, "storyboard.json")
        gh.upload_staging_asset(rel["id"], timeline_path, "timeline.json")
        gh.upload_staging_asset(rel["id"], transcript_path, "transcript.json")
        manifest_local.unlink(missing_ok=True)

        dispatch_res = gh.trigger_render_workflow(
            job_id=job_id,
            job_prefix=job_prefix,
            storyboard_version=str(sb["version"]),
            allow_4k=allow_4k,
            storage_backend="github",
            staging_release_id=staging_id,
        )

    job_record = {
        "job_id": job_id,
        "job_prefix": job_prefix,
        "storage_backend": "r2" if use_r2 else "github",
        "staging_release_id": staging_id,
        "status": "Preparing Render",
        "github_dispatch": dispatch_res,
        "created_at": utc_now_iso(),
    }
    save_json(REPORTS_DIR / f"cloud_job_{job_id}.json", job_record)
    logger.info("Dispatched cloud render job %s (backend=%s) -> GitHub Actions", job_id, job_record["storage_backend"])
    return job_record


def dispatch_cloud_analyze(source_video: Path, whisper_model: str = "base") -> dict[str, Any]:
    """Upload source podcast video to R2 or private draft-release staging and run cloud transcription/analysis."""
    from github_cloud import GitHubCloudClient

    source_local = Path(source_video).resolve()
    if not source_local.exists():
        raise FileNotFoundError(f"Source video not found: {source_local}")

    job_id = f"analyze-{uuid.uuid4().hex[:10]}"
    cfg = load_editing_settings().get("cloud", {})
    prefix = cfg.get("prefix", "podcast-editor").strip("/")
    job_prefix = f"{prefix}/jobs/{job_id}"

    gh = GitHubCloudClient()
    use_r2 = _r2_is_configured()
    if use_r2:
        from upload_media import CloudStorageClient

        r2 = CloudStorageClient()
        source_key = f"{job_prefix}/inputs/source_{source_local.name}"
        r2.upload_file(source_local, source_key)
        dispatch_res = gh.trigger_render_workflow(
            job_id=job_id,
            job_prefix=job_prefix,
            storyboard_version="0",
            mode="analyze",
            storage_backend="r2",
            source_key=source_key,
            whisper_model=whisper_model,
        )
        staging_id = ""
    else:
        import re as _re

        existing_rels = gh.session.get(f"https://api.github.com/repos/{gh.owner}/{gh.repo}/releases", timeout=20).json()
        rel = next((r for r in existing_rels if r.get("tag_name") == f"staging-{job_id}"), None)
        if rel is None:
            rel = gh.create_staging_release(job_id)
        staging_id = str(rel["id"])
        safe_src = _re.sub(r"[^A-Za-z0-9._-]+", "_", source_local.name)
        src_name = f"source_{safe_src}"
        gh.upload_staging_file_resumable(rel["id"], source_local, src_name)
        dispatch_res = gh.trigger_render_workflow(
            job_id=job_id,
            job_prefix=job_prefix,
            storyboard_version="0",
            mode="analyze",
            storage_backend="github",
            staging_release_id=staging_id,
            source_key=src_name,
            whisper_model=whisper_model,
        )

    rec = {
        "job_id": job_id,
        "job_prefix": job_prefix,
        "storage_backend": "r2" if use_r2 else "github",
        "staging_release_id": staging_id,
        "status": "Media Analysis",
        "github_dispatch": dispatch_res,
        "created_at": utc_now_iso(),
    }
    save_json(REPORTS_DIR / f"cloud_job_{job_id}.json", rec)
    logger.info("Dispatched cloud analyze job %s (backend=%s)", job_id, rec["storage_backend"])
    return rec


def main() -> int:
    parser = argparse.ArgumentParser(description="Render approved podcast timeline locally (runner) or via GitHub Actions cloud.")
    parser.add_argument("--mode", choices=["local-pipeline", "cloud-dispatch"], default="cloud-dispatch")
    parser.add_argument("--storyboard", type=Path, default=STORYBOARD_DIR / "storyboard.json")
    parser.add_argument("--transcript", type=Path, default=TRANSCRIPT_DIR / "transcript.json")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "final_podcast_documentary.mp4")
    parser.add_argument("--4k", dest="allow_4k", action="store_true")
    parser.add_argument("--cleanup-work", action="store_true")
    args = parser.parse_args()

    if args.mode == "cloud-dispatch":
        res = dispatch_cloud_render(args.storyboard, args.transcript, allow_4k=args.allow_4k)
        print(f"Cloud render dispatched: job_id={res['job_id']} | prefix={res['job_prefix']}")
    else:
        res = run_local_pipeline(
            args.storyboard,
            args.transcript,
            args.out,
            allow_4k=args.allow_4k,
            cleanup_work=args.cleanup_work,
        )
        print(f"Render complete & verified: {res['output_mp4']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
