"""GitHub Actions cloud runner entrypoint: runs heavy analysis or final render on Ubuntu runner via R2/S3."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from analyze_transcript import analyze_project_transcript
from common import (
    ASSETS_DIR,
    EDITING_DECISIONS_DIR,
    IMAGE_PROMPTS_DIR,
    OUTPUT_DIR,
    REPORTS_DIR,
    STORYBOARD_DIR,
    STORYBOARD_FRAMES_DIR,
    TRANSCRIPT_DIR,
    get_logger,
    load_json,
    save_json,
    utc_now_iso,
)
from generate_image_prompts import build_image_prompts
from generate_storyboard import generate_storyboard
from github_cloud import GitHubCloudClient
from inspect_media import inspect_and_save
from render_video import run_local_pipeline
from transcribe import transcribe_media

logger = get_logger("cloud_runner_entry")


def _get_r2():
    from upload_media import CloudStorageClient

    return CloudStorageClient()


def _publish_status(r2: Any, job_prefix: str, stage: str, progress: float, detail: str = "") -> None:
    status_file = REPORTS_DIR / "cloud_status.json"
    save_json(
        status_file,
        {
            "stage": stage,
            "progress_pct": progress,
            "detail": detail,
            "updated_at": utc_now_iso(),
        },
    )
    if r2 is not None:
        r2.upload_file(status_file, f"{job_prefix}/status.json")
    logger.info("CLOUD STAGE [%s %.0f%%]: %s", stage, progress, detail)


def _resolve_asset_id(assets: dict[str, int], name: str) -> int | None:
    if name in assets:
        return assets[name]
    import re as _re

    # Match GitHub's release asset name normalization (spaces/special chars -> dots)
    norm = _re.sub(r"[^A-Za-z0-9._-]+", ".", name).strip(".")
    norm = _re.sub(r"\.+", ".", norm)
    for k, aid in assets.items():
        if k == norm or k.lower() == norm.lower():
            return aid
    if ".part_" in name:
        suffix = name[name.rfind(".part_") :]
        for k, aid in assets.items():
            if k.endswith(suffix):
                return aid
    return None


def _download_github_asset_or_chunks(
    gh: GitHubCloudClient,
    assets: dict[str, int],
    asset_name: str,
    dest_path: Path,
) -> Path:
    dest_path = Path(dest_path).resolve()
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    direct_id = _resolve_asset_id(assets, asset_name)
    if direct_id is not None:
        return gh.download_staging_asset(direct_id, dest_path)
    manifest_name = f"{asset_name}.chunks.json"
    manifest_id = _resolve_asset_id(assets, manifest_name)
    if manifest_id is None:
        raise KeyError(f"Staging asset '{asset_name}' (or '{manifest_name}') not found in release assets.")
    manifest_p = dest_path.parent / f"_{manifest_name}"
    gh.download_staging_asset(manifest_id, manifest_p)
    manifest = load_json(manifest_p)
    with dest_path.open("wb") as out_f:
        for part_name in manifest.get("parts", []):
            part_id = _resolve_asset_id(assets, part_name)
            if part_id is None:
                raise KeyError(f"Chunk '{part_name}' not found in release assets.")
            part_p = dest_path.parent / f"_{part_name}"
            gh.download_staging_asset(part_id, part_p)
            out_f.write(part_p.read_bytes())
            part_p.unlink(missing_ok=True)
    manifest_p.unlink(missing_ok=True)
    return dest_path


def run_cloud_analyze(
    r2: Any,
    gh: GitHubCloudClient | None,
    staging_release_id: int | None,
    job_prefix: str,
    source_key: str,
    whisper_model: str,
) -> None:
    runner_tmp = Path("/tmp/podcast_runner_analyze") if os.name != "nt" else OUTPUT_DIR / "_runner_analyze"
    runner_tmp.mkdir(parents=True, exist_ok=True)
    local_src = runner_tmp / Path(source_key).name

    _publish_status(r2, job_prefix, "Media Analysis", 10.0, "Downloading source media to runner")
    if r2 is not None:
        r2.download_file(source_key, local_src)
    else:
        assert gh is not None and staging_release_id is not None
        assets = {a["name"]: a["id"] for a in gh.list_staging_assets(staging_release_id)}
        _download_github_asset_or_chunks(gh, assets, source_key, local_src)

    inspect_path = REPORTS_DIR / "media_inspection.json"
    inspect_and_save(local_src, inspect_path, check_faces=True)

    _publish_status(r2, job_prefix, "Transcribing", 35.0, f"Running faster-whisper ({whisper_model})")
    tr_path = TRANSCRIPT_DIR / "transcript.json"
    transcribe_media(local_src, model_size=whisper_model, device="cpu", compute_type="int8", out_path=tr_path)

    _publish_status(r2, job_prefix, "Media Analysis", 65.0, "Analyzing transcript & generating image prompts")
    an_path = EDITING_DECISIONS_DIR / "analysis.json"
    analyze_project_transcript(local_src, tr_path, an_path)
    build_image_prompts(an_path)

    _publish_status(r2, job_prefix, "Storyboard Ready", 85.0, "Extracting frames and building storyboard")
    generate_storyboard(local_src, inspect_path, an_path, extract_frames=True)

    if r2 is not None:
        for local_f, r_name in [
            (inspect_path, "media_inspection.json"),
            (tr_path, "transcript.json"),
            (an_path, "analysis.json"),
            (IMAGE_PROMPTS_DIR / "image_prompts.json", "image_prompts.json"),
            (IMAGE_PROMPTS_DIR / "image_prompts.md", "image_prompts.md"),
            (STORYBOARD_DIR / "storyboard.json", "storyboard.json"),
            (STORYBOARD_DIR / "storyboard_review.html", "storyboard_review.html"),
        ]:
            if local_f.exists():
                r2.upload_file(local_f, f"{job_prefix}/analysis/{r_name}")

        for frame in STORYBOARD_FRAMES_DIR.glob("*.jpg"):
            r2.upload_file(frame, f"{job_prefix}/analysis/frames/{frame.name}")

    _publish_status(r2, job_prefix, "Waiting for Approval", 100.0, "Storyboard ready for user review")
    shutil.rmtree(runner_tmp, ignore_errors=True)


def run_cloud_render(
    r2: Any,
    gh: GitHubCloudClient | None,
    staging_release_id: int | None,
    job_prefix: str,
    allow_4k: bool,
) -> None:
    runner_tmp = Path("/tmp/podcast_runner_render") if os.name != "nt" else OUTPUT_DIR / "_runner_render"
    runner_tmp.mkdir(parents=True, exist_ok=True)

    _publish_status(r2, job_prefix, "Preparing Render", 5.0, "Downloading approved storyboard & assets")
    bundle_path = runner_tmp / "bundle_manifest.json"
    sb_path = STORYBOARD_DIR / "storyboard.json"
    tr_path = TRANSCRIPT_DIR / "transcript.json"

    if r2 is not None:
        r2.download_file(f"{job_prefix}/bundle_manifest.json", bundle_path)
        r2.download_file(f"{job_prefix}/storyboard.json", sb_path)
        r2.download_file(f"{job_prefix}/transcript.json", tr_path)
        bundle = load_json(bundle_path)
        asset_map: dict[str, str] = bundle.get("asset_map", {})
        local_map: dict[str, str] = {}
        for orig_local, remote_key in asset_map.items():
            dl_dest = runner_tmp / "inputs" / Path(remote_key).name
            if not dl_dest.exists():
                r2.download_file(remote_key, dl_dest)
            local_map[orig_local] = str(dl_dest.resolve())
    else:
        assert gh is not None and staging_release_id is not None
        assets = {a["name"]: a["id"] for a in gh.list_staging_assets(staging_release_id)}
        _download_github_asset_or_chunks(gh, assets, "bundle_manifest.json", bundle_path)
        _download_github_asset_or_chunks(gh, assets, "storyboard.json", sb_path)
        _download_github_asset_or_chunks(gh, assets, "transcript.json", tr_path)
        bundle = load_json(bundle_path)
        asset_map = bundle.get("asset_map", {})
        local_map = {}
        for orig_local, asset_name in asset_map.items():
            dl_dest = runner_tmp / "inputs" / asset_name
            if not dl_dest.exists():
                _download_github_asset_or_chunks(gh, assets, asset_name, dl_dest)
            local_map[orig_local] = str(dl_dest.resolve())

    sb = load_json(sb_path)
    sb["source_file"] = local_map.get(sb["source_file"], sb["source_file"])
    music_entries = []
    sfx_entries = []
    for sc in sb.get("scenes", []):
        for field in ("main_visual_path", "music_file", "sfx_file"):
            old_v = sc.get(field, "")
            if old_v:
                if old_v in local_map:
                    sc[field] = local_map[old_v]
                else:
                    # Fallback match by basename across Windows/POSIX separators
                    bname = old_v.replace("\\", "/").rsplit("/", 1)[-1]
                    for k_orig, v_local in local_map.items():
                        if k_orig.replace("\\", "/").rsplit("/", 1)[-1] == bname:
                            sc[field] = v_local
                            break
        ps = sc.get("procedural_spec") or {}
        if ps.get("secondary_image_path"):
            old_s = ps["secondary_image_path"]
            if old_s in local_map:
                ps["secondary_image_path"] = local_map[old_s]
            else:
                bname = old_s.replace("\\", "/").rsplit("/", 1)[-1]
                for k_orig, v_local in local_map.items():
                    if k_orig.replace("\\", "/").rsplit("/", 1)[-1] == bname:
                        ps["secondary_image_path"] = v_local
                        break
        if sc.get("music_file"):
            music_entries.append({"file_path": sc["music_file"], "rights_confirmed": True})
        if sc.get("sfx_file"):
            sfx_entries.append({"file_path": sc["sfx_file"], "rights_confirmed": True})

    save_json(sb_path, sb)
    save_json(ASSETS_DIR / "music" / "manifest.json", {"asset_type": "music", "tracks": music_entries})
    save_json(ASSETS_DIR / "sfx" / "manifest.json", {"asset_type": "sfx", "effects": sfx_entries})

    _publish_status(r2, job_prefix, "Editing", 25.0, "Running segmented FFmpeg video editing & audio mixing")
    final_mp4 = OUTPUT_DIR / "final_podcast_documentary.mp4"
    report = run_local_pipeline(
        storyboard_path=sb_path,
        transcript_path=tr_path,
        output_mp4=final_mp4,
        allow_4k=allow_4k,
        cleanup_work=True,
    )

    if r2 is not None:
        _publish_status(r2, job_prefix, "Uploading Final Video", 90.0, "Uploading verified MP4, SRT, VTT, and QA report")
        r2.upload_file(final_mp4, f"{job_prefix}/outputs/final_podcast_documentary.mp4")
        for extra in (
            OUTPUT_DIR / "captions.srt",
            OUTPUT_DIR / "captions.vtt",
            REPORTS_DIR / "editing_report.json",
            REPORTS_DIR / "qa_report.json",
        ):
            if extra.exists():
                r2.upload_file(extra, f"{job_prefix}/outputs/{extra.name}")
    elif gh is not None and staging_release_id is not None:
        # Clean up input staging release once workflow artifacts upload the verified final MP4
        try:
            gh.delete_staging_release(staging_release_id)
        except Exception as exc:
            logger.warning("Failed to delete staging release %s: %s", staging_release_id, exc)

    _publish_status(r2, job_prefix, "Completed", 100.0, f"Verified MP4 ready ({report['qa_report']['media']['duration_s']}s)")
    shutil.rmtree(runner_tmp, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="GitHub Actions cloud runner pipeline entrypoint.")
    parser.add_argument("--mode", choices=["analyze", "render"], required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--job-prefix", required=True)
    parser.add_argument("--storage-backend", choices=["r2", "github"], default="r2")
    parser.add_argument("--staging-release-id", default="")
    parser.add_argument("--source-key", default="")
    parser.add_argument("--whisper-model", default="base")
    parser.add_argument("--allow-4k", default="false")
    args = parser.parse_args()

    r2 = _get_r2() if args.storage_backend == "r2" else None
    gh = None
    staging_id: int | None = int(args.staging_release_id) if args.staging_release_id else None
    if args.storage_backend == "github":
        repo_full = os.environ.get("GITHUB_REPOSITORY", "")
        owner, _, repo = repo_full.partition("/")
        gh = GitHubCloudClient(token=os.environ.get("GITHUB_TOKEN"), owner=owner or None, repo=repo or None)

    try:
        if args.mode == "analyze":
            if not args.source_key:
                raise ValueError("--source-key is required for analyze mode.")
            run_cloud_analyze(r2, gh, staging_id, args.job_prefix, args.source_key, args.whisper_model)
        else:
            run_cloud_render(r2, gh, staging_id, args.job_prefix, allow_4k=(args.allow_4k.lower() == "true"))
    except Exception as exc:
        logger.exception("Cloud job %s failed", args.job_id)
        try:
            _publish_status(r2, args.job_prefix, "Failed", 0.0, str(exc))
        except Exception:
            pass
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
