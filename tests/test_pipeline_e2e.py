"""Comprehensive automated tests for the Science Podcast Editing Pipeline, Approval Gate, and FFmpeg/QA output."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "podcast_editor" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import analyze_transcript
import build_timeline
import check_env
import common
import generate_captions
import generate_image_prompts
import generate_storyboard
import github_cloud
import inspect_media
import process_audio
import render_video
import transcribe
import verify_render


def _make_synthetic_media(tmp_dir: Path) -> dict[str, Path]:
    """Generate synthetic 1080p podcast clip (with moving speaker face circle), 16:9 science image, BGM, and SFX."""
    ffmpeg = common.find_binary("ffmpeg")
    src_mp4 = tmp_dir / "synthetic_podcast.mp4"
    bgm_wav = tmp_dir / "synthetic_bgm.wav"
    sfx_wav = tmp_dir / "synthetic_sfx.wav"
    sci_img = tmp_dir / "dopamine_pathway_test.png"

    # 8-second 1280x720 synthetic speaker clip with moving bright face oval + spoken-band 220Hz/440Hz tone & pause at 3.5-5.0s
    common.run_subprocess(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=#1E293B:s=1280x720:r=30:d=8",
            "-f",
            "lavfi",
            "-i",
            "sine=f=220:r=48000:d=8",
            "-vf",
            "drawbox=x='540+20*sin(t*2)':y='180+10*cos(t*2)':w=200:h=240:color=#F1C27D@1.0:t=fill,"
            "drawbox=x='590+20*sin(t*2)':y='250+10*cos(t*2)':w=25:h=20:color=#111827@1.0:t=fill,"
            "drawbox=x='665+20*sin(t*2)':y='250+10*cos(t*2)':w=25:h=20:color=#111827@1.0:t=fill",
            "-af",
            "volume='if(between(t,3.5,5.0),0.001,0.45)':eval=frame",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ac",
            "2",
            str(src_mp4),
        ]
    )

    # Synthetic licensed BGM (10s warm chord)
    common.run_subprocess(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=f=130.81:r=48000:d=10",
            "-f",
            "lavfi",
            "-i",
            "sine=f=196.00:r=48000:d=10",
            "-filter_complex",
            "[0:a][1:a]amix=inputs=2:duration=shortest,volume=0.25",
            "-ac",
            "2",
            str(bgm_wav),
        ]
    )

    # Synthetic licensed soft whoosh SFX (0.6s filtered noise sweep)
    common.run_subprocess(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "anoisesrc=d=0.6:c=pink:r=48000",
            "-af",
            "lowpass=f=900,afade=t=in:st=0:d=0.15,afade=t=out:st=0.2:d=0.4,volume=0.35",
            "-ac",
            "2",
            str(sfx_wav),
        ]
    )

    # Synthetic 1920x1080 scientific visual diagram (16:9)
    im = Image.new("RGB", (1920, 1080), (12, 18, 32))
    draw = ImageDraw.Draw(im)
    draw.ellipse((320, 220, 920, 820), outline=(245, 176, 65), width=6)
    draw.line((620, 520, 1280, 420), fill=(56, 189, 248), width=8)
    draw.ellipse((1180, 320, 1380, 520), outline=(56, 189, 248), width=6)
    im.save(sci_img)

    return {"src_mp4": src_mp4, "bgm_wav": bgm_wav, "sfx_wav": sfx_wav, "sci_img": sci_img}


def test_environment_health() -> None:
    rep = check_env.run_health_check()
    assert rep["all_ok"] is True, f"Missing dependencies: {rep}"


def test_full_pipeline_and_approval_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Isolate project working directories to tmp_path so real workspace stays clean
    assets_dir = tmp_path / "assets"
    proj_dir = tmp_path / "project"
    out_dir = tmp_path / "output"
    for sub in (
        assets_dir / "images",
        assets_dir / "music",
        assets_dir / "sfx",
        proj_dir / "transcript",
        proj_dir / "storyboard" / "frames",
        proj_dir / "editing_decisions",
        proj_dir / "image_prompts",
        proj_dir / "reports",
        out_dir,
    ):
        sub.mkdir(parents=True, exist_ok=True)

    for mod in (common, inspect_media, analyze_transcript, generate_image_prompts, generate_storyboard, build_timeline, generate_captions, process_audio, render_video, verify_render):
        if hasattr(mod, "ASSETS_DIR"):
            monkeypatch.setattr(mod, "ASSETS_DIR", assets_dir)
        if hasattr(mod, "TRANSCRIPT_DIR"):
            monkeypatch.setattr(mod, "TRANSCRIPT_DIR", proj_dir / "transcript")
        if hasattr(mod, "STORYBOARD_DIR"):
            monkeypatch.setattr(mod, "STORYBOARD_DIR", proj_dir / "storyboard")
        if hasattr(mod, "STORYBOARD_FRAMES_DIR"):
            monkeypatch.setattr(mod, "STORYBOARD_FRAMES_DIR", proj_dir / "storyboard" / "frames")
        if hasattr(mod, "EDITING_DECISIONS_DIR"):
            monkeypatch.setattr(mod, "EDITING_DECISIONS_DIR", proj_dir / "editing_decisions")
        if hasattr(mod, "IMAGE_PROMPTS_DIR"):
            monkeypatch.setattr(mod, "IMAGE_PROMPTS_DIR", proj_dir / "image_prompts")
        if hasattr(mod, "REPORTS_DIR"):
            monkeypatch.setattr(mod, "REPORTS_DIR", proj_dir / "reports")
        if hasattr(mod, "OUTPUT_DIR"):
            monkeypatch.setattr(mod, "OUTPUT_DIR", out_dir)

    media = _make_synthetic_media(tmp_path)

    # Register licensed BGM & SFX manifests
    common.save_json(
        assets_dir / "music" / "manifest.json",
        {
            "asset_type": "music",
            "tracks": [
                {
                    "file_path": str(media["bgm_wav"]),
                    "mood": "neuroscience_intellectual",
                    "rights_confirmed": True,
                    "license_source": "Synthetic Test Tone",
                }
            ],
        },
    )
    common.save_json(
        assets_dir / "sfx" / "manifest.json",
        {
            "asset_type": "sfx",
            "effects": [
                {
                    "file_path": str(media["sfx_wav"]),
                    "category": "soft_whoosh",
                    "rights_confirmed": True,
                    "license_source": "Synthetic Test SFX",
                }
            ],
        },
    )

    # 1. Inspect media
    insp_path = proj_dir / "reports" / "media_inspection.json"
    insp = inspect_media.inspect_and_save(media["src_mp4"], insp_path, check_faces=True)
    assert insp["media"]["width"] == 1280
    assert insp["media"]["duration_s"] >= 7.5

    # 2. Save deterministic transcript fixture matching synthetic spoken timing
    tr_path = proj_dir / "transcript" / "transcript.json"
    common.save_json(
        tr_path,
        {
            "source_file": str(media["src_mp4"]),
            "language": "en",
            "segment_count": 2,
            "low_confidence_count": 0,
            "segments": [
                {
                    "segment_index": 1,
                    "start_s": 0.2,
                    "end_s": 3.4,
                    "text": "Dopamine drives motivation across the ventral tegmental area and striatum.",
                    "edited_text": "",
                    "confidence": 0.95,
                    "low_confidence": False,
                    "words": [
                        {"word": "Dopamine", "start": 0.2, "end": 0.7, "probability": 0.97},
                        {"word": "drives", "start": 0.75, "end": 1.1, "probability": 0.95},
                        {"word": "motivation", "start": 1.15, "end": 1.7, "probability": 0.94},
                        {"word": "across", "start": 1.75, "end": 2.0, "probability": 0.95},
                        {"word": "the", "start": 2.05, "end": 2.2, "probability": 0.98},
                        {"word": "striatum.", "start": 2.25, "end": 3.3, "probability": 0.92},
                    ],
                },
                {
                    "segment_index": 2,
                    "start_s": 5.1,
                    "end_s": 7.8,
                    "text": "Neuroplasticity strengthens synapses through focused attention.",
                    "edited_text": "",
                    "confidence": 0.94,
                    "low_confidence": False,
                    "words": [
                        {"word": "Neuroplasticity", "start": 5.1, "end": 5.8, "probability": 0.94},
                        {"word": "strengthens", "start": 5.85, "end": 6.4, "probability": 0.95},
                        {"word": "synapses", "start": 6.45, "end": 7.0, "probability": 0.93},
                        {"word": "through", "start": 7.05, "end": 7.3, "probability": 0.96},
                        {"word": "attention.", "start": 7.35, "end": 7.8, "probability": 0.94},
                    ],
                },
            ],
        },
    )

    # 3. Analyze transcript & generate image prompts
    an_path = proj_dir / "editing_decisions" / "analysis.json"
    an = analyze_transcript.analyze_project_transcript(media["src_mp4"], tr_path, an_path)
    assert len(an["silences"]) >= 1
    assert len(an["visual_opportunities"]) >= 1

    prompts_json = proj_dir / "image_prompts" / "image_prompts.json"
    prompts = generate_image_prompts.build_image_prompts(an_path, prompts_json, proj_dir / "image_prompts" / "image_prompts.md", min_gap_s=2.0)
    assert len(prompts) >= 1
    img_id = prompts[0]["image_id"]
    generate_image_prompts.import_user_image(img_id, media["sci_img"], approve=True, prompts_path=prompts_json)

    # 4. Generate storyboard + HTML review
    sb_path = proj_dir / "storyboard" / "storyboard.json"
    sb = generate_storyboard.generate_storyboard(
        media["src_mp4"],
        inspection_path=insp_path,
        analysis_path=an_path,
        prompts_path=prompts_json,
        out_json=sb_path,
        extract_frames=True,
    )
    assert sb["approved"] is False
    assert (proj_dir / "storyboard" / "storyboard_review.html").exists()

    # 5. HARD APPROVAL GATE TEST: unapproved storyboard MUST fail build_timeline & render_video
    with pytest.raises(PermissionError, match="RENDER GATE LOCKED"):
        build_timeline.build_timeline(sb_path, proj_dir / "editing_decisions" / "timeline.json")

    with pytest.raises(PermissionError, match="RENDER GATE LOCKED"):
        render_video.run_local_pipeline(sb_path, tr_path, out_dir / "blocked.mp4")

    # 6. Approve all scenes, then edit scene 1 -> MUST invalidate approval to needs_reapproval!
    sb_approved = generate_storyboard.set_scene_approval(None, "approved", sb_path)
    assert sb_approved["approved"] is True

    sb_edited = generate_storyboard.update_scene_edit(1, {"zoom_factor": 1.08}, sb_path)
    assert sb_edited["approved"] is False
    assert sb_edited["scenes"][0]["approval_status"] == "needs_reapproval"

    with pytest.raises(PermissionError, match="RENDER GATE LOCKED"):
        build_timeline.build_timeline(sb_path, proj_dir / "editing_decisions" / "timeline.json")

    # 7. Re-approve all scenes and execute full FFmpeg editing + audio mix + caption burn-in + QA verification!
    generate_storyboard.set_scene_approval(None, "approved", sb_path)
    final_mp4 = out_dir / "final_test_output.mp4"
    report = render_video.run_local_pipeline(
        storyboard_path=sb_path,
        transcript_path=tr_path,
        output_mp4=final_mp4,
        allow_4k=False,
        cleanup_work=True,
    )

    assert final_mp4.exists()
    assert report["qa_report"]["passed"] is True
    assert report["qa_report"]["media"]["width"] == 1920
    assert report["qa_report"]["media"]["height"] == 1080
    assert report["qa_report"]["media"]["video_codec"] == "h264"
    assert report["qa_report"]["media"]["audio_codec"] == "aac"
    assert report["qa_report"]["pip_caption_geometry"]["overlaps"] is False
    assert (out_dir / "captions.srt").exists()
    assert (out_dir / "captions.vtt").exists()


def test_github_secret_encryption_and_wav_extract(tmp_path: Path) -> None:
    import base64
    from nacl import public

    priv = public.PrivateKey.generate()
    pub_b64 = base64.b64encode(bytes(priv.public_key)).decode("utf-8")
    enc_b64 = github_cloud._encrypt_secret_libsodium(pub_b64, "test_r2_secret_value")
    decrypted = public.SealedBox(priv).decrypt(base64.b64decode(enc_b64)).decode("utf-8")
    assert decrypted == "test_r2_secret_value"

    # Verify speech WAV extraction from synthetic video
    media = _make_synthetic_media(tmp_path)
    wav_out = transcribe.extract_speech_wav(media["src_mp4"], tmp_path / "speech_16k.wav")
    assert wav_out.exists() and wav_out.stat().st_size > 1000


def test_procedural_pipe_and_capcut_word_limit(tmp_path: Path) -> None:
    import edit_video

    media = _make_synthetic_media(tmp_path)
    seg_out = tmp_path / "proc_seg.mp4"
    scene = {
        "scene_number": 1,
        "src_start_s": 0.0,
        "src_end_s": 1.0,
        "main_visual_type": "approved_image",
        "main_visual_path": str(media["sci_img"]),
        "pip_visible": False,
        "procedural_spec": {"visual_kind": "neural_network_anim", "seed": 7},
    }
    out_spec = {"width": 640, "height": 360, "fps": 30.0, "video_codec": "libx264"}
    pip_spec = {"width_ratio": 0.18, "position": "top-right", "margin_x_ratio": 0.03, "margin_y_ratio": 0.04}
    res = edit_video.render_segment(
        scene,
        media["src_mp4"],
        out_spec,
        pip_spec,
        tmp_path / "m.png",
        tmp_path / "r.png",
        seg_out,
        exact_frames=30,
    )
    assert res.exists() and res.stat().st_size > 1000

    # Verify CapCut max 4-5 words per caption cue
    words = [
        {"word": w, "out_start_s": i * 0.3, "out_end_s": (i + 1) * 0.3}
        for i, w in enumerate("Inhale deeply through your nose and exhale completely through thinly pursed lips now".split())
    ]
    cues = generate_captions._group_words_into_lines(words, max_chars_per_line=22, max_lines=2, max_words_per_cue=4, hard_max_words=5)
    assert all(len(c["plain_text"].split()) <= 5 for c in cues)


def test_multi_section_bgm_crossfade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify multi-track music acrossfade filtergraph binds [-map [bgm_out]] cleanly in FFmpeg."""
    media = _make_synthetic_media(tmp_path)
    assets_dir = tmp_path / "assets"
    (assets_dir / "music").mkdir(parents=True)
    (assets_dir / "sfx").mkdir(parents=True)
    bgm2 = assets_dir / "music" / "bgm2.wav"
    bgm2.write_bytes(media["bgm_wav"].read_bytes())
    common.save_json(
        assets_dir / "music" / "manifest.json",
        {
            "tracks": [
                {"file_path": str(media["bgm_wav"]), "rights_confirmed": True},
                {"file_path": str(bgm2), "rights_confirmed": True},
            ]
        },
    )
    common.save_json(assets_dir / "sfx" / "manifest.json", {"effects": [{"file_path": str(media["sfx_wav"]), "rights_confirmed": True}]})
    monkeypatch.setattr(process_audio, "ASSETS_DIR", assets_dir)

    raw_voice = tmp_path / "voice.wav"
    common.run_subprocess([common.find_binary("ffmpeg"), "-y", "-i", str(media["src_mp4"]), "-vn", "-ac", "2", "-ar", "48000", "-t", "5", str(raw_voice)])
    tl_path = tmp_path / "timeline.json"
    common.save_json(
        tl_path,
        {
            "total_duration_s": 5.0,
            "scenes": [
                {"scene_number": 1, "out_start_s": 0.0, "out_end_s": 2.5, "music_file": str(media["bgm_wav"]), "sfx_file": ""},
                {"scene_number": 2, "out_start_s": 2.5, "out_end_s": 5.0, "music_file": str(bgm2), "sfx_file": str(media["sfx_wav"])},
            ],
        },
    )
    res = process_audio.mix_final_audio(raw_voice, timeline_path=tl_path, work_dir=tmp_path / "work")
    assert Path(res["mixed_audio_wav"]).exists() and res["music_sections"] == 2


def test_caption_sync_preserves_words_and_splits_pauses(tmp_path: Path) -> None:
    """Ensure edited_text keeps Whisper word timings and cues never bridge >=0.4s pauses."""
    raw_words = [
        {"word": " just", "start": 10.0, "end": 10.2, "probability": 0.99},
        {"word": " slightly.", "start": 10.2, "end": 10.6, "probability": 0.99},
        {"word": " Now", "start": 15.0, "end": 15.3, "probability": 0.99},
        {"word": " move", "start": 15.3, "end": 15.6, "probability": 0.99},
    ]
    aligned = generate_captions._align_edited_text_to_words("just nod. Now move", raw_words, 10.0, 15.6)
    assert aligned[2]["word"] == "Now" and aligned[2]["start"] == pytest.approx(15.0, abs=0.05)

    mapped = [{"word": w["word"], "out_start_s": w["start"], "out_end_s": w["end"]} for w in aligned]
    cues = generate_captions._group_words_into_lines(mapped, max_chars_per_line=28, max_lines=1, max_words_per_cue=4, hard_max_words=4)
    assert len(cues) == 2
    assert cues[0]["end_s"] <= 11.0
    assert cues[1]["start_s"] >= 14.9




