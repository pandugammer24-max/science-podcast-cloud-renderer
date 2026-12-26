# Autonomous Science Podcast Video Editing Workspace

Code-based, documentary-style podcast editing pipeline built directly inside the workspace using **Python**, **FFmpeg**, **faster-whisper**, **OpenCV**, **PyAV**, **pysubs2**, **Cloudflare R2 / S3**, and **GitHub Actions** cloud rendering.

## Core Capabilities

- **Cloud-Only Heavy Processing:** Media analysis, transcription, segmented FFmpeg editing, caption burn-in, audio mixing, and final MP4 rendering run on GitHub-hosted Ubuntu runners via `.github/workflows/podcast_render.yml`. Original videos and finished MP4s stay in private Cloudflare R2 / S3 storage—never in Git.
- **Permanent Circular Presenter Overlay:** Keeps Dr. Andrew Huberman's actual synchronized moving video visible in the top-right corner (~18% width, 1:1 facial proportion, anti-aliased circular crop, thin border, subtle shadow) throughout the entire video.
- **Transcript-Grounded Scientific Image Prompts:** Generates structured 16:9 English prompts with `Image ID`, timestamp, spoken sentence, scientific subject, negative prompt, and references. Externally supplied images are validated and linked by `Image ID`.
- **Premium Science Documentary Captions:** Bold modern sans-serif typography, white text with warm amber/yellow keyword highlighting, subtle dark backing/shadow, max 2 lines, bottom-center safe margin verified never to overlap the circular PiP. Exports `.srt`, `.vtt`, and burned-in `.ass` + selectable `mov_text` track.
- **Audio & SFX Engineering:** Highpass, 50/60 Hz hum removal, FFT noise reduction, EQ, compression, limiter, EBU R128 `-14 LUFS` loudness normalization, voice-priority sidechain ducking on mandatory licensed background music, and selective licensed SFX.
- **Mandatory Storyboard Approval Gate:** Generates a complete chronological HTML storyboard (`podcast_editor/project/storyboard/storyboard_review.html`) with actual extracted frames and composed PiP/caption previews. Final rendering is hard-locked until all scenes are explicitly approved; editing any approved scene automatically invalidates approval (`needs_reapproval`).

## Workspace Structure

```text
podcast_editor/
  scripts/          # Modular Python + FFmpeg pipeline scripts
  config/           # editing_settings.json, caption_settings.json, audio_settings.json
  assets/           # images/, footage/, music/, sfx/ (+ license manifests)
  project/          # transcript/, storyboard/, editing_decisions/, image_prompts/, reports/
  output/           # Downloaded final MP4, SRT, VTT, ASS
.github/workflows/  # podcast_render.yml & ci_verify.yml
```

## Quick Commands

```powershell
# 1. Verify environment & dependencies
python podcast_editor/scripts/check_env.py

# 2. Authenticate GitHub securely via browser OAuth Device Flow
python podcast_editor/scripts/github_cloud.py auth

# 3. Test Cloudflare R2 / S3 storage
python podcast_editor/scripts/upload_media.py test

# 4. Run full automated test suite
pytest -v tests/
```
