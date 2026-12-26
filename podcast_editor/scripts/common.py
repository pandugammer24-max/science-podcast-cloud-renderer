"""Shared configuration, logging, paths, credential access, and approval-gate utilities."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Optional

# Workspace paths
SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_PKG_DIR = SCRIPTS_DIR.parent
WORKSPACE_ROOT = PROJECT_PKG_DIR.parent

CONFIG_DIR = PROJECT_PKG_DIR / "config"
ASSETS_DIR = PROJECT_PKG_DIR / "assets"
PROJECT_DATA_DIR = PROJECT_PKG_DIR / "project"
OUTPUT_DIR = PROJECT_PKG_DIR / "output"
LOGS_DIR = WORKSPACE_ROOT / "logs"

TRANSCRIPT_DIR = PROJECT_DATA_DIR / "transcript"
STORYBOARD_DIR = PROJECT_DATA_DIR / "storyboard"
STORYBOARD_FRAMES_DIR = STORYBOARD_DIR / "frames"
EDITING_DECISIONS_DIR = PROJECT_DATA_DIR / "editing_decisions"
IMAGE_PROMPTS_DIR = PROJECT_DATA_DIR / "image_prompts"
REPORTS_DIR = PROJECT_DATA_DIR / "reports"

KEYRING_SERVICE = "AntigravityPodcastEditor.Credentials"


def ensure_workspace_dirs() -> None:
    for d in (
        CONFIG_DIR,
        ASSETS_DIR / "images",
        ASSETS_DIR / "footage",
        ASSETS_DIR / "music",
        ASSETS_DIR / "sfx",
        TRANSCRIPT_DIR,
        STORYBOARD_DIR,
        STORYBOARD_FRAMES_DIR,
        EDITING_DECISIONS_DIR,
        IMAGE_PROMPTS_DIR,
        REPORTS_DIR,
        OUTPUT_DIR,
        LOGS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def format_timestamp(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hrs:02d}:{mins:02d}:{secs:06.3f}"


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_editing_settings() -> dict[str, Any]:
    return load_json(CONFIG_DIR / "editing_settings.json", {})


def load_caption_settings() -> dict[str, Any]:
    return load_json(CONFIG_DIR / "caption_settings.json", {})


def load_audio_settings() -> dict[str, Any]:
    return load_json(CONFIG_DIR / "audio_settings.json", {})


class _RedactingFilter(logging.Filter):
    SENSITIVE_MARKERS = ("ghp_", "gho_", "github_pat_", "AKIA", "Bearer ", "AWS_SECRET")

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        for marker in self.SENSITIVE_MARKERS:
            if marker in msg:
                record.msg = "[REDACTED SENSITIVE VALUE]"
                record.args = ()
                break
        return True


def get_logger(name: str = "podcast_editor") -> logging.Logger:
    ensure_workspace_dirs()
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    redactor = _RedactingFilter()

    fh = RotatingFileHandler(LOGS_DIR / "pipeline.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    fh.addFilter(redactor)
    logger.addHandler(fh)

    eh = RotatingFileHandler(LOGS_DIR / "errors.log", maxBytes=2_000_000, backupCount=2, encoding="utf-8")
    eh.setLevel(logging.ERROR)
    eh.setFormatter(fmt)
    eh.addFilter(redactor)
    logger.addHandler(eh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    sh.addFilter(redactor)
    logger.addHandler(sh)
    return logger


def find_binary(name: str) -> str:
    """Locate ffmpeg/ffprobe cleanly on Windows or Linux."""
    found = shutil.which(name)
    if found:
        return found
    if os.name == "nt":
        candidates = [
            Path(f"C:/ffmpeg/bin/{name}.exe"),
            Path(f"C:/Program Files/ffmpeg/bin/{name}.exe"),
        ]
        for c in candidates:
            if c.exists():
                return str(c)
    raise FileNotFoundError(f"Required binary '{name}' not found on PATH or standard locations.")


def run_subprocess(cmd: list[str], check: bool = True, timeout: Optional[int] = None) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {proc.returncode}): {' '.join(cmd[:6])}...\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    return proc


def get_secret(key: str, env_var: Optional[str] = None) -> str:
    if env_var:
        val = os.environ.get(env_var, "").strip()
        if val:
            return val
    try:
        import keyring

        val = keyring.get_password(KEYRING_SERVICE, key)
        if val:
            return val.strip()
    except Exception:
        pass
    return ""


def set_secret(key: str, value: str) -> bool:
    try:
        import keyring

        keyring.set_password(KEYRING_SERVICE, key, value.strip())
        return True
    except Exception:
        return False


def assert_storyboard_approved(storyboard_path: Optional[Path] = None) -> dict[str, Any]:
    """
    HARD APPROVAL GATE:
    Raises PermissionError unless the storyboard exists, has >= 1 scene,
    is explicitly marked approved, has zero pending/rejected/needs_reapproval scenes,
    and all referenced audio/visual assets have verified licenses.
    """
    sb_path = storyboard_path or (STORYBOARD_DIR / "storyboard.json")
    if not sb_path.exists():
        raise PermissionError(f"Storyboard not found at {sb_path}. Generate and approve storyboard first.")

    sb = load_json(sb_path)
    if not sb.get("approved", False):
        raise PermissionError(
            "RENDER GATE LOCKED: Storyboard has not been explicitly approved by the user."
        )
    scenes = sb.get("scenes", [])
    if not scenes:
        raise PermissionError("RENDER GATE LOCKED: Storyboard contains no scenes.")

    unapproved = [
        f"Scene {sc.get('scene_number')} ({sc.get('approval_status')})"
        for sc in scenes
        if sc.get("approval_status") != "approved"
    ]
    if unapproved:
        raise PermissionError(
            "RENDER GATE LOCKED: Not all scenes are approved: " + ", ".join(unapproved[:10])
        )

    unlicensed = [
        f"Scene {sc.get('scene_number')} ({sc.get('asset_license_status')})"
        for sc in scenes
        if sc.get("asset_license_status") not in ("verified", "verified_user_owned", "licensed_royalty_free", "creative_commons")
    ]
    if unlicensed:
        raise PermissionError(
            "RENDER GATE LOCKED: Unverified asset license in: " + ", ".join(unlicensed[:10])
        )
    return sb
