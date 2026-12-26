"""Verify all local workspace dependencies, binaries, and cloud configuration."""

from __future__ import annotations

import importlib
import platform
import shutil
import sys
from pathlib import Path

from common import find_binary, get_logger, load_editing_settings, run_subprocess

logger = get_logger("check_env")

REQUIRED_MODULES = [
    "av",
    "cv2",
    "faster_whisper",
    "ctranslate2",
    "numpy",
    "PIL",
    "pysubs2",
    "soundfile",
    "boto3",
    "requests",
    "nacl",
    "keyring",
    "yaml",
    "pytest",
]


def run_health_check() -> dict[str, object]:
    report: dict[str, object] = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "modules": {},
        "binaries": {},
        "all_ok": True,
    }

    mod_status: dict[str, str] = {}
    for mod in REQUIRED_MODULES:
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "installed")
            mod_status[mod] = f"OK ({ver})"
        except Exception as exc:
            mod_status[mod] = f"MISSING ({exc})"
            report["all_ok"] = False
    report["modules"] = mod_status

    bin_status: dict[str, str] = {}
    for b in ("ffmpeg", "ffprobe"):
        try:
            p = find_binary(b)
            out = run_subprocess([p, "-version"]).stdout.splitlines()[0]
            bin_status[b] = f"OK ({out})"
        except Exception as exc:
            bin_status[b] = f"MISSING ({exc})"
            report["all_ok"] = False

    git_p = shutil.which("git")
    bin_status["git"] = f"OK ({git_p})" if git_p else "MISSING"
    if not git_p:
        report["all_ok"] = False
    report["binaries"] = bin_status

    cfg = load_editing_settings().get("cloud", {})
    report["cloud_configured"] = bool(cfg.get("endpoint_url") and cfg.get("bucket_name") and cfg.get("github_owner"))
    return report


if __name__ == "__main__":
    import json

    res = run_health_check()
    print(json.dumps(res, indent=2))
    sys.exit(0 if res["all_ok"] else 1)
