"""Generate original, 100% copyright-free (CC0) documentary ambient music beds and restrained cinematic SFX."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from common import ASSETS_DIR, get_logger, save_json

logger = get_logger("generate_cc0_audio_assets")
SR = 48000


def _adsr_loop_pad(freqs: list[float], duration_s: float = 48.0, seed: int = 7) -> np.ndarray:
    """Synthesize a warm, restrained documentary ambient chord progression in stereo."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, duration_s, int(SR * duration_s), endpoint=False)
    left = np.zeros_like(t)
    right = np.zeros_like(t)

    # 4-chord cycle across duration_s
    chord_len = duration_s / 4.0
    progression = [
        [freqs[0], freqs[0] * 1.5, freqs[0] * 1.1892, freqs[0] * 2.2449],  # minor add9
        [freqs[0] * 0.8909, freqs[0] * 1.3348, freqs[0] * 1.7818, freqs[0] * 2.0],
        [freqs[0] * 0.7937, freqs[0] * 1.1892, freqs[0] * 1.5, freqs[0] * 1.7818],
        [freqs[0] * 0.8909, freqs[0] * 1.3348, freqs[0] * 1.6818, freqs[0] * 2.0],
    ]

    for c_idx, chord in enumerate(progression):
        c_start = c_idx * chord_len
        c_end = (c_idx + 1) * chord_len
        mask = np.clip((t - c_start) / 2.2, 0.0, 1.0) * np.clip((c_end - t) / 2.2, 0.0, 1.0)
        # Smooth cosine crossfade envelope
        mask = 0.5 - 0.5 * np.cos(np.pi * mask)
        for f in chord:
            detune = rng.uniform(-0.0025, 0.0025)
            phase_l = rng.uniform(0, 2 * np.pi)
            phase_r = rng.uniform(0, 2 * np.pi)
            lfo = 0.82 + 0.18 * np.sin(2 * np.pi * rng.uniform(0.06, 0.14) * t + phase_l)
            tone_l = np.sin(2 * np.pi * f * (1.0 + detune) * t + phase_l) + 0.25 * np.sin(2 * np.pi * f * 2.0 * t + phase_l)
            tone_r = np.sin(2 * np.pi * f * (1.0 - detune) * t + phase_r) + 0.25 * np.sin(2 * np.pi * f * 2.0 * t + phase_r)
            left += (tone_l * lfo * mask) / (len(chord) * 2.2)
            right += (tone_r * lfo * mask) / (len(chord) * 2.2)

    # Gentle warm sub-bass root pulse
    sub_env = 0.5 - 0.5 * np.cos(2 * np.pi * (t / chord_len))
    sub = 0.14 * np.sin(2 * np.pi * (freqs[0] * 0.5) * t) * (0.4 + 0.6 * sub_env)
    left += sub
    right += sub

    # Normalize safely to -16 dBFS peak for clean headroom
    stereo = np.stack([left, right], axis=1)
    peak = np.max(np.abs(stereo)) or 1.0
    stereo = (stereo / peak) * 0.16
    return stereo.astype(np.float32)


def _soft_whoosh(duration_s: float = 0.85, seed: int = 11) -> np.ndarray:
    """Synthesize a soft documentary transition whoosh using smoothed filtered noise."""
    rng = np.random.default_rng(seed)
    n = int(SR * duration_s)
    t = np.linspace(0.0, duration_s, n, endpoint=False)
    noise_l = rng.normal(0.0, 1.0, n)
    noise_r = rng.normal(0.0, 1.0, n)

    # Moving-average lowpass smoothing for warm air whoosh (zero harsh hiss)
    win = 45
    kernel = np.ones(win) / win
    smooth_l = np.convolve(noise_l, kernel, mode="same")
    smooth_r = np.convolve(noise_r, kernel, mode="same")
    # Second pass for warmer roll-off
    smooth_l = np.convolve(smooth_l, kernel, mode="same")
    smooth_r = np.convolve(smooth_r, kernel, mode="same")

    env = np.sin(np.pi * (t / duration_s)) ** 2.2
    sub_thump = 0.15 * np.sin(2 * np.pi * 68.0 * t) * np.exp(-((t - duration_s * 0.48) ** 2) / (2 * 0.09 ** 2))
    stereo = np.stack([smooth_l * env + sub_thump, smooth_r * env + sub_thump], axis=1)
    peak = np.max(np.abs(stereo)) or 1.0
    return ((stereo / peak) * 0.25).astype(np.float32)


def _gentle_accent(duration_s: float = 1.4, freq: float = 293.66) -> np.ndarray:
    """Synthesize a subtle warm documentary chime/accent for visual transitions."""
    n = int(SR * duration_s)
    t = np.linspace(0.0, duration_s, n, endpoint=False)
    env = np.clip(t / 0.03, 0.0, 1.0) * np.exp(-3.0 * t)
    sig_l = (0.7 * np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(2 * np.pi * (freq * 1.5) * t)) * env
    sig_r = (0.7 * np.sin(2 * np.pi * (freq * 1.002) * t) + 0.3 * np.sin(2 * np.pi * (freq * 1.5) * t)) * env
    stereo = np.stack([sig_l, sig_r], axis=1)
    peak = np.max(np.abs(stereo)) or 1.0
    return ((stereo / peak) * 0.22).astype(np.float32)


def generate_and_register_all() -> dict[str, object]:
    music_dir = ASSETS_DIR / "music"
    sfx_dir = ASSETS_DIR / "sfx"
    music_dir.mkdir(parents=True, exist_ok=True)
    sfx_dir.mkdir(parents=True, exist_ok=True)

    tracks_spec = [
        ("ambient_nsdr_calm.wav", "minimal_ambient_science", [146.83], 48.0, 7),
        ("neuroscience_focus_pad.wav", "neuroscience_intellectual", [164.81], 48.0, 19),
        ("psychology_warm_underscore.wav", "psychology_atmospheric", [130.81], 48.0, 29),
    ]
    music_entries = []
    for fname, mood, freqs, dur, seed in tracks_spec:
        out_p = music_dir / fname
        sf.write(str(out_p), _adsr_loop_pad(freqs, dur, seed), SR, subtype="PCM_16")
        music_entries.append(
            {
                "file_path": str(out_p.resolve()),
                "file_name": fname,
                "mood": mood,
                "duration_s": dur,
                "rights_confirmed": True,
                "license_source": "CC0 / Original Workspace Synthesis (Copyright-Free)",
            }
        )

    sfx_spec = [
        ("soft_whoosh_transition.wav", "soft_whoosh", _soft_whoosh(0.85, 11)),
        ("subtle_science_accent.wav", "transition_accent", _gentle_accent(1.4, 293.66)),
    ]
    sfx_entries = []
    for fname, cat, audio_arr in sfx_spec:
        out_p = sfx_dir / fname
        sf.write(str(out_p), audio_arr, SR, subtype="PCM_16")
        sfx_entries.append(
            {
                "file_path": str(out_p.resolve()),
                "file_name": fname,
                "category": cat,
                "rights_confirmed": True,
                "license_source": "CC0 / Original Workspace Synthesis (Copyright-Free)",
            }
        )

    save_json(
        music_dir / "manifest.json",
        {
            "asset_type": "music",
            "description": "Copyright-free CC0 original ambient documentary underscore tracks.",
            "tracks": music_entries,
        },
    )
    save_json(
        sfx_dir / "manifest.json",
        {
            "asset_type": "sfx",
            "description": "Copyright-free CC0 restrained documentary transition SFX.",
            "effects": sfx_entries,
        },
    )
    logger.info("Generated %d copyright-free music tracks & %d SFX files.", len(music_entries), len(sfx_entries))
    return {"music": music_entries, "sfx": sfx_entries}


if __name__ == "__main__":
    res = generate_and_register_all()
    print(f"Created {len(res['music'])} CC0 music tracks and {len(res['sfx'])} CC0 SFX files.")
