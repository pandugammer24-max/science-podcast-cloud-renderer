"""Generate scientifically grounded 16:9 English image prompts and manage externally supplied image imports."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from PIL import Image

from common import (
    ASSETS_DIR,
    EDITING_DECISIONS_DIR,
    IMAGE_PROMPTS_DIR,
    format_timestamp,
    get_logger,
    load_json,
    save_json,
)

logger = get_logger("generate_image_prompts")

COMMON_NEGATIVE_PROMPT = (
    "text, typography, labels, watermarks, logos, fake charts, fabricated numbers, "
    "cartoon style, neon sci-fi clutter, distorted anatomy, extra limbs, low resolution, "
    "blurry, oversaturated AI artifacts, human portraits"
)

SUBJECT_PROMPT_GUIDES: dict[str, dict[str, str]] = {
    "neuroscience": {
        "visual": (
            "Photorealistic 3D medical anatomical visualization of human neural circuitry and cortical "
            "pathways, illuminated synaptic connections firing softly against a clean dark slate studio backdrop, "
            "anatomically accurate cerebral cortex morphology"
        ),
        "composition": "16:9 horizontal widescreen documentary framing, subject centered-left leaving top-right quadrant clean for speaker circle",
        "reference": "Kandel et al., Principles of Neural Science; Gray's Anatomy neuroanatomy",
    },
    "dopamine": {
        "visual": (
            "Photorealistic anatomical 3D scientific visualization of the human mesolimbic dopamine pathway "
            "highlighting the ventral tegmental area and nucleus accumbens, realistic neural tracts with subtle warm amber "
            "neurotransmitter signaling, clean dark documentary background"
        ),
        "composition": "16:9 horizontal sagittal brain cross-section, clean upper-right negative space for presenter PiP",
        "reference": "Mesolimbic dopaminergic pathway anatomy (VTA -> Nucleus Accumbens -> Prefrontal Cortex)",
    },
    "sleep": {
        "visual": (
            "Cinematic science documentary medical visualization of the human hypothalamus and suprachiasmatic "
            "nucleus receiving optic light signals, calm deep-blue and subtle amber circadian lighting, "
            "anatomically accurate brain cross-section"
        ),
        "composition": "16:9 horizontal wide anatomical cut-away, dark clean upper-right area for speaker PiP",
        "reference": "Suprachiasmatic nucleus circadian entrainment physiology",
    },
    "hormones": {
        "visual": (
            "High-precision medical 3D anatomical illustration of the hypothalamic-pituitary-adrenal endocrine axis, "
            "clean translucent human torso silhouette showing pituitary and adrenal glands, natural documentary lighting"
        ),
        "composition": "16:9 horizontal clinical documentary framing with unobstructed top-right corner",
        "reference": "Endocrine Society HPA-axis anatomical standards",
    },
    "vision": {
        "visual": (
            "Photorealistic microscopic and anatomical cross-section of the human retina, photoreceptors, retinal "
            "ganglion cells, and optic nerve fibers projecting toward the visual cortex, sharp optical depth of field"
        ),
        "composition": "16:9 horizontal macro-anatomical flow from left to center, clean upper-right corner",
        "reference": "Retinal ganglion cell and optic tract neuroanatomy",
    },
    "learning_memory": {
        "visual": (
            "Photorealistic electron-microscopy-inspired 3D visualization of hippocampal dendritic spines and "
            "synaptic cleft remodeling during long-term potentiation, subtle warm gold vesicle release, dark background"
        ),
        "composition": "16:9 horizontal macro synaptic perspective, calm uncluttered upper-right region",
        "reference": "Hippocampal CA1-CA3 synaptic plasticity mechanisms",
    },
    "psychology_stress": {
        "visual": (
            "Photorealistic anatomical visualization of the human autonomic nervous system showing the vagus nerve "
            "and brainstem cardiorespiratory connections, restrained clinical documentary aesthetic, dark neutral background"
        ),
        "composition": "16:9 horizontal upper-body anatomical focus, clean top-right space for speaker PiP",
        "reference": "Autonomic nervous system sympathetic/parasympathetic vagal anatomy",
    },
}


def build_image_prompts(
    analysis_path: Path = EDITING_DECISIONS_DIR / "analysis.json",
    out_json: Path = IMAGE_PROMPTS_DIR / "image_prompts.json",
    out_md: Path = IMAGE_PROMPTS_DIR / "image_prompts.md",
    min_gap_s: float = 10.0,
) -> list[dict[str, Any]]:
    analysis = load_json(analysis_path)
    if not analysis:
        raise FileNotFoundError(f"Analysis file not found: {analysis_path}")

    opportunities = analysis.get("visual_opportunities", [])
    prompts: list[dict[str, Any]] = []
    last_ts = -min_gap_s

    for opp in opportunities:
        ts = float(opp["timestamp_s"])
        if ts - last_ts < min_gap_s:
            continue
        last_ts = ts

        idx = len(prompts) + 1
        image_id = f"IMG-{idx:03d}"
        topic = opp.get("topic", "neuroscience")
        guide = SUBJECT_PROMPT_GUIDES.get(topic, SUBJECT_PROMPT_GUIDES["neuroscience"])
        concepts = ", ".join(opp.get("concepts", [])) or opp.get("subject_label", "scientific concept")
        sentence = opp.get("spoken_sentence", "").strip()
        duration_s = round(min(10.0, max(4.5, float(opp.get("duration_s", 6.0)))), 1)

        english_prompt = (
            f"{guide['visual']}, specifically illustrating {concepts} as discussed in the podcast. "
            f"Cinematic science documentary aesthetic, 8k medical illustration detail, realistic textures, "
            f"soft volumetric lighting, 16:9 widescreen composition with uncluttered top-right corner, no text or labels."
        )

        prompts.append(
            {
                "image_id": image_id,
                "timestamp_s": ts,
                "timestamp_formatted": format_timestamp(ts),
                "spoken_sentence": sentence,
                "scientific_subject": f"{opp.get('subject_label')} ({concepts})",
                "reason_required": (
                    f"Clarifies the spoken scientific explanation of {concepts} with an accurate anatomical/biological visual."
                ),
                "english_prompt": english_prompt,
                "negative_prompt": COMMON_NEGATIVE_PROMPT,
                "recommended_composition": guide["composition"],
                "suggested_duration_s": duration_s,
                "aspect_ratio": "16:9",
                "scientific_accuracy_references": guide["reference"],
                "accuracy_status": "Pending Scientific Review",
                "status": "pending",  # pending | generated | imported | approved | rejected
                "imported_image_path": "",
                "validation_notes": "",
            }
        )

    save_json(out_json, {"count": len(prompts), "prompts": prompts})

    md_lines = ["# Scientific Visual Image Prompts\n", "Generate these externally in 16:9 and import them by `Image ID`.\n"]
    for p in prompts:
        md_lines.extend(
            [
                f"## {p['image_id']} — {p['timestamp_formatted']} ({p['scientific_subject']})",
                f"- **Spoken Sentence:** \"{p['spoken_sentence']}\"",
                f"- **Why Needed:** {p['reason_required']}",
                f"- **Prompt (16:9):** `{p['english_prompt']}`",
                f"- **Negative Prompt:** `{p['negative_prompt']}`",
                f"- **Composition:** {p['recommended_composition']}",
                f"- **Suggested Duration:** {p['suggested_duration_s']}s",
                f"- **Scientific Reference:** {p['scientific_accuracy_references']}",
                f"- **Status:** `{p['status']}`\n",
            ]
        )
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines), encoding="utf-8")
    logger.info("Generated %d scientific image prompt(s) -> %s", len(prompts), out_json)
    return prompts


def import_user_image(
    image_id: str,
    image_path: Path,
    approve: bool = False,
    prompts_path: Path = IMAGE_PROMPTS_DIR / "image_prompts.json",
) -> dict[str, Any]:
    """Validate and associate a user-supplied image with its exact Image ID."""
    image_path = Path(image_path).resolve()
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    data = load_json(prompts_path)
    if not data:
        raise FileNotFoundError(f"Prompts manifest not found: {prompts_path}")

    with Image.open(image_path) as im:
        w, h = im.size
    ratio = w / max(1, h)
    notes = []
    if w < 1280 or h < 720:
        notes.append(f"Low resolution ({w}x{h}); recommend >=1920x1080.")
    if abs(ratio - (16 / 9)) > 0.2:
        notes.append(f"Aspect ratio {w}:{h} ({ratio:.2f}) differs from 16:9 (1.78); will center-crop cleanly.")

    target = None
    for p in data.get("prompts", []):
        if p["image_id"] == image_id:
            p["imported_image_path"] = str(image_path)
            p["status"] = "approved" if approve else "imported"
            p["accuracy_status"] = "User Approved" if approve else "Imported - Pending Review"
            p["validation_notes"] = "; ".join(notes) if notes else f"Validated {w}x{h} (16:9 compatible)"
            target = p
            break

    if target is None:
        raise KeyError(f"Image ID '{image_id}' not found in {prompts_path}")

    save_json(prompts_path, data)

    manifest_path = ASSETS_DIR / "images" / "manifest.json"
    manifest = load_json(manifest_path, {"asset_type": "images", "images": []})
    manifest["images"] = [m for m in manifest.get("images", []) if m.get("image_id") != image_id]
    manifest["images"].append(
        {
            "image_id": image_id,
            "file_path": str(image_path),
            "width": w,
            "height": h,
            "status": target["status"],
            "license_status": "verified_user_owned",
        }
    )
    save_json(manifest_path, manifest)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate or import scientific visual image prompts.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Generate image prompts from transcript analysis")
    p_gen.add_argument("--analysis", type=Path, default=EDITING_DECISIONS_DIR / "analysis.json")
    p_gen.add_argument("--min-gap", type=float, default=10.0)

    p_imp = sub.add_parser("import", help="Import an externally generated image for an Image ID")
    p_imp.add_argument("image_id", help="Target Image ID (e.g. IMG-001)")
    p_imp.add_argument("image_path", type=Path, help="Path to user-supplied 16:9 image")
    p_imp.add_argument("--approve", action="store_true", help="Mark imported image approved")

    args = parser.parse_args()
    if args.cmd == "generate":
        prompts = build_image_prompts(args.analysis, min_gap_s=args.min_gap)
        print(f"Generated {len(prompts)} image prompts.")
    elif args.cmd == "import":
        res = import_user_image(args.image_id, args.image_path, approve=args.approve)
        print(f"Linked {res['image_id']} -> {res['imported_image_path']} ({res['status']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
