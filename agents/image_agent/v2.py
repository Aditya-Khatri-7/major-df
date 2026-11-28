# ruff: noqa: E501
"""Image pipeline v2 (Round 9, Nov 2026): built for modern AI images and AI edits, not 2019 face swaps.

Why: on the team's own Gemini image the v1 face tools said "real" every time and the fused score swung 0.09-0.50 with resizing alone.
Benchmarks (eval/candidate_bench.py): a modern-generator detector and B-Free are complementary (generators vs local edits),
and TruFor localises manipulated regions with a reliability map.

    detectors  image_modern (SwinV2 fine-tuned on OpenFake), image_bfree (B-Free, CVPR 2025, fine-tuned by us) and
               image_commfor (Community Forensics, CVPR 2025); combined by the MEAN of their z-scores
    views      each detector scores 3 versions of the upload: original, WhatsApp-like (1600 px, JPEG 75), 85% centre crop.
               The decision uses the MEDIAN over views; the spread over views is a stability check (an answer that flips
               when the picture is merely re-shared is reported as inconclusive, never as a verdict).
    scale      every detector logit is standardised against the same detector's scores on REAL photos (z-score), so
               "z = 3" means "as unusual as the top 0.1% of real photos" for every detector.
    localiser  TruFor (CVPR 2023) on the original: manipulation map + reliability map + integrity score -> the evidence map.
No tool here was trained on the face-swap video sets; those tools (image_dl, image_clip) are legacy and not used by v2.
"""
from __future__ import annotations

import io
import math
import os
import threading
from pathlib import Path
from typing import Optional

import numpy as np

from agents.schemas import ToolVerdict

MODERN_DIR = Path(os.environ.get("MODERN_MODEL_DIR", "models/modern_detector_v2"))
# v3 (25 Nov): v2 retrained on fair MLLM + DiffSeg + SD edits. Kept ALONGSIDE v2: v3 alone forgets some OpenFake generators.
MODERN3_DIR = Path(os.environ.get("MODERN3_MODEL_DIR", "models/modern_detector_v3"))
# image_clip2 (CLIP probe) was tested on 25 Nov and rejected: +0-4 points on AI images (within noise) but 4% of real photos
# called AI-generated and the Gemini JPEG-50 copy cleared. Kept in DETECTOR_FNS for experiments, not in the default set.
V2_DETECTORS = ("image_modern", "image_modern3", "image_bfree", "image_commfor")
_lock = threading.Lock()
_swin: dict = {}


# ------------------------------------------------------------------ views
# Internal keys stay short (calibration files use them); these are the words shown to people.
VIEW_LABEL = {"original": "original", "whatsapp": "re-shared copy (WhatsApp-like: 1600 px, JPEG 75)", "crop85": "85% centre crop"}


def view_text(values: dict) -> str:
    return ", ".join(f"{VIEW_LABEL.get(n, n)} {v:.2f}" for n, v in values.items())


def views(img) -> list[tuple[str, object]]:
    from PIL import Image
    wa = img.copy()
    wa.thumbnail((1600, 1600))
    buf = io.BytesIO()
    wa.save(buf, "JPEG", quality=75)
    buf.seek(0)
    w, h = img.size
    dx, dy = int(w * 0.075), int(h * 0.075)
    return [("original", img), ("whatsapp", Image.open(buf).convert("RGB")), ("crop85", img.crop((dx, dy, w - dx, h - dy)))]


# ------------------------------------------------------------------ detectors (raw logits)
def _swin_logit(img, model_dir: Path) -> float:
    import torch
    key = str(model_dir)
    with _lock:
        if key not in _swin:
            from transformers import AutoImageProcessor, AutoModelForImageClassification
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            model = AutoModelForImageClassification.from_pretrained(model_dir, use_safetensors=True).to(dev).eval()
            labels = {int(i): str(n).lower() for i, n in model.config.id2label.items()}
            fake = next(i for i, n in labels.items() if n in ("artificial", "ai", "fake"))
            _swin[key] = dict(model=model, proc=AutoImageProcessor.from_pretrained(model_dir), dev=dev, fake=fake,
                              real=next(i for i in labels if i != fake))
    m = _swin[key]
    x = m["proc"](images=img, return_tensors="pt")["pixel_values"].to(m["dev"])
    with torch.no_grad():
        lg = m["model"](pixel_values=x).logits.float()[0]
    return float(lg[m["fake"]] - lg[m["real"]])


def modern_logit(img) -> float:
    return _swin_logit(img, MODERN_DIR)


def modern3_logit(img) -> float:
    return _swin_logit(img, MODERN3_DIR)


def bfree_logit(img) -> float:
    from agents.image_agent.thirdparty import bfree_logit as f
    return f(img)


def commfor_logit(img) -> float:
    from agents.image_agent.thirdparty import commfor_logit as f
    return f(img)


def clip2_logit(img) -> float:
    from agents.image_agent.thirdparty import clip_probe_logit as f
    return f(img)


DETECTOR_FNS = {"image_modern": modern_logit, "image_modern3": modern3_logit, "image_bfree": bfree_logit, "image_commfor": commfor_logit,
                "image_clip2": clip2_logit}


def score_views(img, detectors=V2_DETECTORS) -> dict[str, dict[str, float]]:
    """{detector: {view_name: raw_logit}}"""
    vs = views(img)
    return {d: {name: DETECTOR_FNS[d](v) for name, v in vs} for d in detectors}


# ------------------------------------------------------------------ calibration helpers
def z(cfg: dict, tool: str, logit: float) -> float:
    mu, sd = cfg["stats"][tool]
    return (logit - mu) / max(sd, 1e-6)


def display_prob(zv: float, t_ai: float) -> float:
    """0-1 number for the UI: 0.5 exactly at the AI threshold (not a calibrated probability; the z value is reported too)."""
    return 1.0 / (1.0 + math.exp(-1.5 * (zv - t_ai)))


def combined(cfg: dict, raw: dict[str, dict[str, float]]) -> dict:
    """Per view: combine z over detectors (cfg "combine": "mean" (default since 22 Nov) or "max"). Decision value: median over views.

    Mean, not max: on the fair benchmark (eval/candidate_bench.py, 22 Nov) the mean of SwinV2 + fine-tuned B-Free +
    Community Forensics beat every single detector and every max-combination on 5 of 6 sets (unseen Qwen AUC 0.927),
    because the detectors' false alarms are on different real photos and averaging cancels them."""
    names = next(iter(raw.values())).keys()
    agg = max if cfg.get("combine", "max") == "max" else (lambda xs: float(np.mean(list(xs))))
    per_view = {n: agg(z(cfg, d, raw[d][n]) for d in raw) for n in names}
    vals = list(per_view.values())
    return {"per_view": per_view, "median": float(np.median(vals)), "spread": float(max(vals) - min(vals))}


# ------------------------------------------------------------------ tools as ToolVerdicts
def detector_verdicts(img, cfg: dict) -> list[ToolVerdict]:
    raw = score_views(img)
    out = []
    for d, per in raw.items():
        zs = {n: z(cfg, d, lg) for n, lg in per.items()}
        zm = float(np.median(list(zs.values())))
        p = display_prob(zm, cfg["t_ai"])
        label = {"image_modern": "Modern-generator detector (SwinV2, fine-tuned on OpenFake)",
                 "image_bfree": "B-Free detector (fine-tuned on GPT Image 2 / Nano Banana 2 / FLUX.2 / OpenFake / SD edits)",
                 "image_commfor": "Community Forensics detector (trained on thousands of generators)",
                 "image_modern3": "Modern-generator detector v3 (SwinV2 retrained on GPT Image 2 / Nano Banana 2 / FLUX.2 / edits)",
                 "image_clip2": "CLIP-feature detector (frozen CLIP ViT-L/14 + linear probe on our training mix)"}[d]
        out.append(ToolVerdict(
            tool_name=d, modality="image", score=p, confidence=min(0.95, abs(p - 0.5) * 2),
            explanation=f"{label}: z={zm:.2f} vs real photos (AI threshold {cfg['t_ai']:.2f}); "
                        + view_text(zs) + ".",
            raw_features={"raw_logit": float(np.median(list(per.values()))), "z_median": zm, "z_views": zs, "logit_views": per}))
    return out


def trufor_verdict(img, cfg: dict, out_dir: Optional[Path]) -> tuple[ToolVerdict, dict]:
    from agents.image_agent.thirdparty import trufor
    r = trufor(img)
    tcfg = cfg["trufor"]
    heat = r["map"]
    conf = r["conf"] if r["conf"] is not None else np.ones_like(heat)
    reliable = heat * (conf >= tcfg.get("min_conf", 0.5))            # ignore pixels TruFor itself says it cannot judge
    area = float((reliable >= 0.5).mean())
    flagged = r["score"] >= tcfg["t_edit"] and tcfg["min_area"] <= area <= tcfg["max_area"]
    p = r["score"]
    v = ToolVerdict(tool_name="image_trufor", modality="image", score=p, confidence=min(0.95, abs(p - 0.5) * 2),
                    explanation=(f"TruFor manipulation localiser: integrity score {p:.2f} (edit threshold {tcfg['t_edit']:.2f}), "
                                 f"{area * 100:.1f}% of reliable pixels marked as manipulated."),
                    raw_features={"raw_logit": r["logit"], "edited_area": area, "flagged": bool(flagged)})
    ev = {"map": heat, "conf": conf, "area": area, "flagged": bool(flagged), "score": p, "size": r["size"]}
    return v, ev


# ------------------------------------------------------------------ evidence map
def render_evidence_map(img, heat: np.ndarray, conf: np.ndarray, flagged: bool, out_path: Path) -> list[dict]:
    """Fixed 0-1 colour scale (no min-max stretching), drawn only where TruFor is reliable and the score is >= 0.5.
    A clean photo therefore shows NO colour. Unreliable areas are greyed out."""
    import cv2
    from PIL import Image, ImageDraw

    from agents.image_agent.forensics import top_regions
    base = img.copy()
    base.thumbnail((1600, 1600))
    W, H = base.size
    h = cv2.resize(heat.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    c = cv2.resize(conf.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    rgb = np.asarray(base, np.float32)
    grey = rgb.mean(axis=2, keepdims=True).repeat(3, axis=2)
    out = np.where((c < 0.5)[..., None], 0.6 * grey + 0.4 * rgb, rgb)          # unreliable: desaturated
    show = (h >= 0.5) & (c >= 0.5) if flagged else np.zeros_like(h, bool)
    color = cv2.applyColorMap((np.clip(h, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[:, :, ::-1].astype(np.float32)
    out = np.where(show[..., None], 0.45 * out + 0.55 * color, out)
    pic = Image.fromarray(out.clip(0, 255).astype(np.uint8))
    regions = top_regions(np.where(show, h, 0.0), abs_thresh=0.5, min_frac=0.002) if flagged else []
    d = ImageDraw.Draw(pic)
    for i, r in enumerate(regions, 1):
        b = r["box"]
        d.rectangle([b[0] * W, b[1] * H, b[2] * W, b[3] * H], outline=(255, 255, 255), width=3)
        d.text((b[0] * W + 6, b[1] * H + 4), str(i), fill=(255, 255, 255))
    pic.save(out_path)
    return regions


# ------------------------------------------------------------------ where the whole-image detectors see AI
TILE_GRID = 3


def tile_scores(img, cfg: dict, grid: int = TILE_GRID) -> np.ndarray:
    """Mean detector z-score for each tile of a grid x grid split (single view per tile). Approximate by design:
    a tile shows less context than the whole image, which is why the tile threshold is fitted separately."""
    W, H = img.size
    out = np.zeros((grid, grid), np.float32)
    for r in range(grid):
        for c in range(grid):
            tile = img.crop((c * W // grid, r * H // grid, (c + 1) * W // grid, (r + 1) * H // grid))
            out[r, c] = float(np.mean([z(cfg, d, DETECTOR_FNS[d](tile)) for d in V2_DETECTORS]))
    return out


def render_detector_map(img, tiles: np.ndarray, t_tile: float, out_path: Path) -> int:
    """Shade only tiles whose detector reading reaches t_tile (fixed scale t_tile .. t_tile + 2, fitted on real photos),
    print the reading in those tiles; other tiles stay untouched. Returns the number of shaded tiles."""
    from PIL import Image, ImageDraw, ImageFont
    base = img.copy()
    base.thumbnail((1600, 1600))
    W, H = base.size
    g = tiles.shape[0]
    rgb = np.asarray(base, np.float32)
    out = rgb.copy()
    n = 0
    for r in range(g):
        for c in range(g):
            x0, y0, x1, y1 = c * W // g, r * H // g, (c + 1) * W // g, (r + 1) * H // g
            if tiles[r, c] >= t_tile:
                n += 1
                level = float(np.clip((tiles[r, c] - t_tile) / 2.0, 0, 1))      # fixed scale: t_tile .. t_tile + 2
                col = np.array([255, 200 - 140 * level, 40], np.float32)          # amber (just above) -> red (strong)
                out[y0:y1, x0:x1] = 0.5 * out[y0:y1, x0:x1] + 0.5 * col
    pic = Image.fromarray(out.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(pic)
    font = ImageFont.load_default(size=max(18, W // 22))
    for r in range(g):
        for c in range(g):
            x0, y0, x1, y1 = c * W // g, r * H // g, (c + 1) * W // g, (r + 1) * H // g
            d.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(255, 255, 255), width=1)
            if tiles[r, c] >= t_tile:
                d.rectangle([x0 + 2, y0 + 2, x1 - 3, y1 - 3], outline=(200, 30, 30), width=max(3, W // 200))
                d.text((x0 + 10, y0 + 8), f"{tiles[r, c]:.1f}", fill=(255, 255, 255), font=font, stroke_width=3, stroke_fill=(0, 0, 0))
    pic.save(out_path)
    return n


# ------------------------------------------------------------------ full image analysis
def analyse(path: str, cfg: dict, out_dir: Optional[str] = None) -> tuple[list[ToolVerdict], dict]:
    from PIL import Image, ImageOps

    from agents.image_agent import forensics
    out_dir = Path(out_dir or Path(path).parent)
    with Image.open(path) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
    verdicts = detector_verdicts(img, cfg)
    ev: dict = {"findings": [], "regions": [], "evidence_map_file": None, "maps": {}, "c2pa": None}
    try:
        ev["findings"] += forensics.provenance_findings(path)
        c2 = forensics.c2pa_manifest(path)
        ev["c2pa"] = {k: c2[k] for k in ("declared_ai", "valid", "hash_mismatch", "generators")} if c2 else None
    except Exception as exc:
        ev["findings"].append({"id": "provenance_failed", "strength": "weak", "direction": "neutral", "text": f"Metadata check failed: {type(exc).__name__}."})
    try:
        tv, t = trufor_verdict(img, cfg, out_dir)
        verdicts.append(tv)
        ev["regions"] = render_evidence_map(img, t["map"], t["conf"], t["flagged"], out_dir / "evidence_map.png")
        ev["evidence_map_file"] = "evidence_map.png"
        ev["maps"]["trufor"] = {"score": round(t["score"], 3), "edited_area": round(t["area"], 4), "flagged": t["flagged"]}
        if t["flagged"]:
            ev["findings"].append({"id": "manipulated_region", "strength": "strong" if t["score"] >= 0.9 else "moderate", "direction": "edited",
                                   "region": ev["regions"][0]["box"] if ev["regions"] else None,
                                   "text": f"TruFor marks {t['area'] * 100:.1f}% of the image as manipulated (integrity score {t['score']:.2f}); "
                                           "the region(s) are outlined on the evidence map. TruFor finds edits inside a photo; it does not detect "
                                           "images that are AI-generated as a whole (the detectors cover that)."})
        else:
            ev["findings"].append({"id": "no_manipulated_region", "strength": "weak", "direction": "neutral",
                                   "text": f"TruFor found no manipulated region above its threshold (integrity score {t['score']:.2f})."})
            # Below the image-level threshold TruFor can still mark a clear area (e.g. a person added by an editor that
            # redraws the whole photo). Kept as a separate, indicative map; the UI shows it only for Inconclusive findings.
            # trufor_bench.csv: 19.7-24.3% of real photos have >1% of pixels at this level, so it is a hint, never a verdict.
            weak = float(((t["map"] >= 0.5) & (t["conf"] >= 0.5)).mean())
            if weak >= 0.01:                              # same 1% level as the trufor_bench.csv base rate quoted in the UI
                hint_regions = render_evidence_map(img, t["map"], t["conf"], True, out_dir / "hint_map.png")
                ev["hint_map_file"] = "hint_map.png"
                ev["maps"]["trufor_hint"] = {"marked_area": round(weak, 4), "regions": len(hint_regions)}
    except Exception as exc:
        ev["findings"].append({"id": "localisation_failed", "strength": "weak", "direction": "neutral", "text": f"Localisation could not run: {type(exc).__name__}: {exc}"})
    try:
        t_tile = float(cfg.get("t_tile", 99.0))      # 99 = not calibrated yet: draw the grid, shade nothing
        tiles = tile_scores(img, cfg)
        shaded = render_detector_map(img, tiles, t_tile, out_dir / "detector_map.png")
        ev["detector_map_file"] = "detector_map.png"
        ev["maps"]["detectors"] = {"tiles": [[round(float(x), 2) for x in row] for row in tiles], "t_tile": t_tile, "shaded": shaded}
        verdicts.append(ToolVerdict(tool_name="image_tiles", modality="image", score=min(1.0, shaded / 9), confidence=0.5,
                                    explanation=f"Detector map: {shaded} of 9 tiles above the tile threshold ({t_tile}).",
                                    raw_features={"shaded": int(shaded), "t_tile": t_tile}))
    except Exception as exc:
        ev["findings"].append({"id": "detector_map_failed", "strength": "weak", "direction": "neutral", "text": f"Detector map could not be drawn: {type(exc).__name__}."})
    try:
        from agents.image_agent.watermark import sparkle_found, sparkle_score
        sp = sparkle_score(img)
        found = sparkle_found(sp)
        ev["maps"]["watermark"] = {**sp, "found": found}
        if found:
            ev["findings"].append({"id": "visible_gemini_watermark", "strength": "strong", "direction": "synthetic",
                                   "text": f"A visible Gemini sparkle watermark is present in the bottom-right corner (match {sp['score']:.2f}). "
                                           "A visible logo can be added or removed by anyone; it is evidence, not proof."})
            verdicts.append(ToolVerdict(tool_name="image_watermark", modality="image", score=0.95, confidence=0.85,
                                        explanation=f"Visible Gemini sparkle watermark found (match {sp['score']:.2f}).",
                                        raw_features={"found": True, **sp}))
    except Exception as exc:
        ev["findings"].append({"id": "watermark_check_failed", "strength": "weak", "direction": "neutral", "text": f"Watermark check failed: {type(exc).__name__}."})
    c2 = ev.get("c2pa") or {}
    if c2.get("declared_ai"):
        who = ", ".join(c2.get("generators") or []) or "an AI tool"
        verdicts.append(ToolVerdict(tool_name="image_provenance", modality="image", score=0.99, confidence=0.9,
                                    explanation=f"Content Credentials declare AI generation ({who}); signature state: {c2.get('valid')}.",
                                    raw_features={"declared_ai": True, "signature_state": c2.get("valid"), "hash_mismatch": bool(c2.get("hash_mismatch"))}))
    return verdicts, ev
