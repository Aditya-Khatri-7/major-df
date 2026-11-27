"""Verifier study: when are the detectors too unreliable to say "No AI traces"? (selective prediction / abstention)

    python eval/degradation_study.py

Motivation: a GPT Image 2.6 picture captured as a website screenshot (525 x 706 px) scored 0.31 (just under the clear
threshold) and was reported as "No AI traces". Benchmarks (TextFake, AIGIBench, AI-GenBench) report the same weakness for
screenshots and re-compression; distortion-aware confidence (ICLR 2026) and post-hoc selective classification suggest the
detector should abstain on inputs it cannot judge.

Data: VALIDATION images only (OpenFake validation, MLLM validation fair version), 200 real + 200 AI per source.
Each image is scored as given and as a simulated "web screenshot": shown at 400-900 px wide on a page (bicubic), stored
by the site as JPEG (quality 60-85), captured as a PNG screenshot with a small display rescale (0.9-1.25).
Recorded per image: verdict under the current rule, combined median z, and cheap input-quality measurements
(short side in px, JPEG blockiness, Laplacian sharpness), so candidate abstention rules can be compared on the same rows.
Output: eval/results/degradation_study.csv and a printed summary.
"""
from __future__ import annotations

import io
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = ROOT / "eval" / "results" / "degradation_study.csv"


def web_screenshot(img, rng):
    from PIL import Image
    w = rng.randint(400, 900)
    s = w / img.width
    shown = img.resize((w, max(64, round(img.height * s))), Image.BICUBIC)
    b = io.BytesIO()
    shown.save(b, "JPEG", quality=rng.randint(60, 85))
    shown = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    k = rng.uniform(0.9, 1.25)
    return shown.resize((max(64, round(shown.width * k)), max(64, round(shown.height * k))), Image.BILINEAR)


def quality(img) -> dict:
    """No-reference measurements: size, 8x8 JPEG blockiness (edge energy at block borders vs elsewhere), sharpness."""
    import cv2
    g = np.asarray(img.convert("L"), np.float32)
    dx = np.abs(np.diff(g, axis=1))
    border = dx[:, 7::8].mean() if dx.shape[1] > 8 else 0.0
    inner = np.delete(dx, np.s_[7::8], axis=1).mean() if dx.shape[1] > 8 else 1.0
    return {"short_side": min(img.size), "blockiness": float(border / max(inner, 1e-6)),
            "sharpness": float(cv2.Laplacian(g, cv2.CV_32F).var())}


def rows():
    of = pd.read_csv(ROOT / "data" / "processed" / "image" / "openfake_tiny" / "meta.csv")
    of = of[of.split == "validation"]
    fair = pd.read_csv(ROOT / "data" / "processed" / "image" / "mllm_fair" / "meta.csv")
    fair = fair[fair.split == "val"]
    d = pd.concat([pd.DataFrame({"path": [str(ROOT / p) for p in of.path], "label": (of.label == "fake").astype(int), "source": "openfake_val"}),
                   pd.DataFrame({"path": [str(ROOT / p) for p in fair.path], "label": fair.label, "source": "mllm_val"})])
    return d.groupby(["source", "label"]).sample(200, random_state=1, replace=False).reset_index(drop=True)


def main():
    from PIL import Image, ImageOps

    from agents.fusion import fuse
    from agents.image_agent import v2
    cal = json.loads((ROOT / "models" / "calibration.json").read_text())
    cfg = cal["image_v2"]
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["path", "condition"])
    seen = set(zip(done.path, done.condition))
    rng = random.Random(0)
    recs = []
    for k, (p, lbl, src) in enumerate(zip(*rows()[["path", "label", "source"]].T.values)):
        with Image.open(p) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        shot = web_screenshot(img, rng)
        for cond, x in (("as_given", img), ("web_screenshot", shot)):
            if (p, cond) in seen:
                continue
            raw = v2.score_views(x)
            verdicts = v2.detector_verdicts_from_raw(raw, cfg) if hasattr(v2, "detector_verdicts_from_raw") else None
            c = v2.combined(cfg, raw)
            if verdicts is None:
                from agents.schemas import ToolVerdict
                verdicts = [ToolVerdict(tool_name=d, modality="image", score=0.5, confidence=0.5, explanation="",
                                        raw_features={"logit_views": per}) for d, per in raw.items()]
            r = fuse(verdicts, "image", cfg=cal)          # whole-image rule only (no TruFor): the question is about the detectors
            recs.append({"path": p, "label": int(lbl), "source": src, "condition": cond, "verdict": r.detail,
                         "median_z": c["median"], "min_view_z": min(c["per_view"].values()), **quality(x)})
        if (k + 1) % 50 == 0:
            done = pd.concat([done, pd.DataFrame(recs)], ignore_index=True)
            done.to_csv(OUT, index=False)
            recs = []
            print(f"  {k + 1} images", flush=True)
    done = pd.concat([done, pd.DataFrame(recs)], ignore_index=True)
    done.to_csv(OUT, index=False)
    s = done.groupby(["condition", "source", "label"]).verdict.value_counts(normalize=True).unstack(fill_value=0).round(3)
    print(s.to_string())


if __name__ == "__main__":
    main()
