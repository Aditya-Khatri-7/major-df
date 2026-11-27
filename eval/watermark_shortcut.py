"""Do the detectors rely on the visible Gemini sparkle watermark? (shortcut check)

    python eval/watermark_shortcut.py

Nano Banana 2 images in the MLLM data sometimes carry Gemini's visible sparkle in the bottom-right corner. If the
detectors learned that logo, hiding the corner would lower their reading on Nano Banana 2 images much more than on
GPT Image 2 images (no visible logo). Validation fair images; the corner (18% of the shorter side) is replaced by a
heavy blur of itself; the reading is the mean z over the four detectors (original view).
Also counts how many images visibly carry the sparkle (template correlation, threshold checked on a contact sheet).
Result: eval/results/watermark_shortcut.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402


def hide_corner(img, frac=0.18):
    w, h = img.size
    s = int(min(w, h) * frac)
    box = (w - s, h - s, w, h)
    out = img.copy()
    out.paste(img.crop(box).filter(ImageFilter.GaussianBlur(radius=max(6, s // 6))), box[:2])
    return out


def main():
    from agents.image_agent import v2
    cfg = json.loads((ROOT / "models" / "calibration.json").read_text())["image_v2"]
    f = pd.read_csv(ROOT / "data" / "processed" / "image" / "mllm_fair" / "meta.csv")
    f = f[(f.split == "val") & f.generator.isin(["Nano Banana 2", "GPT Image 2"])]

    def reading(img):
        return float(np.mean([v2.z(cfg, d, v2.DETECTOR_FNS[d](img)) for d in v2.V2_DETECTORS]))
    rows = []
    for p, g in zip(f.path, f.generator):
        img = Image.open(ROOT / p).convert("RGB")
        rows.append({"generator": g, "as_is": reading(img), "corner_hidden": reading(hide_corner(img))})
        if len(rows) % 50 == 0:
            print(f"  {len(rows)}/{len(f)}", flush=True)
    d = pd.DataFrame(rows)
    d["drop"] = d.as_is - d.corner_hidden
    t_ai = cfg["t_ai"]
    res = {}
    for g, x in d.groupby("generator"):
        res[g] = {"n": len(x), "mean_reading_as_is": round(float(x.as_is.mean()), 3),
                  "mean_reading_corner_hidden": round(float(x.corner_hidden.mean()), 3),
                  "mean_drop": round(float(x["drop"].mean()), 3),
                  "above_t_ai_as_is": round(float((x.as_is >= t_ai).mean()), 3),
                  "above_t_ai_corner_hidden": round(float((x.corner_hidden >= t_ai).mean()), 3)}
    (ROOT / "eval" / "results" / "watermark_shortcut.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
