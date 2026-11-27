"""Can case memory recognise the same picture after re-sharing? Perceptual-hash robustness study (validation images).

    python eval/phash_study.py

For 300 validation images (real and AI), the 64-bit DCT perceptual hash of the original is compared with the hash of:
re-shared copy (1600 px, JPEG 75), 85% centre crop, half size, simulated web screenshot, and twice-shared copy.
Distances between DIFFERENT images give the false-match rate. Output: eval/results/phash_study.json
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
from PIL import Image  # noqa: E402

from rag.image_hash import hamming, phash  # noqa: E402


def jpeg(img, side, q):
    img = img.copy()
    img.thumbnail((side, side))
    b = io.BytesIO()
    img.save(b, "JPEG", quality=q)
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


def main():
    from eval.degradation_study import web_screenshot
    of = pd.read_csv(ROOT / "data" / "processed" / "image" / "openfake_tiny" / "meta.csv")
    paths = [str(ROOT / p) for p in of[of.split == "validation"].path.sample(300, random_state=0)]
    rng = random.Random(0)
    same = {k: [] for k in ("reshared", "crop85", "half_size", "web_screenshot", "reshared_twice")}
    hashes = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        h0 = phash(img)
        hashes.append(h0)
        w, hh = img.size
        dx, dy = int(w * 0.075), int(hh * 0.075)
        variants = {"reshared": jpeg(img, 1600, 75), "crop85": img.crop((dx, dy, w - dx, hh - dy)),
                    "half_size": img.resize((w // 2, hh // 2)), "web_screenshot": web_screenshot(img, rng),
                    "reshared_twice": jpeg(jpeg(img, 1600, 75), 1280, 70)}
        for k, v in variants.items():
            same[k].append(hamming(h0, phash(v)))
    diff = [hamming(hashes[i], hashes[j]) for i in range(len(hashes)) for j in range(i + 1, len(hashes))]
    res = {"n_images": len(paths), "n_different_pairs": len(diff)}
    for t in (4, 6, 8, 10, 12):
        res[f"threshold_{t}"] = {**{f"same_found_{k}": round(float(np.mean(np.array(v) <= t)), 3) for k, v in same.items()},
                                 "different_falsely_matched": round(float(np.mean(np.array(diff) <= t)), 5)}
    res["distance_quantiles_same"] = {k: [int(np.quantile(v, q)) for q in (0.5, 0.9, 0.99)] for k, v in same.items()}
    res["distance_quantiles_different"] = [int(np.quantile(diff, q)) for q in (0.0001, 0.001, 0.01, 0.5)]
    (ROOT / "eval" / "results" / "phash_study.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
