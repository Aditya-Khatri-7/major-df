"""Add one new detector's per-view logits to an existing calibration cache, instead of rescoring everything.

    python training/add_detector_to_calib_cache.py --src ft1 --dst ft2 --detector image_modern3
Then: python training/calibrate_image_v2.py --tag ft2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

CACHE = ROOT / "eval" / "cache" / "v2_calib"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--detector", required=True)
    a = ap.parse_args()
    from agents.image_agent import v2
    df = pd.read_csv(CACHE / f"{a.src}.csv")
    cols = {f"{a.detector}|{n}": [] for n in ("original", "whatsapp", "crop85")}
    for k, p in enumerate(df.path):
        with Image.open(p) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        for name, lg in v2.score_views(img, detectors=(a.detector,))[a.detector].items():
            cols[f"{a.detector}|{name}"].append(lg)
        if (k + 1) % 200 == 0:
            print(f"  {k + 1}/{len(df)}", flush=True)
    for c, vals in cols.items():
        df[c] = vals
    df.to_csv(CACHE / f"{a.dst}.csv", index=False)
    print("written", CACHE / f"{a.dst}.csv", flush=True)


if __name__ == "__main__":
    main()
