"""Index DiffSeg30k (data/raw/diffseg30k/extracted) for the TruFor heatmap fine-tune.

    python data/build_diffseg_index.py  -> data/processed/image/diffseg_index.csv
Columns: image, mask, split, editors (e.g. "1;4"), area (edited fraction), holdout.
HunyuanDiT (mask value 7) is the UNSEEN editor: every image containing it is excluded from training, and validation
images edited only by it form the unseen-editor test. Only the published train split is used for training.
"""
from __future__ import annotations

from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "diffseg30k" / "extracted"
OUT = ROOT / "data" / "processed" / "image" / "diffseg_index.csv"
HOLDOUT = 7
EDITORS = {1: "sd2-inpaint", 2: "kolors", 3: "sd3.5", 4: "flux", 5: "sdxl-inpaint", 6: "glide", 7: "hunyuandit", 8: "kandinsky2.2"}


def _one(job):
    split, mask = job
    m = np.asarray(Image.open(mask))
    if m.ndim == 3:
        m = m[..., 0]
    ids = sorted(int(v) for v in np.unique(m) if v)
    return {"image": str(mask).replace(".mask.png", ".image.png"), "mask": str(mask), "split": split,
            "editors": ";".join(map(str, ids)), "area": float((m > 0).mean()), "holdout": HOLDOUT in ids}


def main():
    jobs = [(split, p) for split, d in (("train", "train_copy"), ("validation", "validation_copy"))
            for p in sorted((RAW / d).glob("*.mask.png"))]
    with Pool(12) as pool:
        rows = list(pool.imap(_one, jobs, chunksize=64))
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(df.groupby(["split", "holdout"]).size().to_string())
    print("area quantiles", df.area.quantile([0.1, 0.5, 0.9]).round(3).to_dict())
    for k, v in EDITORS.items():
        print(f"  editor {k} {v:13s} images: {df.editors.str.split(';').apply(lambda e: str(k) in e).sum()}")


if __name__ == "__main__":
    main()
