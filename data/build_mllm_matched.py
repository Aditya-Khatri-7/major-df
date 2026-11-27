"""Pre-resize MLLM AI images (train + val) to their PAIRED real photo's shorter side, saved lossless as PNG.

Removes the size shortcut once on disk (reals ~500 px vs fakes ~1024+ px) and makes training fast: the loader then
only applies the random JPEG (training/finetune_detector.match_real), instead of decoding a 2-megapixel PNG every step.
Output: data/processed/image/mllm_matched/<generator>/<group>.png  (group = content type + stem)
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "image" / "mllm_matched"


def matched_path(generator: str, group: str) -> Path:
    return OUT / generator.replace(" ", "_") / (group.replace("/", "_").replace(" ", "_") + ".png")


def _one(job):
    src, dst, short = job
    if dst.exists():
        return 0
    try:
        with Image.open(src) as im:
            img = im.convert("RGB")
        k = short / min(img.size)
        img = img.resize((max(64, round(img.width * k)), max(64, round(img.height * k))), Image.BICUBIC)
        dst.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst, "PNG", compress_level=1)
        return 1
    except Exception as e:
        print("fail", src, e, file=sys.stderr)
        return 0


def main():
    d = pd.read_csv(ROOT / "data" / "processed" / "image" / "mllm_split.csv")
    d = d[d.split.isin(["train", "val"])]
    short = {}
    for g, p in zip(d[d.label == 0].group, d[d.label == 0].path):
        with Image.open(ROOT / p) as im:
            short[g] = min(im.size)
    fallback = sorted(short.values())[len(short) // 2]
    jobs = [(ROOT / p, matched_path(gen, g), short.get(g, fallback))
            for p, g, gen, lbl in zip(d.path, d.group, d.generator, d.label) if lbl == 1]
    with Pool(12) as pool:
        n = sum(pool.imap_unordered(_one, jobs, chunksize=32))
    print(f"wrote {n} of {len(jobs)} matched images to {OUT}")


if __name__ == "__main__":
    main()
