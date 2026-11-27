"""Fair MLLM test sets (data/processed/image/mllm_fair/{test,unseen_gen}/...).

In the raw MLLM data, real photos are small JPEGs and AI images are large PNGs, so any detector can "win" by spotting
format/size. Here every AI image is resized to its PAIRED real photo's shorter side and saved as JPEG q=90; reals are
copied unchanged. Only test-bucket groups are used (never trained on); Qwen Image 2.1 is the unseen generator.
Output index: data/processed/image/mllm_fair/meta.csv (path, label, generator, split).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data" / "processed" / "image" / "mllm_fair"
PER_GEN = 400


def main():
    d = pd.read_csv(ROOT / "data" / "processed" / "image" / "mllm_split.csv")
    rows = []
    for split in ("val", "test", "unseen_gen"):         # val: for calibration only (never for training or the test tables)
        s = d[d.split == split]
        reals = s[s.label == 0]
        short = {}
        for g, p in zip(reals.group, reals.path):
            with Image.open(ROOT / p) as im:
                short[g] = min(im.size)
        k = 250 if split == "val" else PER_GEN
        fakes = pd.concat([x.sample(min(k, len(x)), random_state=0) for _, x in s[s.label == 1].groupby("generator")])
        fakes = fakes[fakes.group.isin(short)]
        reals = reals.sample(min(k, len(reals)), random_state=0)
        for p, g in zip(reals.path, reals.group):
            rows.append({"path": str(Path(p)), "label": 0, "generator": "Real", "split": split})
        for p, g, gen in zip(fakes.path, fakes.group, fakes.generator):
            dst = OUT / split / gen.replace(" ", "_") / (g.replace("/", "_").replace(" ", "_") + ".jpg")
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(ROOT / p) as im:
                    img = im.convert("RGB")
                k = short[g] / min(img.size)
                img = img.resize((max(64, round(img.width * k)), max(64, round(img.height * k))), Image.BICUBIC)
                img.save(dst, "JPEG", quality=90)
            rows.append({"path": str(dst.relative_to(ROOT)), "label": 1, "generator": gen, "split": split})
    m = pd.DataFrame(rows)
    m.to_csv(OUT / "meta.csv", index=False)
    print(m.groupby(["split", "generator"]).size().to_string())


if __name__ == "__main__":
    main()
