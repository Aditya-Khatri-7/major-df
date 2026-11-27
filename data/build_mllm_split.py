"""Split the MLLM-Generated dataset (GPT Image 2, Nano Banana 2, FLUX.2, Qwen Image 2.1 + paired real photos) for training.

    python data/build_mllm_split.py  -> data/processed/image/mllm_split.csv  (path, label, generator, content_type, group, split)

Leakage rules:
  * One "group" = one real photo + every generated version of it (same content type and file number). A group goes to ONE split only,
    so the model never sees a fake in training whose real twin (or sibling fake) is in validation/test.
  * Qwen Image 2.1 is held out completely (split "unseen_gen"): an honest "generator never seen in training" test.
Group split: 80% train / 10% val / 10% test, fixed seed.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "mllm_gen" / "images"
OUT = ROOT / "data" / "processed" / "image" / "mllm_split.csv"
HOLDOUT_GEN = "Qwen Image 2.1"


def _bucket(group: str) -> str:
    h = int(hashlib.sha256(group.encode()).hexdigest(), 16) % 100
    return "train" if h < 80 else ("val" if h < 90 else "test")


def main():
    rows = []
    for gen_dir in sorted(p for p in RAW.iterdir() if p.is_dir()):
        for type_dir in sorted(p for p in gen_dir.iterdir() if p.is_dir()):
            for f in sorted(type_dir.iterdir()):
                if f.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
                    continue
                group = f"{type_dir.name}/{f.stem}"
                gen = gen_dir.name
                split = "unseen_gen" if gen == HOLDOUT_GEN else _bucket(group)
                rows.append({"path": str(f.relative_to(ROOT)), "label": int(gen != "Real"), "generator": gen,
                             "content_type": type_dir.name, "group": group, "split": split})
    df = pd.DataFrame(rows)
    # Real photos of a held-out group also serve as the "real" half of the unseen-generator test.
    reals_test = df[(df.label == 0) & (df.split == "test")].copy()
    reals_test["split"] = "unseen_gen"
    df = pd.concat([df, reals_test], ignore_index=True)
    # Unseen-generator test uses only Qwen fakes whose group is in the test bucket, so the reals are their own twins.
    qwen = (df.generator == HOLDOUT_GEN)
    df = df[~qwen | df.group.map(_bucket).eq("test")]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(df.groupby(["split", "generator"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
