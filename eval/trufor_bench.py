"""Heatmap (TruFor) test: published vs fine-tuned weights, on images the fine-tune never saw.

    python eval/trufor_bench.py                       # both weight sets, all sets
Sets
    unseen_editor   DiffSeg validation images edited ONLY by HunyuanDiT (held out of training), 0 < area < 0.9 (all 97)
    sd_edits        local_edits/test: Stable Diffusion inpainting on faces (other source; has masks)
    real_openfake   OpenFake test real photos (no edits: any marked pixel is a false alarm)
    real_mllm       MLLM test real photos
Metrics
    pixel_f1   per edited image, map >= 0.5 vs the true mask (mean)
    iou        intersection over union (mean)
    false_area mean fraction of a REAL photo marked as manipulated (map >= 0.5), and share of reals with > 1% marked
    det_auc    image-level TruFor score, edited vs real
Results -> eval/results/trufor_bench.csv
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

IMG = ROOT / "data" / "processed" / "image"
N = 300


def sets():
    d = pd.read_csv(IMG / "diffseg_index.csv")
    u = d[(d.split == "validation") & (d.editors.astype(str) == "7") & (d.area > 0) & (d.area < 0.9)]   # only 97 exist
    le = IMG / "local_edits" / "test"
    meta = pd.read_csv(le / "meta.csv").sample(N, random_state=0)
    of = pd.read_csv(IMG / "openfake_tiny" / "meta.csv")
    of = of[(of.split == "test") & (of.label == "real")].sample(N, random_state=0)
    m = pd.read_csv(IMG / "mllm_split.csv")
    m = m[(m.split == "test") & (m.label == 0)].sample(N, random_state=0)
    return {
        "unseen_editor": [(p, q) for p, q in zip(u.image, u["mask"])],
        "sd_edits": [(str(le / "edited" / f"{i}.png"), str(le / "mask" / f"{i}.png")) for i in meta.id],
        "real_openfake": [(str(ROOT / p), None) for p in of.path],
        "real_mllm": [(str(ROOT / p), None) for p in m.path],
    }


def run(weights: str):
    os.environ["TRUFOR_WEIGHTS"] = weights
    from agents.image_agent import thirdparty as tp
    tp.TRUFOR_WEIGHTS = weights
    tp._cache.pop("trufor", None)
    rows = []
    for name, items in sets().items():
        for img_p, mask_p in items:
            with Image.open(img_p) as im:
                img = im.convert("RGB")
            r = tp.trufor(img)
            pred = r["map"] >= 0.5
            rec = {"set": name, "score": r["score"], "marked": float(pred.mean())}
            if mask_p:
                with Image.open(mask_p) as mm:
                    gt = np.asarray(mm.convert("L").resize(pred.shape[::-1], Image.NEAREST)) > 0
                tp_ = (pred & gt).sum()
                rec["f1"] = 2 * tp_ / max(1, pred.sum() + gt.sum())
                rec["iou"] = tp_ / max(1, (pred | gt).sum())
            rows.append(rec)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, tag: str) -> list[dict]:
    from sklearn.metrics import roc_auc_score
    out = []
    reals = df[df.set.str.startswith("real")]
    for s in ("unseen_editor", "sd_edits"):
        e = df[df.set == s]
        y = np.r_[np.ones(len(e)), np.zeros(len(reals))]
        out.append({"weights": tag, "set": s, "pixel_f1": e.f1.mean(), "iou": e.iou.mean(),
                    "det_auc": roc_auc_score(y, np.r_[e.score, reals.score])})
    for s in ("real_openfake", "real_mllm"):
        r = df[df.set == s]
        out.append({"weights": tag, "set": s, "false_area": r.marked.mean(), "reals_with_gt1pct_marked": (r.marked > 0.01).mean()})
    return out


def main():
    res = []
    cands = [("published", "")] + [(f.stem.replace(".pth", ""), str(f)) for f in sorted((ROOT / "models" / "trufor_ft").glob("epoch*.pth.tar"))]
    for tag, w in cands:
        if w and not Path(w).exists():
            continue
        res += summarise(run(w), tag)
        print(f"done {tag}", flush=True)
    t = pd.DataFrame(res)
    (ROOT / "eval" / "results").mkdir(parents=True, exist_ok=True)
    t.to_csv(ROOT / "eval" / "results" / "trufor_bench.csv", index=False)
    with pd.option_context("display.width", 200):
        print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
