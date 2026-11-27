"""Fit the image-v2 thresholds (models/calibration.json -> "image_v2") on VALIDATION images only.

    python training/calibrate_image_v2.py            # scores (cached) + fit + write calibration
    python training/calibrate_image_v2.py --dry-run  # print what would be written

Data
    OpenFake-tiny validation (real photos + modern-generator fakes): detector statistics and the two thresholds.
    local_edits/train, first 300 pairs (real face + SD inpainting edit): TruFor edit threshold check. TruFor never trained on it.
Rules (stated before looking at any test set)
    stats[tool]  mean / sd of the tool's logit on REAL photos, all 3 views pooled  -> z-scores
    t_ai         lowest value such that <= 3% of real validation photos are called AI-generated, in EVERY source
    t_ok         highest value such that <= 10% of validation fakes are called "no AI traces", in EVERY source
                 (sources: OpenFake validation, MLLM validation fair version)
    trufor       t_edit = 97th percentile of TruFor score on real photos (<= 3% of real photos flagged as edited)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CACHE = ROOT / "eval" / "cache" / "v2_calib"
IMG = ROOT / "data" / "processed" / "image"
VIEWS = ("original", "whatsapp", "crop85")
COMBINE = "mean"
DETS = ("image_modern", "image_modern3", "image_bfree", "image_commfor")


def rows():
    meta = pd.read_csv(IMG / "openfake_tiny" / "meta.csv")
    meta = meta[meta.split == "validation"]
    r = [(str(ROOT / p), int(lbl == "fake"), "openfake_val") for p, lbl in zip(meta.path, meta.label)]
    le = IMG / "local_edits" / "train"
    ids = pd.read_csv(le / "meta.csv").id[:300]
    r += [(str(le / "real" / f"{i}.png"), 0, "edits_real") for i in ids]
    r += [(str(le / "edited" / f"{i}.png"), 1, "edits_edited") for i in ids]
    # MLLM validation (GPT Image 2 / Nano Banana 2 / FLUX.2 + paired reals), fair version (fakes resized + JPEG'd like the
    # reals). Added 22 Nov: fitted on OpenFake alone, t_ok let 25-32% of fakes from other sources through as "no traces".
    fair = IMG / "mllm_fair" / "meta.csv"
    if fair.exists():
        f = pd.read_csv(fair)
        f = f[f.split == "val"]
        r += [(str(ROOT / p), int(lbl), "mllm_val") for p, lbl in zip(f.path, f.label)]
    return r


def score_all(tag: str) -> pd.DataFrame:
    """Raw logits per detector and view, plus TruFor on the original. Cached per tag (change the tag after fine-tuning a detector)."""
    from PIL import Image, ImageOps

    from agents.image_agent import thirdparty, v2
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / f"{tag}.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame()
    seen = set(done.path) if len(done) else set()
    recs = []
    todo = [r for r in rows() if r[0] not in seen]
    for k, (p, lbl, src) in enumerate(todo):
        with Image.open(p) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        rec = {"path": p, "label": lbl, "source": src}
        for d, per in v2.score_views(img).items():
            for name, lg in per.items():
                rec[f"{d}|{name}"] = lg
        t = thirdparty.trufor(img)
        conf = t["conf"] if t["conf"] is not None else np.ones_like(t["map"])
        rec.update(trufor_score=t["score"], trufor_area=float(((t["map"] * (conf >= 0.5)) >= 0.5).mean()))
        recs.append(rec)
        if (k + 1) % 100 == 0 or k + 1 == len(todo):
            done = pd.concat([done, pd.DataFrame(recs)], ignore_index=True)
            done.to_csv(out, index=False)
            recs = []
            print(f"  scored {k + 1}/{len(todo)}", flush=True)
    return done


def decide(df, stats, t_ai, t_ok, tcfg, combine="max"):
    """Vectorised copy of fusion.fuse_image_v2 (kept identical on purpose; tests compare them)."""
    dets = [d for d in DETS if d in stats]
    agg = np.max if combine == "max" else np.mean
    z = {v: agg([(df[f"{d}|{v}"] - stats[d][0]) / stats[d][1] for d in dets], axis=0) for v in VIEWS}
    zv = np.stack([z[v] for v in VIEWS], axis=1)
    s, lo, hi = np.median(zv, axis=1), zv.min(axis=1), zv.max(axis=1)
    edited = (df.trufor_score >= tcfg["t_edit"]) & (df.trufor_area >= tcfg["min_area"]) & (df.trufor_area <= tcfg["max_area"])
    gen = (s >= t_ai) & (lo > t_ok)
    ed = ~gen & edited & (s < t_ai)
    clear = ~gen & ~ed & (s <= t_ok) & (hi < t_ai) & ~edited
    return np.where(gen, "ai_generated", np.where(ed, "ai_edited", np.where(clear, "no_traces", "inconclusive")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="base")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    df = score_all(a.tag)
    of = df[df.source == "openfake_val"]
    real = of[of.label == 0]
    stats = {d: (float(np.mean(real[[f"{d}|{v}" for v in VIEWS]].values)), float(np.std(real[[f"{d}|{v}" for v in VIEWS]].values)))
             for d in DETS}
    reals_all = df[df.label == 0]
    tcfg = {"t_edit": float(np.quantile(reals_all.trufor_score, 0.97)), "min_area": 0.002, "max_area": 0.7, "min_conf": 0.5}

    grid = np.round(np.arange(0.0, 8.01, 0.05), 2)
    # Every limit must hold for the WORST validation source, not the pooled average.
    real_sets = [d[d.label == 0] for _, d in df[df.source.isin(["openfake_val", "mllm_val"])].groupby("source")]
    fake_sets = [d[d.label == 1] for _, d in df[df.source.isin(["openfake_val", "mllm_val"])].groupby("source")]
    t_ai = next(t for t in grid if max((decide(r_, stats, t, -99, tcfg, COMBINE) == "ai_generated").mean() for r_ in real_sets) <= 0.03)
    t_ok = max(t for t in np.round(np.arange(-4.0, t_ai, 0.05), 2)
               if max((decide(f_, stats, t_ai, t, tcfg, COMBINE) == "no_traces").mean() for f_ in fake_sets) <= 0.10)
    fakes = of[of.label == 1]

    def rates(d):
        v = decide(d, stats, t_ai, t_ok, tcfg, COMBINE)
        return pd.Series(v).value_counts(normalize=True).round(3).to_dict()
    report = {"real_val": rates(real), "fake_val": rates(fakes),
              "edits_real": rates(df[df.source == "edits_real"]), "edits_edited": rates(df[df.source == "edits_edited"]),
              "mllm_val_real": rates(df[(df.source == "mllm_val") & (df.label == 0)]),
              "mllm_val_fake": rates(df[(df.source == "mllm_val") & (df.label == 1)])}
    cfg = {"stats": {d: list(stats[d]) for d in DETS}, "combine": COMBINE, "t_ai": float(t_ai), "t_ok": float(t_ok), "trufor": tcfg,
           "fitted_on": f"openfake_tiny validation + local_edits/train[:300], tag={a.tag}", "validation_rates": report}
    print(json.dumps(cfg, indent=1))
    if a.dry_run:
        return
    p = ROOT / "models" / "calibration.json"
    cal = json.loads(p.read_text())
    cal["image_v2"] = cfg
    p.write_text(json.dumps(cal, indent=2))
    print("written to", p)


if __name__ == "__main__":
    main()
