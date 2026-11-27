"""Benchmark candidate image detectors on the same images (Round 9, 21 Nov 2026).

    python eval/candidate_bench.py --detectors bfree commfor trufor modern modern_v2
    python eval/candidate_bench.py --report          # metrics only, from the cached scores

Sets (all held out from every candidate's training as far as we know):
    of_val      OpenFake-tiny validation   -> ONLY used to fix each detector's threshold (5% false alarms on real photos)
    of_test     OpenFake-tiny test (1,250; Flux.2, MJ7, GPT-image-1.5, Z-Image, ...)
    of_wa       the same test images after WhatsApp-like damage (longest side 1600 px, JPEG q75)
    sd_edits    real faces + Stable-Diffusion inpainting edits of 2-40% of the image (exact masks)
    dff         DeepFakeFace test: real faces vs inpainting / insight-swap / text2img faces
    celebdf     Celeb-DF test frames (classic face swap), 300 + 300 sample
Scores are cached per (detector, set) in eval/cache/candidates/ so runs resume.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
IMG = ROOT / "data" / "processed" / "image"
CACHE = ROOT / "eval" / "cache" / "candidates"
OUT = ROOT / "eval" / "results" / "candidates"


# ------------------------------------------------------------------ data
def _of(split: str):
    meta = pd.read_csv(IMG / "openfake_tiny" / "meta.csv")
    meta = meta[meta.split == split]
    return [(str(ROOT / p), int(lbl == "fake"), m) for p, lbl, m in zip(meta.path, meta.label, meta.model)]


def _folder(d: Path, n: int | None = None, seed: int = 0):
    rows = []
    for lbl, sub in ((0, "real"), (1, "fake")):
        files = sorted((d / sub).iterdir())
        if n:
            files = random.Random(seed).sample(files, min(n, len(files)))
        rows += [(str(f), lbl, f.name.split("_")[0] if lbl else "real") for f in files]
    return rows


def _sd_edits():
    d = IMG / "local_edits" / "test"
    meta = pd.read_csv(d / "meta.csv")
    rows = [(str(d / "real" / f"{i}.png"), 0, "real") for i in meta.id]
    rows += [(str(d / "edited" / f"{i}.png"), 1, f"area_{a:.2f}") for i, a in zip(meta.id, meta.area)]
    return rows


def _mllm(split: str, n: int = 400, seed: int = 0):
    """MLLM-Generated set (data/build_mllm_split.py). Grouped split, so no real photo or its fakes leak from training."""
    f = IMG / "mllm_split.csv"
    if not f.exists():
        return []
    m = pd.read_csv(f)
    m = m[m.split == split]
    parts = [g.sample(min(n, len(g)), random_state=seed) for _, g in m.groupby("generator")]
    m = pd.concat(parts) if parts else m
    return [(str(ROOT / p) if not Path(p).is_absolute() else p, int(lbl), gen) for p, lbl, gen in zip(m.path, m.label, m.generator)]


def _mllm_fair(split: str):
    """Fair version (data/build_mllm_fair.py): AI images resized + JPEG'd like their paired real photos."""
    f = IMG / "mllm_fair" / "meta.csv"
    if not f.exists():
        return []
    m = pd.read_csv(f)
    m = m[m.split == split]
    return [(str(ROOT / p), int(lbl), gen) for p, lbl, gen in zip(m.path, m.label, m.generator)]


SETS = {
    "of_val": lambda: _of("validation"),
    "of_test": lambda: _of("test"),
    "of_wa": lambda: _of("test"),
    "sd_edits": _sd_edits,
    "dff": lambda: _folder(IMG / "tests" / "dff"),
    "celebdf": lambda: _folder(IMG / "tests" / "celebdf", n=300),
    "mllm_test": lambda: _mllm("test"),            # seen generators (GPT Image 2, Nano Banana 2, FLUX.2 if present), unseen images
    "mllm_unseen": lambda: _mllm("unseen_gen"),    # Qwen Image 2.1: generator never used in training
    "mllm_fair": lambda: _mllm_fair("test"),       # size/format shortcut removed: the honest number
    "mllm_unseen_fair": lambda: _mllm_fair("unseen_gen"),
    # Website-screenshot copies of the TEST sets (26 Nov; same simulation as eval/degradation_study.py, fixed per image).
    "of_test_shot": lambda: _of("test"),
    "mllm_fair_shot": lambda: _mllm_fair("test"),
    "mllm_unseen_fair_shot": lambda: _mllm_fair("unseen_gen"),
}
DAMAGED = {"of_wa"}
SHOT = {"of_test_shot", "mllm_fair_shot", "mllm_unseen_fair_shot"}


def web_screenshot(img, seed: int):
    from training.finetune_detector import web_screenshot as shot
    return shot(img, random.Random(seed))


def whatsapp(img):
    from PIL import Image
    img = img.copy()
    img.thumbnail((1600, 1600))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=75)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# ------------------------------------------------------------------ detectors
def _swin(model_dir: str):
    import torch
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    model = AutoModelForImageClassification.from_pretrained(ROOT / model_dir).to("cuda").eval()
    proc = AutoImageProcessor.from_pretrained(ROOT / model_dir)
    labels = {int(i): str(n).lower() for i, n in model.config.id2label.items()}
    fake = next(i for i, n in labels.items() if n in ("artificial", "ai", "fake"))
    real = next(i for i in labels if i != fake)

    def f(img):
        x = proc(images=img, return_tensors="pt")["pixel_values"].to("cuda")
        with torch.no_grad():
            lg = model(pixel_values=x).logits.float()[0]
        return float(lg[fake] - lg[real])
    return f


def get_detector(name: str):
    import os
    # Each detector name must load exactly its own weights. Bug found 25 Nov: scoring "bfree_ft" then "bfree" in one
    # process reused the fine-tuned model (env var left set + thirdparty's model cache), so "bfree" on mllm_fair /
    # mllm_unseen_fair was really bfree_ft. Reset both before every detector.
    from agents.image_agent import thirdparty as tp
    for k in ("BFREE_WEIGHTS", "COMMFOR_WEIGHTS"):
        os.environ.pop(k, None)
    tp._cache.pop("bfree", None)
    tp._cache.pop("commfor", None)
    if name.endswith("_ft"):                       # fine-tuned copy, e.g. commfor_ft -> models/detector_ft/commfor/best.pt
        base = name[:-3]
        os.environ[f"{base.upper()}_WEIGHTS"] = str(ROOT / "models" / "detector_ft" / base / "best.pt")
        name = base
    elif "_r" in name and name.rsplit("_r", 1)[1].isdigit():   # later runs, e.g. bfree_r3 -> models/detector_ft/bfree_r3/best.pt
        base = name.rsplit("_r", 1)[0]
        os.environ[f"{base.upper()}_WEIGHTS"] = str(ROOT / "models" / "detector_ft" / name / "best.pt")
        name = base
    from agents.image_agent import thirdparty as tp
    tp.BFREE_WEIGHTS, tp.COMMFOR_WEIGHTS = os.environ.get("BFREE_WEIGHTS", ""), os.environ.get("COMMFOR_WEIGHTS", "")
    return {"bfree": lambda: tp.bfree_logit, "commfor": lambda: tp.commfor_logit, "trufor": lambda: tp.trufor_logit,
            "modern": lambda: _swin("models/modern_detector"), "modern_v2": lambda: _swin("models/modern_detector_v2"),
            "modern_v3": lambda: _swin("models/modern_detector_v3"), "clip2": lambda: tp.clip_probe_logit}[name]()


def score(det: str, set_name: str):
    from PIL import Image
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / f"{det}__{set_name}.csv"
    rows = SETS[set_name]()
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["path", "label", "group", "logit"])
    todo = [r for r in rows if r[0] not in set(done.path)]
    if not todo:
        return
    fn = get_detector(det)
    recs, t0 = [], time.time()
    for k, (p, lbl, grp) in enumerate(todo):
        try:
            with Image.open(p) as im:
                img = im.convert("RGB")
            if set_name in DAMAGED:
                img = whatsapp(img)
            if set_name in SHOT:
                img = web_screenshot(img, zlib.crc32(Path(p).name.encode()))
            lg = fn(img)
        except Exception as exc:                       # keep going; a failed image is reported as NaN
            print(f"  {det} {Path(p).name}: {type(exc).__name__}: {exc}", flush=True)
            lg = float("nan")
        recs.append({"path": p, "label": lbl, "group": grp, "logit": lg})
        if (k + 1) % 200 == 0 or k + 1 == len(todo):
            done = pd.concat([done, pd.DataFrame(recs)], ignore_index=True)
            done.to_csv(out, index=False)
            recs = []
            print(f"  {det} {set_name}: {k + 1}/{len(todo)}  {(time.time() - t0) / (k + 1):.2f}s/img", flush=True)


# ------------------------------------------------------------------ metrics
def report(dets):
    from sklearn.metrics import roc_auc_score
    OUT.mkdir(parents=True, exist_ok=True)
    table, per_gen = [], []
    for det in dets:
        val = CACHE / f"{det}__of_val.csv"
        if not val.exists():
            continue
        v = pd.read_csv(val).dropna()
        thr = float(np.quantile(v[v.label == 0].logit, 0.95))     # 5% false alarms on real photos, fixed before testing
        for s in SETS:
            f = CACHE / f"{det}__{s}.csv"
            if s == "of_val" or not f.exists():
                continue
            d = pd.read_csv(f).dropna()
            if d.label.nunique() < 2:
                continue
            pred = d.logit > thr
            table.append({"detector": det, "set": s, "n": len(d), "auc": round(roc_auc_score(d.label, d.logit), 3),
                          "fakes_caught": round(pred[d.label == 1].mean(), 3), "false_alarms": round(pred[d.label == 0].mean(), 3),
                          "threshold": round(thr, 3)})
            for g, gd in d[d.label == 1].groupby("group"):
                per_gen.append({"detector": det, "set": s, "group": g, "n": len(gd), "caught": round((gd.logit > thr).mean(), 3)})
    t = pd.DataFrame(table)
    g = pd.DataFrame(per_gen)
    t.to_csv(OUT / "summary.csv", index=False)
    g.to_csv(OUT / "per_group.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(t.to_string(index=False))
        if len(g):
            print(g.pivot_table(index=["set", "group"], columns="detector", values="caught").round(2).to_string())
    (OUT / "summary.json").write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--detectors", nargs="+", default=["bfree", "commfor", "trufor", "modern", "modern_v2"])
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if not a.report:
        for det in a.detectors:
            for s in a.sets:
                print(f"[{det}] {s}", flush=True)
                score(det, s)
            import gc

            import torch
            gc.collect()
            torch.cuda.empty_cache()
    report(a.detectors)
