"""Fine-tune the SwinV2 detector a second time (v2 -> v3) on the SAME broad, shortcut-free data as B-Free run 3.

    python training/finetune_modern_v3.py --epochs 2      -> models/modern_detector_v3 (v2 untouched)

Why: v2 was trained on OpenFake only. On the fair MLLM test it is the weakest detector (GPT Image 2 / Nano Banana 2),
which drags down the 3-detector average. Data and safeguards are reused from training/finetune_detector.py:
    train  OpenFake train + MLLM train (fakes resized and JPEG-compressed like their paired reals) + SD face edits
           + DiffSeg fully repainted images and their untouched originals (data/processed/image/diffseg_train.csv)
    aug    share_like (resize, JPEG 30-95, double JPEG, blur, flip); classes and sources balanced by sampling
    val    MLLM val (fair) + OpenFake validation; model chosen on AUC + TPR at 5% FPR (validation only)
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoImageProcessor, AutoModelForImageClassification  # noqa: E402

from training.finetune_detector import match_real, share_like, training_rows, validation_rows  # noqa: E402

SRC, DST = ROOT / "models" / "modern_detector_v2", ROOT / "models" / "modern_detector_v3"


class DS(torch.utils.data.Dataset):
    def __init__(self, df, proc, train):
        self.df, self.proc, self.train = df.reset_index(drop=True), proc, train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        rng = random.Random() if self.train else None
        try:
            with Image.open(r.path) as im:
                img = im.convert("RGB")
        except Exception:
            img = Image.new("RGB", (256, 256))
        m = r.get("match", np.nan)
        if m == m and m:
            img = match_real(img, float(m), rng)
        if self.train:
            img = share_like(img, rng)
        return self.proc(images=img, return_tensors="pt")["pixel_values"][0], torch.tensor(float(r.label))


def evaluate(model, loader, f, r, dev):
    from sklearn.metrics import roc_auc_score
    model.eval()
    z, y = [], []
    with torch.no_grad():                                   # fp32 eval (same as the app)
        for x, t in loader:
            lg = model(pixel_values=x.to(dev)).logits.float().cpu()
            z += (lg[:, f] - lg[:, r]).tolist()
            y += t.int().tolist()
    model.train()
    z, y = np.array(z), np.array(y)
    thr = np.quantile(z[y == 0], 0.95)
    return {"auc": float(roc_auc_score(y, z)), "tpr_at_5fpr": float((z[y == 1] > thr).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--steps-per-epoch", type=int, default=2500)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    dev = "cuda"
    proc = AutoImageProcessor.from_pretrained(SRC)
    model = AutoModelForImageClassification.from_pretrained(SRC, use_safetensors=True).to(dev)
    labels = {int(i): str(n).lower() for i, n in model.config.id2label.items()}
    f = next(i for i, n in labels.items() if n in ("artificial", "ai", "fake"))
    r = next(i for i in labels if i != f)
    tr, va = training_rows(), validation_rows()
    print("train sources:\n", tr.groupby(["source", "label"]).size().to_string(), flush=True)
    cell = tr.groupby(["source", "label"]).path.transform("count")
    n_cells = tr.groupby("label").source.transform("nunique")
    w = (1.0 / cell / n_cells).values
    sampler = torch.utils.data.WeightedRandomSampler(w, a.steps_per_epoch * a.bs, replacement=True)
    tl = torch.utils.data.DataLoader(DS(tr, proc, True), batch_size=a.bs, sampler=sampler, num_workers=a.workers,
                                     pin_memory=True, persistent_workers=True, drop_last=True)
    vl = torch.utils.data.DataLoader(DS(va, proc, False), batch_size=64, num_workers=a.workers)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    total = a.epochs * a.steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 200) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
    v = evaluate(model, vl, f, r, dev)
    print("before fine-tuning: val", v, flush=True)
    best = v["auc"] + v["tpr_at_5fpr"]
    for ep in range(a.epochs):
        t0, run = time.time(), 0.0
        for step, (x, t) in enumerate(tl, 1):
            tgt = torch.where(t > 0.5, f, r).long().to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):   # SwinV2 reads image content; bf16 checked harmless for B-Free
                loss = torch.nn.functional.cross_entropy(model(pixel_values=x.to(dev)).logits.float(), tgt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.item()
            if step % 250 == 0:
                print(f"ep {ep} step {step}/{a.steps_per_epoch} loss {run / 250:.4f} {(time.time() - t0) / step:.2f}s/step", flush=True)
                run = 0.0
        v = evaluate(model, vl, f, r, dev)
        print(f"epoch {ep}: val {v}", flush=True)
        if v["auc"] + v["tpr_at_5fpr"] > best:
            best = v["auc"] + v["tpr_at_5fpr"]
            model.save_pretrained(DST, safe_serialization=True)
            proc.save_pretrained(DST)
            print("  saved best", DST, flush=True)


if __name__ == "__main__":
    main()
