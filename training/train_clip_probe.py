"""CLIP-feature AI-image detector (UnivFD-style): frozen CLIP ViT-L/14 image embeddings + a linear classifier.

    python training/train_clip_probe.py            -> models/clip_probe_v2/probe.npz

Why: our four detectors are trained end to end and plateau at about 65-70% caught on generators they never saw.
Linear probes on frozen CLIP features are reported to generalise better to unseen generators, and they make
different mistakes, which is what an average of detectors needs.
Data and safeguards are shared with training/finetune_detector.py:
    train  OpenFake + MLLM (fakes resized and JPEG-compressed like their paired reals) + SD face edits + DiffSeg
           repainted images and their untouched originals; 1 randomly damaged copy per image (share_like)
    val    MLLM val (fair) + OpenFake validation; C chosen on validation only
Saved as plain arrays (mean, scale, coef, intercept), no pickled objects.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from training.finetune_detector import match_real, share_like, training_rows, validation_rows  # noqa: E402

CLIP_ID = "openai/clip-vit-large-patch14"
CACHE = ROOT / "eval" / "cache" / "clip_feats"
OUT = ROOT / "models" / "clip_probe_v2"


class DS(torch.utils.data.Dataset):
    def __init__(self, df, proc, train, seed):
        self.df, self.proc, self.train, self.seed = df.reset_index(drop=True), proc, train, seed

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        rng = random.Random(self.seed * 1_000_003 + i) if self.train else None
        try:
            with Image.open(r.path) as im:
                img = im.convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224))
        m = r.get("match", np.nan)
        if m == m and m:
            img = match_real(img, float(m), rng)
        if self.train:
            img = share_like(img, rng)
        return self.proc(images=img, return_tensors="pt")["pixel_values"][0]


def features(df, train, seed, tag, model, proc):
    f = CACHE / f"{tag}.npy"
    if f.exists():
        return np.load(f)
    dl = torch.utils.data.DataLoader(DS(df, proc, train, seed), batch_size=64, num_workers=8)
    out = []
    with torch.no_grad():
        for k, x in enumerate(dl):
            e = model.get_image_features(pixel_values=x.to("cuda", torch.float16))
            e = e.pooler_output if hasattr(e, "pooler_output") else e      # transformers 5 returns an output object
            out.append(e.float().cpu().numpy())
            if k % 100 == 0:
                print(f"  {tag}: {k * 64}/{len(df)}", flush=True)
    a = np.concatenate(out)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(f, a)
    return a


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from transformers import CLIPImageProcessor, CLIPModel
    proc = CLIPImageProcessor.from_pretrained(CLIP_ID)
    model = CLIPModel.from_pretrained(CLIP_ID, dtype=torch.float16).to("cuda").eval()
    tr, va = training_rows(), validation_rows()
    print(len(tr), "train rows,", len(va), "val rows", flush=True)
    seeds = (1,)          # one randomly damaged copy per image (a second pass took too long on this laptop)
    Xtr = np.concatenate([features(tr, True, s, f"train_aug{s}", model, proc) for s in seeds])
    ytr = np.concatenate([tr.label.values for _ in seeds])
    # balance (source, label) cells like the fine-tunes
    cell = tr.groupby(["source", "label"]).path.transform("count").values
    w = np.concatenate([1.0 / cell for _ in seeds])
    Xva, yva = features(va, False, 0, "val", model, proc), va.label.values
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    best = None
    for C in (0.01, 0.1, 1.0):
        lr = LogisticRegression(C=C, max_iter=3000).fit((Xtr - mu) / sd, ytr, sample_weight=w / w.mean())
        z = lr.decision_function((Xva - mu) / sd)
        thr = np.quantile(z[yva == 0], 0.95)
        auc, tpr = roc_auc_score(yva, z), float((z[yva == 1] > thr).mean())
        print(f"C={C}: val AUC {auc:.4f}  TPR@5%FPR {tpr:.3f}", flush=True)
        if best is None or auc + tpr > best[0]:
            best = (auc + tpr, C, lr)
    _, C, lr = best
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "probe.npz", mean=mu, scale=sd, coef=lr.coef_[0], intercept=lr.intercept_, C=C)
    print("saved", OUT / "probe.npz", "C =", C, flush=True)


if __name__ == "__main__":
    main()
