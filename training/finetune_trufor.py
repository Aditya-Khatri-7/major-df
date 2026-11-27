"""Fine-tune TruFor's localisation map (the heatmap) and detection score on DiffSeg30k (8 diffusion editors, pixel masks).

    python data/build_diffseg_index.py
    python training/finetune_trufor.py --epochs 3

Why: published TruFor was trained on classic splicing/copy-move. The demo needed the map to light up exactly where an AI
editor changed a face, clothes or background, and stay dark on untouched photos.

Data (training splits only)
    edited  DiffSeg30k train with 0 < edited area < 0.9 (any editor; multi-turn edits merged). HunyuanDiT (value 7) excluded.
            Images repainted over >= 90% of their area are fully AI-generated, not local edits, and are left out.
    real    DiffSeg's own untouched originals (area 0, same source) + MLLM, OpenFake and local_edits train reals.
Shortcut guard: DiffSeg images are PNG while most reals are JPEG, so every DiffSeg image is JPEG-compressed once (q 75-95)
before the shared augmentation (resize, JPEG, flip) that all images get. Validation applies the same rule (q 90).
Precision: fp32 throughout. bf16 autocast wipes out the Noiseprint++ camera-noise residual (measured 22 Nov: face-edit
pixel F1 0.805 in fp32 vs 0.159 under bf16, same model and images); runs 1-2 were trained under bf16 and are invalid.
Frozen: Noiseprint++ (dncnn), the reliability branch and all BatchNorm statistics (small batches). Trained: encoder,
localisation decoder, detection head. Selection on validation only (DiffSeg validation without HunyuanDiT + val reals).
Output: models/trufor_ft/best.pth.tar (same format as the published checkpoint; set TRUFOR_WEIGHTS to use it).
"""
from __future__ import annotations

import argparse
import io
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

IMG = ROOT / "data" / "processed" / "image"
OUT = ROOT / "models" / "trufor_ft"
CROP = 512
Image.MAX_IMAGE_PIXELS = None


def _reals(split: str) -> list[str]:
    paths = []
    m = pd.read_csv(IMG / "mllm_split.csv")
    paths += [str(ROOT / p) for p in m[(m.split == split) & (m.label == 0)].path]
    if split == "train":
        of = pd.read_csv(IMG / "openfake_train" / "meta.csv")
        paths += [str(IMG / "openfake_train" / Path(p).name) for p, lbl in zip(of.path, of.label) if lbl == "real"]
        le = IMG / "local_edits" / "train"
        paths += [str(le / "real" / f"{i}.png") for i in pd.read_csv(le / "meta.csv").id]
    else:
        of = pd.read_csv(IMG / "openfake_tiny" / "meta.csv")
        paths += [str(ROOT / p) for p, lbl, s in zip(of.path, of.label, of.split) if lbl == "real" and s == "validation"]
    return [p for p in paths if Path(p).exists()]


def rows(split: str, n_val: int = 800) -> pd.DataFrame:
    import hashlib
    d = pd.read_csv(IMG / "diffseg_index.csv")
    d = d[~d.holdout]
    # area 0: untouched DiffSeg originals (same source and format as the edits: the best negatives). They all sit in
    # the published train split, so a fixed 10% (by file-name hash) is moved to validation and never trained on.
    # 0 < area < 0.9: local edits (the target). area >= 0.9: whole image repainted over several turns, i.e. fully
    # AI-generated rather than a local edit; excluded so the map does not learn to paint everything red.
    orig = d[d.area == 0]
    val_orig = orig.image.map(lambda p: int(hashlib.sha256(Path(p).name.encode()).hexdigest(), 16) % 10 == 0)
    orig = orig[val_orig] if split != "train" else orig[~val_orig]
    d = d[d.split == ("train" if split == "train" else "validation")]
    edit = d[(d.area > 0) & (d.area < 0.9)]
    reals = _reals("train" if split == "train" else "val")
    if split != "train":
        edit = edit.sample(min(n_val, len(edit)), random_state=0)
        orig = orig.sample(min(n_val // 2, len(orig)), random_state=0)
        reals = random.Random(0).sample(reals, min(n_val // 2, len(reals)))
    e = pd.DataFrame({"image": edit.image, "mask": edit["mask"], "label": 1, "source": "diffseg"})
    o = pd.DataFrame({"image": orig.image, "mask": "", "label": 0, "source": "diffseg"})
    r = pd.DataFrame({"image": reals, "mask": "", "label": 0, "source": "real"})
    parts = [e, o, r]
    # SD face edits WITH masks (small: 2-12% of the image). Run 1 trained only on these faces' real versions, so the model
    # learned "this kind of face photo is never edited" (pixel F1 0.775 -> 0.024). Run 2 added them but rarely, and
    # validation had none, so small edits stayed weak (0.23). Run 3: 10% of them (by id hash) are validation.
    le = IMG / "local_edits" / "train"
    ids = pd.read_csv(le / "meta.csv").id
    is_val = ids.map(lambda i: int(hashlib.sha256(str(i).encode()).hexdigest(), 16) % 10 == 0)
    ids = ids[is_val] if split != "train" else ids[~is_val]
    parts.append(pd.DataFrame({"image": [str(le / "edited" / f"{i}.png") for i in ids],
                               "mask": [str(le / "mask" / f"{i}.png") for i in ids], "label": 1, "source": "sd_faces",
                               "area": 0.05}))
    e["area"] = edit.area.values
    return pd.concat(parts, ignore_index=True)


def _jpeg(img, q):
    b = io.BytesIO()
    img.save(b, "JPEG", quality=q)
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


class DS(torch.utils.data.Dataset):
    def __init__(self, df, train):
        self.df, self.train = df.reset_index(drop=True), train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        rng = random.Random() if self.train else random.Random(i)
        try:
            with Image.open(r.image) as im:
                img = im.convert("RGB")
            if r["mask"]:
                with Image.open(r["mask"]) as mm:
                    m = mm.convert("L")
                m = m.point(lambda v: 255 if v > 0 else 0)
            else:
                m = Image.new("L", img.size, 0)
        except Exception:
            img, m = Image.new("RGB", (CROP, CROP)), Image.new("L", (CROP, CROP), 0)
        if m.size != img.size:
            m = m.resize(img.size, Image.NEAREST)
        if r.source == "diffseg":                       # PNG -> JPEG like the reals (shortcut guard)
            img = _jpeg(img, rng.randint(75, 95) if self.train else 90)
        if self.train:
            if rng.random() < 0.5:
                s = rng.uniform(0.5, 1.0)
                sz = (max(CROP, int(img.width * s)), max(CROP, int(img.height * s)))
                img, m = img.resize(sz, Image.BICUBIC), m.resize(sz, Image.NEAREST)
            if rng.random() < 0.5:
                img = _jpeg(img, rng.randint(60, 95))
            if rng.random() < 0.5:
                img, m = img.transpose(Image.FLIP_LEFT_RIGHT), m.transpose(Image.FLIP_LEFT_RIGHT)
        if min(img.size) < CROP:
            k = CROP / min(img.size)
            sz = (math.ceil(img.width * k), math.ceil(img.height * k))
            img, m = img.resize(sz, Image.BICUBIC), m.resize(sz, Image.NEAREST)
        w, h = img.size
        x0, y0 = (rng.randint(0, w - CROP), rng.randint(0, h - CROP)) if self.train else ((w - CROP) // 2, (h - CROP) // 2)
        img, m = img.crop((x0, y0, x0 + CROP, y0 + CROP)), m.crop((x0, y0, x0 + CROP, y0 + CROP))
        x = torch.from_numpy(np.asarray(img, np.float32).transpose(2, 0, 1).copy()) / 256.0
        y = torch.from_numpy((np.asarray(m) > 127).astype(np.int64))
        return x, y, torch.tensor(float(r.label))


def freeze(model):
    for name, p in model.named_parameters():
        p.requires_grad = not (name.startswith("dncnn") or "conf" in name)
    for mod in model.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.eval()


def evaluate(model, loader, dev):
    model.eval()
    f1s, fa, dets, labels = [], [], [], []
    with torch.no_grad():                    # fp32: bf16 destroys the Noiseprint++ residual (face-edit F1 0.805 -> 0.159)
        for x, y, t in loader:
            pred, conf, det, _ = model(x.to(dev))
            p = torch.softmax(pred.float(), 1)[:, 1].cpu() >= 0.5
            for k in range(len(t)):
                if t[k] == 1:
                    tp = (p[k] & (y[k] == 1)).sum().item()
                    f1s.append(2 * tp / max(1, p[k].sum().item() + (y[k] == 1).sum().item()))
                else:
                    fa.append(p[k].float().mean().item())
            dets += det.float().view(-1).cpu().tolist()
            labels += t.int().tolist()
    model.train()
    freeze(model)
    out = {"pixel_f1_edited": float(np.mean(f1s)) if f1s else float("nan"),
           "false_area_real": float(np.mean(fa)) if fa else float("nan")}
    if len(set(labels)) == 2:
        out["det_auc"] = float(roc_auc_score(labels, dets))
    return out


def validate(model, vl, vf, dev):
    """Selection score = mean(pixel F1 on DiffSeg edits, pixel F1 on small SD face edits) - false area on real photos."""
    v = evaluate(model, vl, dev)
    v["pixel_f1_small_faces"] = evaluate(model, vf, dev)["pixel_f1_edited"]
    v["score"] = 0.5 * (v["pixel_f1_edited"] + v["pixel_f1_small_faces"]) - v["false_area_real"]
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--steps-per-epoch", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--init", default="", help="start from these weights instead of the published TruFor")
    a = ap.parse_args()
    from agents.image_agent.thirdparty import _load_trufor
    dev = "cuda"
    if a.init:
        import agents.image_agent.thirdparty as tpm
        tpm.TRUFOR_WEIGHTS = a.init
    model = _load_trufor().float().to(dev)
    model.train()
    freeze(model)
    tr, va = rows("train"), rows("val")
    print("train:", tr.groupby(["source", "label"]).size().to_dict(), "val:", va.groupby(["source", "label"]).size().to_dict(), flush=True)
    # half edited, half real; reals split evenly between DiffSeg originals and other photos
    w = 0.5 / tr.groupby("label").image.transform("count")
    w[tr.label == 0] = 0.25 / tr[tr.label == 0].groupby("source").image.transform("count")
    small = (tr.source == "diffseg") & (tr.label == 1) & (tr.get("area", 1.0) < 0.25)
    if (tr.source == "sd_faces").any():                       # edited half: 75% DiffSeg (8 editors), 25% SD faces
        ed = tr.label == 1
        # edited half: 20% DiffSeg large edits, 15% DiffSeg small edits (< 25% of the image), 15% SD face edits
        big = ed & (tr.source == "diffseg") & ~small
        w[big] = 0.20 / big.sum()
        w[small] = 0.15 / small.sum()
        w[tr.source == "sd_faces"] = 0.15 / (tr.source == "sd_faces").sum()
    sampler = torch.utils.data.WeightedRandomSampler(w.values, a.steps_per_epoch * a.bs, replacement=True)
    tl = torch.utils.data.DataLoader(DS(tr, True), batch_size=a.bs, sampler=sampler, num_workers=a.workers,
                                     pin_memory=True, persistent_workers=True, drop_last=True)
    vl = torch.utils.data.DataLoader(DS(va[va.source != "sd_faces"], False), batch_size=8, num_workers=a.workers)
    vf = torch.utils.data.DataLoader(DS(va[va.source == "sd_faces"], False), batch_size=8, num_workers=a.workers)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    total = a.epochs * a.steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 200) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
    OUT.mkdir(parents=True, exist_ok=True)
    log = {"before": validate(model, vl, vf, dev)}
    print("before fine-tuning:", log["before"], flush=True)
    best = log["before"]["score"]
    cw = torch.tensor([1.0, 3.0], device=dev)
    for ep in range(a.epochs):
        t0, run = time.time(), 0.0
        for step, (x, y, t) in enumerate(tl, 1):
            x, y, t = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True), t.to(dev)
            pred, conf, det, _ = model(x)          # fp32 on purpose, see evaluate()
            pred, det = pred.float(), det.float().view(-1)
            prob = torch.softmax(pred, 1)[:, 1]
            inter = (prob * y).sum((1, 2))
            dice = 1 - (2 * inter + 1) / (prob.sum((1, 2)) + y.sum((1, 2)) + 1)
            loss = F.cross_entropy(pred, y, weight=cw) + (dice * t).sum() / t.sum().clamp(min=1) \
                + 0.5 * F.binary_cross_entropy_with_logits(det, t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            run += loss.item()
            if step % 250 == 0:
                print(f"ep {ep} step {step}/{a.steps_per_epoch} loss {run / 250:.4f} {(time.time() - t0) / step:.2f}s/step", flush=True)
                run = 0.0
        v = validate(model, vl, vf, dev)
        log[f"epoch{ep}"] = v
        print(f"epoch {ep}: val {v}", flush=True)
        score = v["score"]
        torch.save({"state_dict": model.state_dict()}, OUT / f"epoch{ep}.pth.tar")     # every epoch kept for the honest test
        if score > best:
            best = score
            torch.save({"state_dict": model.state_dict()}, OUT / "best.pth.tar")
            print("  saved best", flush=True)
        (OUT / "log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
