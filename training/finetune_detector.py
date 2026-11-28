"""Fine-tune a published whole-image AI detector (B-Free or Community Forensics) on modern generators and edits (Round 9).

    python training/finetune_detector.py --backbone commfor --epochs 4
    python training/finetune_detector.py --backbone bfree   --epochs 3 --bs 12

Training data (all from TRAIN splits only):
    mllm      GPT Image 2, Nano Banana 2, FLUX.2 + paired real photos (data/processed/image/mllm_split.csv, split=train).
              Qwen Image 2.1 is never used: it is the unseen-generator test.
    openfake  OpenFake train shards (Flux, MJ, GPT-image-1.5, Imagen, ...) + reals (laion/pexels)
    sd_edits  real faces + Stable Diffusion inpainting edits (local edits)
    diffseg   DiffSeg30k train (edited regions by 8 diffusion editors), if downloaded
Every image is randomly damaged like real-world sharing (resize, JPEG 30-95, double JPEG, screenshot PNG, blur, crop),
so the detector learns generator traces that survive WhatsApp, not file-format shortcuts. Classes are balanced by sampling.

Model selection uses ONLY validation data (mllm val + OpenFake validation). Test sets are scored afterwards with eval/candidate_bench.py.
Output: models/detector_ft/<backbone>/best.pt (+ log.json). Original weights are untouched.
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
from PIL import Image, ImageFilter  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

IMG = ROOT / "data" / "processed" / "image"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
Image.MAX_IMAGE_PIXELS = None


# ------------------------------------------------------------------ data
def _mllm(split: str) -> pd.DataFrame:
    """MLLM rows with `match`: for every fake, the shorter side of its PAIRED real photo (same group).
    Reals there are small JPEGs (~500 px) while fakes are large PNGs (~1024+), a shortcut a detector learns instantly
    (found 21 Nov: AUC 0.995 as-is vs 0.869 once sizes/formats were equalised). Fakes are therefore resized to their
    paired real's size and JPEG-compressed like the reals before any other augmentation, in training AND validation."""
    d = pd.read_csv(IMG / "mllm_split.csv")
    d = d[d.split == split].copy()
    d["path"] = [str(ROOT / p) for p in d.path]
    real_short = {}
    for g, p in zip(d[d.label == 0].group, d[d.label == 0].path):
        try:
            with Image.open(p) as im:
                real_short[g] = min(im.size)
        except Exception:
            pass
    fallback = float(np.median(list(real_short.values()))) if real_short else 512.0
    d["match"] = [real_short.get(g, fallback) if lbl == 1 else np.nan for g, lbl in zip(d.group, d.label)]
    # Pre-resized copies (data/build_mllm_matched.py) are much faster to load; the original is used if one is missing.
    from data.build_mllm_matched import matched_path
    cached = [str(matched_path(gen, g)) if lbl == 1 else p for p, g, gen, lbl in zip(d.path, d.group, d.generator, d.label)]
    d["path"] = [c if Path(c).exists() else p for c, p in zip(cached, d.path)]
    return d


def training_rows() -> pd.DataFrame:
    parts = []
    m = IMG / "mllm_split.csv"
    if m.exists():
        d = _mllm("train")
        parts.append(pd.DataFrame({"path": d.path, "label": d.label, "source": "mllm_" + d.generator, "match": d.match}))
    of = pd.read_csv(IMG / "openfake_train" / "meta.csv")
    parts.append(pd.DataFrame({"path": [str(IMG / "openfake_train" / Path(p).name) for p in of.path],
                               "label": (of.label == "fake").astype(int), "source": "openfake"}))
    le = IMG / "local_edits" / "train"
    ids = pd.read_csv(le / "meta.csv").id
    parts.append(pd.DataFrame({"path": [str(le / "real" / f"{i}.png") for i in ids], "label": 0, "source": "sd_edits_real"}))
    parts.append(pd.DataFrame({"path": [str(le / "edited" / f"{i}.png") for i in ids], "label": 1, "source": "sd_edits"}))
    ds = IMG / "diffseg_train.csv"
    if ds.exists():
        d = pd.read_csv(ds)
        parts.append(pd.DataFrame({"path": d.path, "label": d.label, "source": "diffseg"}))
    df = pd.concat(parts, ignore_index=True)
    df = df[[Path(p).exists() for p in df.path]]
    return df.reset_index(drop=True)


def _pico(split: str) -> pd.DataFrame:
    """Pico-Banana-400K pairs (real Flickr photo + Nano-Banana edit), same size and JPEG quality for both.
    Split by pair, fixed by id: 80 % train, 10 % val, 10 % test (test is never read here)."""
    base = ROOT / "data" / "raw" / "pico_banana"
    rows = []
    for r in json.loads((base / "pairs.json").read_text(encoding="utf-8")):
        k = r["id"] % 10
        if split == ("test" if k == 9 else "val" if k == 8 else "train"):
            for d, lbl in (("real", 0), ("edit", 1)):
                rows.append({"path": str(base / d / f"{r['id']:05d}.jpg"), "label": lbl, "source": f"pico_{split}"})
    return pd.DataFrame(rows)


def validation_rows() -> pd.DataFrame:
    parts = []
    m = IMG / "mllm_split.csv"
    if m.exists():
        d = _mllm("val")
        parts.append(pd.DataFrame({"path": d.path, "label": d.label, "source": "mllm_val", "match": d.match}))
    meta = pd.read_csv(IMG / "openfake_tiny" / "meta.csv")
    meta = meta[meta.split == "validation"]
    parts.append(pd.DataFrame({"path": [str(ROOT / p) for p in meta.path], "label": (meta.label == "fake").astype(int), "source": "openfake_val"}))
    return pd.concat(parts, ignore_index=True)


def web_screenshot(img: Image.Image, rng: random.Random) -> Image.Image:
    """A website screenshot (same simulation as eval/degradation_study.py): shown 400-900 px wide (bicubic), stored by the
    site as JPEG 60-85, captured with a display rescale of 0.9-1.25 AFTER the JPEG step. share_like never resamples after
    compression, and that is the step that cost about 10 points on the newest generators (degradation_study.csv, 26 Nov)."""
    w = rng.randint(400, 900)
    s = w / img.width
    img = img.resize((w, max(64, round(img.height * s))), Image.BICUBIC)
    b = io.BytesIO()
    img.save(b, "JPEG", quality=rng.randint(60, 85))
    img = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    k = rng.uniform(0.9, 1.25)
    return img.resize((max(64, round(img.width * k)), max(64, round(img.height * k))), Image.BILINEAR)


def share_like(img: Image.Image, rng: random.Random, shot_prob: float = 0.0) -> Image.Image:
    """Random real-world damage: resize (random filter), JPEG (once or twice), screenshot-style PNG, light blur.
    shot_prob: share of images damaged as a website screenshot instead."""
    if rng.random() < shot_prob:
        img = web_screenshot(img, rng)
        return img.transpose(Image.FLIP_LEFT_RIGHT) if rng.random() < 0.5 else img
    if rng.random() < 0.7:
        s = rng.uniform(0.3, 1.0)
        filt = rng.choice([Image.BICUBIC, Image.BILINEAR, Image.LANCZOS, Image.BOX])
        img = img.resize((max(160, int(img.width * s)), max(160, int(img.height * s))), filt)
    if rng.random() < 0.1:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    for _ in range(2 if rng.random() < 0.25 else 1):
        if rng.random() < 0.7:
            b = io.BytesIO()
            img.save(b, "JPEG", quality=rng.randint(30, 95))
            img = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    return img


def match_real(img: Image.Image, short: float, rng: random.Random | None) -> Image.Image:
    """Resize to the paired real photo's shorter side and JPEG it like the reals (quality ~75-95; fixed 90 for validation)."""
    s = short / min(img.size)
    if abs(min(img.size) - short) <= 1:      # already pre-resized on disk: only the JPEG step remains
        s = 1.0
    filt = rng.choice([Image.BICUBIC, Image.BILINEAR, Image.LANCZOS]) if rng else Image.BICUBIC
    if s != 1.0:
        img = img.resize((max(64, round(img.width * s)), max(64, round(img.height * s))), filt)
    b = io.BytesIO()
    img.save(b, "JPEG", quality=rng.randint(75, 95) if rng else 90)
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


def crop_to(img: Image.Image, size: int, rng: random.Random | None) -> Image.Image:
    """Random (train) or centre (eval) crop of size x size; small images are upscaled just enough (keeps pixel statistics otherwise)."""
    if min(img.size) < size:
        s = size / min(img.size)
        img = img.resize((math.ceil(img.width * s), math.ceil(img.height * s)), Image.BICUBIC)
    w, h = img.size
    if rng is None:
        x, y = (w - size) // 2, (h - size) // 2
    else:
        x, y = rng.randint(0, w - size), rng.randint(0, h - size)
    return img.crop((x, y, x + size, y + size))


class DS(torch.utils.data.Dataset):
    def __init__(self, df, size, train, resize_short=None, shot_prob=0.0):
        self.df, self.size, self.train, self.resize_short = df.reset_index(drop=True), size, train, resize_short
        self.shot_prob = shot_prob

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        rng = random.Random() if self.train else None
        try:
            with Image.open(r.path) as im:
                img = im.convert("RGB")
        except Exception:
            img = Image.new("RGB", (self.size, self.size))
        m = r.get("match", np.nan)
        if m == m and m:                          # MLLM fake: look like its paired real (size + JPEG) before anything else
            img = match_real(img, float(m), rng)
        if not self.train and r.get("shot", 0) == 1:   # fixed screenshot copy of a validation image (same damage every epoch)
            img = web_screenshot(img, random.Random(i))
        if self.train:
            img = share_like(img, rng, self.shot_prob)
        if self.resize_short:                     # Community Forensics' own pipeline: shorter side -> 440, crop 384
            s = self.resize_short / min(img.size)
            img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.BICUBIC)
        img = crop_to(img, self.size, rng)
        x = torch.from_numpy(np.asarray(img, np.float32).transpose(2, 0, 1) / 255.0)
        x = (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]
        return x, torch.tensor(float(r.label))


# ------------------------------------------------------------------ models
class BFreeTrain(torch.nn.Module):
    """B-Free's ViT trained on single 504-px crops (its 5-crop wrapper is used unchanged at inference)."""

    def __init__(self):
        super().__init__()
        from agents.image_agent.thirdparty import _load_bfree
        self.w = _load_bfree().float()

    def forward(self, x):
        return self.w.model(self.w.patch_embed(x))[:, 0]

    def export(self):
        sd = {("patch_embed." + k): v for k, v in self.w.patch_embed.state_dict().items()}
        sd.update(self.w.model.state_dict())
        return {"model": sd}


class CommForTrain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from agents.image_agent.thirdparty import _load_commfor
        self.m = _load_commfor().float()

    def forward(self, x):
        return self.m(x)[:, 0]

    def export(self):
        return {"model": self.m.state_dict()}


BACKBONES = {"bfree": (BFreeTrain, 504, None), "commfor": (CommForTrain, 384, 440)}


def evaluate(model, loader, dev):
    model.eval()
    z, y = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, t in loader:
            z += model(x.to(dev, non_blocking=True)).float().cpu().tolist()
            y += t.int().tolist()
    model.train()
    z, y = np.array(z), np.array(y)
    thr = np.quantile(z[y == 0], 0.95)
    return {"auc": float(roc_auc_score(y, z)), "tpr_at_5fpr": float((z[y == 1] > thr).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=list(BACKBONES), required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--steps-per-epoch", type=int, default=2500)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--tag", default="", help="output to models/detector_ft/<backbone><tag> (keeps earlier runs)")
    ap.add_argument("--shot-prob", type=float, default=0.0, help="share of training images damaged as a website screenshot")
    ap.add_argument("--val-shot", action="store_true", help="validate on every image as given AND as a website screenshot")
    ap.add_argument("--pico", action="store_true", help="add Pico-Banana real/edit pairs")
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = "cuda"
    out = ROOT / "models" / "detector_ft" / (a.backbone + a.tag)
    out.mkdir(parents=True, exist_ok=True)
    cls, size, resize_short = BACKBONES[a.backbone]

    tr, va = training_rows(), validation_rows()
    if a.pico:
        tr = pd.concat([tr, _pico("train")], ignore_index=True)
        va = pd.concat([va, _pico("val")], ignore_index=True)
    if a.val_shot:
        va = pd.concat([va.assign(shot=0), va.assign(shot=1, source=va.source + "_shot")], ignore_index=True)
    print("train sources:\n", tr.groupby(["source", "label"]).size().to_string(), flush=True)
    print("val sources:\n", va.groupby(["source", "label"]).size().to_string(), flush=True)
    # Balance classes and sources: every (source, label) cell gets equal total weight within its label.
    cell = tr.groupby(["source", "label"]).path.transform("count")
    n_cells = tr.groupby("label").source.transform("nunique")
    w = 1.0 / (cell * n_cells)
    sampler = torch.utils.data.WeightedRandomSampler(torch.tensor(w.values, dtype=torch.double), a.steps_per_epoch * a.bs, replacement=True)
    tl = torch.utils.data.DataLoader(DS(tr, size, True, resize_short, a.shot_prob), batch_size=a.bs, sampler=sampler, num_workers=a.workers,
                                     pin_memory=True, persistent_workers=True, drop_last=True)
    vl = torch.utils.data.DataLoader(DS(va, size, False, resize_short), batch_size=a.bs * 2, num_workers=a.workers, pin_memory=True)

    model = cls().to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    total = a.epochs * a.steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 200) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    lossf = torch.nn.BCEWithLogitsLoss()

    log = {"args": vars(a), "epochs": []}
    base = evaluate(model, vl, dev)
    print(f"before fine-tuning: val {base}", flush=True)
    log["before"] = base
    best, bad, step, t0 = base["tpr_at_5fpr"] + base["auc"], 0, 0, time.time()
    torch.save(model.export(), out / "best.pt")
    for ep in range(a.epochs):
        run = 0.0
        for i, (x, y) in enumerate(tl):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(x.to(dev, non_blocking=True)).float(), y.to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run += loss.item()
            if (i + 1) % 250 == 0:
                print(f"ep {ep} step {i + 1}/{a.steps_per_epoch} loss {run / 250:.4f} {(time.time() - t0) / step:.2f}s/step", flush=True)
                run = 0.0
        v = evaluate(model, vl, dev)
        score = v["tpr_at_5fpr"] + v["auc"]
        log["epochs"].append({"epoch": ep, **v})
        print(f"epoch {ep}: val {v}", flush=True)
        torch.save(model.export(), out / "last.pt")
        if score > best:
            best, bad = score, 0
            torch.save(model.export(), out / "best.pt")
            print("  saved best", flush=True)
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop", flush=True)
                break
        (out / "log.json").write_text(json.dumps(log, indent=1))
    (out / "log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
