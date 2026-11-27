"""Loaders for published image-forensics models (code + weights in third_party/, git-ignored; non-commercial research licences).

    bfree    B-Free (Guillaro et al., CVPR 2025): whole-image "AI-generated or AI-inpainted?" detector, DINOv2 ViT-B, 5 crops of 504 px.
    commfor  Community Forensics (Park & Owens, CVPR 2025): ViT-S/16-384 trained on ~4,800 generators. MIT licence.
    trufor   TruFor (Guillaro et al., CVPR 2023): pixel-level manipulation map + image integrity score + reliability (confidence) map.

Every function returns a raw logit (higher = more likely AI / manipulated); calibration happens elsewhere.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

import os

ROOT = Path(__file__).resolve().parents[2] / "third_party"
# Fine-tuned weights (training/finetune_detector.py) can replace the published ones: BFREE_WEIGHTS / COMMFOR_WEIGHTS = path to best.pt
# Default: our fine-tune (training/finetune_detector.py, shortcut-free run 2, 22 Nov) when present; BFREE_WEIGHTS=published forces the original.
_BFREE_FT = Path(__file__).resolve().parents[2] / "models" / "detector_ft" / "bfree" / "best.pt"
BFREE_WEIGHTS = os.environ.get("BFREE_WEIGHTS", str(_BFREE_FT) if _BFREE_FT.exists() else "")
if BFREE_WEIGHTS == "published":
    BFREE_WEIGHTS = ""
# Default: our fp32 fine-tune on DiffSeg30k + SD face edits (run 3, epoch 2, 22 Nov; eval/trufor_bench.py: unseen editor
# pixel F1 0.742 -> 0.883, real photos with >1% marked 63-76% -> 20-24%). TRUFOR_WEIGHTS=published forces the original.
_TRUFOR_FT = Path(__file__).resolve().parents[2] / "models" / "trufor_ft" / "final.pth.tar"
TRUFOR_WEIGHTS = os.environ.get("TRUFOR_WEIGHTS", str(_TRUFOR_FT) if _TRUFOR_FT.exists() else "")
if TRUFOR_WEIGHTS == "published":
    TRUFOR_WEIGHTS = ""
COMMFOR_WEIGHTS = os.environ.get("COMMFOR_WEIGHTS", "")
_lock = threading.Lock()
_cache: dict = {}


_CLASH = ("models", "config", "utils", "networks", "data_core")


class _isolated:
    """The three repos use the same top-level module names (models, utils, ...). Import each one with only its own folder in front."""

    def __init__(self, folder: Path, keep: tuple = ()):
        self.folder, self.keep = str(folder), keep      # keep: this repo's packages that must stay importable (lazy imports at run time)

    def __enter__(self):
        self.saved = {k: v for k, v in sys.modules.items() if k.split(".")[0] in _CLASH}
        for k in self.saved:
            del sys.modules[k]
        sys.path.insert(0, self.folder)

    def __exit__(self, *exc):
        sys.path.remove(self.folder)
        for k in [k for k in sys.modules if k.split(".")[0] in _CLASH and k.split(".")[0] not in self.keep]:
            del sys.modules[k]
        sys.modules.update({k: v for k, v in self.saved.items() if k.split(".")[0] not in self.keep})


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _rgb(img_or_path):
    from PIL import Image, ImageOps
    if isinstance(img_or_path, (str, Path)):
        with Image.open(img_or_path) as im:
            return ImageOps.exif_transpose(im).convert("RGB")
    return img_or_path.convert("RGB")


# ------------------------------------------------------------------ B-Free
def _load_bfree():
    import torch
    code = ROOT / "B-Free" / "code"
    with _isolated(code):
        from networks import get_network  # type: ignore
        model = get_network("timm_c5i504_vit_base_patch14_reg4_dinov2.lvd142m")
    sd = torch.load(BFREE_WEIGHTS or code / "weights" / "BFREE_dino2reg4" / "model_epoch_best.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(sd["model"])
    return model.to(_device()).eval()


def bfree_logit(img_or_path) -> float:
    import torch
    import torchvision.transforms as T
    with _lock:
        if "bfree" not in _cache:
            _cache["bfree"] = _load_bfree()
    model = _cache["bfree"]
    tf = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    x = tf(_rgb(img_or_path))[None].to(_device())
    with torch.no_grad():
        out = model(x).float()
    return float(out[0, 0] if out.shape[1] == 1 else out[0, 1] - out[0, 0])


# ------------------------------------------------------------------ Community Forensics
def _load_commfor():
    import importlib.util
    spec = importlib.util.spec_from_file_location("commfor_models", ROOT / "Community-Forensics" / "models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)            # own module name: TruFor also has a top-level 'models' package
    ViTClassifier = mod.ViTClassifier
    dev = _device()
    model = ViTClassifier.from_pretrained("OwensLab/commfor-model-384", device=dev)
    if COMMFOR_WEIGHTS:
        import torch
        model.load_state_dict(torch.load(COMMFOR_WEIGHTS, map_location="cpu", weights_only=True)["model"])
    return model.to(dev).eval()


def commfor_logit(img_or_path) -> float:
    import torch
    import torchvision.transforms as T
    with _lock:
        if "commfor" not in _cache:
            _cache["commfor"] = _load_commfor()
    model = _cache["commfor"]
    tf = T.Compose([T.Resize(440), T.CenterCrop(384), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    x = tf(_rgb(img_or_path))[None].to(_device())
    with torch.no_grad():
        return float(model(x).float()[0, 0])


# ------------------------------------------------------------------ TruFor
def _load_trufor():
    import numpy as np
    import torch
    src = ROOT / "TruFor" / "test_docker" / "src"
    with _isolated(src, keep=("models",)):
        from config import _C as config  # type: ignore
        cfg = config.clone()
        cfg.defrost()
        cfg.merge_from_file(str(src / "trufor.yaml"))
        cfg.freeze()
        import models.cmx.layer_utils  # type: ignore  # noqa: F401  (imported lazily inside forward())
        from models.cmx.builder_np_conf import myEncoderDecoder  # type: ignore
        model = myEncoderDecoder(cfg=cfg)
    # The checkpoint stores numpy scalars; allow only those instead of disabling weights_only.
    allowed = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype,
               np.dtypes.Float64DType, np.dtypes.Float32DType, np.dtypes.Int64DType]
    with torch.serialization.safe_globals(allowed):
        ck = torch.load(TRUFOR_WEIGHTS or src.parent / "weights" / "trufor.pth.tar", map_location="cpu", weights_only=True)
    model.load_state_dict(ck["state_dict"])
    return model.to(_device()).eval()


MAX_TRUFOR_SIDE = 2048     # bounds GPU memory; TruFor is fully convolutional so any size works


def trufor(img_or_path) -> dict:
    """Return {'logit', 'score', 'map' (HxW prob of manipulation), 'conf' (HxW reliability), 'size'} for the (possibly downscaled) image."""
    import numpy as np
    import torch
    with _lock:
        if "trufor" not in _cache:
            _cache["trufor"] = _load_trufor()
    model = _cache["trufor"]
    img = _rgb(img_or_path)
    if max(img.size) > MAX_TRUFOR_SIDE:
        img = img.copy()
        img.thumbnail((MAX_TRUFOR_SIDE, MAX_TRUFOR_SIDE))
    if torch.cuda.is_available():
        # TruFor needs about 7.5 GB at 2048 px. Memory cached by the detectors that ran just before is released first:
        # otherwise a 16 GB laptop GPU overflows into shared RAM and one large image took 25 s instead of about 5 s
        # (measured 28 Nov). Results are unchanged; only cached, unused blocks are freed.
        torch.cuda.empty_cache()
    x = torch.tensor(np.asarray(img).transpose(2, 0, 1), dtype=torch.float32)[None].to(_device()) / 256.0
    with torch.no_grad():
        pred, conf, det, _ = model(x)
    logit = float(det.float().item())
    out = {"logit": logit, "score": float(torch.sigmoid(det.float()).item()),
           "map": torch.softmax(pred[0].float(), 0)[1].cpu().numpy(),
           "conf": torch.sigmoid(conf[0, 0].float()).cpu().numpy() if conf is not None else None,
           "size": img.size}
    del x, pred, conf, det
    if torch.cuda.is_available():
        torch.cuda.empty_cache()          # give TruFor's working memory back before the next step
    return out


def trufor_logit(img_or_path) -> float:
    return trufor(img_or_path)["logit"]


# ------------------------------------------------------------------ CLIP-feature probe (training/train_clip_probe.py)
_CLIP_PROBE = Path(__file__).resolve().parents[2] / "models" / "clip_probe_v2" / "probe.npz"


def clip_probe_logit(img_or_path) -> float:
    """Frozen CLIP ViT-L/14 image embedding -> standardise -> linear layer (weights stored as plain arrays, no pickle)."""
    import numpy as np
    import torch
    with _lock:
        if "clip_probe" not in _cache:
            from transformers import CLIPImageProcessor, CLIPModel
            z = np.load(_CLIP_PROBE)
            dev = _device()
            model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14", dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
            _cache["clip_probe"] = dict(model=model, proc=CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14"), dev=dev,
                                        mean=z["mean"], scale=z["scale"], coef=z["coef"], b=float(z["intercept"][0]))
    c = _cache["clip_probe"]
    x = c["proc"](images=_rgb(img_or_path), return_tensors="pt")["pixel_values"].to(c["dev"], next(c["model"].parameters()).dtype)
    with torch.no_grad():
        e = c["model"].get_image_features(pixel_values=x)
    e = (e.pooler_output if hasattr(e, "pooler_output") else e).float().cpu().numpy()[0]
    return float(((e - c["mean"]) / c["scale"]) @ c["coef"] + c["b"])
