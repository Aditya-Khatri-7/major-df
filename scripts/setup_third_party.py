"""Fetch the three published detectors the image pipeline v2 needs into third_party/ (git-ignored), at the exact
versions used for every reported result, and verify the weight files.

    python scripts/setup_third_party.py            # clone + download + verify
    python scripts/setup_third_party.py --verify   # only check what is already there

Licences: TruFor and B-Free are research code from GRIP-UNINA (non-commercial terms, see each repo's LICENSE);
Community Forensics code is MIT and its weights are loaded from Hugging Face (OwensLab/commfor-model-384) at run time.
Our own fine-tuned weights (models/detector_ft/bfree/best.pt, models/modern_detector_v3, models/trufor_ft/final.pth.tar)
are not public downloads; copy them from the project machine.
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TP = ROOT / "third_party"

REPOS = {   # folder: (git URL, commit used for all results)
    "TruFor": ("https://github.com/grip-unina/TruFor.git", "ae54475"),
    "B-Free": ("https://github.com/grip-unina/B-Free.git", "c6a9f89"),
    "Community-Forensics": ("https://github.com/JeongsooP/Community-Forensics.git", "ee5b71d"),
}
WEIGHTS = [  # (zip URL, folder to extract into, extracted file, MD5 of that file as used on 26 Nov 2026)
    ("https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip", TP / "TruFor" / "test_docker",
     TP / "TruFor" / "test_docker" / "weights" / "trufor.pth.tar", "55d7075dd1ff945e9c0f9437c5df9495"),
    ("https://www.grip.unina.it/download/prog/B-Free/weights/BFREE_dino2reg4.zip", TP / "B-Free" / "code" / "weights",
     TP / "B-Free" / "code" / "weights" / "BFREE_dino2reg4" / "model_epoch_best.pth", "9cee26788b5dc628864fbc17984add4f"),
]


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify() -> bool:
    ok = True
    for name, (_, commit) in REPOS.items():
        d = TP / name
        head = (subprocess.run(["git", "-C", str(d), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
                if d.exists() else "")
        good = head.startswith(commit)
        ok &= good
        print(f"{'OK ' if good else 'BAD'} {name}: commit {head or 'missing'} (expected {commit})")
    for _, _, f, want in WEIGHTS:
        got = md5(f) if f.exists() else "missing"
        ok &= got == want
        print(f"{'OK ' if got == want else 'BAD'} {f.relative_to(ROOT)}: {got}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if not a.verify:
        TP.mkdir(exist_ok=True)
        for name, (url, commit) in REPOS.items():
            d = TP / name
            if not d.exists():
                subprocess.run(["git", "clone", url, str(d)], check=True)
            subprocess.run(["git", "-C", str(d), "checkout", commit], check=True)
        for url, dest, f, _ in WEIGHTS:
            if f.exists():
                continue
            dest.mkdir(parents=True, exist_ok=True)
            z = dest / Path(url).name
            print("downloading", url)
            urllib.request.urlretrieve(url, z)
            with zipfile.ZipFile(z) as zf:
                for n in zf.namelist():       # refuse paths that would escape the destination folder
                    if n.startswith("/") or ".." in Path(n).parts:
                        raise SystemExit(f"unsafe path in {z.name}: {n}")
                zf.extractall(dest)
            z.unlink()
    sys.exit(0 if verify() else 1)


if __name__ == "__main__":
    main()
