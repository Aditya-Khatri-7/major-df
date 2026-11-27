"""64-bit DCT perceptual hash (pHash) for recognising the same picture after re-sharing, resizing or light cropping.

Standard construction: greyscale, resize to 32 x 32, 2-D DCT, keep the 8 x 8 lowest frequencies (without the DC term
in the median), threshold at their median. Robustness and the match threshold are measured in eval/phash_study.py.
"""
from __future__ import annotations

import numpy as np
from PIL import Image


def phash(img: Image.Image) -> str:
    import cv2
    g = np.asarray(img.convert("L").resize((32, 32), Image.LANCZOS), np.float32)
    d = cv2.dct(g)[:8, :8]
    med = np.median(d.flatten()[1:])
    bits = (d > med).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")
