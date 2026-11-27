"""Visible Gemini sparkle watermark finder (bottom-right four-point star).

Gemini / Nano Banana images can carry a semi-transparent white four-point star about 13% of the shorter side in from
the bottom-right corner, about 5% of the shorter side across. A visible logo is direct evidence of the generator, so a
confident match is reported like declared provenance. Precision first: the threshold is fitted so that no real
validation photo matches (eval/watermark_detect_study.py); test results are reported there.
"""
from __future__ import annotations

import numpy as np

SCALES = (0.035, 0.042, 0.05, 0.058, 0.066)       # star width as a share of the shorter side


def _star(size: int) -> np.ndarray:
    """Astroid |x|^(2/3) + |y|^(2/3) <= 1, the four-point star shape, as a zero-mean template."""
    r = np.linspace(-1, 1, size)
    x, y = np.meshgrid(r, r)
    t = ((np.abs(x) ** (2 / 3) + np.abs(y) ** (2 / 3)) <= 1).astype(np.float32)
    return t - t.mean()


def sparkle_score(img) -> dict:
    """Best normalised correlation between local brightness excess and the star, searched in the bottom-right corner."""
    import cv2
    g = np.asarray(img.convert("L"), np.float32)
    h, w = g.shape
    short = min(h, w)
    if short < 200:
        return {"score": 0.0}
    c = int(short * 0.30)
    region = g[h - c:, w - c:]
    best, where = -1.0, None
    for frac in SCALES:
        s = max(9, int(short * frac) | 1)
        if s >= c:
            continue
        local = region - cv2.GaussianBlur(region, (0, 0), sigmaX=s / 2)       # brightness above the local background
        res = cv2.matchTemplate(local, _star(s), cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx > best:
            best, where = float(mx), (loc[0] + s / 2 + (w - c), loc[1] + s / 2 + (h - c), s)
    out = {"score": round(best, 4)}
    if where:
        out["center_from_corner"] = [round((w - where[0]) / short, 3), round((h - where[1]) / short, 3)]
        out["size"] = round(where[2] / short, 3)
    return out


# Fitted in eval/watermark_detect_study.py on validation (no real or non-Gemini AI image may match); on TEST:
# 0 of 2,852 real photos, 0 of 957 GPT Image 2 / FLUX.2 images, 34 of 862 Nano Banana 2 images (3.9%) matched.
T_SPARKLE = 0.72


def sparkle_found(s: dict) -> bool:
    c = s.get("center_from_corner") or [0, 0]
    return bool(s.get("score", 0) >= T_SPARKLE and 0.11 <= c[0] <= 0.16 and 0.11 <= c[1] <= 0.16 and 0.045 <= s.get("size", 0) <= 0.066)
