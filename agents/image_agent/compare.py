"""Reference comparison: where does a suspect image differ from an original the examiner supplies?

Used when the examiner has the source photo (for example, the original phone picture). Many AI editors (Gemini,
ChatGPT) redraw the whole picture while keeping the layout, so there is no pasted boundary for the edit localiser to
find; against the original, the changed person, clothes or body shape stands out.

Steps: align the original onto the suspect (ORB features + RANSAC homography, falling back to a plain resize),
compare both after a blur that removes compression and resampling noise (colour difference in Lab), keep the
strongest differences (robust threshold), clean them up, box the connected regions. The result is a map of where the
two pictures differ, not proof that an AI made the difference.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

WORK = 768                      # longer side used for the comparison


def _load(path) -> np.ndarray:
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def _fit(img: np.ndarray, long_side: int = WORK) -> np.ndarray:
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def _align(ref: np.ndarray, sus: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    """Warp ref onto sus. Returns (warped ref, valid-pixel mask, method)."""
    h, w = sus.shape[:2]
    plain = cv2.resize(ref, (w, h), interpolation=cv2.INTER_AREA)
    ones = np.full((h, w), 255, np.uint8)
    orb = cv2.ORB_create(4000)
    g1, g2 = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), cv2.cvtColor(sus, cv2.COLOR_BGR2GRAY)
    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 20 or len(k2) < 20:
        return plain, ones, "resize"
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 25:
        return plain, ones, "resize"
    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if H is None or inl is None or int(inl.sum()) < 20:
        return plain, ones, "resize"
    warped = cv2.warpPerspective(ref, H, (w, h))
    valid = cv2.warpPerspective(np.full(ref.shape[:2], 255, np.uint8), H, (w, h))
    valid = cv2.erode(valid, np.ones((9, 9), np.uint8))
    if valid.mean() / 255 < 0.6:                       # bad homography: most of the frame unmatched
        return plain, ones, "resize"
    return warped, valid, f"homography ({int(inl.sum())} matched points)"


def compare_images(suspect_path, reference_path, out_path) -> dict:
    sus = _fit(_load(suspect_path))
    ref = _fit(_load(reference_path))
    ref_w, valid, method = _align(ref, sus)
    k = max(5, (max(sus.shape[:2]) // 96) | 1)
    a = cv2.GaussianBlur(cv2.cvtColor(sus, cv2.COLOR_BGR2LAB).astype(np.float32), (k, k), 0)
    b = cv2.GaussianBlur(cv2.cvtColor(ref_w, cv2.COLOR_BGR2LAB).astype(np.float32), (k, k), 0)
    diff = np.sqrt(((a - b) ** 2).sum(axis=2))
    diff[valid == 0] = 0
    vals = diff[valid > 0]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) + 1e-6
    t = max(med + 4.0 * 1.4826 * mad, 18.0)            # robust cut; 18 Lab units ~ a clearly visible change
    mask = ((diff > t) & (valid > 0)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    area_min = 0.002 * mask.size
    regions = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= area_min:
            regions.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h), "area": round(area / mask.size, 4)})
    keep = np.isin(lab, [i for i in range(1, n) if stats[i][4] >= area_min])
    changed = float(keep.sum() / max((valid > 0).sum(), 1))
    over = sus.copy()
    red = np.zeros_like(over)
    red[:] = (40, 40, 220)
    over[keep] = cv2.addWeighted(over, 0.45, red, 0.55, 0)[keep]
    for r in regions:
        cv2.rectangle(over, (r["x"], r["y"]), (r["x"] + r["w"], r["y"] + r["h"]), (0, 0, 255), 3)
    side = np.concatenate([_fit(ref_w, max(sus.shape[:2])), over], axis=1)
    cv2.putText(side, "original (aligned)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
    cv2.putText(side, "original (aligned)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 1)
    cv2.putText(side, "submitted: changed regions", (sus.shape[1] + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
    cv2.putText(side, "submitted: changed regions", (sus.shape[1] + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 1)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), side)
    # no feature match AND the typical pixel already differs clearly (median Lab difference) -> not the same picture
    same_scene = not (method == "resize" and (changed > 0.25 or med > 20.0))
    return {"method": method, "changed_share": round(changed, 4), "regions": regions, "threshold": round(t, 1),
            "same_scene": same_scene,
            "map_file": Path(out_path).name}
