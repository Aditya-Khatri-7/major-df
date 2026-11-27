"""Is the detector map faithful? Deletion test (after "Explaining AI-Image Detection: What the Heatmap Actually Shows").

    python eval/tile_faithfulness.py

For every validation AI image whose detector map shades at least one tile (tile scores from training/calibrate_tile_map.py):
    S0      whole-image detector reading (mean z over the 4 detectors, original view)
    S_map   reading after hiding the SHADED tiles (each replaced by a heavy blur of itself)
    S_rand  mean reading after hiding the same number of RANDOM unshaded tiles (5 draws)
The map is useful only if hiding what it highlights lowers the reading clearly more than hiding random tiles:
    gap = (S0 - S_map) - (S0 - S_rand), with a bootstrap 95% interval that must lie above 0.
Images where every tile is shaded have no random baseline and are counted separately.
Result: eval/results/tile_faithfulness.json
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def main():
    from PIL import Image, ImageFilter, ImageOps

    from agents.image_agent import v2
    cfg = json.loads((ROOT / "models" / "calibration.json").read_text())["image_v2"]
    t_tile = cfg["t_tile"]
    df = pd.read_csv(ROOT / "eval" / "cache" / "tile_calib.csv")
    fakes = df[df.label == 1]

    def reading(img):
        return float(np.mean([v2.z(cfg, d, v2.DETECTOR_FNS[d](img)) for d in v2.V2_DETECTORS]))

    def hide(img, cells, g):
        out = img.copy()
        W, H = img.size
        blur = img.filter(ImageFilter.GaussianBlur(radius=max(8, min(W, H) // 20)))
        for r, c in cells:
            box = (c * W // g, r * H // g, (c + 1) * W // g, (r + 1) * H // g)
            out.paste(blur.crop(box), box[:2])
        return out

    rng = random.Random(0)
    rows, all_shaded, none_shaded = [], 0, 0
    for p, tiles in zip(fakes.path, fakes.tiles):
        t = np.array(json.loads(tiles))
        g = t.shape[0]
        shaded = [(r, c) for r in range(g) for c in range(g) if t[r, c] >= t_tile]
        if not shaded:
            none_shaded += 1
            continue
        rest = [(r, c) for r in range(g) for c in range(g) if t[r, c] < t_tile]
        if len(rest) < len(shaded):
            all_shaded += 1
            continue
        with Image.open(p) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        s0 = reading(img)
        s_map = reading(hide(img, shaded, g))
        s_rand = float(np.mean([reading(hide(img, rng.sample(rest, len(shaded)), g)) for _ in range(5)]))
        rows.append({"path": p, "n_shaded": len(shaded), "s0": s0, "s_map": s_map, "s_rand": s_rand,
                     "drop_map": s0 - s_map, "drop_rand": s0 - s_rand})
        if len(rows) % 20 == 0:
            print(f"  {len(rows)} images", flush=True)
    r = pd.DataFrame(rows)
    gap = (r.drop_map - r.drop_rand).values
    boot = [np.mean(rng.choices(list(gap), k=len(gap))) for _ in range(2000)]
    res = {"t_tile": t_tile, "n_tested": len(r), "n_no_tile_shaded": none_shaded, "n_too_many_shaded_for_baseline": all_shaded,
           "mean_drop_hiding_map_tiles": round(float(r.drop_map.mean()), 3), "mean_drop_hiding_random_tiles": round(float(r.drop_rand.mean()), 3),
           "gap_mean": round(float(gap.mean()), 3),
           "gap_ci95": [round(float(np.quantile(boot, 0.025)), 3), round(float(np.quantile(boot, 0.975)), 3)],
           "share_images_map_beats_random": round(float((gap > 0).mean()), 3)}
    res["faithful"] = bool(res["gap_ci95"][0] > 0)
    (ROOT / "eval" / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "eval" / "results" / "tile_faithfulness.json").write_text(json.dumps(res, indent=1))
    r.to_csv(ROOT / "eval" / "results" / "tile_faithfulness_rows.csv", index=False)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
