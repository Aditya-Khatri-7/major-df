"""Fit the detector-map tile threshold (models/calibration.json["image_v2"]["t_tile"]) on VALIDATION images only.

    python training/calibrate_tile_map.py

Rule: a real photo should normally show no shaded tile. t_tile is the lowest value at which at most 5% of real
validation photos, in EVERY source (OpenFake validation, MLLM validation fair version), have one or more shaded tiles.
Also reports how many tiles light up on validation AI images. Tile scores are cached in eval/cache/tile_calib.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CACHE = ROOT / "eval" / "cache" / "tile_calib.csv"


def rows():
    of = pd.read_csv(ROOT / "data" / "processed" / "image" / "openfake_tiny" / "meta.csv")
    of = of[of.split == "validation"]
    fair = pd.read_csv(ROOT / "data" / "processed" / "image" / "mllm_fair" / "meta.csv")
    fair = fair[fair.split == "val"]
    r = [(str(ROOT / p), int(lbl == "fake"), "openfake_val") for p, lbl in zip(of.path, of.label)]
    r += [(str(ROOT / p), int(lbl), "mllm_val") for p, lbl in zip(fair.path, fair.label)]
    df = pd.DataFrame(r, columns=["path", "label", "source"])
    # all reals; a sample of fakes (for reporting coverage only)
    return pd.concat([df[df.label == 0], df[df.label == 1].groupby("source").sample(150, random_state=0)], ignore_index=True)


def main():
    from PIL import Image, ImageOps

    from agents.image_agent import v2
    cal_path = ROOT / "models" / "calibration.json"
    cal = json.loads(cal_path.read_text())
    cfg = cal["image_v2"]
    todo = rows()
    done = pd.read_csv(CACHE) if CACHE.exists() else pd.DataFrame(columns=["path"])
    recs = []
    for k, (p, lbl, src) in enumerate(zip(todo.path, todo.label, todo.source)):
        if p in set(done.path):
            continue
        with Image.open(p) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        t = v2.tile_scores(img, cfg)
        recs.append({"path": p, "label": lbl, "source": src, "tile_max": float(t.max()), "tiles": json.dumps(t.round(3).tolist())})
        if len(recs) % 50 == 0:
            done = pd.concat([done, pd.DataFrame(recs)], ignore_index=True)
            done.to_csv(CACHE, index=False)
            recs = []
            print(f"  scored {len(done)}/{len(todo)}", flush=True)
    done = pd.concat([done, pd.DataFrame(recs)], ignore_index=True)
    done.to_csv(CACHE, index=False)
    reals = done[done.label == 0]
    grid = np.round(np.arange(0.0, 8.01, 0.05), 2)
    t_tile = next(t for t in grid if max((g.tile_max >= t).mean() for _, g in reals.groupby("source")) <= 0.05)
    report = {}
    for (src, lbl), g in done.groupby(["source", "label"]):
        tiles = np.array([json.loads(x) for x in g.tiles])
        report[f"{src}|{'fake' if lbl else 'real'}"] = {"any_tile_shaded": round(float((g.tile_max >= t_tile).mean()), 3),
                                                        "mean_tiles_shaded": round(float((tiles >= t_tile).sum((1, 2)).mean()), 2)}
    print(json.dumps({"t_tile": t_tile, "report": report}, indent=1))
    cfg["t_tile"] = float(t_tile)
    cfg["tile_map_validation"] = report
    cal_path.write_text(json.dumps(cal, indent=2))
    print("written t_tile to", cal_path)


if __name__ == "__main__":
    main()
