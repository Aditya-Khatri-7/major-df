"""Validation check of the detector-map rule in agents/fusion.py (TILE_RULE_MIN): an Inconclusive image with at least
k of 9 tiles above t_tile becomes AI-generated. Uses only cached VALIDATION scores (eval/cache/v2_calib/ft2.csv and
eval/cache/tile_calib.csv). Writes eval/results/tile_rule_check.csv.

    python eval/tile_rule_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.calibrate_image_v2 import decide  # noqa: E402


def main():
    cal = json.loads((ROOT / "models" / "calibration.json").read_text())["image_v2"]
    c = pd.read_csv(ROOT / "eval" / "cache" / "v2_calib" / "ft2.csv")
    t = pd.read_csv(ROOT / "eval" / "cache" / "tile_calib.csv")
    d = c.merge(t[["path", "tiles"]], on="path")
    d["verdict"] = decide(d, {k: tuple(x) for k, x in cal["stats"].items()}, cal["t_ai"], cal["t_ok"], cal["trufor"],
                          cal.get("combine", "mean"))
    d["shaded"] = [int((np.array(json.loads(x)) >= cal["t_tile"]).sum()) for x in d.tiles]
    rows = []
    for k in (None, 2, 3, 4, 5):
        v = d.verdict if k is None else pd.Series(np.where((d.verdict == "inconclusive") & (d.shaded >= k), "ai_generated", d.verdict))
        for (src, lbl), g in v.groupby([d.source, d.label]):
            rows.append({"rule_min_tiles": k or "none", "source": src, "label": "ai" if lbl else "real", "n": len(g),
                         "ai_generated": round(float((g == "ai_generated").mean()), 4)})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "eval" / "results" / "tile_rule_check.csv", index=False)
    print(out.pivot_table(index="rule_min_tiles", columns=["source", "label"], values="ai_generated").to_string())


if __name__ == "__main__":
    main()
