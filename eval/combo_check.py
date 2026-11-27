"""Does a new detector run improve the 4-detector average? (detector level, single view; decides whether a full
recalibration + system test is worth running)

    python eval/combo_check.py --old bfree_ft --new bfree_r4

Reads cached logits from eval/cache/candidates (eval/candidate_bench.py). For each detector set, every detector is
standardised on OpenFake VALIDATION real photos (as the app does), z-scores are averaged, and the threshold is the 97th
percentile of that average on the same validation reals (3% false alarms). Reported per TEST set: share of AI images
over the threshold (caught) and share of real photos over it (false alarms). Validation is used only for the scaling
and the threshold, never for the comparison.
Output: eval/results/combo_check_<new>.csv and a printed table.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "eval" / "cache" / "candidates"
OTHERS = ["modern_v2", "modern_v3", "commfor"]
TEST_SETS = ["of_test", "of_wa", "mllm_fair", "mllm_unseen_fair", "sd_edits", "of_test_shot", "mllm_fair_shot", "mllm_unseen_fair_shot"]


def load(det: str, s: str) -> pd.DataFrame | None:
    f = CACHE / f"{det}__{s}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f).dropna(subset=["logit"])
    return d.drop_duplicates("path").set_index("path")


def combo(dets: list[str]) -> dict:
    val = {d: load(d, "of_val") for d in dets}
    if any(v is None for v in val.values()):
        sys.exit(f"missing of_val cache for {[d for d, v in val.items() if v is None]}")
    stats = {d: (v[v.label == 0].logit.mean(), v[v.label == 0].logit.std()) for d, v in val.items()}

    def mean_z(s):
        parts = []
        for d in dets:
            t = load(d, s)
            if t is None:
                return None
            parts.append(((t.logit - stats[d][0]) / stats[d][1]).rename(d))
        m = pd.concat(parts, axis=1, join="inner")
        lab = load(dets[0], s).label.reindex(m.index)
        return pd.DataFrame({"z": m.mean(axis=1), "label": lab})

    v = mean_z("of_val")
    thr = float(np.quantile(v[v.label == 0].z, 0.97))
    out = {}
    for s in TEST_SETS:
        t = mean_z(s)
        if t is None:
            continue
        out[s] = {"caught": float((t[t.label == 1].z > thr).mean()) if (t.label == 1).any() else np.nan,
                  "false_alarm": float((t[t.label == 0].z > thr).mean()) if (t.label == 0).any() else np.nan,
                  "n": len(t)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="bfree_ft")
    ap.add_argument("--new", required=True)
    a = ap.parse_args()
    rows = []
    for name, dets in (("current", OTHERS + [a.old]), (f"with {a.new}", OTHERS + [a.new])):
        for s, r in combo(dets).items():
            rows.append({"system": name, "set": s, **r})
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "eval" / "results" / f"combo_check_{a.new}.csv", index=False)
    print(t.pivot(index="set", columns="system", values=["caught", "false_alarm"]).round(3).to_string())


if __name__ == "__main__":
    main()
