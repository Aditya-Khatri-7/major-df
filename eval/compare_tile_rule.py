"""Does the detector-map rule (agents/fusion.TILE_RULE_MIN) help or hurt on the TEST sets?

Reads eval/results/system_test_ft2d.csv (final system WITH the rule; column tile_rule marks images the rule changed),
rebuilds the same run WITHOUT the rule (those images go back to Inconclusive), and compares per set.

Keep rule only if:  every real-photo set stays at or below 3% AI-generated (the calibration limit), AND
                     more AI / edited images gain a correct AI label than real photos gain a wrong one.

    python eval/compare_tile_rule.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parents[1] / "eval" / "results"


def main():
    d = pd.read_csv(RES / "system_test_ft2d.csv")
    without = d.detail.where(~d.tile_rule.astype(bool), "inconclusive")
    rows = []
    for name, g in d.groupby("set"):
        w = without[g.index]
        rows.append({"set": name, "n": len(g), "changed_by_rule": int(g.tile_rule.sum()),
                     "ai_label_without": round(w.isin(["ai_generated", "ai_edited", "declared_ai"]).mean(), 3),
                     "ai_label_with": round(g.detail.isin(["ai_generated", "ai_edited", "declared_ai"]).mean(), 3),
                     "ai_generated_without": round((w == "ai_generated").mean(), 3),
                     "ai_generated_with": round((g.detail == "ai_generated").mean(), 3),
                     "no_traces": round((g.detail == "no_traces").mean(), 3)})
    t = pd.DataFrame(rows)
    t.to_csv(RES / "tile_rule_test_comparison.csv", index=False)
    print(t.to_string(index=False))
    real = t[t.set.str.startswith("real")]
    gained_fake = int((d[~d.set.str.startswith("real")].tile_rule.astype(bool)).sum())
    gained_real = int((d[d.set.str.startswith("real")].tile_rule.astype(bool)).sum())
    ok_limit = bool((real.ai_generated_with <= 0.03).all())
    keep = ok_limit and gained_fake > gained_real
    print(f"\nAI/edited images newly labelled AI: {gained_fake}; real photos newly called AI: {gained_real}; "
          f"real sets within 3%: {ok_limit}  ->  {'KEEP' if keep else 'REVERT'} the rule")


if __name__ == "__main__":
    main()
