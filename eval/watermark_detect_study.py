"""Gemini sparkle finder: fit on validation, report on test. Precision first (no real photo may match).

    python eval/watermark_detect_study.py

Images (original files, not resized): Nano Banana 2 (target), GPT Image 2 and FLUX.2 (other generators, must not
match), real photos from the MLLM set, OpenFake and DiffSeg (must not match). Split: MLLM val / test buckets; for
OpenFake validation / test; DiffSeg originals by the same 10% hash used elsewhere (val) vs the rest (test).
Rule: score >= t AND star centre 0.11-0.16 of the shorter side from both bottom-right edges AND size 0.045-0.066.
t = lowest value at which no validation real photo and no validation non-Gemini AI image matches.
Result: eval/results/watermark_detect_study.json, eval/cache/sparkle_scores.csv
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

CACHE = ROOT / "eval" / "cache" / "sparkle_scores.csv"


def rows():
    m = pd.read_csv(ROOT / "data" / "processed" / "image" / "mllm_split.csv")
    m = m[m.split.isin(["val", "test"])]
    r = [(str(ROOT / p), g, "val" if s == "val" else "test") for p, g, s in zip(m.path, m.generator, m.split)]
    of = pd.read_csv(ROOT / "data" / "processed" / "image" / "openfake_tiny" / "meta.csv")
    of = of[(of.label == "real") & of.split.isin(["validation", "test"])]
    r += [(str(ROOT / p), "Real (OpenFake)", "val" if s == "validation" else "test") for p, s in zip(of.path, of.split)]
    ds = pd.read_csv(ROOT / "data" / "processed" / "image" / "diffseg_index.csv")
    ds = ds[ds.area == 0].sample(1500, random_state=0)
    r += [(p, "Real (DiffSeg)", "val" if int(hashlib.sha256(Path(p).name.encode()).hexdigest(), 16) % 10 == 0 else "test") for p in ds.image]
    return pd.DataFrame(r, columns=["path", "source", "split"])


def rule(d, t):
    return (d.score >= t) & d.cx.between(0.11, 0.16) & d.cy.between(0.11, 0.16) & d["size"].between(0.045, 0.066)


def main():
    from agents.image_agent.watermark import sparkle_score
    todo = rows()
    done = pd.read_csv(CACHE) if CACHE.exists() else pd.DataFrame(columns=["path"])
    seen = set(done.path)
    recs = []
    for k, (p, src, sp) in enumerate(zip(todo.path, todo.source, todo.split)):
        if p in seen:
            continue
        try:
            with Image.open(p) as im:
                s = sparkle_score(im.convert("RGB"))
        except Exception:
            continue
        c = s.get("center_from_corner") or [0, 0]
        recs.append({"path": p, "source": src, "split": sp, "score": s["score"], "cx": c[0], "cy": c[1], "size": s.get("size", 0)})
        if len(recs) % 500 == 0:
            print(f"  {len(seen) + len(recs)}/{len(todo)}", flush=True)
    d = pd.concat([done, pd.DataFrame(recs)], ignore_index=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(CACHE, index=False)
    neg = d[(d.split == "val") & (d.source != "Nano Banana 2")]
    grid = np.round(np.arange(0.5, 0.99, 0.01), 2)
    t = next(x for x in grid if not rule(neg, x).any())
    res = {"t": float(t), "rule": "score >= t, centre 0.11-0.16 from both bottom-right edges, size 0.045-0.066 of shorter side"}
    for sp in ("val", "test"):
        for src, g in d[d.split == sp].groupby("source"):
            res[f"{sp}|{src}"] = {"n": len(g), "matched": int(rule(g, t).sum()), "share": round(float(rule(g, t).mean()), 4)}
    (ROOT / "eval" / "results" / "watermark_detect_study.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
