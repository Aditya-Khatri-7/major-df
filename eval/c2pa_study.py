"""How often do original generator files carry Content Credentials that declare AI? (provenance path check)

    python eval/c2pa_study.py

Original files from the MLLM dataset (never re-saved), 100 per generator, plus real photos; the parser follows the
whole manifest chain (agents/image_agent/forensics.c2pa_manifest). Result: eval/results/c2pa_study.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd  # noqa: E402


def main():
    from agents.image_agent.forensics import c2pa_manifest
    m = pd.read_csv(ROOT / "data" / "processed" / "image" / "mllm_split.csv")
    res = {}
    for g in ["GPT Image 2", "Nano Banana 2", "FLUX.2", "Qwen Image 2.1", "Real"]:
        ps = m[m.generator == g].path.drop_duplicates()
        ps = ps.sample(min(100, len(ps)), random_state=0)
        any_cr = declared = 0
        for p in ps:
            r = c2pa_manifest(str(ROOT / p))
            any_cr += bool(r)
            declared += bool(r and r["declared_ai"])
        res[g] = {"n": len(ps), "with_content_credentials": any_cr, "declared_ai": declared}
        print(g, res[g], flush=True)
    (ROOT / "eval" / "results" / "c2pa_study.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
