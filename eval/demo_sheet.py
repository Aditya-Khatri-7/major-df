"""Live demo: run the shipped image pipeline on a few sample images and save a contact sheet
(image | evidence map | verdict) to eval/results/demo/demo_sheet.png.

    python eval/demo_sheet.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

IMG = ROOT / "data" / "processed" / "image"
OUT = ROOT / "eval" / "results" / "demo"


def samples():
    fair = pd.read_csv(IMG / "mllm_fair" / "meta.csv")
    of = pd.read_csv(IMG / "openfake_tiny" / "meta.csv")
    of = of[of.split == "test"]
    ds = pd.read_csv(IMG / "diffseg_index.csv")
    ds = ds[(ds.split == "validation") & (ds.editors.astype(str) == "7") & (ds.area > 0.05) & (ds.area < 0.4)]
    le = IMG / "local_edits" / "test"
    return [
        ("Your Gemini image", ROOT / "major project docs submitted" / "Gemini_Generated_Image_d1j2otd1j2otd1j2.png", "AI"),
        ("Real photo", ROOT / of[of.label == "real"].path.iloc[3], "real"),
        ("Real photo 2", ROOT / fair[(fair.split == "test") & (fair.label == 0)].path.iloc[5], "real"),
        ("Qwen (never seen)", ROOT / fair[fair.generator == "Qwen Image 2.1"].path.iloc[2], "AI"),
        ("Nano Banana 2", ROOT / fair[(fair.split == "test") & (fair.generator == "Nano Banana 2")].path.iloc[1], "AI"),
        ("SD face edit", le / "edited" / "test_0007.png", "edited"),
        ("Unseen editor edit", Path(ds.image.iloc[0]), "edited"),
    ]


def main():
    from agents.fusion import fuse
    from agents.image_agent import v2
    cfg = json.loads((ROOT / "models" / "calibration.json").read_text())
    W = 300
    rows = []
    for k, (name, p, truth) in enumerate(samples()):
        out = OUT / f"{k}"
        out.mkdir(parents=True, exist_ok=True)
        verdicts, ev = v2.analyse(str(p), cfg["image_v2"], str(out))
        r = fuse(verdicts, "image", cfg=cfg)
        img = Image.open(p).convert("RGB")
        img.thumbnail((W, W))
        em = out / "evidence_map.png"
        emap = Image.open(em).convert("RGB") if em.exists() else Image.new("RGB", (W, W), "gray")
        emap.thumbnail((W, W))
        zs = {v.tool_name.replace("image_", ""): round(v.raw_features.get("z_median", 0), 1)
              for v in verdicts if "z_median" in v.raw_features}
        rows.append((name, truth, r.detail, img, emap, zs, ev.get("maps", {}).get("trufor", {})))
        print(f"{name:20s} truth={truth:7s} verdict={r.detail:13s} z={zs} trufor={ev.get('maps', {}).get('trufor')}", flush=True)
    font = ImageFont.load_default(size=16)
    sheet = Image.new("RGB", (W * 2 + 360, (W + 10) * len(rows)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (name, truth, detail, img, emap, zs, tru) in enumerate(rows):
        y = i * (W + 10)
        sheet.paste(img, (0, y))
        sheet.paste(emap, (W + 5, y))
        ok = (truth == "real" and detail == "no_traces") or (truth == "AI" and detail == "ai_generated") or \
             (truth == "edited" and detail in ("ai_edited", "ai_generated"))
        col = (0, 130, 0) if ok else ((200, 120, 0) if detail == "inconclusive" else (200, 0, 0))
        x = 2 * W + 15
        d.text((x, y + 10), name, fill="black", font=font)
        d.text((x, y + 35), f"truth: {truth}", fill="gray", font=font)
        d.text((x, y + 60), f"VERDICT: {detail}", fill=col, font=font)
        d.text((x, y + 95), "detector z: " + ", ".join(f"{k} {v}" for k, v in zs.items()), fill="black", font=font)
        d.text((x, y + 120), f"edit score {tru.get('score')}  area {tru.get('edited_area')}", fill="black", font=font)
    sheet.save(OUT / "demo_sheet.png")
    print("saved", OUT / "demo_sheet.png")


if __name__ == "__main__":
    main()
