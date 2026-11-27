"""End-to-end test of the shipped image pipeline (agents/image_agent/v2.analyse + agents/fusion.fuse), the way a user sees it.

    python eval/system_test.py --n 150
Every set is TEST data never used for training or calibration:
    real_openfake      OpenFake test real photos
    real_mllm          MLLM test real photos (small JPEGs, a different source)
    ai_openfake        OpenFake test fakes (about 15 modern generators)
    ai_openfake_wa     same, after a WhatsApp-like re-share
    ai_mllm_fair       GPT Image 2 / Nano Banana 2 / FLUX.2 test, resized + JPEG'd like the reals (no format shortcut)
    ai_unseen_qwen     Qwen Image 2.1: generator never used in training (fair version)
    edit_sd_faces      Stable Diffusion inpainting on faces (local_edits test)
    edit_unseen_editor DiffSeg validation edits made ONLY by HunyuanDiT (editor held out of training)
    gemini_user        the team's own Gemini image and 5 variants
Output: eval/results/system_test.csv (one row per image) and a verdict table per set (share of each verdict).
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

IMG = ROOT / "data" / "processed" / "image"
OUT = ROOT / "eval" / "results"
TMP = ROOT / "eval" / "cache" / "system_test_inputs"


def _wa(img, side=1600, q=75):
    img = img.copy()
    img.thumbnail((side, side))
    b = io.BytesIO()
    img.save(b, "JPEG", quality=q)
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


def sets(n: int) -> dict[str, list[tuple[str, int]]]:
    """{set: [(path, truth)]} with truth 0 = real, 1 = fully AI, 2 = AI-edited."""
    of = pd.read_csv(IMG / "openfake_tiny" / "meta.csv")
    of = of[of.split == "test"]
    m = pd.read_csv(IMG / "mllm_split.csv")
    fair = pd.read_csv(IMG / "mllm_fair" / "meta.csv")
    le = IMG / "local_edits" / "test"
    lm = pd.read_csv(le / "meta.csv").sample(n, random_state=1)
    ds = pd.read_csv(IMG / "diffseg_index.csv")
    ds = ds[(ds.split == "validation") & (ds.editors.astype(str) == "7") & (ds.area > 0) & (ds.area < 0.9)]
    out = {
        "real_openfake": [(str(ROOT / p), 0) for p in of[of.label == "real"].path.sample(n, random_state=1)],
        "real_mllm": [(str(ROOT / p), 0) for p in m[(m.split == "test") & (m.label == 0)].path.sample(n, random_state=1)],
        "ai_openfake": [(str(ROOT / p), 1) for p in of[of.label == "fake"].path.sample(n, random_state=1)],
        "ai_mllm_fair": [(str(ROOT / p), 1) for p in fair[(fair.split == "test") & (fair.label == 1)].path.sample(n, random_state=1)],
        "ai_unseen_qwen": [(str(ROOT / p), 1) for p in fair[(fair.split == "unseen_gen") & (fair.label == 1)].path.sample(n, random_state=1)],
        "edit_sd_faces": [(str(le / "edited" / f"{i}.png"), 2) for i in lm.id],
        "edit_unseen_editor": [(p, 2) for p in ds.image.sample(min(n, len(ds)), random_state=1)],
    }
    TMP.mkdir(parents=True, exist_ok=True)
    wa = []
    for p, t in out["ai_openfake"]:
        dst = TMP / ("wa_" + Path(p).stem + ".jpg")
        if not dst.exists():
            with Image.open(p) as im:
                _wa(im.convert("RGB")).save(dst, "JPEG", quality=95)
        wa.append((str(dst), 1))
    out["ai_openfake_wa"] = wa
    gem = ROOT / "major project docs submitted" / "Gemini_Generated_Image_d1j2otd1j2otd1j2.png"
    if gem.exists():
        src = Image.open(gem).convert("RGB")
        w, h = src.size
        variants = {"original": src, "whatsapp": _wa(src), "whatsapp_x2": _wa(_wa(src), 1280, 70),
                    "half_size": src.resize((w // 2, h // 2)), "crop_center": src.crop((w // 6, h // 6, 5 * w // 6, 5 * h // 6)),
                    "jpeg50": _wa(src, 4000, 50)}
        out["gemini_user"] = []
        for k, im in variants.items():
            dst = TMP / f"gemini_{k}.png"
            im.save(dst)
            out["gemini_user"].append((str(dst), 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--maps", type=int, default=3, help="evidence maps kept per set")
    ap.add_argument("--tag", default="", help="suffix for the result files, e.g. ft2b -> system_test_ft2b.csv")
    a = ap.parse_args()
    import json

    from agents.fusion import fuse
    from agents.image_agent import v2
    from agents.verifier_agent import _input_gate      # the verifier's input checks, as in the live app
    cfg = json.loads((ROOT / "models" / "calibration.json").read_text())
    rows = []
    for name, items in sets(a.n).items():
        for k, (p, truth) in enumerate(items):
            # always pass a folder: with none, analyse() writes evidence_map.png next to the input (inside the dataset)
            out_dir = OUT / "system_maps" / name / f"{k:03d}" if k < a.maps else TMP / "scratch_maps"
            out_dir.mkdir(parents=True, exist_ok=True)
            verdicts, ev = v2.analyse(p, cfg["image_v2"], str(out_dir))
            r = fuse(verdicts, "image", cfg=cfg)
            gate = _input_gate({"modality": "image", "input_ref": p})
            if gate:
                r.verdict, r.detail = "uncertain", "inconclusive"
            tru = ev.get("maps", {}).get("trufor", {})
            rows.append({"set": name, "path": p, "truth": truth, "verdict": r.verdict, "detail": r.detail,
                         "trufor_score": tru.get("score"), "edited_area": tru.get("edited_area"), "gated": bool(gate),
                         "shaded": ev.get("maps", {}).get("detectors", {}).get("shaded"),
                         "tile_rule": any("redrew" in n for n in r.notes)})
        print(f"done {name} ({len(items)})", flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"system_test{'_' + a.tag if a.tag else ''}.csv", index=False)
    tab = pd.crosstab(df.set, df.detail, normalize="index").round(4)   # 4 places: sums of shares must not pick up rounding
    with pd.option_context("display.width", 200):
        print(tab.to_string())
    tab.to_csv(OUT / f"system_test_summary{'_' + a.tag if a.tag else ''}.csv")


if __name__ == "__main__":
    main()
