"""The team's Gemini image in six versions through the complete current pipeline (orchestrator, RAG, verifier).

    python eval/gemini_variants.py   -> eval/results/gemini_variants_final.json
Versions as in eval/system_test.py: original file, WhatsApp-like copy, twice re-shared, half size, centre crop, JPEG 50.
Only the original file keeps its Content Credentials; every re-save strips them.
"""
from __future__ import annotations

import io
import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PIL import Image  # noqa: E402

OUT = ROOT / "eval" / "results"
TMP = ROOT / "eval" / "cache" / "gemini_variants"


def wa(im, side=1600, q=75):
    im = im.copy()
    im.thumbnail((side, side))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


def main():
    import shutil

    from agents.orchestrator import get_graph
    from agents.schemas import initial_state
    src_path = ROOT / "demo_samples" / "v2" / "team_gemini_image.png"
    src = Image.open(src_path).convert("RGB")
    w, h = src.size
    TMP.mkdir(parents=True, exist_ok=True)
    shutil.copy(src_path, TMP / "original.png")                       # byte-identical: credentials kept
    for name, im in {"whatsapp": wa(src), "whatsapp_x2": wa(wa(src), 1280, 70), "half_size": src.resize((w // 2, h // 2)),
                     "crop_center": src.crop((w // 6, h // 6, 5 * w // 6, 5 * h // 6)), "jpeg50": wa(src, 4000, 50)}.items():
        im.save(TMP / f"{name}.png")
    graph = get_graph()
    res = {}
    for f in sorted(TMP.glob("*.png")):
        job = TMP / f"job_{f.stem}"
        job.mkdir(exist_ok=True)
        inp = job / "input.png"
        shutil.copy(f, inp)
        st = graph.invoke(initial_state(str(uuid.uuid4()), "image", str(inp)))
        res[f.stem] = {"finding": st.get("verdict_detail"), "notes": st.get("verifier_notes")}
        print(f.stem, res[f.stem]["finding"], flush=True)
    (OUT / "gemini_variants_final.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
