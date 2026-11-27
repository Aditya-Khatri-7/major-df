"""Stress test of the running API with unusual inputs: nothing may crash, hang or give a confident answer it cannot back.

    python eval/edge_case_check.py [--base http://localhost:8765]

Images: tiny, very large, extreme aspect ratio, greyscale, RGBA with transparency, palette PNG, CMYK JPEG, EXIF-rotated,
16-bit PNG, single colour, animated GIF (rejected type), WebP, truncated file, non-image bytes, empty file, renamed text.
Text: too short, minimum length, non-English, very repetitive, very long, emoji / zero-width characters.
Each case records the HTTP status, the verdict and the time; a 5xx or a timeout is a failure.
Results: eval/results/edge_cases.json
"""
from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def png(img, **kw):
    b = io.BytesIO()
    img.save(b, "PNG", **kw)
    return b.getvalue()


def jpg(img, **kw):
    b = io.BytesIO()
    img.save(b, "JPEG", quality=90, **kw)
    return b.getvalue()


def photo(w=640, h=480, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (12, 16, 3), dtype=np.uint8)).resize((w, h), Image.BICUBIC)


def image_cases():
    real = Image.open(ROOT / "demo_samples" / "image_real.jpg").convert("RGB")
    c = {}
    c["tiny_16px"] = (png(photo(16, 16)), "image/png")
    c["small_64px"] = (png(photo(64, 48)), "image/png")
    c["large_4000px"] = (jpg(real.resize((4000, 3000))), "image/jpeg")
    c["panorama_3000x200"] = (jpg(photo(3000, 200)), "image/jpeg")
    c["tall_200x3000"] = (jpg(photo(200, 3000)), "image/jpeg")
    c["greyscale"] = (png(real.convert("L")), "image/png")
    rgba = real.convert("RGBA")
    a = np.asarray(rgba).copy()
    a[:, : a.shape[1] // 2, 3] = 0
    c["rgba_half_transparent"] = (png(Image.fromarray(a)), "image/png")
    c["palette_png"] = (png(real.convert("P", palette=Image.ADAPTIVE)), "image/png")
    c["cmyk_jpeg"] = (jpg(real.convert("CMYK")), "image/jpeg")
    ex = Image.Exif()
    ex[0x0112] = 6                                   # rotate 90 on display
    b = io.BytesIO()
    real.save(b, "JPEG", quality=90, exif=ex)
    c["exif_rotated"] = (b.getvalue(), "image/jpeg")
    c["png_16bit"] = (png(Image.fromarray((np.asarray(real.convert("L")).astype(np.uint16) * 257))), "image/png")
    c["single_colour"] = (png(Image.new("RGB", (800, 600), (200, 30, 30))), "image/png")
    g = io.BytesIO()
    frames = [photo(200, 200, s) for s in range(3)]
    frames[0].save(g, "GIF", save_all=True, append_images=frames[1:])
    c["animated_gif"] = (g.getvalue(), "image/gif")
    w = io.BytesIO()
    real.save(w, "WEBP", quality=85)
    c["webp"] = (w.getvalue(), "image/webp")
    full = jpg(real)
    c["truncated_jpeg"] = (full[: len(full) // 2], "image/jpeg")
    c["random_bytes"] = (np.random.default_rng(1).integers(0, 255, 50000, dtype=np.uint8).tobytes(), "image/png")
    c["empty_file"] = (b"", "image/png")
    c["text_renamed_png"] = (b"hello this is not an image" * 100, "image/png")
    return c


def text_cases():
    ai = (ROOT / "demo_samples" / "text_AI_generated.txt").read_text(encoding="utf-8")
    return {
        "too_short": "Only a few words here.",
        "exactly_20_words": " ".join(["word"] * 20),
        "hindi": "यह एक परीक्षण वाक्य है जिसे यह जाँचने के लिए लिखा गया है कि प्रणाली हिंदी पाठ को कैसे संभालती है और क्या यह बिना त्रुटि के उत्तर देती है। " * 3,
        "repetitive": "the same sentence again. " * 200,
        "very_long": (ai + " ") * 60,
        "zero_width_and_emoji": ai.replace(" ", " ​") + " 😀🚀",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8765")
    a = ap.parse_args()
    out = []
    for name, (data, ctype) in image_cases().items():
        t0 = time.time()
        try:
            r = requests.post(f"{a.base}/analyze/image", files={"file": (f"{name}.bin", data, ctype)}, timeout=300)
            body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            rec = {"case": name, "kind": "image", "status": r.status_code, "verdict": body.get("verdict_detail") or body.get("verdict"),
                   "detail": (body.get("detail") if isinstance(body.get("detail"), str) else None), "seconds": round(time.time() - t0, 1)}
        except Exception as exc:
            rec = {"case": name, "kind": "image", "status": "EXCEPTION", "error": f"{type(exc).__name__}: {exc}",
                   "seconds": round(time.time() - t0, 1)}
        rec["failure"] = not isinstance(rec["status"], int) or rec["status"] >= 500
        out.append(rec)
        print(rec, flush=True)
    for name, text in text_cases().items():
        t0 = time.time()
        try:
            r = requests.post(f"{a.base}/analyze/text", json={"text": text}, timeout=600)
            body = r.json()
            rec = {"case": name, "kind": "text", "status": r.status_code, "verdict": body.get("verdict"),
                   "detail": (body.get("detail") if isinstance(body.get("detail"), str) else None), "seconds": round(time.time() - t0, 1)}
        except Exception as exc:
            rec = {"case": name, "kind": "text", "status": "EXCEPTION", "error": f"{type(exc).__name__}: {exc}",
                   "seconds": round(time.time() - t0, 1)}
        rec["failure"] = not isinstance(rec["status"], int) or rec["status"] >= 500
        out.append(rec)
        print(rec, flush=True)
    (ROOT / "eval" / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "eval" / "results" / "edge_cases.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("FAILURES:", [r["case"] for r in out if r["failure"]])


if __name__ == "__main__":
    main()
