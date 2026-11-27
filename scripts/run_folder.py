"""Run every image in a folder through the running app and print one line per image.

    python scripts/run_folder.py [folder] [--base http://localhost:8765]

Default folder: team_test_27nov. Results are also saved to <folder>/results.csv.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import requests

EXT = {".jpg", ".jpeg", ".png", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default="team_test_27nov")
    ap.add_argument("--base", default="http://localhost:8765")
    a = ap.parse_args()
    folder = Path(a.folder)
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXT)
    if not files:
        print(f"No images in {folder}. Put JPEG / PNG / WebP files there.")
        return
    rows = []
    for p in files:
        t0 = time.time()
        try:
            r = requests.post(f"{a.base}/analyze/image", files={"file": (p.name, p.read_bytes())}, timeout=180)
            j = r.json() if r.ok else {}
            finding = j.get("verdict_detail") or j.get("verdict") or f"HTTP {r.status_code}: {r.text[:80]}"
            case = j.get("job_id", "")
        except Exception as exc:          # one bad file must not stop the run
            finding, case = f"error: {exc}", ""
        sec = round(time.time() - t0, 1)
        rows.append({"file": str(p.relative_to(folder)), "finding": finding, "seconds": sec,
                     "open_in_browser": f"{a.base}/ui/?case={case}" if case else ""})
        print(f"{str(p.relative_to(folder)):45s} {finding:14s} {sec:5.1f}s  {rows[-1]['open_in_browser']}")
    with open(folder / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    counts = {}
    for r in rows:
        counts[r["finding"]] = counts.get(r["finding"], 0) + 1
    print("\nTotal:", ", ".join(f"{k} {v}" for k, v in counts.items()), f"(saved {folder / 'results.csv'})")


if __name__ == "__main__":
    main()
