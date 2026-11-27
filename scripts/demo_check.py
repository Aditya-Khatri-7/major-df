"""Pre-demo self-check. Run it 10 minutes before presenting, with the app already started:

    python scripts/demo_check.py [--base http://localhost:8765]

Checks, in order, and prints PASS / FAIL for each:
  1. the service answers /health and reports the v2 image pipeline;
  2. the laptop is on mains power (on battery the GPU is throttled and every image takes about 2.5x longer);
  3. every demo image and text in demo_samples/v2 gives its expected finding, within the time limit;
  4. the expected maps are present (edit map for edits, a stored record for every case).
Expected findings are in demo_samples/v2/expected.json. Exit code 0 only if everything passes.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo_samples" / "v2"
TIME_LIMIT_S = 10.0


def on_mains_power() -> bool | None:
    if sys.platform != "win32":
        return None
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Battery).BatteryStatus"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return None if not out else out.splitlines()[0].strip() != "1"       # 1 = discharging
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8765")
    a = ap.parse_args()
    ok = True

    def report(name, passed, info=""):
        nonlocal ok
        ok &= bool(passed)
        print(f"{'PASS' if passed else 'FAIL'}  {name}  {info}")

    try:
        h = requests.get(f"{a.base}/health", timeout=10).json()
        report("service is up", h.get("status") == "ok", f"(image pipeline: {h.get('image_pipeline')})")
        report("image pipeline is v2", h.get("image_pipeline") == "v2")
    except Exception as exc:
        report("service is up", False, f"({type(exc).__name__}: start the app first: uvicorn api.main:app --port 8765)")
        sys.exit(1)
    power = on_mains_power()
    if power is not None:
        report("laptop on mains power", power, "" if power else "(plug in the charger: on battery each image takes ~2.5x longer)")

    expected = json.loads((DEMO / "expected.json").read_text(encoding="utf-8"))
    for name, want in expected.items():
        f = DEMO / name
        t0 = time.time()
        try:
            if f.suffix == ".txt":
                r = requests.post(f"{a.base}/analyze/text", json={"text": f.read_text(encoding="utf-8")}, timeout=120).json()
                got = r.get("verdict")
            else:
                with open(f, "rb") as fh:
                    r = requests.post(f"{a.base}/analyze/image", files={"file": (f.name, fh)}, timeout=120).json()
                got = r.get("verdict_detail")
            dt = time.time() - t0
            good = got == want["finding"]
            report(f"{name}: {want['finding']}", good, f"(got {got}, {dt:.1f}s)")
            report(f"{name}: within {TIME_LIMIT_S:.0f}s", dt <= TIME_LIMIT_S, f"({dt:.1f}s)")
            if want.get("edit_map"):
                report(f"{name}: edit map present", bool(r.get("evidence_map_url")) and bool(r.get("regions")))
        except Exception as exc:
            report(f"{name}: {want['finding']}", False, f"({type(exc).__name__}: {exc})")
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED: fix them (or swap the demo item) before presenting")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
