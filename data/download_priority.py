"""Download the MLLM-Generated dataset in priority order (the full 50 GB is too slow on this connection).

    1. Real + Nano Banana 2 + GPT Image 2 (the apps that fooled the demo)   ~30 GB
    2. Qwen Image 2.1, only the groups of the test bucket (unseen-generator test, ~900 images)
    3. (optional, --flux) FLUX.2
Already-downloaded files are skipped, so the script can be stopped and restarted.
"""
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.build_mllm_split import _bucket  # noqa: E402

REPO, DST = "zr-zhang/MLLM-Generated-Image-Detection-Dataset", "data/raw/mllm_gen"
files = HfApi().list_repo_files(REPO, repo_type="dataset")
stage1 = [f for f in files if f.split("/")[1:2] and f.split("/")[1] in ("Real", "Nano Banana 2", "GPT Image 2")]
stage2 = [f for f in files if f.startswith("images/Qwen Image 2.1/") and _bucket(f"{f.split('/')[2]}/{Path(f).stem}") == "test"]
stage3 = [f for f in files if f.startswith("images/FLUX.2/")] if "--flux" in sys.argv else []
for name, part in (("stage1", stage1), ("stage2", stage2), ("stage3", stage3)):
    if not part:
        continue
    todo = [f for f in part if not (Path(DST) / f).exists()]
    print(f"{name}: {len(part)} files, {len(todo)} to fetch", flush=True)
    for i in range(0, len(todo), 2000):          # chunks keep the allow-list short and show progress
        snapshot_download(REPO, repo_type="dataset", local_dir=DST, allow_patterns=todo[i:i + 2000], max_workers=8)
        print(f"  {name}: {min(i + 2000, len(todo))}/{len(todo)}", flush=True)
print("DONE", flush=True)
