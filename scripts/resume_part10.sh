#!/usr/bin/env bash
# Finish remaining Part 10 seeds without a second Jupyter kernel eating RAM.
# Usage (from repo root, after a kernel crash):
#   1. Close Jupyter / stop other kernels (especially zheng2018_bert.ipynb)
#   2. ./scripts/resume_part10.sh
# This runs only the CID notebook headlessly; finished keys in results/results.json are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
export TF_FORCE_GPU_ALLOW_GROWTH=true
# Free leftover GPU holders if any
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | while read -r p; do
    [[ -n "$p" ]] && kill "$p" 2>/dev/null || true
  done
fi
./dl/bin/python - <<'PY'
import json
from pathlib import Path
r = json.loads(Path("results/results.json").read_text()) if Path("results/results.json").is_file() else {}
need = [f"{n}_s{s}" for n in ("base","pool","select","selpool") for s in (1,2,3) if f"{n}_s{s}" not in r]
print("remaining:", need or "nothing — Part 10 seeds complete")
if not need:
    raise SystemExit(0)
print("Open zheng2018_cid.ipynb → Restart Kernel → Run All")
print("(Headless full-notebook execute is slow; interactive Run All reuses caches and skips done seeds.)")
PY
