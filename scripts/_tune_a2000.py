"""Tune zheng2018_combined.ipynb for RTX A2000 8GB + cuDNN."""
from __future__ import annotations

import json
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "zheng2018_combined.ipynb"
nb = json.loads(p.read_text(encoding="utf-8"))


def src(i: int) -> str:
    return "".join(nb["cells"][i]["source"])


def set_src(i: int, text: str) -> None:
    if not text.endswith("\n"):
        text += "\n"
    nb["cells"][i]["source"] = text.splitlines(keepends=True)


# Part 1 markdown
t = src(2)
t = t.replace(
    "GPU (optional): Colab *Runtime → GPU*, or a local CUDA TensorFlow build.",
    "GPU: NVIDIA RTX A2000 **8 GB** + CuDNN (TF 2.21 needs `nvidia-cudnn-cu12` ≥ 9.3). "
    "Memory growth is enabled so TF does not reserve the whole card.",
)
set_src(2, t)

# Setup / hyperparams
t = src(4)
t = t.replace(
    "# ---- GPU: growth so TF does not grab the whole 6 GB at once ----",
    "# ---- GPU: growth so TF does not grab the whole 8 GB A2000 at once ----",
)
t = t.replace(
    "BATCH_SIZE    = 8          # paper: 8. 4 fits a 6 GB laptop GPU",
    "BATCH_SIZE    = 8          # paper: 8 — fits RTX A2000 8 GB with memory growth",
)
if "USE_CUDNN" not in t:
    needle = "BATCH_SIZE    = 8"
    insert = (
        "# LSTM/Conv use cuDNN kernels when nvidia-cudnn-cu12 >= 9.3 (TF 2.21).\n"
        "USE_CUDNN = True\n"
        "try:\n"
        "    import importlib.metadata as _md\n"
        "    from packaging.version import Version as _V\n"
        "    _cv = _md.version('nvidia-cudnn-cu12')\n"
        "    USE_CUDNN = _V(_cv.split('+')[0]) >= _V('9.3.0')\n"
        "except Exception:\n"
        "    import os as _os\n"
        "    USE_CUDNN = _os.environ.get('CUDA_VISIBLE_DEVICES') != '-1'\n"
        "print('USE_CUDNN:', USE_CUDNN)\n"
        "\n"
        + needle
    )
    t = t.replace(needle, insert, 1)
set_src(4, t)

# Replace hardcoded use_cudnn=False
old_comment = (
    '# use_cudnn=False: on this laptop GPU, cuDNN RNN often raises "Dnn is not supported"\n'
    "# (needs CuDNN >= 9.3 for TF 2.21). Still trains correctly; just slower on GPU.\n"
)
new_comment = "# USE_CUDNN is set in the setup cell (True when nvidia-cudnn-cu12 >= 9.3).\n"

for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    s = src(i)
    if "use_cudnn=False" not in s:
        continue
    s = s.replace(old_comment, new_comment)
    s = s.replace("use_cudnn=False", "use_cudnn=USE_CUDNN")
    set_src(i, s)
    print("patched use_cudnn in cell", i)

# Keep USE_CUDNN in sync near cudnn_ok_for_tf21
for i, c in enumerate(nb["cells"]):
    s = src(i)
    if "def cudnn_ok_for_tf21" not in s:
        continue
    marker = "    return True, ver\n"
    if marker in s and "USE_CUDNN = cudnn_ok_for_tf21" not in s:
        s = s.replace(
            marker,
            marker
            + "\n\nif \"USE_CUDNN\" not in globals():\n"
            + "    USE_CUDNN = cudnn_ok_for_tf21()[0]\n",
            1,
        )
        set_src(i, s)
        print("synced USE_CUDNN after cudnn_ok_for_tf21 in", i)

# Notes
t = src(82)
t = t.replace("| Batch size | 8 | 4 (6 GB GPU) |", "| Batch size | 8 | 8 (RTX A2000 8 GB) |")
set_src(82, t)

# Contribution A markdown
t = src(83)
t = t.replace(
    "**GPU tip (laptop ~6 GB):** TensorFlow may still hold VRAM after Part 10. The next cell frees TF\n"
    "sessions and empties the CUDA cache before loading PyTorch. If you still hit OOM, restart the kernel,\n"
    "re-run Parts 1–3 (load caches only), then jump here.",
    "**GPU tip (RTX A2000 8 GB):** TensorFlow may still hold VRAM after Part 10. The next cell frees TF\n"
    "sessions and empties the CUDA cache before loading PyTorch. If you still hit OOM, restart the kernel,\n"
    "re-run Parts 1–3 (load caches only), then jump here.",
)
set_src(83, t)

# Contribution A setup
t = src(84)
t = t.replace(
    "BATCH_SIZE   = 2                 # 6 GB GPU\n"
    "GRAD_ACCUM   = 4                 # 2 x 4 = 8 pairs per update\n",
    "BATCH_SIZE   = 4                 # RTX A2000 8 GB (fp16)\n"
    "GRAD_ACCUM   = 2                 # 4 x 2 = 8 pairs per update (paper batch)\n",
)
t = t.replace(
    "GRADIENT_CHECKPOINTING = True",
    "GRADIENT_CHECKPOINTING = True   # keep on for 8 GB; set False if you have headroom",
)
set_src(84, t)

p.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("saved", p)

nb2 = json.loads(p.read_text(encoding="utf-8"))
for i, c in enumerate(nb2["cells"]):
    s = "".join(c.get("source", []))
    if "BATCH_SIZE" in s and ("A2000" in s or "Contribution A setup" in s or "USE_CUDNN" in s):
        for ln in s.splitlines():
            if any(k in ln for k in ("BATCH_SIZE", "GRAD_ACCUM", "USE_CUDNN =", "print('USE_CUDNN")):
                print(i, ln.strip())

print(
    "remaining use_cudnn=False:",
    sum("use_cudnn=False" in "".join(c.get("source", [])) for c in nb2["cells"]),
)
print(
    "use_cudnn=USE_CUDNN cells:",
    sum("use_cudnn=USE_CUDNN" in "".join(c.get("source", [])) for c in nb2["cells"]),
)
