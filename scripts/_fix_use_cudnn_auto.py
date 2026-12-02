"""Native Windows TF has no GPU; use_cudnn=True crashes. Switch to 'auto'."""
import json
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "zheng2018_combined.ipynb"
nb = json.loads(p.read_text(encoding="utf-8"))

for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    s = "".join(c.get("source", []))
    orig = s

    if "USE_CUDNN = True" in s and "nvidia-cudnn-cu12" in s:
        # Replace the USE_CUDNN block with a Windows-aware note + auto
        old_block = """# LSTM/Conv use cuDNN kernels when nvidia-cudnn-cu12 >= 9.3 (TF 2.21).
USE_CUDNN = True
try:
    import importlib.metadata as _md, re as _re
    _cv = _md.version('nvidia-cudnn-cu12')
    _m = _re.match(r'(\\d+)\\.(\\d+)', _cv)
    USE_CUDNN = (int(_m.group(1)), int(_m.group(2))) >= (9, 3) if _m else False
except Exception:
    import os as _os
    USE_CUDNN = _os.environ.get('CUDA_VISIBLE_DEVICES') != '-1'
print('USE_CUDNN:', USE_CUDNN)
"""
        new_block = """# Native Windows: TF >= 2.11 has no CUDA GPU. use_cudnn must be "auto"
# (True raises ValueError). PyTorch/Contribution A still uses the A2000.
# On WSL2 with a TF GPU build, "auto" will pick cuDNN when available.
USE_CUDNN = "auto"
print("USE_CUDNN:", USE_CUDNN, "| TF GPUs:", tf.config.list_physical_devices("GPU"))
"""
        if old_block in s:
            s = s.replace(old_block, new_block)
        else:
            # Fallback: force assignment
            s = s.replace("use_cudnn=USE_CUDNN", 'use_cudnn="auto"')

    s = s.replace("use_cudnn=USE_CUDNN", 'use_cudnn="auto"')

    # Fix leftover comment
    s = s.replace(
        '# use_cudnn=USE_CUDNN: on this laptop GPU, cuDNN RNN often raises "Dnn is not supported"\n'
        "# (needs CuDNN >= 9.3 for TF 2.21). Still trains correctly; just slower on GPU.\n",
        '# use_cudnn="auto": uses cuDNN when the backend supports it, else pure TF.\n',
    )
    s = s.replace(
        "# USE_CUDNN is set in the setup cell (True when nvidia-cudnn-cu12 >= 9.3).\n",
        '# use_cudnn="auto": uses cuDNN when the backend supports it, else pure TF.\n',
    )

    if s != orig:
        if not s.endswith("\n"):
            s += "\n"
        nb["cells"][i]["source"] = s.splitlines(keepends=True)
        print("patched cell", i)

# Markdown note
for i, c in enumerate(nb["cells"]):
    s = "".join(c.get("source", []))
    old = (
        "**GPU / CuDNN:** TensorFlow 2.21 needs **CuDNN ≥ 9.3**. The setup cell sets "
        "`USE_CUDNN` and only hides the GPU if the package is too old. On RTX A2000 8 GB "
        "with CuDNN 9.3+, expect `TF … | GPU: [PhysicalDevice(...)]` after setup. If needed:\n"
    )
    new = (
        "**GPU / CuDNN:** On **native Windows**, TensorFlow ≥ 2.11 does **not** use the NVIDIA GPU "
        "(even with CuDNN installed) — LSTMs use `use_cudnn=\"auto\"` and train on CPU. "
        "Your **RTX A2000** is used by **Contribution A (PyTorch)**. For TF on GPU, use **WSL2**. "
        "Optional package (harmless on Windows):\n"
    )
    if old in s:
        s = s.replace(old, new)
        if not s.endswith("\n"):
            s += "\n"
        nb["cells"][i]["source"] = s.splitlines(keepends=True)
        print("patched md cell", i)

p.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("saved")

# verify
nb2 = json.loads(p.read_text(encoding="utf-8"))
print("use_cudnn=USE_CUDNN left:", sum("use_cudnn=USE_CUDNN" in "".join(c.get("source", [])) for c in nb2["cells"]))
print('use_cudnn="auto" count:', sum('use_cudnn="auto"' in "".join(c.get("source", [])) for c in nb2["cells"]))
