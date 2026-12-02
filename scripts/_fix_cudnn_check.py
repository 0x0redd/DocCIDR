import json
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "zheng2018_combined.ipynb"
nb = json.loads(p.read_text(encoding="utf-8"))
s = "".join(nb["cells"][4]["source"])

old = """# LSTM/Conv use cuDNN kernels when nvidia-cudnn-cu12 >= 9.3 (TF 2.21).
USE_CUDNN = True
try:
    import importlib.metadata as _md
    from packaging.version import Version as _V
    _cv = _md.version('nvidia-cudnn-cu12')
    USE_CUDNN = _V(_cv.split('+')[0]) >= _V('9.3.0')
except Exception:
    import os as _os
    USE_CUDNN = _os.environ.get('CUDA_VISIBLE_DEVICES') != '-1'
print('USE_CUDNN:', USE_CUDNN)
"""

new = """# LSTM/Conv use cuDNN kernels when nvidia-cudnn-cu12 >= 9.3 (TF 2.21).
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

if old not in s:
    raise SystemExit("USE_CUDNN block not found")
s = s.replace(old, new)
if not s.endswith("\n"):
    s += "\n"
nb["cells"][4]["source"] = s.splitlines(keepends=True)

old_note = (
    "**GPU / CuDNN:** TensorFlow 2.21 needs **CuDNN ≥ 9.3**, but this venv had "
    "`nvidia-cudnn-cu12` 9.1 → `Dnn is not supported` on LSTM/Conv. The setup cell "
    "hides the GPU in that case so the notebook runs on CPU. After upgrading CuDNN, "
    "**Restart Kernel** and GPU will be used again:\n"
)
new_note = (
    "**GPU / CuDNN:** TensorFlow 2.21 needs **CuDNN ≥ 9.3**. The setup cell sets "
    "`USE_CUDNN` and only hides the GPU if the package is too old. On RTX A2000 8 GB "
    "with CuDNN 9.3+, expect `TF … | GPU: [PhysicalDevice(...)]` after setup. If needed:\n"
)

for i, c in enumerate(nb["cells"]):
    t = "".join(c.get("source", []))
    if old_note in t:
        t = t.replace(old_note, new_note)
        if not t.endswith("\n"):
            t += "\n"
        nb["cells"][i]["source"] = t.splitlines(keepends=True)
        print("updated cudnn note cell", i)

p.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("ok")
