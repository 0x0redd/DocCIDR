"""Merge zheng2018_cid.ipynb + zheng2018_bert.ipynb → zheng2018_combined.ipynb."""
from __future__ import annotations

import json
import uuid
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CID_PATH = ROOT / "zheng2018_cid.ipynb"
BERT_PATH = ROOT / "zheng2018_bert.ipynb"
OUT_PATH = ROOT / "zheng2018_combined.ipynb"


def new_id() -> str:
    return uuid.uuid4().hex[:8]


def fix_source_lines(text: str) -> list[str]:
    if not text.endswith("\n"):
        text += "\n"
    return text.splitlines(keepends=True)


def clear_cell(cell: dict) -> dict:
    cell = deepcopy(cell)
    if cell["cell_type"] == "code":
        cell["outputs"] = []
        cell["execution_count"] = None
    cell["id"] = new_id()
    return cell


def make_markdown(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": new_id(),
        "metadata": {},
        "source": fix_source_lines(text),
    }


def make_code(text: str) -> dict:
    return {
        "cell_type": "code",
        "id": new_id(),
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": fix_source_lines(text),
    }


def src(cell: dict) -> str:
    return "".join(cell.get("source", []))


def main() -> None:
    cid = json.loads(CID_PATH.read_text(encoding="utf-8"))
    bert = json.loads(BERT_PATH.read_text(encoding="utf-8"))

    cells = [clear_cell(c) for c in cid["cells"]]
    bert_cells = [clear_cell(c) for c in bert["cells"]]

    cells[0]["source"] = fix_source_lines(
        """# Document-level CID relation extraction (Zheng et al., 2018)

Goal: for every (chemical, disease) pair in a PubMed abstract, predict whether the chemical
causes the disease (CID = chemical-induced disease).

Paper: *An effective neural model extracting document level chemical-induced disease relations
from biomedical literature* (JBI 83, 2018). DOI: https://doi.org/10.1016/j.jbi.2018.05.001

This notebook follows the paper pipeline (preprocessing, BiLSTM+CNN model, post-processing rules)
using **local CDR data** under `Dataset/` and **Stanford CoreNLP** for sentence split / tokenize / POS
(paper §2.2.2). If Java + CoreNLP are not installed, it falls back to **Stanza** so the notebook still runs.

**Contribution A** (end of notebook): PubMedBERT / BioBERT with entity markers on the same CDR split —
our transformer baseline vs the Zheng LSTM+CNN model.
"""
    )

    cells[1]["source"] = fix_source_lines(
        """## At a glance

```
PubTator CDR → CoreNLP (sentences + POS) → candidate pairs + entity markers
             → Word∥POS embeddings → BiLSTM + CNN (+ title) → softmax
             → post-processing rules → P / R / F
             → Contribution A: PubMedBERT / BioBERT (entity markers) → P / R / F
```

Pipeline figure after setup. Part 5 = LSTM+CNN architecture. Parts 9–10 = ablations / seeded comparison.
**Contribution A** = transformer fine-tuning (run after Part 10 so `split.json` / preds exist).
"""
    )

    for i in range(len(cells) - 1, -1, -1):
        text = src(cells[i])
        if text.startswith("## Notes vs the paper"):
            cells[i]["source"] = fix_source_lines(
                text.rstrip()
                + """

| Contribution A | — | PubMedBERT / BioBERT with `[CHEM]`/`[DIS]` markers (see section below) |
"""
            )
            break

    for c in cells:
        text = src(c)
        if "transformer notebook (Part 11)" in text:
            c["source"] = fix_source_lines(
                text.replace(
                    "transformer notebook (Part 11)",
                    "Contribution A (PubMedBERT / BioBERT below)",
                )
            )
        elif "Part 11" in text:
            c["source"] = fix_source_lines(text.replace("Part 11", "Contribution A"))

    contrib_intro = """## Contribution A — PubMedBERT / BioBERT (entity markers)

Fine-tunes a biomedical transformer with entity markers on the **same CDR split** as Part 10.
Scores match Part 7 (gold includes CIDs beyond K).

**Run order:** finish Parts 1–10 first (needs `results/prepared_docs.pkl`, `results/split.json`,
`results/mesh_tree_numbers.json`, and preferably `pred_base_s*.json` for the comparison plot).

**GPU tip (laptop ~6 GB):** TensorFlow may still hold VRAM after Part 10. The next cell frees TF
sessions and empties the CUDA cache before loading PyTorch. If you still hit OOM, restart the kernel,
re-run Parts 1–3 (load caches only), then jump here.

Optional: switch `MODEL_NAME` / `SHORT_NAME` to BioBERT.
"""

    config_src = r'''# Contribution A setup — free TF GPU memory, then load PyTorch / Hugging Face
import importlib.util, subprocess, sys, gc, os

# Free TensorFlow VRAM if Parts 1-10 ran in this kernel
try:
    import tensorflow as tf
    tf.keras.backend.clear_session()
    for g in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass
except Exception:
    pass
gc.collect()

missing = [p for p, m in [("torch", "torch"), ("transformers", "transformers"),
                          ("matplotlib", "matplotlib")]
           if importlib.util.find_spec(m) is None]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
print("installed now:", missing or "nothing")

import json, pickle, random, math, time
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import torch
from torch import nn
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup

if "REPO_ROOT" not in globals():
    REPO_ROOT = Path(".").resolve()
if "RESULTS_DIR" not in globals():
    RESULTS_DIR = REPO_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

MODEL_NAME = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"   # PubMedBERT
# MODEL_NAME = "dmis-lab/biobert-base-cased-v1.2"                             # BioBERT
SHORT_NAME = "pubmedbert"        # result keys: change to "biobert" with BioBERT

MAX_LEN      = 512
BATCH_SIZE   = 2                 # 6 GB GPU
GRAD_ACCUM   = 4                 # 2 x 4 = 8 pairs per update
LR           = 2e-5
EPOCHS       = 5
PATIENCE     = 2                 # stop after 2 epochs without a better dev F1
THRESHOLD    = 0.5
K_WINDOW     = 4
SEEDS        = [1, 2, 3]
GRADIENT_CHECKPOINTING = True

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_FP16 = DEVICE.type == "cuda"
if DEVICE.type == "cuda":
    torch.cuda.empty_cache()
print("device:", DEVICE, torch.cuda.get_device_name(0) if USE_FP16 else "")
if DEVICE.type != "cuda":
    print("WARNING: no CUDA — Contribution A will be very slow on CPU.")
'''

    data_src = r'''# Same split as Part 10 (in-memory if you ran top-to-bottom; else load caches)
if "by_pmid" in globals() and "split" in globals() and "new_train_docs" in globals() and "new_dev_docs" in globals():
    print("reusing Part 10 docs / split from memory")
else:
    with open(RESULTS_DIR / "prepared_docs.pkl", "rb") as f:
        train_docs, _dev_docs, test_docs = pickle.load(f)
    split = json.loads((RESULTS_DIR / "split.json").read_text())
    by_pmid = {d["pmid"]: d for d in train_docs + _dev_docs + test_docs}
    new_train_docs = [by_pmid[p] for p in split["train"]]
    new_dev_docs = [by_pmid[p] for p in split["dev"]]
    test_docs = [by_pmid[p] for p in split["test"]]

if "tree_numbers" not in globals():
    tree_numbers = json.loads((RESULTS_DIR / "mesh_tree_numbers.json").read_text())

gold_dev = {(d["pmid"], c, s) for d in new_dev_docs for (c, s) in d["cids"]}
gold = {(d["pmid"], c, s) for d in test_docs for (c, s) in d["cids"]}


def candidate_pairs(doc, k_limit=None):
    """Same as Part 3: (chem, dis, label, span)."""
    chems = {i for e in doc["entities"] if e["type"] == "Chemical" for i in e["ids"]}
    dises = {i for e in doc["entities"] if e["type"] == "Disease" for i in e["ids"]}
    pairs = []
    for c in sorted(chems):
        for d in sorted(dises):
            if not doc["sent_of"].get(c) or not doc["sent_of"].get(d):
                continue
            span = min(abs(i - j) for i in doc["sent_of"][c] for j in doc["sent_of"][d]) + 1
            if k_limit is not None and span > k_limit:
                continue
            pairs.append((c, d, int((c, d) in doc["cids"]), span))
    return pairs


def prf(pred, gold_set):
    tp = len(pred & gold_set)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold_set) if gold_set else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return round(100 * p, 1), round(100 * r, 1), round(100 * f, 1)


def is_intra(pmid, c, d):
    doc = by_pmid[pmid]
    return len(set(doc["sent_of"][c]) & set(doc["sent_of"][d])) > 0


def rule_1(pred, docs):
    new = set(pred)
    found = {pmid for pmid, _, _ in pred}
    for doc in docs:
        if doc["pmid"] in found:
            continue
        chem = Counter(i for e in doc["entities"] if e["type"] == "Chemical" for i in e["ids"])
        dis = Counter(i for e in doc["entities"] if e["type"] == "Disease" for i in e["ids"])
        if chem and dis:
            new.add((doc["pmid"], chem.most_common(1)[0][0], dis.most_common(1)[0][0]))
    return new


def more_general(a, b):
    return any(tb.startswith(ta + ".") for ta in tree_numbers.get(a, []) for tb in tree_numbers.get(b, []))


def rule_2(pred, docs):
    new = set(pred)
    for doc in docs:
        diseases = {i for e in doc["entities"] if e["type"] == "Disease" for i in e["ids"]}
        in_title = {i for e in doc["entities"]
                    if e["type"] == "Disease" and e["start"] < len(doc["title"]) for i in e["ids"]}
        for d in diseases - in_title:
            if any(more_general(d, o) for o in diseases if o != d):
                new = {x for x in new if not (x[0] == doc["pmid"] and x[2] == d)}
    return new


RESULTS_BERT_FILE = RESULTS_DIR / "results_bert.json"   # separate from LSTM results.json
RESULTS_BERT = json.loads(RESULTS_BERT_FILE.read_text()) if RESULTS_BERT_FILE.is_file() else {}


def save_result(key, value):
    RESULTS_BERT[key] = value
    RESULTS_BERT_FILE.write_text(json.dumps(RESULTS_BERT, indent=2))


# Alias used by the training / summary cells below
RESULTS = RESULTS_BERT

print(len(new_train_docs), "train /", len(new_dev_docs), "dev /", len(test_docs), "test articles")
'''

    arch = src(bert_cells[4]).replace("Part 11:", "Contribution A:")
    arch = arch.replace('ax.set_title(f"Part 11:', 'ax.set_title(f"Contribution A:')

    comp = src(bert_cells[14]).replace("Part 11", "Contribution A")

    appended: list[dict] = [
        make_markdown(contrib_intro),
        make_code(config_src),
        make_code(arch),
        make_code(data_src),
    ]

    for idx in [6, 7, 8, 9, 10, 11, 12, 13]:
        c = clear_cell(bert_cells[idx])
        text = src(c)
        text = text.replace("Part 11", "Contribution A")
        text = text.replace("other notebook", "Part 10 above")
        c["source"] = fix_source_lines(text)
        appended.append(c)

    appended.append(make_code(comp))

    out = {
        "nbformat": cid.get("nbformat", 4),
        "nbformat_minor": cid.get("nbformat_minor", 5),
        "metadata": cid.get("metadata", {}),
        "cells": cells + appended,
    }
    OUT_PATH.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT_PATH}")
    print(f"cells: {len(out['cells'])} (paper {len(cells)} + contribution {len(appended)})")
    n = sum(1 for c in out["cells"] if "Contribution A" in src(c))
    print(f"cells mentioning Contribution A: {n}")


if __name__ == "__main__":
    main()
