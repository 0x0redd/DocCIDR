"""Constants and paths shared by the CID library (values come from zheng2018_combined.ipynb)."""
from __future__ import annotations

import os
from pathlib import Path

# APP/backend/cid/config.py -> DocCIDR
REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = Path(os.environ.get("CID_RESULTS_DIR", REPO_ROOT / "results"))
ARTIFACTS_DIR = Path(os.environ.get("CID_ARTIFACTS_DIR", RESULTS_DIR / "artifacts"))

# ---- Zheng et al. 2018 hyper-parameters (notebook cell 4) ----
K_WINDOW = 4
MAX_SENTS = 30
MAX_WORDS = 120
WORD_DIM = 100
POS_DIM = 10
CNN_WINDOW = 5
CNN_FILTERS = 300
DROPOUT = 0.5
LEARNING_RATE = 0.001
BATCH_SIZE = 8
THRESHOLD = 0.5
EMPTY = 2   # index of the <empty> sentence slot

# ---- Split used to fit the vocabulary (notebook cell 17) ----
UNION_SEED = 100
DEV_SUBSET = 3

# ---- Contribution A: PubMedBERT ----
BERT_MODEL_NAME = os.environ.get(
    "CID_BERT_MODEL", "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext")
BERT_MARKERS = ["[CHEM]", "[/CHEM]", "[DIS]", "[/DIS]"]
BERT_MAX_LEN = 512

# ---- Artefact files ----
VOCAB_FILE = ARTIFACTS_DIR / "vocab.json"
CONFIG_FILE = ARTIFACTS_DIR / "config.json"
ZHENG_WEIGHTS = Path(os.environ.get("CID_ZHENG_WEIGHTS", RESULTS_DIR / "main.weights.h5"))
BERT_CHECKPOINT = ARTIFACTS_DIR / "pubmedbert_s1.pt"
BERT_TOKENIZER_DIR = ARTIFACTS_DIR / "pubmedbert_tokenizer"
BERT_CONFIG_DIR = ARTIFACTS_DIR / "pubmedbert_config"
MESH_TREE_FILE = RESULTS_DIR / "mesh_tree_numbers.json"
