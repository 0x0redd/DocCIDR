"""Export what the web app needs to run Zheng's model at inference time.

Writes (to results/artifacts/, or $CID_ARTIFACTS_DIR):
  vocab.json   word2idx and pos2idx, rebuilt exactly as notebook cell 19 does
  config.json  hyper-parameters, vocabulary sizes, embedding shapes and the source files

The vocabulary was never saved by the notebook. It is deterministic: the new training set is
fixed by results/split.json and results/prepared_docs.pkl, and the vocab is fit on those
documents. The script asserts that its size equals the rows of results/embedding_matrices.npz
and spot-checks that the embedding rows match the word2vec vectors, so a wrong order would fail.

Run:  python scripts/export_inference_artifacts.py
"""
from __future__ import annotations

import json
import pickle
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "APP" / "backend"))

from cid import config as C  # noqa: E402
from cid.encode import build_vocab  # noqa: E402
from cid.preprocess import make_instances  # noqa: E402


def main() -> None:
    docs_pkl = C.RESULTS_DIR / "prepared_docs.pkl"
    split_json = C.RESULTS_DIR / "split.json"
    emb_npz = C.RESULTS_DIR / "embedding_matrices.npz"
    for p in (docs_pkl, split_json, emb_npz):
        if not p.is_file():
            raise SystemExit(f"Missing {p}. Run the notebook (Parts 1-4) first.")

    with open(docs_pkl, "rb") as f:
        train_docs, dev_docs, test_docs = pickle.load(f)
    split = json.loads(split_json.read_text())
    by_pmid = {d["pmid"]: d for d in train_docs + dev_docs + test_docs}
    new_train_docs = [by_pmid[p] for p in split["train"]]
    print(f"{len(new_train_docs)} training articles from split.json")

    # The saved split must be the one cell 17 produces (seed 100, subset 3).
    union = list(train_docs) + list(dev_docs)
    random.Random(C.UNION_SEED).shuffle(union)
    fold = len(union) // 10
    expected = [d["pmid"] for i in range(10) if i != C.DEV_SUBSET for d in union[i * fold:(i + 1) * fold]]
    assert expected == split["train"], "split.json differs from the notebook's seed-100 partition"

    train_instances = make_instances(new_train_docs, k_limit=None)
    word2idx, pos2idx = build_vocab(train_instances)
    print(len(train_instances), "train pairs,", len(word2idx), "words,", len(pos2idx), "POS tags")

    emb = np.load(emb_npz)
    word_matrix, pos_matrix = emb["word"], emb["pos"]
    assert word_matrix.shape[0] == len(word2idx), (
        f"vocab size {len(word2idx)} != embedding rows {word_matrix.shape[0]}")
    assert pos_matrix.shape[0] == len(pos2idx), (
        f"POS vocab size {len(pos2idx)} != POS embedding rows {pos_matrix.shape[0]}")

    # Order check: rows of words known to word2vec must equal their vector.
    kv_path = C.REPO_ROOT / "embeddings" / "w2v_word.kv"
    checked = 0
    if kv_path.is_file():
        from gensim.models import KeyedVectors
        kv = KeyedVectors.load(str(kv_path))
        for word, idx in word2idx.items():
            if idx > 2 and word in kv.key_to_index:
                if not np.allclose(word_matrix[idx], kv[word], atol=1e-6):
                    raise SystemExit(f"Embedding row {idx} does not match word2vec for {word!r}: wrong vocab order")
                checked += 1
        assert checked > 1000, f"only {checked} words could be checked against word2vec"
        print(f"order check passed on {checked} words (embedding rows == word2vec vectors)")
    else:
        print("WARNING: embeddings/w2v_word.kv not found, vocabulary order was only checked by size")

    C.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    C.VOCAB_FILE.write_text(json.dumps({"word2idx": word2idx, "pos2idx": pos2idx}, ensure_ascii=False),
                            encoding="utf-8")
    config = {
        "k_window": C.K_WINDOW, "max_sents": C.MAX_SENTS, "max_words": C.MAX_WORDS,
        "word_dim": C.WORD_DIM, "pos_dim": C.POS_DIM, "cnn_window": C.CNN_WINDOW,
        "cnn_filters": C.CNN_FILTERS, "dropout": C.DROPOUT, "threshold": C.THRESHOLD,
        "n_words": len(word2idx), "n_pos": len(pos2idx),
        "word_matrix_shape": list(word_matrix.shape), "pos_matrix_shape": list(pos_matrix.shape),
        "weights": str(C.ZHENG_WEIGHTS.relative_to(C.REPO_ROOT)) if C.ZHENG_WEIGHTS.is_relative_to(C.REPO_ROOT)
        else str(C.ZHENG_WEIGHTS),
        "vocab_fit_on": "split.json train (seed 100, subset 3), no K filter",
        "n_train_pairs": len(train_instances),
        "bert_model": C.BERT_MODEL_NAME, "bert_markers": C.BERT_MARKERS, "bert_max_len": C.BERT_MAX_LEN,
    }
    C.CONFIG_FILE.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("wrote", C.VOCAB_FILE)
    print("wrote", C.CONFIG_FILE)


if __name__ == "__main__":
    main()
