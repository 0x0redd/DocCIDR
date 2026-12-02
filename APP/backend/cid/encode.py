"""Vocabulary + tensor encoding for the Zheng model (notebook cells 19 and 21)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .config import EMPTY, MAX_SENTS, MAX_WORDS


def build_vocab(train_instances: list[dict]) -> tuple[dict[str, int], dict[str, int]]:
    """Fit word2idx / pos2idx on the training instances (0 pad, 1 unk, 2 empty)."""
    word_counts: Counter = Counter()
    pos_set: set[str] = set()
    for inst in train_instances:
        for words, tags in [inst["title"]] + inst["abstract"]:
            word_counts.update(words)
            pos_set.update(tags)
    word2idx = {"<pad>": 0, "<unk>": 1, "<empty>": 2}
    for w, _ in word_counts.most_common():
        word2idx[w] = len(word2idx)
    pos2idx = {"<pad>": 0, "<unk>": 1, "<empty>": 2}
    for p in sorted(pos_set):
        pos2idx[p] = len(pos2idx)
    return word2idx, pos2idx


def load_vocab(path: Path) -> tuple[dict[str, int], dict[str, int]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["word2idx"], data["pos2idx"]


def encode_sentence(items: list[str], vocab: dict[str, int]) -> list[int]:
    """Tokens -> indices, cut or padded (right padding) to MAX_WORDS."""
    ids = [vocab.get(x, 1) for x in items][:MAX_WORDS]
    if not ids:
        ids = [1]
    return ids + [0] * (MAX_WORDS - len(ids))


def encode(instances: list[dict], word2idx: dict[str, int], pos2idx: dict[str, int]):
    n = len(instances)
    doc_words = np.zeros((n, MAX_SENTS, MAX_WORDS), dtype="int32")
    doc_pos = np.zeros((n, MAX_SENTS, MAX_WORDS), dtype="int32")
    doc_words[:, :, 0] = EMPTY
    doc_pos[:, :, 0] = EMPTY
    title_words = np.zeros((n, MAX_WORDS), dtype="int32")
    title_pos = np.zeros((n, MAX_WORDS), dtype="int32")
    labels = np.zeros(n, dtype="int32")

    for k, inst in enumerate(instances):
        sents = inst["abstract"][:MAX_SENTS] or [inst["title"]]
        for s, (words, tags) in enumerate(sents):
            doc_words[k, s] = encode_sentence(words, word2idx)
            doc_pos[k, s] = encode_sentence(tags, pos2idx)
        tw, tt = inst["title"]
        title_words[k] = encode_sentence(tw, word2idx)
        title_pos[k] = encode_sentence(tt, pos2idx)
        labels[k] = inst["label"]

    return {"doc_words": doc_words, "doc_pos": doc_pos,
            "title_words": title_words, "title_pos": title_pos}, labels
