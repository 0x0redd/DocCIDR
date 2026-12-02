"""K filter, threshold and post-processing rules 1 and 2 (notebook cells 34, 41-43)."""
from __future__ import annotations

import json
from collections import Counter
from functools import lru_cache

from . import config as C


@lru_cache(maxsize=1)
def tree_numbers() -> dict[str, list[str]]:
    if C.MESH_TREE_FILE.is_file():
        return json.loads(C.MESH_TREE_FILE.read_text())
    return {}


def prf(pred: set, gold: set) -> tuple[float, float, float]:
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return round(100 * p, 1), round(100 * r, 1), round(100 * f, 1)


def rule_1(pred: set, docs: list[dict]) -> set:
    """A document with no predicted CID gets its most frequent chemical x most frequent disease."""
    new = set(pred)
    found = {pmid for pmid, _, _ in pred}
    for doc in docs:
        if doc["pmid"] in found:
            continue
        chem_count = Counter(i for e in doc["entities"] if e["type"] == "Chemical" for i in e["ids"])
        dis_count = Counter(i for e in doc["entities"] if e["type"] == "Disease" for i in e["ids"])
        if chem_count and dis_count:
            new.add((doc["pmid"], chem_count.most_common(1)[0][0], dis_count.most_common(1)[0][0]))
    return new


def more_general(a: str, b: str, trees: dict[str, list[str]] | None = None) -> bool:
    trees = tree_numbers() if trees is None else trees
    return any(tb.startswith(ta + ".") for ta in trees.get(a, []) for tb in trees.get(b, []))


def rule_2(pred: set, docs: list[dict]) -> set:
    """Drop a disease more general than another disease of the article unless it is in the title."""
    new = set(pred)
    for doc in docs:
        diseases = {i for e in doc["entities"] if e["type"] == "Disease" for i in e["ids"]}
        in_title = {i for e in doc["entities"]
                    if e["type"] == "Disease" and e["start"] < len(doc["title"]) for i in e["ids"]}
        for d in diseases - in_title:
            if any(more_general(d, other) for other in diseases if other != d):
                new = {x for x in new if not (x[0] == doc["pmid"] and x[2] == d)}
    return new


def decide(doc: dict, pairs: list[dict], probs: dict[str, float], k: int, threshold: float) -> dict:
    """Apply K, threshold and both rules to one article.

    `pairs` are the analyze() pairs (key, chem, dis, span). Returns per-pair flags plus P/R/F when gold exists.
    """
    pmid = doc["pmid"]
    scored = [p for p in pairs if p["key"] in probs]
    kept = [p for p in scored if p["span"] <= k]
    raw = {(pmid, p["chem"], p["dis"]) for p in kept if probs[p["key"]] >= threshold}
    after1 = rule_1(raw, [doc])
    after2 = rule_2(after1, [doc])

    out = {}
    for p in scored:
        t = (pmid, p["chem"], p["dis"])
        out[p["key"]] = {
            "prob": round(float(probs[p["key"]]), 4),
            "in_k": p["span"] <= k,
            "model_yes": t in raw,
            "rule1_added": t in after1 and t not in raw,
            "rule2_removed": t in after1 and t not in after2,
            "final": t in after2,
        }
    result = {"pairs": out, "k": k, "threshold": threshold}
    if doc.get("cids"):
        gold = {(pmid, c, d) for c, d in (tuple(x) for x in doc["cids"])}
        result["metrics"] = {
            "gold": len(gold),
            "no_rules": prf(raw, gold),
            "rule1": prf(after1, gold),
            "final": prf(after2, gold),
        }
    return result
