"""High-level functions used by the Django views: analyze, predict, decide."""
from __future__ import annotations

import copy
import hashlib
import json
import threading
import time
from collections import Counter, OrderedDict
from typing import Any

from . import config as C
from .postprocess import decide as _decide
from .preprocess import (candidate_pairs, get_nlp, make_instances, nlp_backend_name, normalize_word,
                         prepare_document, render)

MODELS = ("zheng", "bert")

# ---------------------------------------------------------------------------
# Document normalisation + cache of the (slow) NLP step
# ---------------------------------------------------------------------------


def _normalize(doc: dict) -> dict:
    """Keep only what the pipeline needs, with the types it expects (cids as tuples)."""
    d = {
        "pmid": str(doc.get("pmid") or "UNKNOWN"),
        "title": str(doc.get("title") or "").strip(),
        "abstract": str(doc.get("abstract") or "").strip(),
        "entities": [
            {"start": int(e["start"]), "end": int(e["end"]), "text": str(e.get("text", "")),
             "type": e["type"], "ids": [str(i) for i in (e.get("ids") or ([e["id"]] if e.get("id") else []))]}
            for e in doc.get("entities", []) if e.get("type") in ("Chemical", "Disease")
        ],
        "cids": {tuple(x) for x in doc.get("cids", [])},
    }
    d["entities"] = [e for e in d["entities"] if e["ids"]]
    if not d["title"]:
        raise ValueError("Le titre est vide.")
    return d


_CACHE: "OrderedDict[str, dict]" = OrderedDict()
_CACHE_LOCK = threading.Lock()
_NLP_LOCK = threading.Lock()


def prepared(doc: dict) -> dict:
    """Run sentence splitting + POS once per (title, abstract, entities)."""
    d = _normalize(doc)
    key = hashlib.sha1(json.dumps([d["title"], d["abstract"], d["entities"]], sort_keys=True)
                       .encode()).hexdigest()
    with _CACHE_LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            hit = _CACHE[key]
            hit["cids"] = d["cids"]
            hit["pmid"] = d["pmid"]
            return hit
    with _NLP_LOCK:
        prepare_document(d, nlp=get_nlp(), keep_raw=True)
    with _CACHE_LOCK:
        _CACHE[key] = d
        while len(_CACHE) > 16:
            _CACHE.popitem(last=False)
    return d


# ---------------------------------------------------------------------------
# analyze: everything the 7 steps of the UI display
# ---------------------------------------------------------------------------


def _chips(raw_tokens: list[dict], entities: list[dict], text: str) -> list[dict]:
    """Same walk as merge_entities_into_sentence, but keeps the surface forms for display."""
    ents = sorted(entities, key=lambda e: (e["start"], e["end"]))
    chips: list[dict] = []
    i = 0

    def ov(ent, t):
        return t["start"] >= 0 and ent["start"] < t["end"] and ent["end"] > t["start"]

    while i < len(raw_tokens):
        t = raw_tokens[i]
        hit = next((e for e in ents if ov(e, t)), None) if t["start"] >= 0 else None
        if hit is None:
            chips.append({"t": t["word"], "pos": t["pos"], "norm": normalize_word(t["word"])})
            i += 1
            continue
        j = i
        while j < len(raw_tokens) and ov(hit, raw_tokens[j]):
            j += 1
        j = max(j, i + 1)
        surface = text[raw_tokens[i]["start"]:raw_tokens[j - 1]["end"]]
        prefix = "C_" if hit["type"] == "Chemical" else "D_"
        chips.append({"t": surface, "pos": "NN", "type": hit["type"], "ids": hit["ids"],
                      "tag": prefix + hit["ids"][0]})
        i = j
    # brackets without any entity inside are dropped by the paper's preprocessing
    stack: list[int] = []
    for k, c in enumerate(chips):
        if c["t"] in ("(", "["):
            stack.append(k)
        elif c["t"] in (")", "]") and stack:
            o = stack.pop()
            if not any("type" in chips[q] for q in range(o, k + 1)):
                for q in range(o, k + 1):
                    chips[q]["rm"] = True
    return chips


def _word_class(w: str) -> str:
    if w in ("ch_start", "ch_end"):
        return "mc"
    if w in ("ds_start", "ds_end"):
        return "md"
    if w.startswith("C_"):
        return "c"
    if w.startswith("D_"):
        return "d"
    return "num" if w == "<num>" else ""


def _entity_table(doc: dict, kind: str) -> list[dict]:
    names: dict[str, Counter] = {}
    count: Counter = Counter()
    for e in doc["entities"]:
        if e["type"] != kind:
            continue
        for i in e["ids"]:
            count[i] += 1
            names.setdefault(i, Counter())[e["text"].lower()] += 1
    return [{"id": i, "name": names[i].most_common(1)[0][0], "n": count[i],
             "sents": sorted(doc["sent_of"].get(i, []))} for i in sorted(count)]


def analyze(doc: dict) -> dict[str, Any]:
    d = prepared(doc)
    text = d["title"] + " " + d["abstract"]

    sentences = []
    for si, raw in enumerate(d["raw_sentences"]):
        valid = [t for t in raw if t["start"] >= 0]
        if si == 0:
            a, b = 0, len(d["title"])
        elif valid:
            a, b = valid[0]["start"], valid[-1]["end"]
        else:
            a = b = 0
        sentences.append({"i": si, "a": a, "b": b, "chips": _chips(raw, d["entities"], text) if raw else []})
    # title sentence: raw tokens come from the title only, keep chips even when raw is empty
    chems, dises = _entity_table(d, "Chemical"), _entity_table(d, "Disease")
    name_c = {x["id"]: x for x in chems}
    name_d = {x["id"]: x for x in dises}

    has_gold = bool(d["cids"])
    pairs = []
    for c, ds, label, span in candidate_pairs(d, None):
        rows = [[[w, t, _word_class(w)] for w, t in zip(words, tags)] for words, tags in render(d, c, ds)]
        abs_rows = rows[1:] or rows[:1]
        pairs.append({
            "key": f"{c}|{ds}", "chem": c, "dis": ds, "chem_name": name_c[c]["name"], "dis_name": name_d[ds]["name"],
            "span": span, "delta": span - 1, "gold": bool(label) if has_gold else None,
            "mentions": name_c[c]["n"] + name_d[ds]["n"], "rows": rows,
            "dims": {"n": min(len(abs_rows), C.MAX_SENTS), "L": min(max(len(r) for r in abs_rows), C.MAX_WORDS),
                     "Lt": min(len(rows[0]), C.MAX_WORDS),
                     "truncated": len(abs_rows) > C.MAX_SENTS or max(len(r) for r in abs_rows) > C.MAX_WORDS},
        })

    return {
        "doc": {"pmid": d["pmid"], "title": d["title"], "abstract": d["abstract"], "entities": d["entities"],
                "cids": sorted([list(x) for x in d["cids"]]), "gold": has_gold},
        "text_len": len(text), "title_len": len(d["title"]), "words": len(text.split()),
        "backend": nlp_backend_name(), "sentences": sentences, "chemicals": chems, "diseases": dises,
        "pairs": pairs, "k_default": C.K_WINDOW, "threshold_default": C.THRESHOLD,
    }


# ---------------------------------------------------------------------------
# predict / decide
# ---------------------------------------------------------------------------


def score(doc: dict, models: list[str]) -> dict[str, Any]:
    """Probabilities of every candidate pair for each requested model (no K, no threshold)."""
    d = prepared(doc)
    pairs = [(c, ds) for c, ds, _, _ in candidate_pairs(d, None)]
    out: dict[str, Any] = {}
    for name in models:
        if name not in MODELS:
            raise ValueError(f"Modèle inconnu : {name}")
        t0 = time.time()
        if name == "zheng":
            from .zheng_model import get_zheng
            instances = make_instances([d], k_limit=None)
            probs = get_zheng().predict(instances)
            warnings: list[str] = []
        else:
            from .bert_model import get_bert
            bert = get_bert()
            probs = bert.predict(d, pairs)
            lost = bert.markers_lost(d, pairs)
            warnings = [f"{sum(lost)} paire(s) : une entité marquée dépasse 512 jetons et a été coupée."] if any(lost) else []
        out[name] = {"probs": {f"{c}|{ds}": round(float(p), 5) for (c, ds), p in zip(pairs, probs)},
                     "seconds": round(time.time() - t0, 2), "warnings": warnings}
    return out


def decide(doc: dict, probs_by_model: dict[str, dict[str, float]], k: int, threshold: float) -> dict[str, Any]:
    d = prepared(doc)
    pair_info = [{"key": f"{c}|{ds}", "chem": c, "dis": ds, "span": span}
                 for c, ds, _, span in candidate_pairs(d, None)]
    res = {}
    for name, probs in probs_by_model.items():
        res[name] = _decide(d, pair_info, {k_: float(v) for k_, v in probs.items()}, int(k), float(threshold))
    return res


def predict(doc: dict, models: list[str], k: int, threshold: float) -> dict[str, Any]:
    scored = score(doc, models)
    decisions = decide(doc, {m: v["probs"] for m, v in scored.items()}, k, threshold)
    return {"models": {m: {**scored[m], **decisions[m]} for m in scored}, "k": k, "threshold": threshold}
