"""Parity test: the web-app pipeline must give the notebook's scores for Zheng's model.

Reference: results/results.json  (main_no_pp, main_rule1, main_final on the CDR test set).

Modes
  --mode cached  test docs from results/prepared_docs.pkl -> cid library (fast, no Java needed)
  --mode e2e     raw Dataset/.../CDR_TestSet.PubTator.txt -> CoreNLP -> cid.pipeline.predict (what the API does)
  --mode api     same documents sent to a running server (--api http://127.0.0.1:8000)
  --limit N      only the first N articles (the numbers then are not comparable to results.json)

Run from APP/backend:   python tests/parity_zheng.py --mode cached
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "APP" / "backend"))

from cid import config as C  # noqa: E402
from cid.parsing import parse_pubtator  # noqa: E402
from cid.postprocess import prf, rule_1, rule_2  # noqa: E402

CDR_TEST = ROOT / "Dataset" / "CDR_Data" / "CDR_Data" / "CDR.Corpus.v010516" / "CDR_TestSet.PubTator.txt"
TOL = 0.15   # percentage points; scores are rounded to 0.1 in results.json


def report(name: str, got, want) -> bool:
    ok = all(abs(a - b) <= TOL for a, b in zip(got, want))
    print(f"  {name:<10} got P/R/F {tuple(got)}  expected {tuple(want)}  {'OK' if ok else 'MISMATCH'}")
    return ok


def mode_cached(limit: int | None, model: str = "zheng"):
    from cid.preprocess import candidate_pairs, make_instances

    with open(C.RESULTS_DIR / "prepared_docs.pkl", "rb") as f:
        _, _, test_docs = pickle.load(f)
    test_docs = test_docs[:limit]
    if model == "bert":      # no reference score on disk: the numbers are only printed
        from cid.bert_model import get_bert
        bert = get_bert()
        pred = set()
        for n, d in enumerate(test_docs, 1):
            pairs = [(c, s) for c, s, _, _ in candidate_pairs(d, C.K_WINDOW)]
            probs = bert.predict(d, pairs)
            pred |= {(d["pmid"], c, s) for (c, s), p in zip(pairs, probs) if p >= C.THRESHOLD}
            if n % 50 == 0:
                print(f"  {n} articles", flush=True)
    else:
        from cid.zheng_model import get_zheng
        instances = make_instances(test_docs, k_limit=C.K_WINDOW)
        probs = get_zheng().predict(instances)
        pred = {(i["pmid"], i["chem"], i["dis"]) for i, p in zip(instances, probs) if p >= C.THRESHOLD}
    p1 = rule_1(pred, test_docs)
    p2 = rule_2(p1, test_docs)
    gold = {(d["pmid"], c, s) for d in test_docs for (c, s) in d["cids"]}
    return gold, pred, p1, p2


def _collect(docs_with_gold, predict_fn):
    gold, pred, p1, p2 = set(), set(), set(), set()
    for n, (doc, cids) in enumerate(docs_with_gold, 1):
        pmid = doc["pmid"]
        gold |= {(pmid, c, d) for c, d in cids}
        res = predict_fn(doc)["models"]["zheng"]["pairs"]
        for key, v in res.items():
            c, d = key.split("|")
            t = (pmid, c, d)
            if v["model_yes"]:
                pred.add(t)
            if v["model_yes"] or v["rule1_added"]:
                p1.add(t)
            if v["final"]:
                p2.add(t)
        if n % 50 == 0:
            print(f"  {n} articles", flush=True)
    return gold, pred, p1, p2


def read_docs(limit):
    docs = parse_pubtator(CDR_TEST.read_text(encoding="utf-8"))[:limit]
    return [({k: v for k, v in d.items() if k != "cids"} | {"cids": d["cids"]}, d["cids"]) for d in docs]


def mode_e2e(limit):
    from cid.pipeline import predict

    def fn(doc):
        return predict(doc, ["zheng"], C.K_WINDOW, C.THRESHOLD)

    return _collect(read_docs(limit), fn)


def mode_api(limit, base):
    import requests

    def fn(doc):
        r = requests.post(base.rstrip("/") + "/api/predict",
                          json={"doc": doc, "model": "zheng", "K": C.K_WINDOW, "threshold": C.THRESHOLD}, timeout=300)
        r.raise_for_status()
        return r.json()

    return _collect(read_docs(limit), fn)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cached", "e2e", "api"], default="cached")
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", choices=["zheng", "bert"], default="zheng",
                    help="bert: cached mode only, prints scores (no reference file exists)")
    args = ap.parse_args()

    gold, pred, p1, p2 = {"cached": lambda: mode_cached(args.limit, args.model),
                          "e2e": lambda: mode_e2e(args.limit),
                          "api": lambda: mode_api(args.limit, args.api)}[args.mode]()
    ref = json.loads((C.RESULTS_DIR / "results.json").read_text())
    print(f"mode={args.mode} gold={len(gold)} pred={len(pred)}")
    got = {"no_rules": prf(pred, gold), "rule1": prf(p1, gold), "final": prf(p2, gold)}
    if args.limit or args.model == "bert":
        print("scores (no reference to compare with):", got)
        return 0
    ok = report("no rules", got["no_rules"], ref["main_no_pp"])
    ok &= report("+ rule 1", got["rule1"], ref["main_rule1"])
    ok &= report("final", got["final"], ref["main_final"])
    print("PARITY OK" if ok else "PARITY FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
