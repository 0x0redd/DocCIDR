"""Smoke test of the running API.   python tests/smoke_api.py [base_url] [--pmid 10514093] [--model zheng|bert|both]"""
from __future__ import annotations

import argparse
import json
import sys
import time

import requests

DEMO_PUBTATOR = """DEMO|t|Lidocaine-induced cardiac arrest in an elderly patient with ventricular arrhythmia.
DEMO|a|A 67-year-old man received 100 mg of intravenous lidocaine for ventricular arrhythmia after surgery. Within 5 minutes he developed severe bradycardia followed by cardiac arrest. Resuscitation with epinephrine (1 mg) was successful. The patient had a history of hypotension (blood pressure 85/50 mmHg) treated with fluids.
DEMO\t0\t9\tLidocaine\tChemical\tD008012
DEMO\t18\t32\tcardiac arrest\tDisease\tD006323
DEMO\t68\t90\tventricular arrhythmia\tDisease\tD001145
DEMO\t150\t159\tlidocaine\tChemical\tD008012
DEMO\t163\t185\tventricular arrhythmia\tDisease\tD001145
DEMO\tCID\tD008012\tD006323
"""


def call(base, method, path, **kw):
    t0 = time.time()
    r = getattr(requests, method)(base + path, timeout=600, **kw)
    print(f"{method.upper()} {path} -> {r.status_code} in {time.time() - t0:.1f}s")
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("base", nargs="?", default="http://127.0.0.1:8000")
    ap.add_argument("--pmid", default=None)
    ap.add_argument("--model", default="zheng")
    args = ap.parse_args()
    base = args.base.rstrip("/")

    r = call(base, "get", "/api/models")
    print(json.dumps(r.json(), indent=1))

    if args.pmid:
        r = call(base, "post", "/api/articles/parse", json={"pmid": args.pmid})
    else:
        r = call(base, "post", "/api/articles/parse", json={"text": DEMO_PUBTATOR})
    r.raise_for_status()
    doc = r.json()["doc"]
    print("parsed:", doc["pmid"], doc["title"][:60], "|", len(doc["entities"]), "entities |", doc["src"])

    r = call(base, "post", "/api/analyze", json={"doc": doc})
    r.raise_for_status()
    a = r.json()
    print(f"analyze: backend={a['backend']} sentences={len(a['sentences'])} "
          f"chem={len(a['chemicals'])} dis={len(a['diseases'])} pairs={len(a['pairs'])}")
    for p in a["pairs"][:5]:
        print("  ", p["key"], p["chem_name"], "->", p["dis_name"], "span", p["span"], "gold", p["gold"])

    r = call(base, "post", "/api/predict", json={"doc": a["doc"], "model": args.model, "K": 4, "threshold": 0.5})
    print(r.status_code, json.dumps(r.json(), indent=1)[:1800])
    if r.status_code != 200:
        return 1
    res = r.json()["models"]
    probs = {m: v["probs"] for m, v in res.items()}
    r = call(base, "post", "/api/decide", json={"doc": a["doc"], "probs": probs, "K": 1, "threshold": 0.3})
    r.raise_for_status()
    print("decide ok:", {m: v.get("metrics") for m, v in r.json()["models"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
