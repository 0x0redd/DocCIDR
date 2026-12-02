"""PubTator3 client: MeSH-annotated title + abstract of one PMID."""
from __future__ import annotations

import re

import requests

from .parsing import ParseError, clean_document, parse_pubtator

BASE = "https://www.ncbi.nlm.nih.gov/research/pubtator3-api/publications/export/pubtator"


class PubTatorError(RuntimeError):
    pass


def fetch_pmid(pmid: str, timeout: float = 30.0) -> dict:
    pmid = re.sub(r"\D", "", str(pmid))
    if not pmid:
        raise PubTatorError("PMID invalide.")
    last = None
    for params in ({"pmids": pmid, "concepts": "chemical,disease"}, {"pmids": pmid}):
        try:
            r = requests.get(BASE, params=params, timeout=timeout,
                             headers={"User-Agent": "DocCIDR/1.0 (research prototype)"})
        except requests.RequestException as e:
            raise PubTatorError(f"PubTator3 injoignable : {e}") from e
        if r.status_code == 200 and r.text.strip():
            try:
                docs = parse_pubtator(r.text, src="PubTator3")
            except ParseError:
                last = "réponse vide"
                continue
            doc = clean_document(docs[0])
            doc["src"] = "PubTator3 (annotations automatiques)"
            doc["annot"] = "pubtator3"
            return doc
        last = f"HTTP {r.status_code}"
    raise PubTatorError(f"PMID {pmid} introuvable sur PubTator3 ({last}).")
