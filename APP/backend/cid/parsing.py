"""Readers for the input formats: PubTator, MEDLINE, PubMed XML, BioC XML, plain text.

Every reader returns a list of documents:
  {"pmid", "title", "abstract", "entities": [{"start","end","text","type","ids"}],
   "cids": [[chem, dis], ...], "gold": bool, "src": str, "annot": "file" | "none"}
Offsets are relative to  title + " " + abstract  (the CDR / PubTator convention).
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Any

MESH_ID = re.compile(r"^[A-Z]\d{3,}$")


class ParseError(ValueError):
    pass


def norm_ids(raw: str | None) -> list[str]:
    """'MESH:D008012', 'D001+D002', 'D001|D002' -> ['D008012'] / ['D001','D002']; non-MeSH ids are dropped."""
    out = []
    for piece in re.split(r"[|;,+]", raw or ""):
        piece = piece.strip()
        if not piece or piece in ("-", "-1"):
            continue
        piece = re.sub(r"^MESH:", "", piece, flags=re.I).strip()
        if MESH_ID.match(piece):
            out.append(piece)
    return out


def norm_type(t: str | None) -> str | None:
    t = t or ""
    if re.search(r"chem", t, re.I):
        return "Chemical"
    if re.search(r"disease", t, re.I):
        return "Disease"
    return None


def _doc(pmid, title, abstract, entities, cids, gold, src) -> dict[str, Any]:
    return {"pmid": pmid or "", "title": title.strip(), "abstract": abstract.strip(), "entities": entities,
            "cids": cids, "gold": gold, "src": src, "annot": "file" if entities else "none"}


# ---------------------------------------------------------------------------
# PubTator
# ---------------------------------------------------------------------------


def parse_pubtator(txt: str, src: str = "fichier PubTator") -> list[dict]:
    docs: list[dict] = []
    cur: dict | None = None

    def close():
        nonlocal cur
        if cur and (cur["title"] or cur["abstract"]):
            docs.append(_doc(cur["pmid"], cur["title"], cur["abstract"], cur["ents"], cur["cids"], cur["gold"],
                             src + (" avec relations CID (corpus CDR)" if cur["gold"] else "")))
        cur = None

    for line in txt.splitlines():
        m = re.match(r"^([^|\t]+)\|t\|(.*)$", line)
        if m:
            close()
            cur = {"pmid": m.group(1), "title": m.group(2), "abstract": "", "ents": [], "cids": [], "gold": False}
            continue
        m = re.match(r"^([^|\t]+)\|a\|(.*)$", line)
        if m:
            if cur is not None and m.group(1) == cur["pmid"]:
                cur["abstract"] = m.group(2)
            continue
        if cur is None:
            continue
        p = line.split("\t")
        if len(p) < 4 or p[0] != cur["pmid"]:
            continue
        if p[1] == "CID":
            c, d = norm_ids(p[2]), norm_ids(p[3])
            if c and d:
                cur["gold"] = True
                cur["cids"].append([c[0], d[0]])
            continue
        if p[1].isdigit() and p[2].isdigit() and len(p) > 4:
            etype = norm_type(p[4])
            ids = norm_ids(p[5]) if len(p) > 5 else []
            if etype and ids:
                cur["ents"].append({"start": int(p[1]), "end": int(p[2]), "text": p[3], "type": etype, "ids": ids})
    close()
    if not docs:
        raise ParseError("Aucune ligne |t| ou |a| trouvée.")
    return docs


# ---------------------------------------------------------------------------
# MEDLINE / PubMed XML / BioC XML / plain text
# ---------------------------------------------------------------------------


def parse_medline(txt: str) -> list[dict]:
    records = [r for r in re.split(r"\n\s*\n(?=PMID\s*-\s)", txt.strip()) if r.strip()]
    docs = []
    for rec in records:
        f: dict[str, str] = {}
        cur = None
        for line in rec.splitlines():
            m = re.match(r"^([A-Z]{2,4})\s*-\s(.*)$", line)
            if m:
                cur = m.group(1)
                if cur not in f:
                    f[cur] = m.group(2)
                elif cur in ("AB", "TI"):
                    f[cur] += " " + m.group(2)
                else:
                    cur = None
            elif cur and re.match(r"^\s{4,}", line):
                f[cur] += " " + line.strip()
        if f.get("TI"):
            docs.append(_doc(f.get("PMID"), f["TI"], f.get("AB", ""), [], [], False, "fichier PubMed (MEDLINE)"))
    if not docs:
        raise ParseError("Champ TI (titre) introuvable.")
    return docs


def _text(el: ET.Element | None) -> str:
    return "".join(el.itertext()).strip() if el is not None else ""


def _strip_ns(root: ET.Element) -> None:
    for el in root.iter():
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]


def parse_xml(txt: str) -> list[dict]:
    try:
        root = ET.fromstring(txt)
    except ET.ParseError as e:
        raise ParseError(f"XML illisible : {e}") from e
    _strip_ns(root)

    if root.tag == "collection" or root.find(".//document") is not None:
        return _parse_bioc(root)

    docs = []
    for art in root.iter("PubmedArticle"):
        title = _text(art.find(".//ArticleTitle"))
        if not title:
            continue
        abs_ = " ".join(_text(n) for n in art.findall(".//Abstract/AbstractText"))
        docs.append(_doc(_text(art.find(".//MedlineCitation/PMID")) or _text(art.find(".//PMID")),
                         title, abs_, [], [], False, "fichier PubMed XML"))
    if not docs:
        raise ParseError("ArticleTitle introuvable.")
    return docs


def _parse_bioc(root: ET.Element) -> list[dict]:
    docs = []
    for doc in root.iter("document"):
        title = abstract = ""
        t_off = a_off = 0
        raw = []
        for p in doc.findall("passage"):
            ptype = ""
            for inf in p.findall("infon"):
                if inf.get("key") == "type":
                    ptype = inf.text or ""
            ptext = p.findtext("text") or ""
            off = int(p.findtext("offset") or 0)
            if re.search(r"title", ptype, re.I) and not title:
                title, t_off, is_title = ptext, off, True
            elif re.search(r"abstract", ptype, re.I) and not abstract:
                abstract, a_off, is_title = ptext, off, False
            else:
                continue
            for a in p.findall("annotation"):
                infons = {i.get("key"): (i.text or "") for i in a.findall("infon")}
                loc = a.find("location")
                if loc is None:
                    continue
                etype = norm_type(infons.get("type"))
                ids = norm_ids(infons.get("identifier") or infons.get("MESH") or infons.get("Identifier"))
                if etype and ids:
                    raw.append((is_title, int(loc.get("offset")), int(loc.get("length")),
                                a.findtext("text") or "", etype, ids))
        ents = []
        for is_title, o, ln, text, etype, ids in raw:
            s = o - t_off if is_title else len(title) + 1 + (o - a_off)
            ents.append({"start": s, "end": s + ln, "text": text, "type": etype, "ids": ids})
        if title or abstract:
            docs.append(_doc(doc.findtext("id"), title, abstract, ents, [], False, "fichier BioC XML"))
    if not docs:
        raise ParseError("Aucun document BioC lisible.")
    return docs


def parse_plain(txt: str) -> list[dict]:
    lines = [l.strip() for l in txt.splitlines() if l.strip()]
    if not lines:
        raise ParseError("Texte vide.")
    return [_doc(None, lines[0], " ".join(lines[1:]), [], [], False, "texte collé")]


def parse_any(txt: str) -> list[dict]:
    t = txt.strip().lstrip("\ufeff")
    if t.startswith("<"):
        docs = parse_xml(t)
    elif re.search(r"^[^\n|]+\|t\|", t, re.M):
        docs = parse_pubtator(t)
    elif re.search(r"^PMID\s*-\s", t, re.M):
        docs = parse_medline(t)
    else:
        docs = parse_plain(t)
    return [clean_document(d) for d in docs]


# ---------------------------------------------------------------------------
# Entity cleaning (offsets must match the text, no overlaps)
# ---------------------------------------------------------------------------


def _find_all(text: str, mention: str) -> list[tuple[int, int]]:
    pat = re.compile(r"(?<![A-Za-z0-9])" + re.escape(mention) + r"(?![A-Za-z0-9])", re.I)
    return [(m.start(), m.end()) for m in pat.finditer(text)]


def clean_entities(text: str, ents: list[dict]) -> list[dict]:
    ok = []
    for e in ents:
        if text[e["start"]:e["end"]].lower() == str(e["text"]).lower():
            ok.append(e)
            continue
        near = sorted(_find_all(text, e["text"]), key=lambda se: abs(se[0] - e["start"]))
        if near:
            s, en = near[0]
            ok.append({**e, "start": s, "end": en, "text": text[s:en]})
    ok.sort(key=lambda e: (e["start"], -(e["end"] - e["start"])))
    out, last = [], -1
    for e in ok:
        if e["start"] >= last:
            out.append(e)
            last = e["end"]
    return out


def clean_document(doc: dict) -> dict:
    text = doc["title"] + " " + doc["abstract"]
    doc = {**doc, "entities": clean_entities(text, doc["entities"])}
    doc["annot"] = "file" if doc["entities"] else "none"
    return doc
