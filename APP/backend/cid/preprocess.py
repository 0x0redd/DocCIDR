"""Zheng 2018 preprocessing (notebook cells 11-15): sentences, POS, entity placeholders,
candidate pairs and entity markers. Same logic as the notebook, so the vocabulary matches."""
from __future__ import annotations

import atexit
import json
import os
import re
import shutil
import socket
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import REPO_ROOT

# ---------------------------------------------------------------------------
# NLP backends: CoreNLP (preferred, what the models were trained with) or Stanza
# ---------------------------------------------------------------------------


class StanzaBackend:
    name = "stanza"

    def __init__(self) -> None:
        import stanza

        stanza.download("en", processors="tokenize,pos", verbose=False)
        self.nlp = stanza.Pipeline("en", processors="tokenize,pos", tokenize_no_ssplit=False, verbose=False)

    def annotate(self, text: str) -> list[list[dict]]:
        doc = self.nlp(text)
        sentences = []
        for sent in doc.sentences:
            tokens = []
            for w in sent.words:
                start = int(w.start_char) if w.start_char is not None else -1
                end = int(w.end_char) if w.end_char is not None else -1
                tokens.append({"word": w.text, "pos": w.xpos or w.upos or "NN", "start": start, "end": end})
            sentences.append(tokens)
        return sentences

    def close(self) -> None:
        pass


class CoreNLPBackend:
    name = "corenlp"

    def __init__(self, home: Path) -> None:
        from stanfordcorenlp import StanfordCoreNLP

        jars = list(Path(home).glob("stanford-corenlp-*.jar"))
        if not jars:
            raise FileNotFoundError(f"No stanford-corenlp-*.jar under {home}")
        extra = REPO_ROOT / "corenlp-english-extra" / "stanford-corenlp-models-english-extra.jar"
        if extra.is_file() and not (Path(home) / extra.name).exists():
            try:
                shutil.copy2(extra, Path(home) / extra.name)
            except Exception:
                pass
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.nlp = StanfordCoreNLP(str(home), port=port, memory=os.environ.get("CID_CORENLP_MEMORY", "2g"),
                                   timeout=60000)
        self.props = {"annotators": "tokenize,ssplit,pos", "outputFormat": "json",
                      "tokenize.options": "ptb3Escaping=false"}

    def annotate(self, text: str) -> list[list[dict]]:
        data = json.loads(self.nlp.annotate(text, properties=self.props))
        sentences = []
        for sent in data.get("sentences", []):
            tokens = []
            for t in sent.get("tokens", []):
                tokens.append({
                    "word": t.get("originalText") or t.get("word"),
                    "pos": t.get("pos", "NN"),
                    "start": int(t["characterOffsetBegin"]),
                    "end": int(t["characterOffsetEnd"]),
                })
            sentences.append(tokens)
        return sentences

    def close(self) -> None:
        try:
            self.nlp.close()
        except Exception:
            pass


def ensure_java_on_path() -> str | None:
    """Put a JDK on PATH for this process if `java` is missing."""
    found = shutil.which("java")
    if found:
        return found
    candidates: list[Path] = []
    if os.environ.get("JAVA_HOME"):
        candidates.append(Path(os.environ["JAVA_HOME"]) / "bin" / "java.exe")
        candidates.append(Path(os.environ["JAVA_HOME"]) / "bin" / "java")
    candidates += [
        Path(r"C:\Program Files\Java\jdk-11.0.33.0.3\bin\java.exe"),
        Path(r"C:\Program Files\Java\latest\bin\java.exe"),
    ]
    java_root = Path(r"C:\Program Files\Java")
    if java_root.is_dir():
        candidates += sorted(java_root.glob("jdk-11*\\bin\\java.exe"), reverse=True)
    for exe in candidates:
        if exe.is_file():
            os.environ["JAVA_HOME"] = str(exe.parent.parent)
            os.environ["PATH"] = str(exe.parent) + os.pathsep + os.environ.get("PATH", "")
            return str(exe)
    return None


def find_corenlp_home() -> Path | None:
    env = os.environ.get("CORENLP_HOME")
    if env and Path(env).is_dir():
        return Path(env)
    for cand in [REPO_ROOT / "stanford-corenlp-4.6.0", REPO_ROOT / "stanford-corenlp",
                 REPO_ROOT / "corenlp", Path.home() / "stanford-corenlp"]:
        if cand.is_dir() and list(cand.glob("stanford-corenlp-*.jar")):
            return cand
    return None


_NLP = None
_NLP_LOCK = threading.Lock()


def get_nlp():
    """Lazy singleton. CID_NLP_BACKEND=corenlp|stanza forces one, default = CoreNLP then Stanza."""
    global _NLP
    with _NLP_LOCK:
        if _NLP is not None:
            return _NLP
        wanted = os.environ.get("CID_NLP_BACKEND", "auto").lower()
        err: Exception | None = None
        if wanted in ("auto", "corenlp"):
            java = ensure_java_on_path()
            home = find_corenlp_home()
            if java and home:
                os.environ["CORENLP_HOME"] = str(home)
                try:
                    _NLP = CoreNLPBackend(home)
                except Exception as e:  # noqa: BLE001
                    err = e
            elif wanted == "corenlp":
                err = RuntimeError("Java or the CoreNLP folder was not found")
            if _NLP is None and wanted == "corenlp":
                raise RuntimeError(f"CoreNLP did not start: {err}")
        if _NLP is None:
            _NLP = StanzaBackend()
        atexit.register(_NLP.close)
        return _NLP


def nlp_backend_name() -> str:
    return _NLP.name if _NLP is not None else "not started"


# ---------------------------------------------------------------------------
# Tokens, sentences, entity placeholders
# ---------------------------------------------------------------------------


def normalize_word(w: str) -> str:
    w = w.lower()
    if re.fullmatch(r"[\d.,]*\d[\d.,]*", w):
        return "<num>"
    return w


def _overlaps(ent: dict, t: dict) -> bool:
    return ent["start"] < t["end"] and ent["end"] > t["start"]


def merge_entities_into_sentence(abs_tokens: list[dict], entities: list[dict]) -> list[dict]:
    """Replace token spans that overlap entities with one placeholder token."""
    merged = []
    i = 0
    while i < len(abs_tokens):
        t = abs_tokens[i]
        hit = None
        if t["start"] >= 0:
            for ent in entities:
                if _overlaps(ent, t):
                    hit = ent
                    break
        if hit is None:
            merged.append({"word": normalize_word(t["word"]), "pos": t["pos"]})
            i += 1
            continue
        j = i
        while j < len(abs_tokens):
            tj = abs_tokens[j]
            if tj["start"] < 0 or not _overlaps(hit, tj):
                break
            j += 1
        merged.append({"word": None, "type": hit["type"], "ids": hit["ids"], "pos": "NN"})
        i = max(j, i + 1)
    return merged


def prepare_document(doc: dict[str, Any], nlp=None, keep_raw: bool = False) -> dict[str, Any]:
    """Adds doc['sentences'] and doc['sent_of'] (title = sentence 0), like the notebook.
    keep_raw=True also stores doc['raw_sentences'] (tokens with offsets) for the UI."""
    nlp = nlp or get_nlp()
    entities = sorted(doc["entities"], key=lambda e: (e["start"], e["end"]))
    raw_sentences: list[list[dict]] = []

    def annotate_side(text: str, base: int) -> tuple[list[list[dict]], list[list[dict]]]:
        if not text:
            return [], []
        merged_out, raw_out = [], []
        for sent in nlp.annotate(text):
            abs_tokens = []
            for t in sent:
                if t["start"] >= 0:
                    abs_tokens.append({"word": t["word"], "pos": t["pos"],
                                       "start": base + t["start"], "end": base + t["end"]})
                else:
                    abs_tokens.append({"word": t["word"], "pos": t["pos"], "start": -1, "end": -1})
            raw_out.append(abs_tokens)
            merged_out.append(merge_entities_into_sentence(abs_tokens, entities))
        return merged_out, raw_out

    title_parts, title_raw = annotate_side(doc["title"], 0)
    if not title_parts:
        fallback = [{"word": normalize_word(w), "pos": "NN"} for w in doc["title"].split()]
        title_parts = [fallback or [{"word": "<pad>", "pos": "NN"}]]
        title_raw = [[]]
    title_sent = [t for s in title_parts for t in s]          # paper: title = one sentence

    abs_sents, abs_raw = annotate_side(doc["abstract"], len(doc["title"]) + 1)
    doc["sentences"] = [title_sent] + abs_sents
    if keep_raw:
        doc["raw_sentences"] = [[t for s in title_raw for t in s]] + abs_raw
    doc["sent_of"] = defaultdict(set)
    for si, sent in enumerate(doc["sentences"]):
        for t in sent:
            if t.get("word") is None:
                for eid in t["ids"]:
                    doc["sent_of"][eid].add(si)
    return doc


# ---------------------------------------------------------------------------
# Candidate pairs and entity markers (cells 14-15)
# ---------------------------------------------------------------------------


def remove_brackets(words: list[str], tags: list[str]) -> tuple[list[str], list[str]]:
    """Delete ( ... ) / [ ... ] groups that do not contain a candidate entity."""
    out_w, out_t, buffer = [], [], None
    for w, t in zip(words, tags):
        if buffer is None and w in ("(", "["):
            buffer = [(w, t)]
        elif buffer is not None:
            buffer.append((w, t))
            if w in (")", "]"):
                if any(x in ("ch_start", "ds_start") for x, _ in buffer):
                    out_w += [x for x, _ in buffer]
                    out_t += [y for _, y in buffer]
                buffer = None
        else:
            out_w.append(w)
            out_t.append(t)
    if buffer:
        out_w += [x for x, _ in buffer]
        out_t += [y for _, y in buffer]
    return out_w, out_t


def render(doc: dict, chem: str | None = None, dis: str | None = None) -> list[tuple[list[str], list[str]]]:
    """List of (words, tags) per sentence. If chem/dis given, mark that pair."""
    result = []
    for sentence in doc["sentences"]:
        words, tags = [], []
        for t in sentence:
            if t["word"] is not None:
                words.append(t["word"])
                tags.append(t["pos"])
            elif chem is not None and t["type"] == "Chemical" and chem in t["ids"]:
                words += ["ch_start", "C_" + chem, "ch_end"]
                tags += ["MARK", "NN", "MARK"]
            elif dis is not None and t["type"] == "Disease" and dis in t["ids"]:
                words += ["ds_start", "D_" + dis, "ds_end"]
                tags += ["MARK", "NN", "MARK"]
            else:
                prefix = "C_" if t["type"] == "Chemical" else "D_"
                words.append(prefix + t["ids"][0])
                tags.append("NN")
        if chem is not None or dis is not None:
            words, tags = remove_brackets(words, tags)
        result.append((words, tags))
    return result


def candidate_pairs(doc: dict, k_limit: int | None = None) -> list[tuple[str, str, int, int]]:
    """Every chemical x disease pair as (chem, dis, label, span).
    span = smallest number of consecutive sentences holding both entities."""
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


def make_instances(docs: list[dict], k_limit: int | None = None, mark_entities: bool = True) -> list[dict]:
    """One instance per candidate pair (same structure as the notebook)."""
    instances = []
    for doc in docs:
        for c, d, label, span in candidate_pairs(doc, k_limit):
            sents = render(doc, c, d) if mark_entities else render(doc, None, None)
            instances.append({
                "pmid": doc["pmid"], "chem": c, "dis": d, "label": label, "span": span,
                "title": sents[0] if sents else ([], []),
                "abstract": sents[1:] if len(sents) > 1 else [],
            })
    return instances
