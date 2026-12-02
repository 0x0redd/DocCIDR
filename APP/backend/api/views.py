"""REST endpoints. All state lives in the request: the client sends the document back each time."""
from __future__ import annotations

import logging

from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

from cid import config as C
from cid.parsing import ParseError, clean_document, parse_any
from cid.pubtator3 import PubTatorError, fetch_pmid

log = logging.getLogger(__name__)


def _error(message: str, code: int = status.HTTP_400_BAD_REQUEST) -> Response:
    return Response({"error": message}, status=code)


def _doc_from(request):
    doc = request.data.get("doc")
    if not isinstance(doc, dict) or not doc.get("title"):
        raise ValueError("Champ « doc » manquant ou sans titre.")
    return doc


def _int(value, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(value)))
    except (TypeError, ValueError):
        return default


def _float(value, default: float) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


def _models_from(value) -> list[str]:
    if value in (None, "", "both"):
        return ["zheng", "bert"]
    if isinstance(value, str):
        return [value]
    return list(value)


class ModelsView(APIView):
    """GET /api/models: which models can run right now."""

    def get(self, request):
        from cid.bert_model import bert_available
        from cid.zheng_model import zheng_available

        z_ok, z_detail = zheng_available()
        b_ok, b_detail = bert_available()
        device = "cpu"
        try:
            import torch
            if torch.cuda.is_available():
                device = torch.cuda.get_device_name(0)
        except Exception:  # noqa: BLE001
            pass
        return Response({"models": [
            {"id": "zheng", "name": "Zheng et al. 2018 (BiLSTM + CNN)", "available": z_ok, "detail": z_detail,
             "device": "CPU (TensorFlow)"},
            {"id": "bert", "name": "PubMedBERT (Contribution A)", "available": b_ok, "detail": b_detail,
             "device": device},
        ], "defaults": {"K": C.K_WINDOW, "threshold": C.THRESHOLD}})


class ParseView(APIView):
    """POST /api/articles/parse  {pmid} | {text} | multipart file  ->  one article ready for /analyze."""

    def post(self, request):
        pmid = (request.data.get("pmid") or "").strip() if hasattr(request.data, "get") else ""
        upload = request.FILES.get("file") if hasattr(request, "FILES") else None
        text = request.data.get("text") if hasattr(request.data, "get") else None
        index = _int(request.data.get("index"), 0, 0, 10_000)
        try:
            if upload is not None:
                text = upload.read().decode("utf-8", errors="replace")
            if pmid and not text:
                return Response({"doc": fetch_pmid(pmid), "count": 1, "index": 0, "others": []})
            if not text or not str(text).strip():
                return _error("Fournissez un PMID, un fichier ou du texte.")
            docs = parse_any(str(text))
        except PubTatorError as e:
            return _error(str(e), status.HTTP_502_BAD_GATEWAY)
        except ParseError as e:
            return _error(str(e))
        index = min(index, len(docs) - 1)
        return Response({
            "doc": docs[index], "count": len(docs), "index": index,
            "others": [{"pmid": d["pmid"], "title": d["title"][:90]} for d in docs[:50]] if len(docs) > 1 else [],
        })


class AnalyzeView(APIView):
    """POST /api/analyze  {doc}  ->  sentences, tokens, entities, candidate pairs (steps 1 to 6)."""

    def post(self, request):
        from cid.pipeline import analyze
        try:
            doc = clean_document(_doc_from(request)) if request.data.get("clean", True) else _doc_from(request)
            return Response(analyze(doc))
        except ValueError as e:
            return _error(str(e))
        except Exception as e:  # noqa: BLE001
            log.exception("analyze failed")
            return _error(f"Analyse impossible : {e}", status.HTTP_500_INTERNAL_SERVER_ERROR)


class PredictView(APIView):
    """POST /api/predict  {doc, model: zheng|bert|both, K, threshold}  ->  probabilities and decisions."""

    def post(self, request):
        from cid.pipeline import predict
        models = _models_from(request.data.get("model"))
        k = _int(request.data.get("K"), C.K_WINDOW, 0, 1000)
        thr = _float(request.data.get("threshold"), C.THRESHOLD)
        try:
            doc = _doc_from(request)
            return Response(predict(doc, models, k, thr))
        except ValueError as e:
            return _error(str(e))
        except FileNotFoundError as e:
            return _error(str(e), status.HTTP_503_SERVICE_UNAVAILABLE)
        except Exception as e:  # noqa: BLE001
            log.exception("predict failed")
            return _error(f"Prédiction impossible : {e}", status.HTTP_500_INTERNAL_SERVER_ERROR)


class DecideView(APIView):
    """POST /api/decide  {doc, probs: {model: {key: p}}, K, threshold}: K, threshold and rules only (no model)."""

    def post(self, request):
        from cid.pipeline import decide
        probs = request.data.get("probs")
        if not isinstance(probs, dict) or not probs:
            return _error("Champ « probs » manquant.")
        k = _int(request.data.get("K"), C.K_WINDOW, 0, 1000)
        thr = _float(request.data.get("threshold"), C.THRESHOLD)
        try:
            return Response({"models": decide(_doc_from(request), probs, k, thr), "k": k, "threshold": thr})
        except ValueError as e:
            return _error(str(e))
        except Exception as e:  # noqa: BLE001
            log.exception("decide failed")
            return _error(f"Décision impossible : {e}", status.HTTP_500_INTERNAL_SERVER_ERROR)
