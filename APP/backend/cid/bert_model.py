"""Contribution A: PubMedBERT with entity markers (notebook cells 87-92), PyTorch.

Torch / transformers are imported lazily so the Django process starts without them.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from . import config as C
from .preprocess import candidate_pairs


def marked_text(doc: dict, chem: str, dis: str) -> str:
    """Title + abstract, with every mention of the candidate pair wrapped in markers."""
    text = doc["title"] + " " + doc["abstract"]
    parts, cursor = [], 0
    for e in sorted(doc["entities"], key=lambda e: e["start"]):
        if e["start"] < cursor:
            continue                                       # overlapping mention
        if e["type"] == "Chemical" and chem in e["ids"]:
            left, right = " [CHEM] ", " [/CHEM] "
        elif e["type"] == "Disease" and dis in e["ids"]:
            left, right = " [DIS] ", " [/DIS] "
        else:
            continue
        parts += [text[cursor:e["start"]], left, text[e["start"]:e["end"]], right]
        cursor = e["end"]
    parts.append(text[cursor:])
    return "".join(parts)


def load_tokenizer(prefer_saved: bool = True):
    """Tokenizer + the 4 marker tokens. Same ids as in training (markers are appended last)."""
    from transformers import AutoTokenizer

    if prefer_saved and C.BERT_TOKENIZER_DIR.is_dir():
        return AutoTokenizer.from_pretrained(str(C.BERT_TOKENIZER_DIR))
    tok = AutoTokenizer.from_pretrained(C.BERT_MODEL_NAME)
    tok.add_special_tokens({"additional_special_tokens": C.BERT_MARKERS})
    return tok


def make_marker_classifier():
    """Returns the MarkerClassifier class (defined lazily so torch is only imported on use)."""
    import torch
    from torch import nn
    from transformers import AutoModel

    class MarkerClassifier(nn.Module):
        """[CLS] || mean state at [CHEM] || mean state at [DIS] -> small classifier."""

        def __init__(self, tokenizer, chem_id: int, dis_id: int, pretrained: bool = True,
                     gradient_checkpointing: bool = False):
            super().__init__()
            self.chem_id, self.dis_id = chem_id, dis_id
            if pretrained:
                self.encoder = AutoModel.from_pretrained(C.BERT_MODEL_NAME, use_safetensors=True)
            else:   # architecture only: the weights come from our checkpoint
                from transformers import AutoConfig
                cfg_dir = C.BERT_CONFIG_DIR
                cfg = AutoConfig.from_pretrained(str(cfg_dir) if cfg_dir.is_dir() else C.BERT_MODEL_NAME)
                self.encoder = AutoModel.from_config(cfg)
            self.encoder.resize_token_embeddings(len(tokenizer))
            if gradient_checkpointing:
                try:
                    self.encoder.activation_checkpointing_enable()
                except Exception:
                    self.encoder.gradient_checkpointing_enable()
            h = self.encoder.config.hidden_size
            self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(3 * h, h), nn.ReLU(),
                                      nn.Dropout(0.1), nn.Linear(h, 2))

        @staticmethod
        def pool(states, ids, token_id):
            m = (ids == token_id).unsqueeze(-1).to(states.dtype)
            return (states * m).sum(1) / m.sum(1).clamp(min=1)

        def forward(self, ids, mask):
            states = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
            pair = torch.cat([states[:, 0], self.pool(states, ids, self.chem_id),
                              self.pool(states, ids, self.dis_id)], dim=-1)
            return self.head(pair)

    return MarkerClassifier


def save_checkpoint(model, tokenizer, path: Path | None = None, meta: dict | None = None) -> Path:
    """Save the fine-tuned weights + tokenizer + encoder config next to each other."""
    import torch

    path = Path(path or C.BERT_CHECKPOINT)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save({"state_dict": state, "model_name": C.BERT_MODEL_NAME,
                "n_tokens": len(tokenizer), "max_len": C.BERT_MAX_LEN, **(meta or {})}, path)
    tokenizer.save_pretrained(str(C.BERT_TOKENIZER_DIR))
    model.encoder.config.save_pretrained(str(C.BERT_CONFIG_DIR))
    return path


def save_best_state(best_state: dict, model, tokenizer, path: Path | None = None, meta: dict | None = None) -> Path:
    """Same as save_checkpoint but from a state_dict already copied to the CPU (best epoch)."""
    import torch

    path = Path(path or C.BERT_CHECKPOINT)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "model_name": C.BERT_MODEL_NAME,
                "n_tokens": len(tokenizer), "max_len": C.BERT_MAX_LEN, **(meta or {})}, path)
    tokenizer.save_pretrained(str(C.BERT_TOKENIZER_DIR))
    model.encoder.config.save_pretrained(str(C.BERT_CONFIG_DIR))
    return path


class BertPredictor:
    """Loads results/artifacts/pubmedbert_s1.pt once and scores candidate pairs."""

    def __init__(self, checkpoint: Path | None = None) -> None:
        import torch

        self.checkpoint = Path(checkpoint or C.BERT_CHECKPOINT)
        if not self.checkpoint.is_file():
            raise FileNotFoundError(
                f"PubMedBERT checkpoint not found: {self.checkpoint}. "
                "Run scripts/train_bert_checkpoint.py or the 'save checkpoint' cell of the notebook.")
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = self.device.type == "cuda"
        self.tokenizer = load_tokenizer()
        self.chem_id, self.dis_id = self.tokenizer.convert_tokens_to_ids(["[CHEM]", "[DIS]"])
        data = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        cls = make_marker_classifier()
        self.model = cls(self.tokenizer, self.chem_id, self.dis_id, pretrained=False)
        self.model.load_state_dict(data["state_dict"])
        self.model.to(self.device).eval()
        self.meta = {k: v for k, v in data.items() if k != "state_dict"}
        self.lock = threading.Lock()

    def predict(self, doc: dict, pairs: list[tuple[str, str]], batch_size: int = 8) -> np.ndarray:
        """P(CID) for each (chem, dis) of the document."""
        if not pairs:
            return np.zeros(0)
        torch = self.torch
        texts = [marked_text(doc, c, d) for c, d in pairs]
        encoded = self.tokenizer(texts, truncation=True, max_length=C.BERT_MAX_LEN)["input_ids"]
        probs: list[float] = []
        with self.lock, torch.no_grad(), torch.autocast(device_type=self.device.type, dtype=torch.float16,
                                                        enabled=self.use_fp16):
            for i in range(0, len(encoded), batch_size):
                chunk = encoded[i:i + batch_size]
                length = max(len(x) for x in chunk)
                ids = torch.full((len(chunk), length), self.tokenizer.pad_token_id, dtype=torch.long)
                mask = torch.zeros((len(chunk), length), dtype=torch.long)
                for k, x in enumerate(chunk):
                    ids[k, :len(x)] = torch.tensor(x)
                    mask[k, :len(x)] = 1
                logits = self.model(ids.to(self.device), mask.to(self.device))
                probs += torch.softmax(logits.float(), dim=-1)[:, 1].tolist()
        return np.array(probs)

    def markers_lost(self, doc: dict, pairs: list[tuple[str, str]]) -> list[bool]:
        """True when truncation at 512 tokens cut off a marked entity (for the UI warning)."""
        texts = [marked_text(doc, c, d) for c, d in pairs]
        encoded = self.tokenizer(texts, truncation=True, max_length=C.BERT_MAX_LEN)["input_ids"]
        return [(self.chem_id not in ids) or (self.dis_id not in ids) for ids in encoded]


_PREDICTOR: BertPredictor | None = None
_LOCK = threading.Lock()


def get_bert() -> BertPredictor:
    global _PREDICTOR
    with _LOCK:
        if _PREDICTOR is None:
            _PREDICTOR = BertPredictor()
        return _PREDICTOR


def bert_available() -> tuple[bool, str]:
    if not C.BERT_CHECKPOINT.is_file():
        return False, f"checkpoint missing ({C.BERT_CHECKPOINT.name})"
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except Exception as e:  # noqa: BLE001
        return False, f"torch/transformers not importable: {e}"
    return True, "ready"
