"""Zheng et al. 2018 BiLSTM + CNN + title BiLSTM (notebook cells 24-32), Keras 3 on CPU.

The graph is rebuilt exactly as in the notebook, then results/main.weights.h5 is loaded.
TensorFlow is imported lazily and hidden from the GPU, which stays free for PyTorch.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np

from . import config as C
from .encode import encode, load_vocab

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")


def _build_keras_model(n_words: int, n_pos: int):
    from tensorflow import keras
    from tensorflow.keras import layers

    EMPTY = C.EMPTY

    class DropMask(layers.Layer):
        def call(self, x):
            return x

        def compute_mask(self, x, mask=None):
            return None

    class SentenceMask(layers.Layer):
        def call(self, doc_word_ids):
            return keras.ops.not_equal(doc_word_ids[:, :, 0], EMPTY)

    class ZeroEmptySentences(layers.Layer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.supports_masking = True

        def call(self, x, sent_mask):
            return x * keras.ops.expand_dims(keras.ops.cast(sent_mask, x.dtype), -1)

        def compute_mask(self, x, sent_mask=None, mask=None):
            return None

    inputs = {
        "doc_words": keras.Input(shape=(C.MAX_SENTS, C.MAX_WORDS), dtype="int32", name="doc_words"),
        "doc_pos": keras.Input(shape=(C.MAX_SENTS, C.MAX_WORDS), dtype="int32", name="doc_pos"),
        "title_words": keras.Input(shape=(C.MAX_WORDS,), dtype="int32", name="title_words"),
        "title_pos": keras.Input(shape=(C.MAX_WORDS,), dtype="int32", name="title_pos"),
    }
    # M2 embeddings (initialised to zero: the trained values come from the weights file)
    word_embedding = layers.Embedding(
        n_words, C.WORD_DIM, mask_zero=True,
        embeddings_initializer=keras.initializers.Constant(np.zeros((n_words, C.WORD_DIM), "float32")),
        name="word_embedding")
    pos_embedding = layers.Embedding(
        n_pos, C.POS_DIM, mask_zero=True,
        embeddings_initializer=keras.initializers.Constant(np.zeros((n_pos, C.POS_DIM), "float32")),
        name="pos_embedding")
    doc_x = layers.Concatenate(name="doc_word_pos")([word_embedding(inputs["doc_words"]),
                                                     pos_embedding(inputs["doc_pos"])])
    title_x = layers.Concatenate(name="title_word_pos")([word_embedding(inputs["title_words"]),
                                                         pos_embedding(inputs["title_pos"])])
    # M3 BiLSTM over the words of each sentence
    bilstm_words = layers.Bidirectional(layers.LSTM(110, use_cudnn="auto"), name="bilstm1_words")
    sentence_vectors = layers.TimeDistributed(bilstm_words, name="each_sentence")(doc_x)
    sentence_vectors = DropMask(name="drop_word_mask")(sentence_vectors)
    sent_mask = SentenceMask(name="sentence_mask")(inputs["doc_words"])
    sentence_vectors = ZeroEmptySentences(name="zero_empty")(sentence_vectors, sent_mask)
    sentence_vectors = layers.Dropout(C.DROPOUT)(sentence_vectors)
    # M4 BiLSTM over the sentences
    d_l = layers.Bidirectional(layers.LSTM(220, use_cudnn="auto"), name="bilstm2_sentences")(
        sentence_vectors, mask=sent_mask)
    d_l = layers.Dropout(C.DROPOUT)(d_l)
    # M5 CNN over neighbouring sentences
    conv = layers.Conv1D(C.CNN_FILTERS, C.CNN_WINDOW, activation="relu", padding="same",
                         name="cnn_sentences")(sentence_vectors)
    d_c = layers.GlobalMaxPooling1D(name="max_pool")(conv)
    # M6 BiLSTM over the title
    d_t = layers.Bidirectional(layers.LSTM(110, use_cudnn="auto"), name="bilstm3_title")(title_x)
    d_t = layers.Dropout(C.DROPOUT)(d_t)
    # M7 concatenate + softmax
    merged = layers.Concatenate(name="concat_views")([d_l, d_c, d_t])
    merged = layers.Dropout(C.DROPOUT)(merged)
    out = layers.Dense(2, activation="softmax", name="softmax")(merged)
    return keras.Model(inputs=inputs, outputs=out, name="cid_lstm_cnn")


class ZhengPredictor:
    """Loads vocab + weights once; scores instances produced by cid.preprocess.make_instances."""

    def __init__(self, weights: Path | None = None) -> None:
        import tensorflow as tf

        try:
            tf.config.set_visible_devices([], "GPU")      # TF stays on the CPU, PyTorch keeps the GPU
        except Exception:
            pass
        self.weights = Path(weights or C.ZHENG_WEIGHTS)
        if not C.VOCAB_FILE.is_file():
            raise FileNotFoundError(f"{C.VOCAB_FILE} missing. Run scripts/export_inference_artifacts.py")
        if not self.weights.is_file():
            raise FileNotFoundError(f"Zheng weights not found: {self.weights}")
        self.word2idx, self.pos2idx = load_vocab(C.VOCAB_FILE)
        self.model = _build_keras_model(len(self.word2idx), len(self.pos2idx))
        self.model.load_weights(self.weights)
        self.lock = threading.Lock()

    def predict(self, instances: list[dict]) -> np.ndarray:
        if not instances:
            return np.zeros(0)
        X, _ = encode(instances, self.word2idx, self.pos2idx)
        data = {k: X[k] for k in self.model.input}
        with self.lock:
            return self.model.predict(data, batch_size=C.BATCH_SIZE, verbose=0)[:, 1]


_PREDICTOR: ZhengPredictor | None = None
_LOCK = threading.Lock()


def get_zheng() -> ZhengPredictor:
    global _PREDICTOR
    with _LOCK:
        if _PREDICTOR is None:
            _PREDICTOR = ZhengPredictor()
        return _PREDICTOR


def zheng_available() -> tuple[bool, str]:
    if not C.VOCAB_FILE.is_file():
        return False, "vocab.json missing (run scripts/export_inference_artifacts.py)"
    if not C.ZHENG_WEIGHTS.is_file():
        return False, f"weights missing ({C.ZHENG_WEIGHTS.name})"
    try:
        import tensorflow  # noqa: F401
    except Exception as e:  # noqa: BLE001
        return False, f"tensorflow not importable: {e}"
    return True, "ready"
