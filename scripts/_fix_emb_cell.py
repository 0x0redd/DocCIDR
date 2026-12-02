"""Fix broken indentation in the embeddings cell of zheng2018_combined.ipynb."""
import json
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "zheng2018_combined.ipynb"
nb = json.loads(p.read_text(encoding="utf-8"))

NEW = r'''# ---------------------------------------------------------------------------
# Word / POS embeddings — Zheng et al. §3.2 (PubTator pretraining + CDR)
# ---------------------------------------------------------------------------
# Paper: word2vec on ~22 GB PubTator bioconcepts *offsets* texts + CDR;
#        POS2vec on a random ~1/5 of that corpus (~4.6 GB), 43 PTB tags.
#
# NCBI retired bioconcepts2pubtator_offsets.gz. Current equivalent with text:
#   PubTator3 BioCXML  (https://ftp.ncbi.nlm.nih.gov/pub/lu/PubTator3/BioCXML.0.tar.gz)
#
# Build once (long; ~18 GB download + training):
#   source dl/bin/activate
#   python scripts/build_pubtator_embeddings.py --download
# Optional faster partial run: add  --max-docs 100000
# ---------------------------------------------------------------------------

from gensim.models import Word2Vec


def load_word2vec_compat(path):
    """Load a gensim Word2Vec saved under another numpy (BitGenerator pickle mismatch)."""
    path = Path(path)
    try:
        return Word2Vec.load(str(path))
    except Exception as first_err:
        import pickle
        from numpy.random import _pickle as npickle
        from gensim.utils import SaveLoad

        class _DummyRNG:
            def __init__(self, *a, **k):
                pass
            def __setstate__(self, state):
                pass
            def __getstate__(self):
                return {}
            def seed(self, *a, **k):
                pass

        def _bit_generator_ctor(bit_generator_name="MT19937"):
            return _DummyRNG()

        npickle.__bit_generator_ctor = _bit_generator_ctor
        npickle.__randomstate_ctor = (
            lambda bit_generator_name="MT19937", bit_generator_ctor=_bit_generator_ctor: _DummyRNG()
        )
        npickle.__generator_ctor = (
            lambda bit_generator_name="MT19937", bit_generator_ctor=_bit_generator_ctor: _DummyRNG()
        )

        class _CompatUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if name in ("RandomState", "Generator", "MT19937", "SeedSequence",
                            "BitGenerator", "Philox", "PCG64", "SFC64") and "numpy" in module:
                    return _DummyRNG
                return super().find_class(module, name)

        with open(path, "rb") as f:
            model = _CompatUnpickler(f, encoding="latin1").load()
        compress, subname = SaveLoad._adapt_by_suffix(str(path))
        try:
            model._load_specials(str(path), None, compress, subname)
        except FileNotFoundError:
            pass
        print(f"  loaded with numpy-compat fallback ({type(first_err).__name__})")
        return model


if EMB_CACHE.is_file():
    saved = np.load(EMB_CACHE)
    embedding_matrix, pos_embedding_matrix = saved["word"], saved["pos"]
    assert embedding_matrix.shape[0] == len(word2idx), "vocabulary changed: delete " + str(EMB_CACHE)
    print("Loaded embedding matrices from", EMB_CACHE)
else:
    EMB_DIR = REPO_ROOT / "embeddings"
    WORD_MODEL_PATH = EMB_DIR / "w2v_word.model"
    POS_MODEL_PATH = EMB_DIR / "w2v_pos.model"

    def _matrix_from_w2v(model, vocab, dim):
        mat = np.random.normal(0, 0.1, (len(vocab), dim)).astype("float32")
        mat[0] = 0
        hits = 0
        for tok, index in vocab.items():
            if tok in model.wv:
                mat[index] = model.wv[tok]
                hits += 1
        return mat, hits

    if WORD_MODEL_PATH.is_file():
        print("Loading PubTator(+CDR) word2vec:", WORD_MODEL_PATH)
        w2v = load_word2vec_compat(WORD_MODEL_PATH)
        kv_path = EMB_DIR / "w2v_word.kv"
        if not kv_path.is_file():
            w2v.wv.save(str(kv_path))
        embedding_matrix, w_hits = _matrix_from_w2v(w2v, word2idx, WORD_DIM)
        print(f"  word OOV coverage: {w_hits}/{len(word2idx)} ({100*w_hits/max(1,len(word2idx)):.1f}% in-vocab hits)")
    else:
        print("WARNING: missing", WORD_MODEL_PATH)
        print("  Falling back to CDR-only word2vec. Run:")
        print("    python scripts/build_pubtator_embeddings.py --download")
        w2v_word_sents = []
        for doc in train_docs + dev_docs + test_docs:
            for words, tags in render(doc, None, None):
                if words:
                    w2v_word_sents.append(words)
        w2v = Word2Vec(
            w2v_word_sents, vector_size=WORD_DIM, window=5, min_count=1, epochs=20, seed=42, workers=4
        )
        embedding_matrix, w_hits = _matrix_from_w2v(w2v, word2idx, WORD_DIM)
        print(f"  CDR-only hits: {w_hits}/{len(word2idx)}")

    if POS_MODEL_PATH.is_file():
        print("Loading PubTator POS2vec:", POS_MODEL_PATH)
        pos2v = load_word2vec_compat(POS_MODEL_PATH)
        kv_pos = EMB_DIR / "w2v_pos.kv"
        if not kv_pos.is_file():
            pos2v.wv.save(str(kv_pos))
        pos_embedding_matrix, p_hits = _matrix_from_w2v(pos2v, pos2idx, POS_DIM)
        print(f"  POS OOV coverage: {p_hits}/{len(pos2idx)} ({100*p_hits/max(1,len(pos2idx)):.1f}% in-vocab hits)")
    else:
        print("WARNING: missing", POS_MODEL_PATH, "— POS2vec on CDR tag sequences")
        w2v_pos_sents = []
        for doc in train_docs + dev_docs + test_docs:
            for words, tags in render(doc, None, None):
                if tags:
                    w2v_pos_sents.append(tags)
        pos2v = Word2Vec(
            w2v_pos_sents, vector_size=POS_DIM, window=5, min_count=1, epochs=20, seed=42, workers=4
        )
        pos_embedding_matrix, p_hits = _matrix_from_w2v(pos2v, pos2idx, POS_DIM)
        print(f"  CDR-only POS hits: {p_hits}/{len(pos2idx)}")

    np.savez(EMB_CACHE, word=embedding_matrix, pos=pos_embedding_matrix)

    # The full word2vec models can take several GB of RAM. Only the two small matrices
    # above are needed from here on, so the models are deleted.
    for name in ["w2v", "pos2v", "w2v_word_sents", "w2v_pos_sents"]:
        globals().pop(name, None)
    gc.collect()

print("word emb", embedding_matrix.shape, "| POS emb", pos_embedding_matrix.shape)
print("RAM used by this kernel:", ram(), "GB")
'''

patched = 0
for i, c in enumerate(nb["cells"]):
    s = "".join(c.get("source", []))
    if "load_word2vec_compat" in s and "WORD_MODEL_PATH" in s:
        if not NEW.endswith("\n"):
            NEW_TEXT = NEW + "\n"
        else:
            NEW_TEXT = NEW
        nb["cells"][i]["source"] = NEW_TEXT.splitlines(keepends=True)
        nb["cells"][i]["outputs"] = []
        nb["cells"][i]["execution_count"] = None
        patched += 1
        print("fixed cell", i)

if patched != 1:
    raise SystemExit(f"expected 1 cell, got {patched}")

p.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("saved", p)

# sanity: loading code must not sit inside the function after return
s = "".join(nb["cells"][i]["source"] for i, c in enumerate(nb["cells"]) if "load_word2vec_compat" in "".join(c.get("source", [])))
assert "else:\n    EMB_DIR" in s or 'else:\n    EMB_DIR = REPO_ROOT / "embeddings"' in s
assert "w2v = load_word2vec_compat(WORD_MODEL_PATH)" in s
print("structure ok")
