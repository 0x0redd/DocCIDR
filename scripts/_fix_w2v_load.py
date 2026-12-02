"""Patch zheng2018_combined.ipynb to load gensim models across numpy versions."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
p = ROOT / "zheng2018_combined.ipynb"
nb = json.loads(p.read_text(encoding="utf-8"))

HELPER = '''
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
        npickle.__randomstate_ctor = lambda bit_generator_name="MT19937", bit_generator_ctor=_bit_generator_ctor: _DummyRNG()
        npickle.__generator_ctor = lambda bit_generator_name="MT19937", bit_generator_ctor=_bit_generator_ctor: _DummyRNG()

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
'''

old_load_word = '        w2v = Word2Vec.load(str(WORD_MODEL_PATH))\n'
new_load_word = '        w2v = load_word2vec_compat(WORD_MODEL_PATH)\n'
old_load_pos = '        pos2v = Word2Vec.load(str(POS_MODEL_PATH))\n'
new_load_pos = '        pos2v = load_word2vec_compat(POS_MODEL_PATH)\n'

patched = 0
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    s = "".join(c.get("source", []))
    if "WORD_MODEL_PATH = EMB_DIR" not in s or "Word2Vec.load" not in s:
        continue
    if "def load_word2vec_compat" not in s:
        # Insert helper just before WORD_MODEL_PATH assignment
        s = s.replace(
            "    WORD_MODEL_PATH = EMB_DIR / \"w2v_word.model\"\n",
            HELPER + "\n    WORD_MODEL_PATH = EMB_DIR / \"w2v_word.model\"\n",
            1,
        )
    s = s.replace(old_load_word, new_load_word)
    s = s.replace(old_load_pos, new_load_pos)
    # Also save portable KeyedVectors once after successful load (optional, cheap)
    if "w2v.wv.save" not in s and "loaded with numpy-compat" not in s:
        s = s.replace(
            new_load_word
            + "        embedding_matrix, w_hits = _matrix_from_w2v(w2v, word2idx, WORD_DIM)\n",
            new_load_word
            + "        kv_path = EMB_DIR / \"w2v_word.kv\"\n"
            + "        if not kv_path.is_file():\n"
            + "            w2v.wv.save(str(kv_path))\n"
            + "        embedding_matrix, w_hits = _matrix_from_w2v(w2v, word2idx, WORD_DIM)\n",
        )
        s = s.replace(
            new_load_pos
            + "        pos_embedding_matrix, p_hits = _matrix_from_w2v(pos2v, pos2idx, POS_DIM)\n",
            new_load_pos
            + "        kv_pos = EMB_DIR / \"w2v_pos.kv\"\n"
            + "        if not kv_pos.is_file():\n"
            + "            pos2v.wv.save(str(kv_pos))\n"
            + "        pos_embedding_matrix, p_hits = _matrix_from_w2v(pos2v, pos2idx, POS_DIM)\n",
        )
    if not s.endswith("\n"):
        s += "\n"
    nb["cells"][i]["source"] = s.splitlines(keepends=True)
    patched += 1
    print("patched cell", i)

if patched != 1:
    raise SystemExit(f"expected 1 cell, got {patched}")

p.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("saved", p)
