# CID classifier web app (Next.js + Django)

Enter a PMID (annotated by the PubTator3 API) or upload a PubTator / MEDLINE / PubMed XML / BioC XML /
plain-text file. The app shows the seven steps of the pipeline (article, entities, preprocessing, candidate pairs,
network input, model, prediction) and scores every chemical–disease pair with:

- **Zheng et al. 2018** BiLSTM + CNN (Keras, runs on the CPU), and/or
- **PubMedBERT** with entity markers (Contribution A, PyTorch, runs on the NVIDIA GPU).

K filter, threshold and post-processing rules 1 and 2 are applied on top. When the file contains gold `CID`
lines (CDR corpus), precision / recall / F1 are shown.

```
APP/
  Pipeline CID PubMed.html   original static skeleton (kept for reference)
  backend/                   Django + DRF
    cid/                     library extracted from zheng2018_combined.ipynb
    api/, config/            REST endpoints, settings
    tests/                   parity_zheng.py, smoke_api.py
  frontend/                  Next.js (App Router, TypeScript), French UI
scripts/
  export_inference_artifacts.py   vocab.json + config.json for Zheng inference
  train_bert_checkpoint.py        fine-tune one PubMedBERT seed and save it for the app
```

## One-time preparation

All commands from the repo root (`DocCIDR`) with the `dl` environment active (see `ENVIRONMENT.md`).

1. **Zheng artefacts.** The notebook never saved the vocabulary, so rebuild it (fast, deterministic):

   ```powershell
   python scripts\export_inference_artifacts.py
   ```

   It writes `results/artifacts/vocab.json` and `config.json`, and asserts that the vocabulary has exactly the rows of
   `results/embedding_matrices.npz` (10 504 words) and that the embedding rows equal the word2vec vectors.
   `results/main.weights.h5` (the trained main model) is used as is.

2. **PubMedBERT checkpoint.** The notebook trained three seeds but did not keep the weights. Either:

   - run the new cell **"Save the PubMedBERT checkpoint (for the web app)"** at the end of Contribution A in
     `zheng2018_combined.ipynb`, or
   - run `python scripts\train_bert_checkpoint.py` (same recipe, one seed, keeps the best-dev-F1 epoch; about 35 min
     on the RTX A2000, longer if the CPU is busy).

   Both write `results/artifacts/pubmedbert_s1.pt` plus `pubmedbert_tokenizer/` and `pubmedbert_config/`. Until it
   exists, the app works with Zheng only and shows PubMedBERT as unavailable. Set `CID_ARTIFACTS_DIR` to store the
   artefacts somewhere else.

   The checkpoint may also be trained on another machine and copied here: drop the `.pt` file at
   `results/artifacts/pubmedbert_s1.pt`. It must be a `torch.save` dict with a `state_dict` entry (the best-epoch
   weights of the marker classifier, trained with the recipe above), e.g.:

   ```python
   torch.save({"state_dict": best_state,
               "model_name": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
               "n_tokens": len(tokenizer), "max_len": 512},
              "results/artifacts/pubmedbert_s1.pt")
   ```

   Copying `pubmedbert_tokenizer/` and `pubmedbert_config/` as well lets the app run without contacting the
   Hugging Face hub (the tokenizer falls back to downloading the base model otherwise).

3. **NLP backend.** Preprocessing needs the same tokenizer and POS tagger as the training data: JDK 11 on `PATH`
   (or `JAVA_HOME`) and `stanford-corenlp-4.6.0/` in the repo root (see `ENVIRONMENT.md` §3). Without them the
   backend falls back to Stanza, whose tokens differ slightly, so scores can drift. `CID_NLP_BACKEND=corenlp|stanza`
   forces one, `CID_CORENLP_MEMORY` (default `2g`) sizes the Java server.

4. **MeSH tree numbers** for rule 2 are read from `results/mesh_tree_numbers.json` (made by the notebook).

## Run

Terminal 1, the API:

```powershell
cd APP\backend
python manage.py runserver --noreload 8000
```

`--noreload` matters: the auto-reloader would start a second process and load TensorFlow, PyTorch and the Java
server twice. Models are loaded lazily at the first prediction (`CID_PRELOAD=1` loads them at start-up).

Terminal 2, the UI:

```powershell
cd APP\frontend
npm install
npm run dev
```

Open <http://localhost:3000>. Next.js proxies `/api/*` to `http://127.0.0.1:8000` (change with `CID_API_URL`).

Production build: `npm run build; npm start`.

## API

| Method and path | Body | Returns |
| --- | --- | --- |
| `GET /api/models` | | availability, device and defaults (K = 4, threshold 0.5) of both models |
| `POST /api/articles/parse` | `{pmid}`, or `{text, index?}`, or multipart `file` | `{doc, count, index, others}` (first article of the file by default) |
| `POST /api/analyze` | `{doc}` | sentences, token chips, entity tables, candidate pairs with the exact network input rows |
| `POST /api/predict` | `{doc, model: "zheng"\|"bert"\|"both", K, threshold}` | probabilities per pair and per model, decisions, rule flags, P/R/F when gold exists |
| `POST /api/decide` | `{doc, probs, K, threshold}` | the same decisions without running a network (used when the sliders move) |

`doc` is `{pmid, title, abstract, entities: [{start, end, text, type, ids}], cids}` with offsets relative to
`title + " " + abstract`. The server keeps no state: the UI sends the document back each time (the slow
CoreNLP step is cached by content).

## Tests

```powershell
cd APP\backend
python tests\parity_zheng.py --mode cached   # library vs results/results.json (needs only TensorFlow)
python tests\parity_zheng.py --mode e2e      # raw CDR test file -> CoreNLP -> pipeline
python tests\parity_zheng.py --mode api      # same, through the running server
python tests\smoke_api.py [--pmid 10514093] [--model zheng|bert|both]
```

Expected on the CDR test set (`results/results.json`): no rules 36.1 / 66.9 / 46.9, + rule 1 36.6 / 70.4 / 48.2,
final 39.7 / 68.3 / 50.2 (P / R / F).

## Notes

- The K filter follows the notebook: the span of a pair is the number of consecutive sentences that hold both
  entities (Δ + 1), and pairs with span > K are not scored as positives. Gold CIDs beyond K still count as misses.
- PubTator3 annotations are automatic and differ from the manual CDR ones; scores on arbitrary articles are indicative.
- On native Windows TensorFlow has no GPU: Zheng runs on the CPU, PubMedBERT on CUDA (fp16 autocast).
