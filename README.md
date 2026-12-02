# DocCIDR

A reproduction and interactive classifier for **document-level chemical-induced disease (CID) relation extraction**, based on:

> Zheng et al. (2018). *An effective neural model extracting document-level chemical-induced disease relations from biomedical literature.*  
> [Journal of Biomedical Informatics](https://doi.org/10.1016/j.jbi.2018.05.001)

For each PubMed abstract, the task is to decide whether a chemical–disease pair expresses a **chemical-induced disease** relation. The project contains the notebook implementation, the training/export scripts, and a web application that runs the two models interactively.

## What is implemented

- **Zheng et al. 2018 model**: word/POS embeddings, three BiLSTM views (abstract, neighbouring-sentence CNN, title), K filter, and post-processing rules 1 and 2.
- **Contribution A / PubMedBERT model**: PubMedBERT fine-tuned with `[CHEM]`, `[/CHEM]`, `[DIS]`, and `[/DIS]` entity markers.
- **Web application**: Next.js/TypeScript frontend with a Django/DRF backend.
  - Enter a PMID and retrieve MeSH annotations through PubTator3, or upload/paste PubTator, MEDLINE, PubMed XML, BioC XML, or plain text.
  - Inspect the seven pipeline stages: article extraction, entities, preprocessing, candidate pairs, network input, model architecture, and prediction.
  - Choose **Zheng LSTM + CNN**, **PubMedBERT**, or **both**.
  - Adjust the **K filter** and **decision threshold**.
  - View P(CID), rule badges, and per-article precision/recall/F1 when gold CID relations are available.

## Repository layout

| Path | Purpose |
|---|---|
| `zheng2018_combined.ipynb` | Main notebook: data preparation, preprocessing, Zheng training/evaluation, experiments, and Contribution A (PubMedBERT). |
| `APP/` | Interactive CID classifier web application. |
| `APP/backend/` | Django/DRF API and reusable `cid/` inference library. |
| `APP/frontend/` | Next.js/TypeScript interface. |
| `APP/Pipeline CID PubMed.html` | Original static pipeline skeleton. |
| `scripts/export_inference_artifacts.py` | Rebuilds the Zheng vocabulary and inference metadata. |
| `scripts/train_bert_checkpoint.py` | Trains one PubMedBERT seed and saves it for web inference. |
| `Dataset/` | Local CDR corpus downloaded by the notebook. |
| `results/` | Trained weights, embeddings, predictions, evaluation results, and web-app artefacts. |
| `ENVIRONMENT.md` | Instructions for recreating the Python environment. |
| `requirements.txt` | Python dependencies, including Django, TensorFlow, PyTorch, and Hugging Face packages. |

## Quick start

### 1. Prepare the Python environment

Follow [`ENVIRONMENT.md`](ENVIRONMENT.md) to recreate the `dl` Conda environment, then install the requirements:

```powershell
conda activate dl
pip install -r requirements.txt
```

The notebook also requires JDK 11 and Stanford CoreNLP 4.6.0 for paper-faithful preprocessing. It can fall back to Stanza if Java/CoreNLP is unavailable.

### 2. Run the notebook

Open `zheng2018_combined.ipynb` and run it from the top. It prepares the CDR corpus, builds and saves embeddings, trains the Zheng model, evaluates it on the test set, and then runs the PubMedBERT Contribution A experiments.

The current tuned results saved by the notebook include:

| Zheng model | Precision | Recall | F1 |
|---|---:|---:|---:|
| No post-processing | 36.1 | 66.9 | 46.9 |
| + Rule 1 | 36.6 | 70.4 | 48.2 |
| + Rule 1 and Rule 2 | 39.7 | 68.3 | 50.2 |

The API was checked against these results on the CDR test set.

### 3. Prepare web-app artefacts

The Zheng vocabulary was not saved by the notebook, so export it before running the web application:

```powershell
python scripts\export_inference_artifacts.py
```

This writes:

```text
results/artifacts/vocab.json
results/artifacts/config.json
```

For PubMedBERT, either run the **“Save the PubMedBERT checkpoint”** cell in Contribution A, or run:

```powershell
python scripts\train_bert_checkpoint.py
```

Both expect this layout:

```text
results/artifacts/
├── pubmedbert_s1.pt
├── pubmedbert_config/
└── pubmedbert_tokenizer/
```

A checkpoint trained on another machine can be copied to the same location. It must be a `torch.save(...)` dictionary containing `state_dict`, following the format used by `scripts/train_bert_checkpoint.py` and `APP/backend/cid/bert_model.py`.

## Run the web application

Start the Django API in one terminal:

```powershell
cd APP\backend
python manage.py runserver --noreload 8000
```

Then start the Next.js frontend in another terminal:

```powershell
cd APP\frontend
npm install
npm run dev
```

Open <http://localhost:3000>.

The frontend proxies `/api/*` requests to the Django API on `http://127.0.0.1:8000`. Use the `CID_API_URL` environment variable in `APP/frontend/next.config.ts` if the API runs elsewhere.

## Tests

From `APP/backend`:

```powershell
# Zheng inference library compared with results/results.json
python tests\parity_zheng.py --mode cached

# Raw CDR test file -> CoreNLP -> pipeline
python tests\parity_zheng.py --mode e2e

# Same CDR test run through the running Django API
python tests\parity_zheng.py --mode api

# Smoke test of the API endpoints
python tests\smoke_api.py
```

## Important notes

- TensorFlow on native Windows is CPU-only, so the Zheng model runs on CPU while PyTorch can use the NVIDIA GPU.
- Both models load lazily and are cached by the Django process; `--noreload` prevents the development server from starting a second copy of the model stack.
- Large corpus files, trained weights, embeddings, predictions, checkpoints, Node modules, and other generated artefacts are excluded with `.gitignore`.
- The `Dataset/` CDR corpus is kept locally and is not intended to be committed.
