# Recreate the `dl` environment

This matches the conda env **`dl`** on the original machine:

| | |
| --- | --- |
| Python | 3.10.22 (any 3.10.x is fine) |
| TensorFlow | 2.21.0 + Keras 3.12.4 |
| PyTorch | 2.6.0+cu124 (CUDA 12.4) |
| Notebook | Jupyter Notebook 7.6 / JupyterLab via `jupyter` |

On native Windows, TensorFlow 2.11 and later does **not** use the GPU. Training in `zheng2018_cid.ipynb` runs on CPU unless you use WSL2. PyTorch in this env does see a CUDA 12.4 GPU.

Copy `requirements.txt` and this file onto the other machine (or clone the repo).

## 1. Create the env

Install [Miniconda or Anaconda](https://docs.conda.io/en/latest/miniconda.html) if it is not already there, then:

```powershell
conda create -n dl python=3.10 -y
conda activate dl
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Register the kernel so Jupyter can select it:

```powershell
python -m ipykernel install --user --name dl --display-name "Python (dl)"
```

### No NVIDIA GPU

Do not install the CUDA wheel. Remove the `torch==2.6.0+cu124` line and the `--extra-index-url` line from `requirements.txt`, install the rest, then:

```powershell
pip install torch==2.6.0
```

### Linux or macOS

Activation is `conda activate dl` in bash/zsh as well. The CUDA wheel works on Linux with an NVIDIA driver that supports CUDA 12.4. macOS has no CUDA wheel; use the CPU install above.

## 2. Check the install

```powershell
python -c "import tensorflow as tf; import torch; import gensim, sklearn, stanza; print('tf', tf.__version__); print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
```

You want `tf 2.21.0` and `torch 2.6.0+cu124`. `cuda True` only if an NVIDIA GPU and a matching driver are present.

## 3. Extra tools for `zheng2018_cid.ipynb`

Python packages are not enough for the paper pipeline. The notebook also needs:

1. **JDK 11** on `PATH` (`java -version` should report 11). Optional override: `JAVA_HOME`.
2. **Stanford CoreNLP 4.6.0** unzipped in the repo as `stanford-corenlp-4.6.0/`.
3. **English-extra models** at `corenlp-english-extra/stanford-corenlp-models-english-extra.jar`. The notebook copies this jar into the CoreNLP folder on first run. Optional override: `CORENLP_HOME`.

CDR corpus files stay local (they are gitignored):

```
Dataset/
  CDR_Data/CDR_Data/CDR.Corpus.v010516/
    CDR_TrainingSet.PubTator.txt
    CDR_DevelopmentSet.PubTator.txt
    CDR_TestSet.PubTator.txt
```

## 4. Run

```powershell
conda activate dl
cd DocCIDR
jupyter notebook zheng2018_cid.ipynb
```

Run the notebook top to bottom. After the preprocessing cell it should print `NLP_BACKEND = corenlp`.

## 5. Web app (Next.js + Django)

The Python side reuses this env (`requests` is the only package added to `requirements.txt`). The UI needs
**Node.js 20+** (tested with Node 24 and npm 11): `cd APP\frontend; npm install`.
Preparation steps, run commands and API are in [`APP/README.md`](APP/README.md).
