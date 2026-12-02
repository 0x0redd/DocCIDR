"""Fine-tune ONE PubMedBERT seed (same recipe as Contribution A in zheng2018_combined.ipynb)
and save the best-dev-F1 epoch to results/artifacts/pubmedbert_s1.pt for the web app.

The notebook trained three seeds but did not keep their weights. The notebook also has a cell
"Save the PubMedBERT checkpoint" that does the same from its own in-memory data; use whichever
you prefer. About 35 minutes on an RTX A2000 8 GB.

Run:  python scripts/train_bert_checkpoint.py [--seed 1] [--epochs 5] [--force]
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "APP" / "backend"))

from cid import config as C  # noqa: E402
from cid.bert_model import load_tokenizer, make_marker_classifier, marked_text, save_best_state  # noqa: E402
from cid.preprocess import candidate_pairs  # noqa: E402

MAX_LEN, BATCH_SIZE, GRAD_ACCUM, LR, PATIENCE = C.BERT_MAX_LEN, 4, 2, 2e-5, 2


def prf(pred: set, gold: set) -> tuple[float, float, float]:
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return round(100 * p, 1), round(100 * r, 1), round(100 * f, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--force", action="store_true", help="retrain even if the checkpoint exists")
    args = ap.parse_args()

    if C.BERT_CHECKPOINT.is_file() and not args.force:
        raise SystemExit(f"{C.BERT_CHECKPOINT} already exists (use --force to retrain)")

    import torch
    from torch import nn
    from transformers import get_linear_schedule_with_warmup

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"
    print("device:", device, "| fp16:", use_fp16, flush=True)

    with open(C.RESULTS_DIR / "prepared_docs.pkl", "rb") as f:
        train_docs, dev_docs, test_docs = pickle.load(f)
    split = json.loads((C.RESULTS_DIR / "split.json").read_text())
    by_pmid = {d["pmid"]: d for d in train_docs + dev_docs + test_docs}
    new_train_docs = [by_pmid[p] for p in split["train"]]
    new_dev_docs = [by_pmid[p] for p in split["dev"]]
    gold_dev = {(d["pmid"], c, s) for d in new_dev_docs for (c, s) in d["cids"]}

    tokenizer = load_tokenizer(prefer_saved=False)
    chem_id, dis_id = tokenizer.convert_tokens_to_ids(["[CHEM]", "[DIS]"])

    def make_examples(docs, k_limit):
        texts, examples = [], []
        for doc in docs:
            for c, d, label, _ in candidate_pairs(doc, k_limit):
                texts.append(marked_text(doc, c, d))
                examples.append({"pmid": doc["pmid"], "chem": c, "dis": d, "label": label})
        encoded = tokenizer(texts, truncation=True, max_length=MAX_LEN)["input_ids"]
        for ex, ids in zip(examples, encoded):
            ex["input_ids"] = ids
        return examples

    train_ex = make_examples(new_train_docs, None)
    dev_ex = make_examples(new_dev_docs, C.K_WINDOW)
    print(f"pairs: train {len(train_ex)}, dev {len(dev_ex)}", flush=True)

    def batches(examples, batch_size, shuffle):
        order = list(range(len(examples)))
        if shuffle:
            random.shuffle(order)
        for i in range(0, len(order), batch_size):
            chunk = [examples[j] for j in order[i:i + batch_size]]
            length = max(len(e["input_ids"]) for e in chunk)
            ids = torch.full((len(chunk), length), tokenizer.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(chunk), length), dtype=torch.long)
            for k, e in enumerate(chunk):
                ids[k, :len(e["input_ids"])] = torch.tensor(e["input_ids"])
                mask[k, :len(e["input_ids"])] = 1
            yield ids, mask, torch.tensor([e["label"] for e in chunk], dtype=torch.long)

    def predict(model, examples):
        model.eval()
        probs = []
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16):
            for ids, mask, _ in batches(examples, 16, shuffle=False):
                logits = model(ids.to(device), mask.to(device))
                probs += torch.softmax(logits.float(), dim=-1)[:, 1].tolist()
        return np.array(probs)

    def to_pairs(examples, probs, thr=C.THRESHOLD):
        return {(e["pmid"], e["chem"], e["dis"]) for e, p in zip(examples, probs) if p >= thr}

    seed = args.seed
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = make_marker_classifier()(tokenizer, chem_id, dis_id, pretrained=True,
                                     gradient_checkpointing=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    updates = args.epochs * math.ceil(len(train_ex) / (BATCH_SIZE * GRAD_ACCUM))
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * updates), updates)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    loss_fn = nn.CrossEntropyLoss()

    best_f, best_state, bad = -1.0, None, 0
    for epoch in range(args.epochs):
        model.train()
        start, total = time.time(), 0.0
        optimizer.zero_grad()
        for step, (ids, mask, y) in enumerate(batches(train_ex, BATCH_SIZE, shuffle=True)):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16):
                loss = loss_fn(model(ids.to(device), mask.to(device)).float(), y.to(device)) / GRAD_ACCUM
            scaler.scale(loss).backward()
            total += loss.item() * GRAD_ACCUM
            if (step + 1) % GRAD_ACCUM == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer); scaler.update()
                optimizer.zero_grad(); scheduler.step()
            if step % 200 == 0:
                print(f"  epoch {epoch + 1} step {step}/{math.ceil(len(train_ex) / BATCH_SIZE)}", flush=True)
        p, r, f = prf(to_pairs(dev_ex, predict(model, dev_ex)), gold_dev)
        print(f"epoch {epoch + 1}: loss {total / (step + 1):.4f} | dev P/R/F = {p} / {r} / {f} "
              f"| {time.time() - start:.0f} s", flush=True)
        if f > best_f:
            best_f, bad = f, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            save_best_state(best_state, model, tokenizer,
                            meta={"seed": seed, "dev_f1": best_f, "epoch": epoch + 1})
            print("  saved checkpoint (best dev F1 so far)", flush=True)
        else:
            bad += 1
            if bad >= PATIENCE:
                print("early stopping", flush=True)
                break
    print(f"done: best dev F1 {best_f}; checkpoint {C.BERT_CHECKPOINT}", flush=True)


if __name__ == "__main__":
    main()
