"""Insert a 'save the PubMedBERT checkpoint' cell after the Contribution A seed loop."""
import json
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / "zheng2018_combined.ipynb"
nb = json.loads(NB.read_text(encoding="utf-8"))

MARK = "# Save the PubMedBERT checkpoint for the web app"
if any(MARK in "".join(c["source"]) for c in nb["cells"]):
    raise SystemExit("cell already present")

md = """### Save the PubMedBERT checkpoint (for the web app)

The seed loop above keeps scores but not the weights. This cell fine-tunes **one seed** again and writes
`results/artifacts/pubmedbert_s1.pt` (+ tokenizer and config) for `APP/backend`.
Skip it if you already ran `python scripts/train_bert_checkpoint.py` (about 35 min on the A2000)."""

code = '''# Save the PubMedBERT checkpoint for the web app
# Re-trains seed 1 with the same recipe as train_one() and stores the best-dev-F1 weights.
import sys
sys.path.insert(0, str(REPO_ROOT / "APP" / "backend"))
from cid import config as CIDCFG
from cid.bert_model import save_best_state

CKPT = CIDCFG.BERT_CHECKPOINT
if CKPT.is_file():
    print("Checkpoint already exists:", CKPT, "(delete it to retrain)")
else:
    random.seed(1); np.random.seed(1); torch.manual_seed(1); torch.cuda.manual_seed_all(1)
    ck_model = MarkerClassifier().to(DEVICE)
    ck_opt = torch.optim.AdamW(ck_model.parameters(), lr=LR, weight_decay=0.01)
    ck_updates = EPOCHS * math.ceil(len(train_ex) / (BATCH_SIZE * GRAD_ACCUM))
    ck_sched = get_linear_schedule_with_warmup(ck_opt, int(0.1 * ck_updates), ck_updates)
    ck_scaler = torch.amp.GradScaler("cuda", enabled=USE_FP16)
    ck_loss = nn.CrossEntropyLoss()
    ck_best, ck_bad = -1.0, 0
    for epoch in range(EPOCHS):
        ck_model.train(); ck_opt.zero_grad()
        for step, (ids, mask, y) in enumerate(batches(train_ex, BATCH_SIZE, shuffle=True)):
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_FP16):
                loss = ck_loss(ck_model(ids.to(DEVICE), mask.to(DEVICE)).float(), y.to(DEVICE)) / GRAD_ACCUM
            ck_scaler.scale(loss).backward()
            if (step + 1) % GRAD_ACCUM == 0:
                ck_scaler.unscale_(ck_opt)
                torch.nn.utils.clip_grad_norm_(ck_model.parameters(), 1.0)
                ck_scaler.step(ck_opt); ck_scaler.update()
                ck_opt.zero_grad(); ck_sched.step()
        p, r, f = prf(to_pairs(dev_ex, predict(ck_model, dev_ex)), gold_dev)
        print(f"  epoch {epoch + 1}: dev P/R/F = {p} / {r} / {f}")
        if f > ck_best:
            ck_best, ck_bad = f, 0
            state = {k: v.detach().cpu().clone() for k, v in ck_model.state_dict().items()}
            save_best_state(state, ck_model, tokenizer, meta={"seed": 1, "dev_f1": f, "epoch": epoch + 1})
            print("  checkpoint saved")
        else:
            ck_bad += 1
            if ck_bad >= PATIENCE:
                break
    del ck_model, ck_opt; gc.collect(); torch.cuda.empty_cache()
    print("Saved", CKPT)
'''

def lines(s):
    parts = s.split("\n")
    return [p + "\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])

# insert after the seed-loop cell (the one that calls train_one(seed))
idx = next(i for i, c in enumerate(nb["cells"]) if "train_one(seed)" in "".join(c["source"]) and c["cell_type"] == "code" and "for seed in SEEDS" in "".join(c["source"]))
md_cell = {"cell_type": "markdown", "metadata": {}, "source": lines(md)}
code_cell = {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines(code)}
nb["cells"][idx + 1:idx + 1] = [md_cell, code_cell]
NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("inserted after cell", idx, "-> total cells", len(nb["cells"]))
