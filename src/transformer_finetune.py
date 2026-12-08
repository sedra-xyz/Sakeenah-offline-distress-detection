"""Level 1 compact transformers (Phase 1 report, Section 7.3) -- run on your own laptop.

Fine-tunes a pretrained model for Task 1 or Task 2, tunes the distress threshold on validation,
quantises it to 8 bits (dynamic int8, Zafrir et al., 2019), and writes predictions in the same
format as the classical models so evaluate_external.py can add them to the results table.

Examples (from the project root):
  pip install -r requirements-transformers.txt
  python src/transformer_finetune.py --model distilbert-base-multilingual-cased --task 1
  python src/transformer_finetune.py --model CAMeL-Lab/bert-base-arabic-camelbert-da --task 1
  python src/transformer_finetune.py --model UBC-NLP/MARBERTv2 --task 2 --seeds 0 1 2

Smoke test without internet (random tiny model, checks that the code runs):
  python src/transformer_finetune.py --model tiny-random --task 1 --epochs 1
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, BertConfig,
                          BertForSequenceClassification, PreTrainedTokenizerFast)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import decide, tune_threshold  # noqa: E402
from noise import add_noise  # noqa: E402
from preprocess import preprocess  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC, HB, OUT = ROOT / "data/processed", ROOT / "data/handbuilt", ROOT / "results/external"


def tiny_random(labels):
    """A 2-layer randomly initialised BERT with a character tokenizer, for offline smoke tests."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    texts = pd.read_csv(PROC / "task1_train.csv").clean.tolist()
    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(texts, trainers.WordPieceTrainer(vocab_size=2000, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]"]))
    hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]")
    cfg = BertConfig(vocab_size=hf_tok.vocab_size, hidden_size=64, num_hidden_layers=2, num_attention_heads=2,
                     intermediate_size=128, num_labels=len(labels))
    return hf_tok, BertForSequenceClassification(cfg)


def load_task(task):
    col = "label" if task == 1 else "group"
    tr = pd.read_csv(PROC / f"task{task}_train.csv")
    va = pd.read_csv(PROC / f"task{task}_val.csv")
    te = pd.read_csv(PROC / f"task{task}_test.csv")
    sak = pd.read_csv(HB / "sakeenah_test.csv")
    ars = pd.read_csv(HB / "arabic_symptom_test.csv")
    kag = pd.read_csv(PROC / "kaggle_phrases.csv")
    ars["group"] = ars.source_en.map(dict(zip(kag.phrase.str.strip(), kag.group)))
    ars["label"] = "distress"
    asr = pd.read_csv(PROC / "kaggle_asr_test.csv")
    tests = {}
    for nz, r in {"clean": 0, "noise10": .1, "noise20": .2}.items():
        tests[("pool_test" if task == 1 else "kaggle_test", nz)] = te.assign(x=te.clean.map(lambda s: add_noise(s, r)))
        tests[("ar_symptom", nz)] = ars.assign(x=ars.text.map(preprocess).map(lambda s: add_noise(s, r)))
        if task == 1:
            tests[("sakeenah", nz)] = sak.assign(x=sak.text.map(preprocess).map(lambda s: add_noise(s, r)))
    tests[("kaggle_asr", "whisper")] = asr.assign(x=asr.asr_text.fillna("").map(preprocess), label="distress")
    tests[("kaggle_asr", "clean")] = asr.assign(x=asr.phrase.map(preprocess), label="distress")
    return tr, va, tests, col


def batches(texts, labels, bs, shuffle, rng):
    idx = np.arange(len(texts))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        yield [texts[k] for k in j], (None if labels is None else torch.tensor([labels[k] for k in j]))


@torch.no_grad()
def scores(model, tok, texts, bs=64):
    model.eval()
    out = []
    for xb, _ in batches(texts, None, bs, False, None):
        enc = tok(xb, padding=True, truncation=True, max_length=64, return_tensors="pt")
        out.append(torch.softmax(model(**enc).logits, -1).numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", type=int, choices=[1, 2], default=1)
    ap.add_argument("--train", choices=["bilingual", "en_only"], default="bilingual")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = ap.parse_args()
    tr, va, tests, col = load_task(args.task)
    if args.train == "en_only":
        tr, va = tr[tr.lang == "en"], va[va.lang == "en"]
    labels = sorted(tr[col].unique())
    l2i = {l: i for i, l in enumerate(labels)}
    tag = args.model.split("/")[-1]
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        if args.model == "tiny-random":
            tok, model = tiny_random(labels)
        else:
            tok = AutoTokenizer.from_pretrained(args.model)
            model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(labels))
        X, y = tr.clean.tolist(), [l2i[l] for l in tr[col]]
        counts = np.bincount(y, minlength=len(labels))
        weights = torch.tensor(len(y) / (len(labels) * np.maximum(counts, 1)), dtype=torch.float)   # class weights
        loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        best, bad, best_state = -1, 0, None
        for ep in range(args.epochs):
            model.train()
            for xb, yb in batches(X, y, args.bs, True, rng):
                enc = tok(xb, padding=True, truncation=True, max_length=64, return_tensors="pt")
                loss = loss_fn(model(**enc).logits, yb)
                loss.backward()
                opt.step()
                opt.zero_grad()
            vs = scores(model, tok, va.clean.tolist())
            from sklearn.metrics import f1_score
            f1 = f1_score(va[col], [labels[i] for i in vs.argmax(1)], average="macro")
            print(f"seed {seed} epoch {ep + 1} val macro-F1 {f1:.3f}", flush=True)
            if f1 > best:
                best, bad = f1, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience:          # early stopping on validation
                    break
        model.load_state_dict(best_state)
        model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)   # 8-bit
        vs = scores(model, tok, va.clean.tolist())
        thr = tune_threshold(vs, va[col].tolist(), labels) if args.task == 1 else None
        # predictions
        for (ts, nz), df in tests.items():
            s = scores(model, tok, df.x.tolist())
            ctx = df.context.tolist() if ts == "sakeenah" else None
            p = decide(s, labels, threshold=thr, contexts=ctx)
            df.assign(pred=p)[[c for c in ["text", "phrase", "label", "group", "lang", "context", "hard_type", "pred"]
                               if c in df.columns or c == "pred"]].to_csv(
                OUT / f"task{args.task}__{tag}-int8__{args.train}__seed{seed}__{ts}__{nz}.csv", index=False)
        # deployment measures
        path = OUT / f"{tag}-int8_task{args.task}.pt"
        torch.save(model.state_dict(), path)
        torch.set_num_threads(1)
        sample = (tests[list(tests)[0]].x.tolist() * 20)[:1050]
        for t in sample[:50]:
            scores(model, tok, [t])
        lat = []
        for t in sample[50:1050]:
            st = time.perf_counter()
            scores(model, tok, [t])
            lat.append((time.perf_counter() - st) * 1000)
        json.dump(dict(model=f"{tag} (8-bit)", train=args.train, task=args.task, seed=seed, threshold=thr, size_mb=os.path.getsize(path) / 1e6,
                       median_ms=float(np.median(lat)), p95_ms=float(np.percentile(lat, 95)), offline=True),
                  open(OUT / f"deploy__{tag}-int8__{args.train}__task{args.task}__seed{seed}.json", "w"))
        print("saved predictions to", OUT)


if __name__ == "__main__":
    main()
