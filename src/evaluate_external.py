"""Score the predictions written by transformer_finetune.py and llm_eval.py on your laptop.

Reads results/external/*.csv and writes results/external_results.csv with the same measures as
the classical models, so the rows can be added to the main results table (report Section 5).
Usage:  python src/evaluate_external.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import bootstrap_recall_ci, classification_scores, distress_scores  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "results/external"
T1 = ["distress", "yes", "no", "question", "normal"]


def score(df, model, testset, condition, task):
    rows = []
    if task == 1:
        y, p = df.label.tolist(), df.pred.tolist()
        lo, hi = bootstrap_recall_ci(y, p)
        r = dict(task=1, model=model, testset=testset, condition=condition, n=len(df), **distress_scores(y, p),
                 recall_ci_low=lo, recall_ci_high=hi, **classification_scores(y, p, [l for l in T1 if l in set(y)]))
        if "hard_type" in df:
            hard = df.hard_type.fillna("") != ""
            r["hard_case_acc"] = float((df.pred[hard] == df.label[hard]).mean())
        rows.append(r)
        if "lang" in df and df.lang.nunique() > 1:
            for lang, d in df.groupby("lang"):
                rows += score(d.drop(columns=["lang"]), model, f"{testset}_{lang}", condition, 1)
    else:
        y = df.group.tolist()
        p = (df.pred_symptom if "pred_symptom" in df else df.pred).fillna("none").tolist()
        rows.append(dict(task=2, model=model, testset=testset, condition=condition, n=len(df),
                         **classification_scores(y, p, sorted(set(y)))))
    return rows


def main():
    rows = []
    for f in sorted(EXT.glob("*.csv")):
        parts = f.stem.split("__")
        df = pd.read_csv(f)
        if parts[0] == "llm":                      # llm__<model>__<testset>
            model, ts = parts[1], parts[2]
            rows += score(df, model, ts, "whisper" if ts == "kaggle_asr" else "clean", 1)
            if "group" in df and df.group.notna().any():
                d = df[df.group.notna()]
                rows += score(d, model, ts, "whisper" if ts == "kaggle_asr" else "clean", 2)
        else:                                      # task<k>__<model>__<train>__seed<s>__<testset>__<cond>
            task, model, train, seed, ts, cond = parts
            r = score(df, f"{model} [{train}]", ts, cond, int(task[-1]))
            for x in r:
                x["seed"] = int(seed.replace("seed", ""))
            rows += r
    out = pd.DataFrame(rows)
    deploy = [json.load(open(f)) for f in EXT.glob("deploy__*.json")]
    out.to_csv(ROOT / "results/external_results.csv", index=False)
    pd.DataFrame(deploy).to_csv(ROOT / "results/external_deployment.csv", index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
