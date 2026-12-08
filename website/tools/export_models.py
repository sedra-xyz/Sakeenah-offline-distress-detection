"""Export the Level 1 phone models to JSON for the website (runs once; the JSON files are already included).

  Task 1: results/models/task1_svm.joblib  (TF-IDF + linear SVM, bilingual, seed 0, from run_experiments.py)
  Task 2: a TF-IDF + linear SVM trained exactly as in run_experiments.run_task2 (bilingual, seed 0),
          because run_experiments.py does not save the Task 2 model.

Also checks the "unsure" band used for the cloud second opinion on the VALIDATION set only
(the Sakeenah test set is never used for choosing anything).

Usage, from the project folder with the project's venv active:
    python website/tools/export_models.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from models import SklearnText  # noqa: E402

OUT = ROOT / "website" / "static" / "models"
THRESHOLD = 0.2409          # results/task1_thresholds.csv, TF-IDF + linear SVM, bilingual (tuned on validation)
UNSURE = dict(distress_floor=0.15, min_confidence=0.40)


def export(pipe, extra):
    feats = pipe.named_steps["feats"].transformer_list
    clf = pipe.named_steps["clf"]
    out = dict(classes=[str(c) for c in clf.classes_], intercept=np.round(clf.intercept_, 5).tolist(), **extra, features=[])
    off = 0
    for name, vec in feats:
        vocab = vec.vocabulary_
        coef = clf.coef_[:, off:off + len(vocab)]
        terms = {t: [round(float(vec.idf_[i]), 4)] + [round(float(x), 4) for x in coef[:, i]] for t, i in vocab.items()}
        out["features"].append(dict(name=name, analyzer=vec.analyzer, ngram_range=list(vec.ngram_range), terms=terms))
        off += len(vocab)
    return out


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p1 = joblib.load(ROOT / "results/models/task1_svm.joblib")
    m1 = export(p1, dict(task=1, model="TF-IDF + linear SVM (bilingual, seed 0)", scores="softmax(decision_function)",
                         distress_threshold=THRESHOLD, context_labels=["yes", "no", "distress"]))
    json.dump(m1, open(OUT / "task1_svm.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))

    t2 = pd.read_csv(ROOT / "data/processed/task2_train.csv")
    m2 = SklearnText("svm", seed=0).fit(t2.clean.tolist(), t2.group.tolist())
    e2 = export(m2.pipe, dict(task=2, model="TF-IDF + linear SVM (bilingual, seed 0)", scores="softmax(decision_function)"))
    json.dump(e2, open(OUT / "task2_svm.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))

    val = pd.read_csv(ROOT / "data/processed/task1_val.csv")
    s = softmax(p1.decision_function(val.clean.fillna("").tolist()))
    pd_, top = s[:, list(p1.classes_).index("distress")], s.max(axis=1)
    det = pd_ >= THRESHOLD
    band = ~det & ((pd_ >= UNSURE["distress_floor"]) | (top < UNSURE["min_confidence"]))
    isd = val.label.values == "distress"
    print(f"validation: {band.mean():.0%} of messages go to the cloud; "
          f"{(band & isd).sum()} of {(isd & ~det).sum()} distress messages missed by the threshold are in the band")
    for f in ("task1_svm.json", "task2_svm.json"):
        print(f, round((OUT / f).stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
