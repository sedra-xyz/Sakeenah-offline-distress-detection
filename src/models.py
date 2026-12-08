"""Level 1 (phone) classical models: TF-IDF + Logistic Regression, TF-IDF + linear SVM, fastText.

All models expose predict_scores(texts) -> (n, k) array over self.classes_, so that the same
decision rule (threshold tuning on distress, context of the last question) applies to every model.
"""
import os
import subprocess
import sys
import tempfile

import fasttext
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

fasttext.FastText.eprint = lambda *a, **k: None     # silence fastText warnings


def tfidf_features():
    # word 1-2-grams + character 2-5-grams (char_wb keeps n-grams inside word boundaries)
    return FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True,
                                 token_pattern=r"(?u)\b\w+\b")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class SklearnText:
    def __init__(self, kind="lr", class_weight="balanced", seed=0):
        self.kind, self.seed = kind, seed
        clf = (LogisticRegression(C=10, max_iter=3000, class_weight=class_weight, random_state=seed)
               if kind == "lr" else LinearSVC(C=0.5, class_weight=class_weight, random_state=seed))
        self.pipe = Pipeline([("feats", tfidf_features()), ("clf", clf)])

    @property
    def name(self):
        return {"lr": "TF-IDF + Logistic Regression", "svm": "TF-IDF + linear SVM"}[self.kind]

    def fit(self, texts, labels):
        self.pipe.fit(texts, labels)
        self.classes_ = list(self.pipe.classes_)
        return self

    def predict_scores(self, texts):
        if self.kind == "lr":
            return self.pipe.predict_proba(texts)
        return _softmax(self.pipe.decision_function(texts))

    def save(self, path):
        joblib.dump(self.pipe, path, compress=3)
        return os.path.getsize(path)


class FastTextModel:
    name = "fastText"

    def __init__(self, seed=0, quantize=True):
        self.seed, self.quantize = seed, quantize

    def fit(self, texts, labels, class_weight=True):
        labels = list(labels)
        self.classes_ = sorted(set(labels))
        reps = {c: 1 for c in self.classes_}
        if class_weight:                          # fastText has no class weights: oversample rare classes
            counts = {c: labels.count(c) for c in self.classes_}
            reps = {c: max(1, round(max(counts.values()) / counts[c])) for c in self.classes_}
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
            for t, l in zip(texts, labels):
                for _ in range(reps[l]):
                    f.write(f"__label__{l.replace(' ', '_')} {t}\n")
            path = f.name
        # Train in a fresh process: inside the long experiment process fastText occasionally reported
        # "Encountered NaN" although the same data trains fine on its own.
        out = path[:-4] + (".ftz" if self.quantize else ".bin")
        code = (
            "import sys, fasttext\n"
            "p, out, seed, q = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] == '1'\n"
            "for lr in (0.2, 0.1, 0.05):\n"
            "    try:\n"
            "        m = fasttext.train_supervised(p, epoch=30, lr=lr, wordNgrams=2, minn=2, maxn=5, dim=50,\n"
            "                                      bucket=200000, loss='softmax', thread=1, seed=seed, verbose=0)\n"
            "        break\n"
            "    except RuntimeError:\n"
            "        continue\n"
            "if q:\n"
            "    m.quantize(input=p, retrain=True, qnorm=True, cutoff=50000, thread=1, verbose=0)\n"
            "m.save_model(out)\n"
            "print(lr)\n")
        res = subprocess.run([sys.executable, "-c", code, path, out, str(self.seed), "1" if self.quantize else "0"],
                             capture_output=True, text=True, check=True)
        self.lr = float(res.stdout.strip().splitlines()[-1])
        self.model = fasttext.load_model(out)
        os.unlink(path)
        os.unlink(out)
        return self

    def predict_scores(self, texts):
        idx = {c.replace(" ", "_"): i for i, c in enumerate(self.classes_)}
        out = np.zeros((len(texts), len(self.classes_)))
        labs, probs = self.model.predict([t.replace("\n", " ") for t in texts], k=-1)
        for r, (ls, ps) in enumerate(zip(labs, probs)):
            for l, p in zip(ls, ps):
                out[r, idx[l.replace("__label__", "")]] = p
        return out

    def save(self, path):
        self.model.save_model(path)
        return os.path.getsize(path)


# ------------------------------------------------------------------ decision rules (Phase 1, 7.4)
CONTEXT_LABELS = ["yes", "no", "distress"]


def decide(scores, classes, threshold=None, contexts=None, pos="distress"):
    """Argmax, with optional distress threshold and optional last-question context restriction."""
    scores = np.array(scores, dtype=float)
    ci = {c: i for i, c in enumerate(classes)}
    preds = []
    for r, s in enumerate(scores):
        s = s.copy()
        if contexts is not None and contexts[r] == "help_q":
            mask = np.array([c in CONTEXT_LABELS for c in classes])
            s[~mask] = -np.inf
        if threshold is not None and pos in ci and s[ci[pos]] >= threshold:
            preds.append(pos)
            continue
        if threshold is not None and pos in ci:
            s[ci[pos]] = -np.inf if np.isfinite(s).sum() > 1 else s[ci[pos]]
        preds.append(classes[int(np.argmax(s))])
    return preds


def tune_threshold(scores, y_true, classes, target_recall=0.95, pos="distress"):
    """Highest distress-probability threshold that still gives recall >= target on validation."""
    p = np.array(scores)[:, classes.index(pos)]
    yt = np.array(y_true) == pos
    best = None
    for t in np.unique(np.round(p, 4))[::-1]:
        if (p[yt] >= t).mean() >= target_recall:
            best = float(t)
            break
    return best if best is not None else float(p[yt].min())
