"""Evaluation measures (Phase 1 report, Section 8)."""
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, f1_score, fbeta_score, precision_score, recall_score


def distress_scores(y_true, y_pred, pos="distress"):
    yt = np.array(y_true) == pos
    yp = np.array(y_pred) == pos
    if yt.sum() == 0:
        return dict(recall=np.nan, miss_rate=np.nan, precision=np.nan, f2=np.nan)
    rec = recall_score(yt, yp, zero_division=0)
    return dict(recall=rec, miss_rate=1 - rec, precision=precision_score(yt, yp, zero_division=0),
                f2=fbeta_score(yt, yp, beta=2, zero_division=0))


def classification_scores(y_true, y_pred, labels=None):
    labels = labels or sorted(set(y_true))
    out = dict(accuracy=float(np.mean(np.array(y_true) == np.array(y_pred))),
               macro_f1=f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    for lab, f in zip(labels, f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)):
        out[f"f1_{lab}"] = f
    return out


def bootstrap_recall_ci(y_true, y_pred, pos="distress", n=2000, seed=0):
    """95% CI of distress recall by resampling the distress items of the test set."""
    yt, yp = np.array(y_true), np.array(y_pred)
    hits = (yp[yt == pos] == pos).astype(float)
    if len(hits) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    boots = rng.choice(hits, size=(n, len(hits)), replace=True).mean(axis=1)
    return tuple(np.percentile(boots, [2.5, 97.5]))


def mcnemar(y_true, pred_a, pred_b):
    """Exact McNemar test on the items where exactly one of the two models is correct."""
    yt = np.array(y_true)
    a, b = np.array(pred_a) == yt, np.array(pred_b) == yt
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return dict(a_only=n01, b_only=n10, p_value=p)


def confusion(y_true, y_pred, labels):
    return confusion_matrix(y_true, y_pred, labels=labels)
