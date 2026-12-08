"""Run all Phase 2 experiments that can run offline on a laptop CPU.

Usage:  python src/run_experiments.py            (from the project root)
Writes results/*.csv, results/predictions/*.csv and results/models/*.
"""
import json
import os

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")  # single-threaded CPU

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from keyword_baselines import KEYWORDS, KeywordBaselineA, KeywordBaselineB  # noqa: E402
from metrics import bootstrap_recall_ci, classification_scores, distress_scores, mcnemar  # noqa: E402
from models import FastTextModel, SklearnText, decide, tune_threshold  # noqa: E402
from noise import add_noise  # noqa: E402
from preprocess import preprocess  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC, HB, RES = ROOT / "data/processed", ROOT / "data/handbuilt", ROOT / "results"
(RES / "predictions").mkdir(parents=True, exist_ok=True)
(RES / "models").mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2]
T1_LABELS = ["distress", "yes", "no", "question", "normal"]
NOISE = {"clean": 0.0, "noise10": 0.10, "noise20": 0.20}

# Arabic stop-words used ONLY in the preprocessing ablation (to show why we keep negators)
STOP_EN = {"i", "am", "is", "are", "the", "a", "an", "my", "me", "to", "of", "and", "in", "it", "not", "no", "do",
           "can", "be", "have", "at", "on", "for", "with", "this", "that", "so", "very", "too"}
STOP_AR = {"ما", "لا", "مو", "مش", "في", "من", "على", "انا", "و", "يا", "هو", "هي", "ان", "الى", "عن", "مع"}


# ------------------------------------------------------------------ data
def load():
    t1 = {s: pd.read_csv(PROC / f"task1_{s}.csv") for s in ["train", "val", "test"]}
    t2 = {s: pd.read_csv(PROC / f"task2_{s}.csv") for s in ["train", "val", "test"]}
    sak = pd.read_csv(HB / "sakeenah_test.csv")
    sak["clean"] = sak.text.map(preprocess)
    ars = pd.read_csv(HB / "arabic_symptom_test.csv")
    kag = pd.read_csv(PROC / "kaggle_phrases.csv")
    key2group = dict(zip(kag.phrase.str.strip(), kag.group))
    ars["group"] = ars.source_en.map(key2group)
    ars["clean"] = ars.text.map(preprocess)
    ars["label"], ars["lang"] = "distress", "ar"
    asr = pd.read_csv(PROC / "kaggle_asr_test.csv")
    asr["clean"] = asr.asr_text.fillna("").map(preprocess)
    asr["clean_ref"] = asr.phrase.map(preprocess)
    asr["label"], asr["lang"] = "distress", "en"
    return t1, t2, sak, ars, asr


def en_only(df):
    return df[df.lang == "en"]


# ------------------------------------------------------------------ helpers
def eval_rows(y, pred, meta, labels=T1_LABELS):
    d = distress_scores(y, pred)
    lo, hi = bootstrap_recall_ci(y, pred)
    present = [l for l in labels if l in set(y)]
    c = classification_scores(y, pred, present)
    return {**meta, "n": len(y), **d, "recall_ci_low": lo, "recall_ci_high": hi, **c}


def make_trained(name, seed):
    if name == "lr":
        return SklearnText("lr", seed=seed)
    if name == "svm":
        return SklearnText("svm", seed=seed)
    return FastTextModel(seed=seed)


def task1_testsets(t1, sak, ars, asr):
    sets = {}
    pt = t1["test"]
    for nz, r in NOISE.items():
        sets[("pool_test", nz)] = pt.assign(x=pt.clean.map(lambda s: add_noise(s, r)), context="open", hard_type="")
        sets[("sakeenah", nz)] = sak.assign(x=sak.clean.map(lambda s: add_noise(s, r)))
        sets[("ar_symptom", nz)] = ars.assign(x=ars.clean.map(lambda s: add_noise(s, r)), context="open", hard_type="")
    sets[("kaggle_asr", "whisper")] = asr.assign(x=asr.clean, context="open", hard_type="")
    sets[("kaggle_asr", "clean")] = asr.assign(x=asr.clean_ref, context="open", hard_type="")
    return sets


# ------------------------------------------------------------------ Task 1
def run_task1(t1, sak, ars, asr):
    rows, preds_store, thresholds = [], {}, []
    tests = task1_testsets(t1, sak, ars, asr)

    def record(model_name, level, seed, setting, variant, pred_fn, use_ctx_where_available=True):
        for (ts, nz), df in tests.items():
            ctx = df.context.tolist() if (use_ctx_where_available and ts == "sakeenah") else None
            p = pred_fn(df.x.tolist(), ctx)
            meta = dict(task=1, model=model_name, level=level, seed=seed, train=setting, variant=variant,
                        testset=ts, condition=nz)
            rows.append(eval_rows(df.label.tolist(), p, meta))
            if ts == "sakeenah":
                hard = df.hard_type.fillna("") != ""
                rows[-1]["hard_case_acc"] = float(np.mean(np.array(p)[hard.values] == df.label.values[hard.values]))
                for lang in ["en", "ar"]:
                    m = (df.lang == lang).values
                    sub = eval_rows(df.label.values[m].tolist(), list(np.array(p)[m]), {**meta, "testset": f"sakeenah_{lang}"})
                    rows.append(sub)
            if seed == 0:
                preds_store[(model_name, setting, variant, ts, nz)] = p

    # keyword baselines (no training, no seeds)
    for kb in [KeywordBaselineA(), KeywordBaselineB()]:
        record(kb.name, "Baseline", 0, "none", "rules", lambda X, C, kb=kb: kb.predict(X, C), False)

    trained = {}
    for setting in ["bilingual", "en_only"]:
        tr = t1["train"] if setting == "bilingual" else en_only(t1["train"])
        va = t1["val"] if setting == "bilingual" else en_only(t1["val"])
        for mname in ["lr", "svm", "fasttext"]:
            for seed in SEEDS:
                m = make_trained(mname, seed).fit(tr.clean.tolist(), tr.label.tolist())
                thr = tune_threshold(m.predict_scores(va.clean.tolist()), va.label.tolist(), m.classes_)
                thresholds.append(dict(model=m.name, train=setting, seed=seed, threshold=thr))
                if seed == 0:
                    trained[(mname, setting)] = (m, thr)
                cls = m.classes_
                record(m.name, "1", seed, setting, "argmax",
                       lambda X, C, m=m: decide(m.predict_scores(X), cls), False)
                record(m.name, "1", seed, setting, "threshold",
                       lambda X, C, m=m, t=thr: decide(m.predict_scores(X), cls, threshold=t), False)
                record(m.name, "1", seed, setting, "threshold+context",
                       lambda X, C, m=m, t=thr: decide(m.predict_scores(X), cls, threshold=t, contexts=C), True)
                print(f"  task1 {setting:9s} {m.name:30s} seed {seed} threshold {thr:.3f}", flush=True)
    pd.DataFrame(thresholds).to_csv(RES / "task1_thresholds.csv", index=False)
    return pd.DataFrame(rows), preds_store, trained, tests


def run_preprocessing_ablation(t1, sak):
    """LR trained on raw text, on normalised text, and on normalised text with stop-words removed."""
    rows = []
    raw_pre = lambda s: str(s).lower()  # noqa: E731
    stop = lambda s: " ".join(w for w in preprocess(s).split() if w not in STOP_EN | STOP_AR)  # noqa: E731
    for name, fn in [("raw (lower-case only)", raw_pre), ("normalised (ours)", preprocess),
                     ("normalised + stop-words removed", stop)]:
        tr, va = t1["train"], t1["val"]
        m = SklearnText("lr").fit(tr.text.map(fn).tolist(), tr.label.tolist())
        thr = tune_threshold(m.predict_scores(va.text.map(fn).tolist()), va.label.tolist(), m.classes_)
        for ts, df in [("sakeenah", sak), ("pool_test", t1["test"])]:
            X = df.text.map(fn).tolist()
            ctx = df.context.tolist() if ts == "sakeenah" else None
            p = decide(m.predict_scores(X), m.classes_, threshold=thr, contexts=ctx)
            r = eval_rows(df.label.tolist(), p, dict(preprocessing=name, testset=ts))
            if ts == "sakeenah":
                for ht in ["negation", "word_inside_word", "elongation", "asr_error"]:
                    mk = (df.hard_type == ht).values
                    r[f"acc_{ht}"] = float(np.mean(np.array(p)[mk] == df.label.values[mk]))
                for lang in ["en", "ar"]:
                    mk = (df.lang == lang).values
                    r[f"macro_f1_{lang}"] = classification_scores(df.label.values[mk], np.array(p)[mk])["macro_f1"]
            rows.append(r)
    return pd.DataFrame(rows)


def run_class_weight_ablation(t1, sak):
    rows = []
    for cw in [None, "balanced"]:
        m = SklearnText("lr", class_weight=cw).fit(t1["train"].clean.tolist(), t1["train"].label.tolist())
        for ts, df in [("sakeenah", sak), ("pool_test", t1["test"])]:
            p = decide(m.predict_scores(df.clean.tolist()), m.classes_)
            rows.append(eval_rows(df.label.tolist(), p, dict(class_weight=str(cw), testset=ts)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Task 2
def run_task2(t2, ars, asr):
    rows, trained, preds = [], {}, {}
    g = lambda df: df.group.tolist()  # noqa: E731
    test = t2["test"]
    tests = {}
    for nz, r in NOISE.items():
        tests[("kaggle_test", nz)] = test.assign(x=test.clean.map(lambda s: add_noise(s, r)))
        tests[("ar_symptom", nz)] = ars.assign(x=ars.clean.map(lambda s: add_noise(s, r)))
    tests[("kaggle_asr", "whisper")] = asr.assign(x=asr.clean)
    tests[("kaggle_asr", "clean")] = asr.assign(x=asr.clean_ref)
    groups = sorted(t2["train"].group.unique())
    for setting in ["bilingual", "en_only"]:
        tr = t2["train"] if setting == "bilingual" else en_only(t2["train"])
        for mname in ["lr", "svm", "fasttext"]:
            for seed in SEEDS:
                m = make_trained(mname, seed).fit(tr.clean.tolist(), tr.group.tolist())
                if seed == 0:
                    trained[(mname, setting)] = m
                for (ts, nz), df in tests.items():
                    p = decide(m.predict_scores(df.x.tolist()), m.classes_)
                    c = classification_scores(g(df), p, groups)
                    rows.append(dict(task=2, model=m.name, seed=seed, train=setting, testset=ts, condition=nz,
                                     n=len(df), **c))
                    if seed == 0:
                        preds[(m.name, setting, ts, nz)] = p
                print(f"  task2 {setting:9s} {m.name:30s} seed {seed}", flush=True)
    return pd.DataFrame(rows), trained, preds


def run_cascade(trained1, trained2, ars, t2):
    """End-to-end: Task 1 must say distress, then Task 2 must name the right group."""
    rows = []
    for mname in ["lr", "svm", "fasttext"]:
        m1, thr = trained1[(mname, "bilingual")]
        m2 = trained2[(mname, "bilingual")]
        for ts, df in [("ar_symptom", ars), ("kaggle_test", t2["test"])]:
            X = df.clean.tolist()
            p1 = decide(m1.predict_scores(X), m1.classes_, threshold=thr)
            p2 = decide(m2.predict_scores(X), m2.classes_)
            ok1 = np.array(p1) == "distress"
            ok2 = np.array(p2) == df.group.values
            rows.append(dict(model=m1.name, testset=ts, n=len(df), task1_distress_recall=ok1.mean(),
                             task2_acc_given_detected=ok2[ok1].mean() if ok1.any() else np.nan,
                             end_to_end_acc=(ok1 & ok2).mean()))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ deployment
LATENCY_SNIPPET = r"""
import os, sys, time, json, resource, psutil
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path.insert(0, sys.argv[1])
import numpy as np
from preprocess import preprocess
proc = psutil.Process()
base_rss = proc.memory_info().rss / 1e6
kind, path, textfile = sys.argv[2], sys.argv[3], sys.argv[4]
texts = json.load(open(textfile, encoding="utf-8"))
if kind == "sklearn":
    import joblib
    pipe = joblib.load(path)
    f = (lambda t: pipe.predict_proba([preprocess(t)])) if hasattr(pipe, "predict_proba") else (lambda t: pipe.decision_function([preprocess(t)]))
elif kind == "fasttext":
    import fasttext
    fasttext.FastText.eprint = lambda *a, **k: None
    m = fasttext.load_model(path)
    f = lambda t: m.predict([preprocess(t)], k=-1)
else:
    from keyword_baselines import KeywordBaselineA, KeywordBaselineB
    kb = KeywordBaselineA() if kind == "kwA" else KeywordBaselineB()
    f = lambda t: kb.predict_one(preprocess(t))
for t in texts[:50]:
    f(t)
lat = []
for t in texts[:1000]:
    s = time.perf_counter(); f(t); lat.append((time.perf_counter() - s) * 1000)
peak = proc.memory_info().rss / 1e6
print(json.dumps(dict(median_ms=float(np.median(lat)), p95_ms=float(np.percentile(lat, 95)),
                      rss_after_mb=peak, base_rss_mb=base_rss, n=len(lat))))
"""


def run_deployment(trained1, t1, sak):
    texts = (sak.text.tolist() + t1["test"].text.tolist() * 3)[:1050]
    tf = RES / "models" / "_latency_texts.json"
    json.dump(texts, open(tf, "w", encoding="utf-8"), ensure_ascii=False)
    snip = RES / "models" / "_latency.py"
    snip.write_text(LATENCY_SNIPPET)
    rows = []
    kw_path = RES / "models" / "keywords.json"
    json.dump(KEYWORDS, open(kw_path, "w", encoding="utf-8"), ensure_ascii=False)
    jobs = [("Keywords, substring (A)", "kwA", kw_path), ("Keywords, whole-word + negation (B)", "kwB", kw_path)]
    for mname in ["lr", "svm", "fasttext"]:
        m, _ = trained1[(mname, "bilingual")]
        ext = "ftz" if mname == "fasttext" else "joblib"
        path = RES / "models" / f"task1_{mname}.{ext}"
        m.save(str(path))
        jobs.append((m.name, "fasttext" if mname == "fasttext" else "sklearn", path))
    for name, kind, path in jobs:
        out = subprocess.run([sys.executable, str(snip), str(ROOT / "src"), kind, str(path), str(tf)],
                             capture_output=True, text=True, check=True).stdout
        r = json.loads(out)
        rows.append(dict(model=name, size_mb=os.path.getsize(path) / 1e6, **r,
                         model_mem_mb=r["rss_after_mb"] - r["base_rss_mb"], offline=True))
    # JSON export of the LR model for the Node.js server (Phase 1, 7.6)
    rows.append(dict(model="TF-IDF + LR exported as JSON (for Node.js)",
                     size_mb=export_lr_json(trained1[("lr", "bilingual")][0], RES / "models" / "task1_lr.json") / 1e6))
    return pd.DataFrame(rows)


def export_lr_json(model, path):
    pipe = model.pipe
    feats = pipe.named_steps["feats"].transformer_list
    clf = pipe.named_steps["clf"]
    out = dict(classes=list(clf.classes_), intercept=clf.intercept_.round(5).tolist(), features=[])
    offset = 0
    for name, vec in feats:
        vocab = vec.vocabulary_
        n = len(vocab)
        coef = clf.coef_[:, offset:offset + n]
        out["features"].append(dict(name=name, analyzer=vec.analyzer, ngram_range=list(vec.ngram_range),
                                    idf=dict(zip(vocab.keys(), np.round(vec.idf_[list(vocab.values())], 4).tolist())),
                                    coef={k: np.round(coef[:, i], 4).tolist() for k, i in vocab.items()}))
        offset += n
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    return os.path.getsize(path)


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    t1, t2, sak, ars, asr = load()
    print("Task 1 ...", flush=True)
    r1, p1, trained1, tests1 = run_task1(t1, sak, ars, asr)
    r1.to_csv(RES / "task1_results_all.csv", index=False)
    print("Task 2 ...", flush=True)
    r2, trained2, p2 = run_task2(t2, ars, asr)
    r2.to_csv(RES / "task2_results_all.csv", index=False)
    run_cascade(trained1, trained2, ars, t2).to_csv(RES / "cascade_results.csv", index=False)
    run_preprocessing_ablation(t1, sak).to_csv(RES / "ablation_preprocessing.csv", index=False)
    run_class_weight_ablation(t1, sak).to_csv(RES / "ablation_class_weight.csv", index=False)

    # predictions on the Sakeenah test set (seed 0) for inspection and McNemar tests
    sak_pred = sak[["text", "label", "lang", "dialect", "context", "hard_type"]].copy()
    for (mn, st, var, ts, nz), p in p1.items():
        if ts == "sakeenah" and nz == "clean" and st in ("none", "bilingual") and var in ("rules", "threshold+context"):
            sak_pred[mn] = p
    sak_pred.to_csv(RES / "predictions" / "task1_sakeenah_predictions.csv", index=False)
    for (mn, st, ts, nz), p in p2.items():
        pass
    ars_pred = ars[["text", "source_en", "dialect", "group"]].copy()
    for (mn, st, ts, nz), p in p2.items():
        if ts == "ar_symptom" and nz == "clean":
            ars_pred[f"{mn} [{st}]"] = p
    ars_pred.to_csv(RES / "predictions" / "task2_ar_symptom_predictions.csv", index=False)

    # McNemar tests on the Sakeenah test set
    models = [c for c in sak_pred.columns if c not in ["text", "label", "lang", "dialect", "context", "hard_type"]]
    mc = []
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            mc.append(dict(model_a=a, model_b=b, **mcnemar(sak_pred.label, sak_pred[a], sak_pred[b])))
    pd.DataFrame(mc).to_csv(RES / "mcnemar_sakeenah.csv", index=False)

    print("Deployment ...", flush=True)
    run_deployment(trained1, t1, sak).to_csv(RES / "deployment.csv", index=False)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
