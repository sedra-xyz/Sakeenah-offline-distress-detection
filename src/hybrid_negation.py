"""Follow-up experiment: trained model + Baseline B's negation rule.

The error analysis showed the trained models read "I'm not okay" / "مو زين" as "no", while the
negation rule of Baseline B gets these right. This script adds the rule on top of each trained
model: if a negator directly precedes a "fine" word, the label becomes distress.
Writes results/tables/hybrid_negation.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from keyword_baselines import FINE_WORDS, NEGATORS  # noqa: E402
from metrics import bootstrap_recall_ci, classification_scores, distress_scores  # noqa: E402
from models import decide, tune_threshold  # noqa: E402
from noise import add_noise  # noqa: E402
from run_experiments import RES, load, make_trained  # noqa: E402


def negated_fine(text):
    t = text.split()
    return any(w in FINE_WORDS and any(n in NEGATORS for n in t[max(0, i - 2):i]) for i, w in enumerate(t))


def main():
    t1, _, sak, _, _ = load()
    rows = []
    for mname in ["lr", "svm", "fasttext"]:
        m = make_trained(mname, 0).fit(t1["train"].clean.tolist(), t1["train"].label.tolist())
        thr = tune_threshold(m.predict_scores(t1["val"].clean.tolist()), t1["val"].label.tolist(), m.classes_)
        for nz, r in {"clean": 0, "noise10": .1, "noise20": .2}.items():
            X = [add_noise(s, r) for s in sak.clean]
            base = decide(m.predict_scores(X), m.classes_, threshold=thr, contexts=sak.context.tolist())
            hyb = ["distress" if negated_fine(x) else p for x, p in zip(X, base)]
            for var, p in [("model (threshold+context)", base), ("model + negation rule", hyb)]:
                lo, hi = bootstrap_recall_ci(sak.label, p)
                neg = (sak.hard_type == "negation").values
                rows.append(dict(model=m.name, variant=var, condition=nz, **distress_scores(sak.label, p),
                                 recall_ci_low=lo, recall_ci_high=hi,
                                 macro_f1=classification_scores(sak.label.tolist(), p)["macro_f1"],
                                 negation_acc=float(np.mean(np.array(p)[neg] == sak.label.values[neg]))))
    out = pd.DataFrame(rows).round(3)
    out.to_csv(RES / "tables" / "hybrid_negation.csv", index=False)
    print(out.to_string())


if __name__ == "__main__":
    main()
