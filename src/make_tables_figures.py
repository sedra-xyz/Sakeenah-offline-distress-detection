"""Build the summary tables (results/tables/) and figures (results/figures/) used in the report."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import confusion  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TAB, FIG = RES / "tables", RES / "figures"
TAB.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

# reference categorical palette (fixed order), text and surface tokens
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})

ORDER = ["Keywords, substring (A)", "Keywords, whole-word + negation (B)", "TF-IDF + Logistic Regression",
         "TF-IDF + linear SVM", "fastText"]
SHORT = {"Keywords, substring (A)": "Keywords A", "Keywords, whole-word + negation (B)": "Keywords B",
         "TF-IDF + Logistic Regression": "TF-IDF + LR", "TF-IDF + linear SVM": "TF-IDF + SVM", "fastText": "fastText"}

t1 = pd.read_csv(RES / "task1_results_all.csv")
t2 = pd.read_csv(RES / "task2_results_all.csv")
dep = pd.read_csv(RES / "deployment.csv")
main = t1[(t1.train.isin(["none", "bilingual"])) & (t1.variant.isin(["rules", "threshold+context"]))]


def agg(df, cols):
    return df.groupby("model")[cols].mean().reindex(ORDER)


# ------------------------------------------------------------------ Table: main results (Phase 1, 8.6)
sak = agg(main[(main.testset == "sakeenah") & (main.condition == "clean")],
          ["recall", "recall_ci_low", "recall_ci_high", "precision", "f2", "macro_f1", "hard_case_acc"])
noisy = agg(main[(main.testset == "sakeenah") & (main.condition == "noise20")], ["macro_f1"])
en = agg(main[(main.testset == "sakeenah_en") & (main.condition == "clean")], ["recall", "macro_f1"])
ar = agg(main[(main.testset == "sakeenah_ar") & (main.condition == "clean")], ["recall", "macro_f1"])
d = dep.set_index("model").reindex(ORDER)
tab = pd.DataFrame({
    "Level": ["Baseline A", "Baseline B", "1 (phone)", "1 (phone)", "1 (phone)"],
    "Distress recall (95% CI)": [f"{r:.2f} ({lo:.2f}-{hi:.2f})" for r, lo, hi in
                                 zip(sak.recall, sak.recall_ci_low, sak.recall_ci_high)],
    "Precision": sak.precision.round(2), "F2": sak.f2.round(2), "Macro-F1": sak.macro_f1.round(3),
    "Hard-case acc.": sak.hard_case_acc.round(2),
    "Macro-F1 drop at 20% noise": (sak.macro_f1 - noisy.macro_f1).round(3),
    "AR - EN macro-F1": (ar.macro_f1 - en.macro_f1).round(3),
    "Size (MB)": d.size_mb.round(3), "Median latency (ms)": d.median_ms.round(3), "p95 latency (ms)": d.p95_ms.round(3),
    "Offline": "Yes"}, index=ORDER)
tab.index.name = "Model"
tab.to_csv(TAB / "main_results_task1.csv")
open(TAB / "main_results_task1.md", "w").write(tab.to_markdown())

# Task 1 detail per test set
rows = []
for ts, cond in [("pool_test", "clean"), ("pool_test", "noise10"), ("pool_test", "noise20"), ("sakeenah", "clean"),
                 ("sakeenah", "noise10"), ("sakeenah", "noise20"), ("kaggle_asr", "clean"), ("kaggle_asr", "whisper"),
                 ("ar_symptom", "clean"), ("ar_symptom", "noise10"), ("ar_symptom", "noise20")]:
    a = agg(main[(main.testset == ts) & (main.condition == cond)], ["recall", "macro_f1"])
    for m in ORDER:
        rows.append(dict(testset=ts, condition=cond, model=m, distress_recall=a.recall[m], macro_f1=a.macro_f1[m]))
pd.DataFrame(rows).round(3).to_csv(TAB / "task1_by_testset.csv", index=False)

# decision-rule ablation on the Sakeenah set
abl = t1[(t1.train == "bilingual") & (t1.testset == "sakeenah") & (t1.condition == "clean")]
abl = abl.groupby(["model", "variant"])[["recall", "precision", "f2", "macro_f1", "hard_case_acc"]].mean().round(3)
abl.to_csv(TAB / "ablation_decision_rule.csv")

# cross-lingual: bilingual vs English-only training
cl = t1[(t1.variant == "threshold+context") & (t1.condition == "clean") &
        (t1.testset.isin(["sakeenah_en", "sakeenah_ar", "ar_symptom"]))]
cl = cl.groupby(["model", "train", "testset"])[["recall", "macro_f1"]].mean().round(3).unstack("testset")
cl.to_csv(TAB / "cross_lingual_task1.csv")

# Task 2 summary
t2s = t2.groupby(["train", "model", "testset", "condition"])[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(3)
t2s.to_csv(TAB / "task2_summary.csv")

# ------------------------------------------------------------------ Figure 1: distress recall with CI
fig, ax = plt.subplots(figsize=(6.4, 3.0))
y = np.arange(len(ORDER))[::-1]
for i, m in enumerate(ORDER):
    col = C[0] if i >= 2 else INK2
    ax.plot([sak.recall_ci_low[m], sak.recall_ci_high[m]], [y[i]] * 2, color=col, lw=2, solid_capstyle="round")
    ax.plot(sak.recall[m], y[i], "o", ms=8, color=col, mec=SURF, mew=2)
    ax.text(sak.recall_ci_low[m] - 0.015, y[i], f"{sak.recall[m]:.2f}", va="center", ha="right", color=INK, fontsize=9)
ax.axvline(0.95, color=C[1], lw=1, ls="--")
ax.text(0.95, y[0] + 0.55, "target 0.95", color=INK2, fontsize=8, ha="center")
ax.set_yticks(y, [SHORT[m] for m in ORDER])
ax.set_xlim(0.2, 1.02)
ax.set_xlabel("Distress recall on the Sakeenah test set (95% bootstrap CI)")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(FIG / "fig1_distress_recall_ci.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ Figure 2: robustness to noise
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), sharey=True)
for ax, ts, title in [(axes[0], "sakeenah", "Sakeenah test set (Task 1)"), (axes[1], "ar_symptom", "Arabic symptom set (Task 1)")]:
    for i, m in enumerate(ORDER):
        vals = [main[(main.testset == ts) & (main.condition == c) & (main.model == m)].recall.mean()
                for c in ["clean", "noise10", "noise20"]]
        ax.plot([0, 10, 20], vals, "-o", color=C[i], lw=2, ms=6, mec=SURF, mew=1.5, label=SHORT[m])
    ax.set_title(title, fontsize=10, color=INK)
    ax.set_xticks([0, 10, 20], ["clean", "10%", "20%"])
    ax.set_xlabel("Simulated word noise")
    ax.grid(axis="y", color=GRID, lw=0.8)
axes[0].set_ylabel("Distress recall")
axes[0].set_ylim(0, 1)
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=5, loc="lower center")
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(FIG / "fig2_noise_robustness.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ Figure 3: confusion matrices
pred = pd.read_csv(RES / "predictions" / "task1_sakeenah_predictions.csv")
labels = ["distress", "yes", "no", "question", "normal"]
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6))
for ax, m in [(axes[0], "Keywords, substring (A)"), (axes[1], "TF-IDF + linear SVM")]:
    cm = confusion(pred.label, pred[m], labels)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=60)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9, color="white" if cm[i, j] > 35 else INK)
    ax.set_xticks(range(5), labels, rotation=30)
    ax.set_yticks(range(5), labels)
    ax.set_xlabel("Predicted")
    ax.set_title(SHORT[m], fontsize=10, color=INK)
    for s in ax.spines.values():
        s.set_visible(False)
axes[0].set_ylabel("True")
fig.tight_layout()
fig.savefig(FIG / "fig3_confusion_sakeenah.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ Figure 4: Task 2 English vs Arabic
fig, ax = plt.subplots(figsize=(6.4, 3.0))
ms = ORDER[2:]
sets = [("kaggle_test", "clean", "English (clean)"), ("kaggle_asr", "whisper", "English (Whisper ASR)"),
        ("ar_symptom", "clean", "Arabic dialect")]
w = 0.26
for k, (ts, cond, lab) in enumerate(sets):
    v = [t2[(t2.train == "bilingual") & (t2.model == m) & (t2.testset == ts) & (t2.condition == cond)].accuracy.mean()
         for m in ms]
    xs = np.arange(len(ms)) + (k - 1) * (w + 0.02)
    ax.bar(xs, v, width=w, color=C[k], label=lab)
    for x, val in zip(xs, v):
        ax.text(x, val + 0.015, f"{val:.2f}", ha="center", fontsize=8, color=INK)
ax.set_xticks(range(len(ms)), [SHORT[m] for m in ms])
ax.set_ylabel("Task 2 accuracy (7 groups)")
ax.set_ylim(0, 1.05)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
fig.tight_layout()
fig.savefig(FIG / "fig4_task2_language_gap.png", dpi=200)
plt.close(fig)
print(tab.to_string())
