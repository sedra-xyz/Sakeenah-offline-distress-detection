"""Figure 5: distress recall (95% CI) and precision for one model per level, Sakeenah test set.
Style copied from src/make_tables_figures.py. Reads results/tables/main_results_task1.csv and results/external_results.csv."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(sys.argv[1])
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
X = pd.read_csv(ROOT / "results/external_results.csv")
X = X[(X.task == 1) & (X.testset == "sakeenah") & (X.condition == "clean")].set_index("model")
M = pd.read_csv(ROOT / "results/tables/main_results_task1.csv")
print(M.columns.tolist())
rows = []
def cls(name, label, col):
    r = M[M.iloc[:, 0] == name].iloc[0]
    ci = str(r["Distress recall (95% CI)"]).split("(")[1].rstrip(")").split("-")
    rows.append((label, float(str(r["Distress recall (95% CI)"]).split()[0]), float(ci[0]), float(ci[1]), float(r["Precision"]), col))
def ext(name, label, col):
    r = X.loc[name]
    rows.append((label, r.recall, r.recall_ci_low, r.recall_ci_high, r.precision, col))
cls("TF-IDF + linear SVM", "SVM (Level 1)", C[0])
cls("fastText", "fastText (Level 1)", C[0])
ext("distilbert-base-multilingual-cased-int8 [bilingual]", "DistilBERT (Level 1b)", C[2])
ext("bert-base-arabic-camelbert-da-int8 [bilingual]", "CAMeLBERT-DA (Level 1b)", C[2])
ext("llama3.2-1b", "Llama 3.2 1B (Level 2)", C[3])
ext("gemini-3.5-flash-lite", "Gemini Flash-Lite (Level 3)", C[4])
fig, ax = plt.subplots(figsize=(6.4, 3.0))
n = len(rows)
for i, (lab, rec, lo, hi, prec, col) in enumerate(rows):
    y = n - 1 - i
    ax.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle="round")
    ax.plot(rec, y, "o", ms=8, color=col, mec=SURF, mew=2)
    ax.text(lo - 0.012, y, f"{rec:.2f}", va="center", ha="right", color=INK, fontsize=9)
    ax.text(1.035, y, f"{prec:.2f}", va="center", ha="left", color=INK2, fontsize=9)
ax.text(1.035, n - 0.35, "precision", va="center", ha="left", color=INK2, fontsize=8)
ax.axvline(0.95, color=C[1], lw=1, ls="--")
ax.text(0.95, n - 0.35, "target 0.95", color=INK2, fontsize=8, ha="center")
ax.set_yticks(range(n)[::-1], [r[0] for r in rows])
ax.set_xlim(0.6, 1.02)
ax.set_ylim(-0.6, n - 0.1)
ax.set_xlabel("Distress recall on the Sakeenah test set (95% bootstrap CI)")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(ROOT / "results/figures/fig5_levels_recall.png", dpi=200)
for r in rows: print(r)
