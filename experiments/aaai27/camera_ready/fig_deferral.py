"""Figure 3: reliability and deferral on ADD v2, with 95% patient-group bootstrap bands.

Displayed class = most probable class. Bands: patient groups resampled with replacement
(as in bootstrap.py; 2,000 replicates), averaged over the five repeats.
Usage: python -I fig_deferral.py <repo>/experiments <fig_dir>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

exp, fig_dir = Path(sys.argv[1]), Path(sys.argv[2])
C = ["asthma", "bronchial", "copd", "healthy", "pneumonia"]; P = [f"p_{c}" for c in C]
MIN = {("asthma", 44100), ("bronchial", 4000), ("pneumonia", 4000)}
BLUE, RED, TEAL, REF = "#0F4D92", "#B64342", "#42949E", dict(color="black", alpha=0.3, lw=1.2, ls="--")
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 1.2, "legend.frameon": False, "pdf.fonttype": 42})
m = pd.read_csv(exp / "data/manifest.csv"); m = m[m.status == "ok"].reset_index(drop=True)
cell = np.array([t in MIN for t in zip(m.label, m.native_sr)])
u, ui = np.unique(m.patient_group, return_inverse=True); n = len(u)
has = np.bincount(ui, cell.astype(float), n) > 0
rng = np.random.default_rng(2027); B = 2000; W = np.zeros((B + 1, n)); W[0] = 1
for s in (np.flatnonzero(has), np.flatnonzero(~has)): W[1:, s] = rng.multinomial(len(s), np.full(len(s), 1 / len(s)), size=B)
X = np.arange(0, 61, 5)


def curves(cfg):
    out = {}; rel = []
    T = {c: np.zeros((5, len(X), B + 1)) for c in ("in", "out")}
    for r in range(5):
        d = pd.read_csv(exp / f"results/preds/{cfg}__grouped__r{r}.csv").set_index("file_id").loc[m.file_id]
        p = d[P].to_numpy(); conf = p.max(1); ok = p.argmax(1) == d.y_true.to_numpy(); rel.append((conf, ok))
        rank = np.empty(len(conf), int); rank[np.argsort(conf, kind="stable")] = np.arange(len(conf))
        for side, c in (("in", cell), ("out", ~cell)):
            e = ~ok & c; den = W @ np.bincount(ui, e.astype(float), n)
            for j, x in enumerate(X):
                T[side][r, j] = W @ np.bincount(ui, (e & (rank < round(len(conf) * x / 100))).astype(float), n) / den
    for side in T:
        t = 100 * T[side].mean(0); out[side] = (t[:, 0], *np.percentile(t[:, 1:], [2.5, 97.5], axis=1))
    conf, ok = (np.concatenate(z) for z in zip(*rel)); b = np.clip((conf * 10).astype(int), 0, 9)
    out["rel"] = np.array([(conf[b == k].mean(), ok[b == k].mean()) for k in range(10) if (b == k).sum() >= 20])
    return out


R = {c: curves(c) for c in ("C2", "C6")}
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.35))
ax[0].axvspan(0.8, 1, color="#CFCECE", alpha=0.35, lw=0); ax[0].plot([0, 1], [0, 1], **REF)
for c, col, mk in (("C2", BLUE, "o"), ("C6", TEAL, "s")): ax[0].plot(*R[c]["rel"].T, color=col, lw=1.8, marker=mk, ms=4.5)
ax[0].text(0.9, 0.24, "High\ntier", ha="center", fontsize=7, color="#4D4D4D")
ax[0].set(xlim=(0.2, 1), ylim=(0.2, 1), xlabel="Displayed top-class probability", ylabel="Accuracy")
ax[0].set_title("(a) Reliability", fontsize=8.5, loc="left", fontweight="bold")
for a, c, t in ((ax[1], "C2", "(b) Deferral, SVM"), (ax[2], "C6", "(c) Deferral, CRNN (shipped)")):
    a.plot([0, 60], [0, 60], **REF); a.axvline(20, color="black", alpha=0.15, lw=1)
    for side, col, mk in (("out", BLUE, "o"), ("in", RED, "s")):
        y, lo, hi = R[c][side]; a.fill_between(X, lo, hi, color=col, alpha=0.16, lw=0)
        a.plot(X, y, color=col, lw=1.8, marker=mk, ms=4.5, markevery=2)
    a.set(xlim=(0, 60), ylim=(0, 100), xticks=[0, 20, 40, 60], xlabel="Least-confident clips deferred (%)", ylabel="Errors deferred (%)")
    a.set_title(t, fontsize=8.5, loc="left", fontweight="bold")
    print(c, {s: [round(float(v[4]), 1) for v in R[c][s]] for s in ("in", "out")})
L = lambda col, mk, lab: Line2D([0], [0], color=col, lw=1.8, marker=mk, ms=4.5, label=lab)
fig.legend(handles=[L(BLUE, "o", "(a) SVM"), L(TEAL, "s", "(a) CRNN (shipped)"), L(BLUE, "o", "(b, c) other errors"),
                    L(RED, "s", "(b, c) source-related errors"), Line2D([0], [0], label="ideal calibration / random deferral", **REF),
                    Patch(color="black", alpha=0.16, label="95% patient-group bootstrap interval")],
           loc="lower center", ncols=3, fontsize=7, handlelength=1.8, columnspacing=1.2)
fig.tight_layout(pad=0.5, w_pad=1.5, rect=(0, 0.15, 1, 1)); fig.savefig(fig_dir / "deferral.pdf"); fig.savefig(sys.argv[3] if len(sys.argv) > 3 else "/dev/null", dpi=170, format="png")
