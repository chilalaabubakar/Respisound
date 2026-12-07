"""Figure 2 of the AAAI paper, in the figures4papers house style
(github.com/ChenLiu-1996/figures4papers, scientific-figure-making skill).

Usage: python -I figs.py <posthoc_out_dir> <fig_dir>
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

OUT, FIG = Path(sys.argv[1]), Path(sys.argv[2])

# Semantic palette from the skill: blue = key series, red = contrast, teal = secondary.
PALETTE = {"blue_main": "#0F4D92", "red_strong": "#B64342", "teal": "#42949E", "neutral": "#CFCECE"}

plt.rcParams.update({
    "font.family": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.2,      # skill uses 2-3 on 9-inch canvases; scaled to a 7-inch, 3-panel figure
    "legend.frameon": False,
    "xtick.major.width": 1.0, "ytick.major.width": 1.0,
    "xtick.major.size": 3.5, "ytick.major.size": 3.5,
    "pdf.fonttype": 42,          # TrueType in the PDF, as AAAI requires (no Type 3)
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})
LW, MS, REF = 1.8, 4.5, dict(color="black", alpha=0.3, linewidth=1.2, linestyle="--")

sel = pd.read_csv(OUT / "selective.csv")
rel = pd.read_csv(OUT / "reliability.csv")

fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))

# (a) Reliability diagram
ax = axes[0]
ax.axvspan(0.80, 1.0, color=PALETTE["neutral"], alpha=0.35, lw=0, zorder=0)
ax.plot([0, 1], [0, 1], **REF)
for cfg, col, mk in (("C2", PALETTE["blue_main"], "o"), ("C6", PALETTE["teal"], "s")):
    r = rel[rel.config == cfg]
    ax.plot(r.conf, r.acc, color=col, lw=LW, marker=mk, ms=MS, solid_capstyle="round")
ax.text(0.9, 0.24, "High\ntier", ha="center", va="bottom", fontsize=7, color="#4D4D4D")
ax.set(xlim=(0.2, 1.0), ylim=(0.2, 1.0), xticks=[0.2, 0.4, 0.6, 0.8, 1.0], yticks=[0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xlabel("Displayed top-class probability")
ax.set_ylabel("Accuracy \u2191")
ax.set_title("(a) Reliability", fontsize=8.5, loc="left", fontweight="bold")

# (b, c) Deferral: share of errors sent to a clinician
for ax, cfg, title in ((axes[1], "C2", "(b) Deferral, SVM"), (axes[2], "C6", "(c) Deferral, CRNN (shipped)")):
    s = sel[sel.config == cfg]
    x = s.defer.to_numpy() * 100
    ax.plot([0, 60], [0, 60], **REF)
    for col, key, mk in ((PALETTE["blue_main"], "majority_err_caught", "o"),
                         (PALETTE["red_strong"], "minority_err_caught", "s")):
        m, sd = s[f"{key}_mean"].to_numpy() * 100, s[f"{key}_std"].to_numpy() * 100
        ax.fill_between(x, m - sd, m + sd, color=col, alpha=0.15, lw=0)
        ax.plot(x, m, color=col, lw=LW, marker=mk, ms=MS, markevery=2, solid_capstyle="round")
    ax.axvline(20, color="black", alpha=0.15, lw=1.0)
    ax.set(xlim=(0, 60), ylim=(0, 100), xticks=[0, 20, 40, 60], yticks=[0, 25, 50, 75, 100])
    ax.set_xlabel("Least-confident clips deferred (%)")
    ax.set_ylabel("Errors deferred (%) \u2191")
    ax.set_title(title, fontsize=8.5, loc="left", fontweight="bold")
# Dedicated legend row (skill pattern): keeps keys off the data.
handles = [Line2D([0], [0], color=PALETTE["blue_main"], lw=LW, marker="o", ms=MS, label="(a) SVM"),
           Line2D([0], [0], color=PALETTE["teal"], lw=LW, marker="s", ms=MS, label="(a) CRNN (shipped)"),
           Line2D([0], [0], color=PALETTE["blue_main"], lw=LW, marker="o", ms=MS, label="(b, c) other errors"),
           Line2D([0], [0], color=PALETTE["red_strong"], lw=LW, marker="s", ms=MS, label="(b, c) source-related errors"),
           Line2D([0], [0], **REF, label="ideal calibration / random deferral"),
           Patch(color="black", alpha=0.15, label="\u00b11 SD over repeats")]
fig.legend(handles=handles, loc="lower center", ncols=3, fontsize=7, handlelength=1.8, columnspacing=1.2,
           bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(pad=0.6, w_pad=1.6, rect=(0, 0.13, 1, 1))
FIG.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG / "deferral.pdf")
fig.savefig(FIG / "deferral_preview.png", dpi=300)
plt.close(fig)
