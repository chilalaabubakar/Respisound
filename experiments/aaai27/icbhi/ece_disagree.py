"""ICBHI: calibration (ECE, 15 bins, top label) and SVM-CRNN disagreement, per cell (post hoc).

Disagreement flags a clip when the two models predict different classes. For each displayed
model we report the share of its errors flagged inside a cell vs outside it, and the share of
its errors in the cell on which the second model made the same wrong prediction.
Means over five repeats of patient-grouped CV.

Usage: python -I ece_disagree.py <icbhi dir>   (e.g. experiments/aaai27/icbhi; uses the committed predictions)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

S = Path(sys.argv[1])
I = ["bronchiectasis", "bronchiolitis", "copd", "healthy", "pneumonia", "urti"]
P = [f"p_{c}" for c in I]
clips = S / "data/clips.csv" if (S / "data/clips.csv").exists() else S / "clips_with_folds.csv"
c = pd.read_csv(clips, dtype={"pid": str})
cells = {"pre-specified": c.device_atypical.to_numpy(),
         "exploratory": ((c.label == "copd") & (c.device == "LittC2SE")).to_numpy()}


def load(cfg, r):
    return pd.read_csv(S / f"results/preds/{cfg}__grouped__r{r}.csv").set_index("clip_id").loc[c.clip_id]


def ece(conf, ok, bins=15):
    e = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(conf, e[1:-1]), 0, bins - 1)
    return sum(abs(ok[idx == b].mean() - conf[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any())


for cfg in ("C2", "C5", "C6", "P1"):
    v = [ece(p[P].max(axis=1).to_numpy(), (p.y_true == p.y_pred).to_numpy()) for p in (load(cfg, r) for r in range(5))]
    print(f"ECE {cfg}: {np.mean(v):.3f} +/- {np.std(v, ddof=1):.3f}")

for shown, other in (("C2", "C6"), ("C6", "C2")):
    acc = {k: [] for k in ("flag", "acc_agree", "acc_dis", "flag_all")}
    per = {n: {k: [] for k in ("in", "out", "same")} for n in cells}
    for r in range(5):
        a, b = load(shown, r), load(other, r)
        wrong = (a.y_true != a.y_pred).to_numpy(); dis = (a.y_pred != b.y_pred).to_numpy()
        acc["flag"].append(dis.mean()); acc["acc_agree"].append(1 - wrong[~dis].mean())
        acc["acc_dis"].append(1 - wrong[dis].mean()); acc["flag_all"].append(dis[wrong].mean())
        for n, cm in cells.items():
            per[n]["in"].append(dis[wrong & cm].mean()); per[n]["out"].append(dis[wrong & ~cm].mean())
            per[n]["same"].append((~dis[wrong & cm]).mean())
    m = {k: round(float(np.mean(x)), 2) for k, x in acc.items()}
    print(f"{shown} shown, {other} second: disagree {m['flag']}, acc agree {m['acc_agree']} / disagree {m['acc_dis']}, "
          f"flags {m['flag_all']} of all errors")
    for n in cells:
        print(f"  {n}: flagged {np.mean(per[n]['in']):.2f} of cell errors vs {np.mean(per[n]['out']):.2f} of other errors; "
              f"same error {np.mean(per[n]['same']):.2f}")
