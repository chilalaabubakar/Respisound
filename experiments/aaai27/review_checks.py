"""Post hoc checks added after internal review (Section 4 and Section 5 additions).

Reads only the committed out-of-fold predictions and manifest on the repo's
camera-ready-revision branch. Nothing is refit.

  1. Patient groups that contain clips at both native sampling rates.
  2. Within mixed-rate groups of the minority-rate classes: SVM accuracy by rate.
  3. Low-pass control (B2): minority-rate error rate and share of errors in the High tier.
  4. Macro recall of the SVM on cases where SVM and another model agree (Table 6, "MR kept").

Usage: python -I review_checks.py <repo_root>/experiments
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(sys.argv[1])
C = ["asthma", "bronchial", "copd", "healthy", "pneumonia"]
P = [f"p_{c}" for c in C]
MINORITY = {("asthma", 44100), ("bronchial", 4000), ("pneumonia", 4000)}

m = pd.read_csv(EXP / "data/manifest.csv")[["file_id", "label", "native_sr", "patient_group"]]


def load(cfg):
    d = pd.concat(pd.read_csv(EXP / f"results/preds/{cfg}__grouped__r{r}.csv") for r in range(5))
    d = d.merge(m, on="file_id")
    d["conf"] = d[P].max(axis=1)
    d["ok"] = d.y_true == d.y_pred
    d["minority"] = [(l, s) in MINORITY for l, s in zip(d.label, d.native_sr)]
    return d


def macro_recall(y, p):
    return float(np.mean([(p[y == k] == k).mean() for k in np.unique(y)]))


# 1. Mixed-rate groups
rates = m.groupby("patient_group").native_sr.nunique()
mixed = set(rates[rates > 1].index)
print("patient groups:", m.patient_group.nunique(), "| with clips at both rates:", len(mixed),
      "| single-rate:", m.patient_group.nunique() - len(mixed))
print("mixed groups by class:", m[m.patient_group.isin(mixed)].groupby("label").patient_group.nunique().to_dict())

# 2. Within mixed groups of minority-rate classes, SVM (C2) accuracy by rate
d = load("C2")
print("\nSVM accuracy by rate within mixed groups of minority-rate classes (clips, accuracy):")
for g in sorted(mixed):
    sub = d[d.patient_group == g]
    if sub.label.iloc[0] in ("asthma", "bronchial", "pneumonia"):
        r = sub.groupby("native_sr").ok.agg(["size", "mean"])
        print(" ", g, {int(k): (int(v["size"] / 5), round(v["mean"], 2)) for k, v in r.iterrows()})
print("minority-rate clips in mixed groups:", int(d[d.minority & d.patient_group.isin(mixed)].shape[0] / 5))

# 3. Low-pass control on source-related errors
print("\nminority-rate error rate | share of minority-rate errors in High tier (p >= 0.80):")
for cfg in ("C2", "B2_C2", "C5", "B2_C5", "C6", "B2_C6"):
    d = load(cfg)
    mi = d[d.minority]
    err = mi[~mi.ok]
    print(f"  {cfg:6s} {1 - mi.ok.mean():.2f} | {(err.conf >= 0.80).mean():.2f}")

# 4. Macro recall kept when SVM agrees with another model
print("\nSVM macro recall on cases where SVM agrees with:")
for other in ("C5", "C6", "C7"):
    vals = []
    for r in range(5):
        a = pd.read_csv(EXP / f"results/preds/C2__grouped__r{r}.csv").set_index("file_id")
        b = pd.read_csv(EXP / f"results/preds/{other}__grouped__r{r}.csv").set_index("file_id").loc[a.index]
        agree = a.y_pred.values == b.y_pred.values
        vals.append(macro_recall(a.y_true.values[agree], a.y_pred.values[agree]))
    print(f"  {other}: {np.mean(vals):.3f} +/- {np.std(vals, ddof=1):.3f}")
