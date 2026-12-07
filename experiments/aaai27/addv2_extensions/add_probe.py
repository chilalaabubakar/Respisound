"""ADD v2: linear probe on frozen PANNs CNN14 embeddings (post hoc), committed grouped folds.

Writes preds in the harness format to <out_dir>/preds/P1__grouped__r*.csv, then reports
macro recall, paired comparisons with the committed C2/C6/C7 runs (corrected resampled
t-test, the paper's wording rules) and the Section 5 safeguard diagnostics.

Usage: python -I add_probe.py <repo>/experiments <embeddings.npy> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

exp, emb, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
CLASSES = ["asthma", "bronchial", "copd", "healthy", "pneumonia"]
P = [f"p_{c}" for c in CLASSES]
MIN = {("asthma", 44100), ("bronchial", 4000), ("pneumonia", 4000)}
m = pd.read_csv(exp / "data/manifest.csv"); m = m[m.status == "ok"].reset_index(drop=True)
X = np.load(emb); y = m.label.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
src = np.array([(l, s) in MIN for l, s in zip(m.label, m.native_sr)])
(out / "preds").mkdir(parents=True, exist_ok=True)


def mrec(yt, yp):
    return float(np.mean([(yp[yt == k] == k).mean() for k in np.unique(yt)]))


runs = []
for r in range(5):
    f = m[f"fold_grouped_r{r}"].to_numpy(); frames = []
    for k in range(5):
        tr, te = np.flatnonzero(f != k), np.flatnonzero(f == k)
        pipe = Pipeline([("scale", StandardScaler()),
                         ("clf", LogisticRegression(class_weight="balanced", C=1.0, max_iter=5000))]).fit(X[tr], y[tr])
        proba = np.zeros((len(te), 5)); proba[:, pipe.classes_] = pipe.predict_proba(X[te]); yp = proba.argmax(1)
        runs.append(dict(repeat=r, fold=k, macro_recall=mrec(y[te], yp)))
        fr = pd.DataFrame({"file_id": m.file_id.iloc[te].to_numpy(), "repeat": r, "fold": k, "y_true": y[te], "y_pred": yp})
        for i, c in enumerate(CLASSES): fr[f"p_{c}"] = proba[:, i]
        frames.append(fr)
    pd.concat(frames).to_csv(out / "preds" / f"P1__grouped__r{r}.csv", index=False)
p1 = pd.DataFrame(runs)
print(f"P1 (PANNs linear probe) macro recall {p1.macro_recall.mean():.3f} +/- {p1.macro_recall.std(ddof=1):.3f}")

for other in ("C2", "C6", "C7"):
    o = pd.concat(pd.read_csv(exp / f"results/runs/{other}__grouped__r{r}.csv") for r in range(5)).sort_values(["repeat", "fold"])
    d = p1.sort_values(["repeat", "fold"]).macro_recall.to_numpy() - o.macro_recall.to_numpy()
    J = len(d); se = np.sqrt((1 / J + 0.25) * d.var(ddof=1)); tc = stats.t.ppf(0.975, J - 1)
    lo, hi = d.mean() - tc * se, d.mean() + tc * se
    v = ("P1 outperforms" if lo > 0 else f"{other} outperforms") if (lo > 0 or hi < 0) else ("comparable" if (-0.03 <= lo and hi <= 0.03) else "inconclusive")
    print(f"  P1 - {other}: {100*d.mean():+.1f} pts [{100*lo:+.1f}, {100*hi:+.1f}]  {v}")

d = pd.concat(pd.read_csv(out / "preds" / f"P1__grouped__r{r}.csv") for r in range(5)).merge(
    m[["file_id", "label", "native_sr"]], on="file_id")
d["conf"] = d[P].max(axis=1); d["ok"] = d.y_true == d.y_pred
d["src"] = [(l, s) in MIN for l, s in zip(d.label, d.native_sr)]
r = {k: [] for k in ("err_src", "err_other", "high_src", "high_other", "defer_src", "defer_other")}
for rep, s in d.groupby("repeat"):
    a, t = s[s.src], s[~s.src]
    r["err_src"].append(1 - a.ok.mean()); r["err_other"].append(1 - t.ok.mean())
    r["high_src"].append((a[~a.ok].conf >= 0.8).mean()); r["high_other"].append((t[~t.ok].conf >= 0.8).mean())
    s2 = s.sort_values("conf"); dfr = s2.iloc[:int(round(0.2 * len(s2)))]
    r["defer_src"].append((~dfr.ok & dfr.src).sum() / (~s2.ok & s2.src).sum())
    r["defer_other"].append((~dfr.ok & ~dfr.src).sum() / (~s2.ok & ~s2.src).sum())
g = lambda k: f"{np.mean(r[k]):.2f}"
print(f"  error rate: source-related clips {g('err_src')} vs other {g('err_other')}")
print(f"  errors shown High: source-related {g('high_src')} vs other {g('high_other')}")
print(f"  20% deferral catches: source-related {g('defer_src')} vs other {g('defer_other')}")
