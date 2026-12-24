"""Camera-ready classical runs on the committed patient-grouped folds (post hoc).

  C2 / C5            reference SVM / RF on F30 recomputed here
  C2_rms / C5_rms    same after equalizing clip RMS (amplitude normalization)
  T1                 balanced logistic regression on frozen AST embeddings
  L0                 logistic regression on clip level + noise-floor proxy only
  W0..W3             SVM trained and tested on one 1.5 s window (start 0, 1.5, 3.0, 4.5 s)
  B0, AGE, B0AGE     ICBHI only: device; age (3 bins: <18, 18-64, 65+); both
                     (the one patient without a recorded age forms its own category)
Paired differences: corrected resampled t-test (Nadeau & Bengio), the paper's wording rules.

Usage: python -I probes.py <addv2|icbhi> <repo>/experiments <feature_dir> <out_dir> <cfg> [<cfg> ...]
       ICBHI demographic configs read <feature_dir>/demographics.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

corpus, exp, feats, out, cfgs = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5:]
if corpus == "addv2":
    C = ["asthma", "bronchial", "copd", "healthy", "pneumonia"]
    m = pd.read_csv(exp / "data/manifest.csv"); m = m[m.status == "ok"].reset_index(drop=True); ids = m.file_id
else:
    C = ["bronchiectasis", "bronchiolitis", "copd", "healthy", "pneumonia", "urti"]
    m = pd.read_csv(exp / "aaai27/icbhi/clips_with_folds.csv", dtype={"pid": str}); ids = m.clip_id
y = m.label.map({c: i for i, c in enumerate(C)}).to_numpy()


def data(c):
    if c in ("C2", "C5"): return np.load(feats / "F30.npy")
    if c.endswith("_rms"): return np.load(feats / "F30_rmsnorm.npy")
    if c == "T1": return np.load(feats / "ast.npy")
    if c == "L0": return pd.read_csv(feats / "level.csv")[["rms_dbfs", "floor_db"]].to_numpy()
    if c[0] == "W": return np.load(feats / "F30_win.npy")[:, int(c[1])]
    d = pd.read_csv(feats / "demographics.txt", sep=r"\s+", header=None, dtype={0: str}).set_index(0)[1]
    a = m.pid.map(d); age = np.where(a.isna(), "missing", np.where(a < 18, "child", np.where(a < 65, "adult", "65+")))
    cols = {"B0": [m.device], "AGE": [age], "B0AGE": [m.device, age]}[c]
    return np.stack([np.asarray(x, dtype=object) for x in cols], 1)


def model(c, seed):
    if c[:2] == "C5": return RandomForestClassifier(100, class_weight="balanced", random_state=seed)
    if c[:2] == "C2" or c[0] == "W":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                                                   probability=True, random_state=seed))
    enc = OneHotEncoder(handle_unknown="ignore") if c in ("B0", "AGE", "B0AGE") else StandardScaler()
    return make_pipeline(enc, LogisticRegression(class_weight="balanced", C=1.0, max_iter=5000))


def run(c, r, k):
    X, f = data(c), m[f"fold_grouped_r{r}"].to_numpy(); tr, te = f != k, f == k
    e = model(c, r * 10 + k).fit(X[tr], y[tr]); P = np.zeros((te.sum(), len(C))); P[:, e.classes_] = e.predict_proba(X[te])
    d = pd.DataFrame({"id": ids[te].to_numpy(), "repeat": r, "fold": k, "y_true": y[te], "y_pred": P.argmax(1)})
    for i, n in enumerate(C): d[f"p_{n}"] = P[:, i]
    return d


out.mkdir(parents=True, exist_ok=True)
for c in cfgs:
    d = pd.concat(Parallel(n_jobs=2)(delayed(run)(c, r, k) for r in range(5) for k in range(5)))
    d.to_csv(out / f"{c}_{corpus}.csv", index=False)
    s = d.groupby(["repeat", "fold"]).apply(lambda g: np.mean([(g.y_pred[g.y_true == t] == t).mean() for t in np.unique(g.y_true)]), include_groups=False)
    print(f"{corpus} {c}: macro recall {s.mean():.3f} +/- {s.std(ddof=1):.3f}", flush=True)
