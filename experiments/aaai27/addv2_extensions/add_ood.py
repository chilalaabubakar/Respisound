"""ADD v2: feature-space detection of unusual inputs vs confidence-based referral (post hoc).

Same method as ood_test.py (tied-covariance Mahalanobis to class means, fitted per training
fold; PCA to 64 dimensions for embeddings), on the committed manifest and grouped folds.
Source-related errors = errors on the paper's minority-rate clips.

Usage: python -I add_ood.py <repo>/experiments <features.npy> <preds_dir> <cfg> [tag]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

exp, feats, preds_dir, cfg = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4]
tag = sys.argv[5] if len(sys.argv) > 5 else Path(feats).stem
CLASSES = ["asthma", "bronchial", "copd", "healthy", "pneumonia"]
P = [f"p_{c}" for c in CLASSES]
MIN = {("asthma", 44100), ("bronchial", 4000), ("pneumonia", 4000)}
m = pd.read_csv(exp / "data/manifest.csv")
m = m[m.status == "ok"].reset_index(drop=True)
X = np.load(feats).astype(np.float64)
y = m.label.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
src = np.array([(l, s) in MIN for l, s in zip(m.label, m.native_sr)])


def maha_scores(Xtr, ytr, Xte, ridge=1e-3, max_dims=64):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    if Xtr.shape[1] > max_dims:
        _, _, vt = np.linalg.svd(Xtr - Xtr.mean(0), full_matrices=False)
        Xtr, Xte = Xtr @ vt[:max_dims].T, Xte @ vt[:max_dims].T
    means = np.stack([Xtr[ytr == c].mean(0) for c in np.unique(ytr)])
    cen = np.concatenate([Xtr[ytr == c] - means[i] for i, c in enumerate(np.unique(ytr))])
    inv = np.linalg.inv(cen.T @ cen / len(cen) + ridge * np.eye(Xtr.shape[1]))
    return np.stack([np.einsum("ij,jk,ik->i", Xte - c, inv, Xte - c) for c in means], 1).min(1)


res = {k: [] for k in ("conf_src", "conf_other", "ood_src", "ood_other")}
for r in range(5):
    pr = pd.read_csv(preds_dir / f"{cfg}__grouped__r{r}.csv").set_index("file_id").loc[m.file_id]
    wrong = pr.y_true.to_numpy() != pr.y_pred.to_numpy()
    conf = pr[P].max(axis=1).to_numpy()
    f = m[f"fold_grouped_r{r}"].to_numpy()
    ood = np.empty(len(m))
    for k in range(5):
        ood[f == k] = maha_scores(X[f != k], y[f != k], X[f == k])
    n = int(round(0.2 * len(m)))
    for name, order in (("conf", np.argsort(conf)), ("ood", np.argsort(-ood))):
        ref = np.zeros(len(m), bool); ref[order[:n]] = True
        res[f"{name}_src"].append((wrong & src & ref).sum() / (wrong & src).sum())
        res[f"{name}_other"].append((wrong & ~src & ref).sum() / (wrong & ~src).sum())
print(f"[ADD v2, {tag}] errors of {cfg} referred at 20% (mean over 5 repeats):")
print(f"  lowest confidence             source-related {np.mean(res['conf_src']):.2f} | other {np.mean(res['conf_other']):.2f}")
print(f"  Mahalanobis (unusual input)   source-related {np.mean(res['ood_src']):.2f} | other {np.mean(res['ood_other']):.2f}")
