"""Feature-space detection of unusual inputs versus confidence-based deferral.

For each outer fold, fit on the training clips only:
  standardizer, class means and a shared (tied) covariance with a small ridge.
Score each test clip by its minimum Mahalanobis distance to the class means
(large = unusual). Refer the 20% highest-scoring clips and compare with
referring the 20% least-confident clips of the displayed model.

Reported: share of the displayed model's errors that are referred, separately for
errors in the pre-specified device-atypical cells, in the exploratory cell
(COPD recorded on LittC2SE) and all other errors.

Usage: python -I ood_test.py <exp_dir> <features.npy> <model_cfg> [label]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["bronchiectasis", "bronchiolitis", "copd", "healthy", "pneumonia", "urti"]
P = [f"p_{c}" for c in CLASSES]
exp, feats, cfg = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
tag = sys.argv[4] if len(sys.argv) > 4 else Path(feats).stem
m = pd.read_csv(exp / "data/clips.csv", dtype={"pid": str})
X = np.load(feats).astype(np.float64)
y = m.y.to_numpy()
explor = ((m.label == "copd") & (m.device == "LittC2SE")).to_numpy()
atyp = m.device_atypical.to_numpy()


def maha_scores(Xtr, ytr, Xte, ridge=1e-3, max_dims=64):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    if Xtr.shape[1] > max_dims:  # high-dimensional embeddings: PCA fitted on the training fold only
        _, _, vt = np.linalg.svd(Xtr - Xtr.mean(0), full_matrices=False)
        Xtr, Xte = Xtr @ vt[:max_dims].T, Xte @ vt[:max_dims].T
    classes = np.unique(ytr)
    means = np.stack([Xtr[ytr == c].mean(0) for c in classes])
    cen = np.concatenate([Xtr[ytr == c] - means[i] for i, c in enumerate(classes)])
    cov = cen.T @ cen / len(cen) + ridge * np.eye(Xtr.shape[1])
    inv = np.linalg.inv(cov)
    d = np.stack([np.einsum("ij,jk,ik->i", Xte - mu_c, inv, Xte - mu_c) for mu_c in means], 1)
    return d.min(1)


res = {k: [] for k in ("conf_atyp", "conf_explor", "conf_other", "ood_atyp", "ood_explor", "ood_other")}
for r in range(5):
    pr = pd.read_csv(exp / f"results/preds/{cfg}__grouped__r{r}.csv").set_index("clip_id").loc[m.clip_id]
    wrong = (pr.y_true.to_numpy() != pr.y_pred.to_numpy())
    conf = pr[P].max(axis=1).to_numpy()
    f = m[f"fold_grouped_r{r}"].to_numpy()
    ood = np.empty(len(m))
    for k in range(5):
        tr, te = f != k, f == k
        ood[te] = maha_scores(X[tr], y[tr], X[te])
    n = int(round(0.2 * len(m)))
    by_conf = np.zeros(len(m), bool); by_conf[np.argsort(conf)[:n]] = True
    by_ood = np.zeros(len(m), bool); by_ood[np.argsort(-ood)[:n]] = True
    other = ~atyp & ~explor
    for name, ref in (("conf", by_conf), ("ood", by_ood)):
        res[f"{name}_atyp"].append((wrong & atyp & ref).sum() / max(1, (wrong & atyp).sum()))
        res[f"{name}_explor"].append((wrong & explor & ref).sum() / max(1, (wrong & explor).sum()))
        res[f"{name}_other"].append((wrong & other & ref).sum() / max(1, (wrong & other).sum()))
print(f"[{tag}] errors of {cfg} referred at a 20% referral rate (mean over 5 repeats):")
for name in ("conf", "ood"):
    lab = "lowest confidence" if name == "conf" else "Mahalanobis (unusual input)"
    print(f"  {lab:28s} pre-specified atypical {np.mean(res[name+'_atyp']):.2f} | "
          f"COPD on LittC2SE {np.mean(res[name+'_explor']):.2f} | other errors {np.mean(res[name+'_other']):.2f}")
