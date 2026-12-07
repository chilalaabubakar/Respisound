"""Cross-corpus safeguard table (post hoc), one definition for every cell.

For each corpus, cell and model: error rate in the cell; share of the cell's errors shown in
the High tier (p >= 0.80) vs share of the model's other errors (outside the cell); share of
each referred by (a) the 20% least-confident clips and (b) the 20% clips farthest from all
class means (tied-covariance Mahalanobis, fitted per training fold; PCA to 64 dims for
embeddings). Means over five repeats of patient-grouped CV.

Usage: python -I cross_table.py <repo>/experiments <work_dir>

<work_dir> holds the derived features (not committed; rebuild them with the scripts named here):
  add_exp/add_F30_full.npy, add_exp/add_panns_emb.npy    (addv2_extensions/add_features.py)
  add_exp/preds/P1__grouped__r*.csv                      (addv2_extensions/add_probe.py; committed copy in addv2_extensions/preds)
  icbhi_exp/data/clips.csv, F30_full.npy, panns_emb.npy (icbhi/prepare.py, icbhi/panns_embed.py; clips.csv = icbhi/clips_with_folds.csv)
  icbhi_exp/results/preds/*.csv                          (icbhi/run_icbhi.py; committed copy in icbhi/results/preds)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

repo, S = Path(sys.argv[1]), Path(sys.argv[2])


def maha(Xtr, ytr, Xte, ridge=1e-3, max_dims=64):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    if Xtr.shape[1] > max_dims:
        _, _, vt = np.linalg.svd(Xtr - Xtr.mean(0), full_matrices=False)
        Xtr, Xte = Xtr @ vt[:max_dims].T, Xte @ vt[:max_dims].T
    cls = np.unique(ytr)
    means = np.stack([Xtr[ytr == c].mean(0) for c in cls])
    cen = np.concatenate([Xtr[ytr == c] - means[i] for i, c in enumerate(cls)])
    inv = np.linalg.inv(cen.T @ cen / len(cen) + ridge * np.eye(Xtr.shape[1]))
    return np.stack([np.einsum("ij,jk,ik->i", Xte - c, inv, Xte - c) for c in means], 1).min(1)


def evaluate(ids, y, folds, cell, preds_dir, cfg, idcol, feats, classes):
    P = [f"p_{c}" for c in classes]
    X = np.load(feats).astype(np.float64)
    r = {k: [] for k in ("err", "high_c", "high_o", "conf_c", "conf_o", "det_c", "det_o")}
    for rep in range(5):
        pr = pd.read_csv(preds_dir / f"{cfg}__grouped__r{rep}.csv").set_index(idcol).loc[ids]
        wrong = pr.y_true.to_numpy() != pr.y_pred.to_numpy()
        conf = pr[P].max(axis=1).to_numpy()
        f = folds[rep]
        det = np.empty(len(ids))
        for k in range(5):
            det[f == k] = maha(X[f != k], y[f != k], X[f == k])
        n = int(round(0.2 * len(ids)))
        by_conf = np.zeros(len(ids), bool); by_conf[np.argsort(conf)[:n]] = True
        by_det = np.zeros(len(ids), bool); by_det[np.argsort(-det)[:n]] = True
        ec, eo = wrong & cell, wrong & ~cell
        r["err"].append(wrong[cell].mean())
        r["high_c"].append((conf[ec] >= 0.8).mean()); r["high_o"].append((conf[eo] >= 0.8).mean())
        r["conf_c"].append(by_conf[ec].mean()); r["conf_o"].append(by_conf[eo].mean())
        r["det_c"].append(by_det[ec].mean()); r["det_o"].append(by_det[eo].mean())
    return {k: float(np.mean(v)) for k, v in r.items()}, int(cell.sum())


rows = []
# ADD v2
A = ["asthma", "bronchial", "copd", "healthy", "pneumonia"]
m = pd.read_csv(repo / "data/manifest.csv"); m = m[m.status == "ok"].reset_index(drop=True)
y = m.label.map({c: i for i, c in enumerate(A)}).to_numpy()
folds = [m[f"fold_grouped_r{r}"].to_numpy() for r in range(5)]
MIN = {("asthma", 44100), ("bronchial", 4000), ("pneumonia", 4000)}
cell = np.array([(l, s) in MIN for l, s in zip(m.label, m.native_sr)])
for name, cfg, pdir, feats in [("SVM", "C2", repo / "results/preds", S / "add_exp/add_F30_full.npy"),
                               ("CRNN", "C6", repo / "results/preds", S / "add_exp/add_F30_full.npy"),
                               ("PANNs", "P1", S / "add_exp/preds", S / "add_exp/add_panns_emb.npy")]:
    res, n = evaluate(m.file_id, y, folds, cell, pdir, cfg, "file_id", feats, A)
    rows.append(("ADD v2", "minority-rate (sampling rate)", name, n, res))
# ICBHI
I = ["bronchiectasis", "bronchiolitis", "copd", "healthy", "pneumonia", "urti"]
c = pd.read_csv(S / "icbhi_exp/data/clips.csv", dtype={"pid": str})
y = c.y.to_numpy(); folds = [c[f"fold_grouped_r{r}"].to_numpy() for r in range(5)]
cells = {"pre-specified (device-atypical)": c.device_atypical.to_numpy(),
         "exploratory: COPD on LittC2SE": ((c.label == "copd") & (c.device == "LittC2SE")).to_numpy()}
for cname, cm in cells.items():
    for name, cfg, feats in [("SVM", "C2", "F30_full"), ("CRNN", "C6", "F30_full"), ("PANNs", "P1", "panns_emb")]:
        res, n = evaluate(c.clip_id, y, folds, cm, S / "icbhi_exp/results/preds", cfg, "clip_id",
                          S / f"icbhi_exp/data/{feats}.npy", I)
        rows.append(("ICBHI", cname, name, n, res))

out = []
for corpus, cname, model, n, r in rows:
    out.append(dict(corpus=corpus, cell=cname, model=model, clips=n, **{k: round(v, 2) for k, v in r.items()}))
df = pd.DataFrame(out)
pd.set_option("display.width", 220)
print(df.to_string(index=False))
df.to_csv(S / "icbhi_exp/cross_table.csv", index=False)
