"""Patient-group bootstrap intervals for the safeguard tables (reviewer request; post hoc).

One definition for both corpora and all models. The displayed class is the class with the highest
displayed probability. (The submission took the SVM's class on ADD v2 from SVC.predict, which
differs from the most probable Platt class on 5 to 6% of clips; corrected here.)
The ICBHI random forest uses probes.py C5: the RF predictions committed with the submission do not
reproduce from the committed code (see README.md in this folder).

Quantities, averaged over the five CV repeats inside every replicate:
  err    error rate in the cell / outside it
  high   share of errors with p >= 0.80, conf share referred among the 20% least-confident clips,
  det    share referred among the 20% of clips farthest from every class mean; each for errors
         inside the cell and outside it, and the difference inside - outside.
Resampling unit: patient group (ADD v2) or patient (ICBHI), drawn with replacement, separately for
units that contribute at least one clip to the cell and all others, so that no replicate loses the
cell; a unit's clips and repeats always move together. Referral flags are computed once on the full
corpus and kept fixed. 10,000 replicates, percentile 95% intervals. Predictions are fixed, so the
intervals reflect sampling of patients given the trained models, not retraining.

Usage: python -I bootstrap.py <repo>/experiments <work_dir> <out.csv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

exp, S, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
B, HIGH = 10_000, 0.80
aa = exp / "aaai27"


def maha(Xtr, ytr, Xte, ridge=1e-3, dims=64):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    if Xtr.shape[1] > dims:
        _, _, vt = np.linalg.svd(Xtr - Xtr.mean(0), full_matrices=False)
        Xtr, Xte = Xtr @ vt[:dims].T, Xte @ vt[:dims].T
    cls = np.unique(ytr); mean = np.stack([Xtr[ytr == c].mean(0) for c in cls])
    cen = np.concatenate([Xtr[ytr == c] - mean[i] for i, c in enumerate(cls)])
    inv = np.linalg.inv(cen.T @ cen / len(cen) + ridge * np.eye(Xtr.shape[1]))
    return np.stack([(((Xte - c) @ inv) * (Xte - c)).sum(1) for c in mean], 1).min(1)


def top20(score):
    f = np.zeros(len(score), bool); f[np.argsort(score, kind="stable")[:int(round(0.2 * len(score)))]] = True
    return f


def analyse(preds, idcol, ids, units, cell, classes, det):
    """Returns the statistics for the point estimate and all replicates."""
    P = [f"p_{c}" for c in classes]
    uu, ui = np.unique(units, return_inverse=True); n = len(uu)
    num = []      # per repeat: counts per unit, (n_units, n_quantities)
    for r in range(5):
        d = preds[r].set_index(idcol).loc[ids]
        p = d[P].to_numpy(); conf = p.max(1); w = p.argmax(1) != d.y_true.to_numpy()
        hi, lo = conf >= HIGH, top20(conf); ood = top20(-det[r])
        cols = []
        for c in (cell, ~cell):
            e = w & c
            cols += [c, e, e & hi, e & lo, e & ood]
        num.append(np.stack([np.bincount(ui, x.astype(float), n) for x in cols], 1))
    N = np.stack(num)                                   # (repeats, units, 10)
    has = np.bincount(ui, cell.astype(float), n) > 0
    rng = np.random.default_rng(2027)
    W = np.zeros((B + 1, n)); W[0] = 1
    for s in (np.flatnonzero(has), np.flatnonzero(~has)):
        W[1:, s] = rng.multinomial(len(s), np.full(len(s), 1 / len(s)), size=B)
    T = np.stack([W @ x for x in N], 1)               # (replicates, repeats, 10)
    with np.errstate(all="ignore"):
        res = {}
        for j, side in enumerate(("in", "out")):
            t = T[:, :, 5 * j:5 * j + 5]
            res[f"err_{side}"] = t[..., 1] / t[..., 0]
            for q, name in ((2, "high"), (3, "conf"), (4, "det")):
                res[f"{name}_{side}"] = t[..., q] / t[..., 1]
        res = {k: np.nanmean(v, 1) for k, v in res.items()}
    for name in ("err", "high", "conf", "det"):
        res[f"{name}_diff"] = res[f"{name}_in"] - res[f"{name}_out"]
    return res, int(has.sum()), float(T[0, :, 1].mean())


rows = []


def add(corpus, cellname, model, detector, *args):
    res, nu, nerr = analyse(*args)
    row = dict(corpus=corpus, cell=cellname, model=model, detector=detector, clips=int(args[4].sum()), units=nu, errors_per_repeat=round(nerr, 1))
    for k, v in res.items():
        lo, hi = np.nanpercentile(v[1:], [2.5, 97.5]); row |= {k: v[0], f"{k}_lo": lo, f"{k}_hi": hi}
    rows.append(row)


def fdet(X, y, folds):
    X = np.load(X).astype(float); o = []
    for f in folds:
        s = np.empty(len(y))
        for k in range(5): s[f == k] = maha(X[f != k], y[f != k], X[f == k])
        o.append(s)
    return o


def rd(d, c): return [pd.read_csv(d / f"{c}__grouped__r{r}.csv") for r in range(5)]


def split(path): d = pd.read_csv(path); return [d[d.repeat == r] for r in range(5)]


A = ["asthma", "bronchial", "copd", "healthy", "pneumonia"]
I = ["bronchiectasis", "bronchiolitis", "copd", "healthy", "pneumonia", "urti"]
m = pd.read_csv(exp / "data/manifest.csv"); m = m[m.status == "ok"].reset_index(drop=True)
c = pd.read_csv(aa / "icbhi/clips_with_folds.csv", dtype={"pid": str})
MIN = {("asthma", 44100), ("bronchial", 4000), ("pneumonia", 4000)}
corp = {
    "ADD v2": (m.file_id, m.patient_group.to_numpy(), A, m, S / "f_add", exp / "results/preds", aa / "addv2_extensions/preds", "file_id", "addv2",
               {"minority-rate": np.array([t in MIN for t in zip(m.label, m.native_sr)])}),
    "ICBHI": (c.clip_id, c.pid.to_numpy(), I, c, S / "f_icbhi", aa / "icbhi/results/preds", aa / "icbhi/results/preds", "clip_id", "icbhi",
              {"pre-specified": c.device_atypical.to_numpy(bool), "exploratory": ((c.label == "copd") & (c.device == "LittC2SE")).to_numpy()})}
for corpus, (ids, units, cls, meta, F, pd1, pd2, idc, tag, cells) in corp.items():
    y = meta.label.map({k: i for i, k in enumerate(cls)}).to_numpy(); folds = [meta[f"fold_grouped_r{r}"].to_numpy() for r in range(5)]
    d30 = fdet(F / "F30.npy", y, folds)
    runs = [("SVM", "F30", rd(pd1, "C2"), idc, d30), ("RF", "F30", rd(pd1, "C5") if corpus == "ADD v2" else split(S / "preds/C5_icbhi.csv"), idc if corpus == "ADD v2" else "id", d30), ("CRNN", "F30 (as submitted)", rd(pd1, "C6"), idc, d30),
            ]
    if (F / "panns.npy").exists(): runs.append(("PANNs", "own embedding", rd(pd2, "P1"), idc, fdet(F / "panns.npy", y, folds)))
    if (S / f"preds/T1_{tag}.csv").exists(): runs.append(("AST", "own embedding", split(S / f"preds/T1_{tag}.csv"), "id", fdet(F / "ast.npy", y, folds)))
    if corpus == "ADD v2": runs.append(("CRNN-6", "F30", rd(pd1, "C7"), idc, d30))
    emb = [S / f"crnn/C6emb_{tag}__r{r}.csv" for r in range(5)]
    if all(e.exists() for e in emb):
        pr = [pd.read_csv(e) for e in emb]
        runs.append(("CRNN retrained", "own embedding", pr, "id", [p.set_index("id").loc[ids].det.to_numpy() for p in pr]))
        runs.append(("CRNN retrained", "F30", pr, "id", d30))
    for cn, cm in cells.items():
        for name, dn, pr, ic, det in runs:
            add(corpus, cn, name, dn, pr, ic, ids, units, cm, cls, det)
R = pd.DataFrame(rows); R.round(4).to_csv(out, index=False)
f = lambda r, k: f"{r[k]:.2f} [{r[k + '_lo']:.2f},{r[k + '_hi']:.2f}]"
for r in rows:
    print(r["corpus"], r["cell"], "|", r["model"], "|", r["detector"], f"| {r['clips']} clips {r['units']} units {r['errors_per_repeat']} errors")
    for k in ("err", "high", "conf", "det"): print("   ", k, "in", f(r, k + "_in"), "out", f(r, k + "_out"), "diff", f(r, k + "_diff"))
