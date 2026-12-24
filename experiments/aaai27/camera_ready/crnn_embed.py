"""Retrain the shipped 1.5 s CRNN (config C6) and score unusual inputs in ITS OWN feature space.

The original runs stored predictions but not weights or embeddings, so the Mahalanobis detector
of the submission used the 30 hand-crafted features for the CRNN. Here every fold is retrained
with the committed folds, seeds and training loop; for each test clip we save
  * the softmax probabilities (window 0-1.5 s, the shipped input),
  * det: minimum Mahalanobis distance to the class means in the 128-d LSTM state that feeds the
    classification layer (tied covariance, 64-d PCA, fitted on the training clips of the fold;
    same estimator as cross_table.py),
  * the predicted class on the windows starting at 1.5, 3.0 and 4.5 s (window sensitivity).

Usage: python -I crnn_embed.py <addv2|icbhi> <repo>/experiments <feature_dir> <out_dir> <repeat>
"""
import copy
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight

corpus, exp, feats, out, rep = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5])
torch.set_num_threads(1)
sys.path[:0] = [str(exp), str(exp.parent / "backend")]
from model_definition import RespiSoundCRNN  # noqa: E402

if corpus == "addv2":
    C = ["asthma", "bronchial", "copd", "healthy", "pneumonia"]
    m = pd.read_csv(exp / "data/manifest.csv"); m = m[m.status == "ok"].reset_index(drop=True)
    ids, groups = m.file_id.to_numpy(), m.patient_group.to_numpy()
else:
    C = ["bronchiectasis", "bronchiolitis", "copd", "healthy", "pneumonia", "urti"]
    m = pd.read_csv(exp / "aaai27/icbhi/clips_with_folds.csv", dtype={"pid": str})
    ids, groups = m.clip_id.to_numpy(), m.pid.to_numpy()
y = m.label.map({c: i for i, c in enumerate(C)}).to_numpy().astype(np.int64)
W = np.load(feats / "mel_win.npy"); X = torch.from_numpy(W[:, 0]).unsqueeze(1); yt = torch.from_numpy(y)
fold = m[f"fold_grouped_r{rep}"].to_numpy()


@torch.no_grad()
def forward(model, X):
    P, E = [], []
    for s in range(0, len(X), 256):
        h = model.cnn(X[s:s + 256]); b, c, f, t = h.size()
        h, _ = model.rnn(h.permute(0, 3, 1, 2).contiguous().view(b, t, c * f))
        E.append(h[:, -1]); P.append(torch.softmax(model.fc(h[:, -1]), 1))
    return torch.cat(P).numpy(), torch.cat(E).numpy().astype(np.float64)


def maha(Xtr, ytr, Xte, ridge=1e-3, dims=64):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    _, _, vt = np.linalg.svd(Xtr - Xtr.mean(0), full_matrices=False)
    Xtr, Xte = Xtr @ vt[:dims].T, Xte @ vt[:dims].T
    cls = np.unique(ytr); mean = np.stack([Xtr[ytr == c].mean(0) for c in cls])
    cen = np.concatenate([Xtr[ytr == c] - mean[i] for i, c in enumerate(cls)])
    inv = np.linalg.inv(cen.T @ cen / len(cen) + ridge * np.eye(Xtr.shape[1]))
    return np.stack([np.einsum("ij,jk,ik->i", Xte - c, inv, Xte - c) for c in mean], 1).min(1)


frames = []
for k in range(5):
    tr, te, seed, t0 = np.flatnonzero(fold != k), np.flatnonzero(fold == k), rep * 10 + k, time.time()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    a, b = next(StratifiedGroupKFold(7, shuffle=True, random_state=seed).split(tr, y[tr], groups[tr]))
    fit, val = tr[a], tr[b]
    pres = np.unique(y[fit]); w = np.ones(len(C), np.float32)
    w[pres] = compute_class_weight("balanced", classes=pres, y=y[fit])
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w)); csum = nn.CrossEntropyLoss(weight=crit.weight, reduction="sum")
    model = RespiSoundCRNN(len(C)); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed); best, state, bad = np.inf, None, 0
    for ep in range(50):
        model.train(); perm = rng.permutation(fit)
        for s in range(0, len(perm), 32):
            i = perm[s:s + 32]; opt.zero_grad(); crit(model(X[i]), yt[i]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            tot = sum(csum(model(X[val[s:s + 256]]), yt[val[s:s + 256]]).item() for s in range(0, len(val), 256))
        vl = tot / crit.weight[yt[val]].sum().item()
        if vl < best: best, state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= 10: break
    model.load_state_dict(state); model.eval()
    P, Ete = forward(model, X[te]); _, Etr = forward(model, X[tr])
    d = pd.DataFrame({"id": ids[te], "repeat": rep, "fold": k, "y_true": y[te], "y_pred": P.argmax(1)})
    for i, c in enumerate(C): d[f"p_{c}"] = P[:, i]
    d["det"] = maha(Etr, y[tr], Ete)
    for j, s in ((1, "1p5"), (2, "3p0"), (3, "4p5")):
        d[f"pred_w{s}"] = forward(model, torch.from_numpy(W[te, j]).unsqueeze(1))[0].argmax(1)
    frames.append(d)
    mr = np.mean([(d.y_pred[d.y_true == c] == c).mean() for c in np.unique(d.y_true)])
    print(f"{corpus} r{rep} f{k}: macro recall {mr:.3f}, {ep + 1} epochs, {time.time() - t0:.0f}s", flush=True)
out.mkdir(parents=True, exist_ok=True)
pd.concat(frames).to_csv(out / f"C6emb_{corpus}__r{rep}.csv", index=False)
