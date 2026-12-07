"""ICBHI 2017 replication of the ADD v2 configurations.

  C2  SVM-RBF, standardized F30, balanced class weights     (as ADD v2 C2)
  C5  RF-100, balanced class weights, F30                    (as ADD v2 C5)
  C6  CRNN, log-Mel 128x47 (first 1.5 s of each clip)        (as ADD v2 C6, the shipped model)
  P1  linear probe (standardized logistic regression, balanced) on frozen PANNs CNN14 embeddings
  B0  device-only probe: logistic regression on one-hot device (analogue of the rate-only probe)

Protocol as in the ADD v2 harness: patient-grouped 5-fold CV x 5 seeds, model seed =
repeat*10 + fold; CRNN inner validation = 1 of 7 stratified patient-grouped folds of the
training data, class weights from inner-training labels, Adam 1e-3, batch 32, <= 50 epochs,
early stopping (patience 10) on class-weighted validation loss, best checkpoint restored.

Usage: python -I run_icbhi.py <data_dir> <results_dir> --configs C2 C5 B0 --protocols grouped clip
       python -I run_icbhi.py <data_dir> <results_dir> --configs C6 --protocols grouped
"""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

CLASSES = ["bronchiectasis", "bronchiolitis", "copd", "healthy", "pneumonia", "urti"]
N_FOLDS, REPEATS = 5, [0, 1, 2, 3, 4]
CRNN = dict(lr=1e-3, batch_size=32, max_epochs=50, patience=10, dropout=0.3, inner_splits=7)


def score(y, p):
    rec = {c: float((p[y == i] == i).mean()) if (y == i).any() else np.nan for i, c in enumerate(CLASSES)}
    return {"macro_recall": float(np.nanmean(list(rec.values()))), "accuracy": float((y == p).mean()),
            **{f"recall_{c}": v for c, v in rec.items()}}


def pred_frame(m, te, r, k, y, p, proba):
    df = pd.DataFrame({"clip_id": m.clip_id.iloc[te].to_numpy(), "repeat": r, "fold": k, "y_true": y, "y_pred": p})
    for i, c in enumerate(CLASSES):
        df[f"p_{c}"] = proba[:, i]
    return df


def classical(cid, seed):
    if cid == "C2":
        return Pipeline([("scale", StandardScaler()),
                         ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                                     probability=True, random_state=seed))])
    if cid == "C5":
        return Pipeline([("clf", RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                                        random_state=seed, n_jobs=-1))])
    if cid == "P1":  # linear probe on frozen PANNs CNN14 embeddings
        return Pipeline([("scale", StandardScaler()),
                         ("clf", LogisticRegression(class_weight="balanced", C=1.0, max_iter=5000))])
    if cid == "B0":
        return Pipeline([("enc", OneHotEncoder(handle_unknown="ignore")),
                         ("clf", LogisticRegression(class_weight="balanced", max_iter=5000))])


def run_crnn_fold(X, y, groups, tr, te, seed):
    import torch
    import torch.nn as nn
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.utils.class_weight import compute_class_weight

    class RespiSoundCRNN(nn.Module):  # identical to backend/model_definition.py
        def __init__(self, num_classes, dropout=0.3):
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2))
            self.dropout = nn.Dropout(dropout)
            self.rnn = nn.LSTM(input_size=64 * 32, hidden_size=128, num_layers=1, batch_first=True)
            self.fc = nn.Linear(128, num_classes)

        def forward(self, x):
            x = self.cnn(x)
            b, c, f, t = x.size()
            x = x.permute(0, 3, 1, 2).contiguous().view(b, t, c * f)
            x, _ = self.rnn(self.dropout(x))
            return self.fc(x[:, -1, :])

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    i_tr, i_va = next(StratifiedGroupKFold(CRNN["inner_splits"], shuffle=True, random_state=seed)
                      .split(tr, y[tr], groups[tr]))
    fit_idx, val_idx = tr[i_tr], tr[i_va]
    present = np.unique(y[fit_idx])
    w = np.ones(len(CLASSES), dtype=np.float32)
    w[present] = compute_class_weight("balanced", classes=present, y=y[fit_idx])
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w))
    crit_sum = nn.CrossEntropyLoss(weight=crit.weight, reduction="sum")
    model = RespiSoundCRNN(len(CLASSES), CRNN["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=CRNN["lr"])
    rng = np.random.default_rng(seed)
    y_t = torch.from_numpy(y).long()
    Xt = torch.from_numpy(X).unsqueeze(1)
    best, best_state, best_ep, bad, ep = np.inf, None, -1, 0, -1
    t0 = time.perf_counter()
    for ep in range(CRNN["max_epochs"]):
        model.train()
        perm = rng.permutation(fit_idx)
        for s in range(0, len(perm), CRNN["batch_size"]):
            bi = perm[s:s + CRNN["batch_size"]]
            opt.zero_grad()
            loss = crit(model(Xt[bi]), y_t[bi])
            loss.backward()
            opt.step()
        model.eval()
        tot, ws = 0.0, 0.0
        with torch.no_grad():
            for s in range(0, len(val_idx), 256):
                bi = val_idx[s:s + 256]
                tot += crit_sum(model(Xt[bi]), y_t[bi]).item()
                ws += crit.weight[y_t[bi]].sum().item()
        vl = tot / ws
        if vl < best:
            best, best_state, best_ep, bad = vl, copy.deepcopy(model.state_dict()), ep, 0
        else:
            bad += 1
            if bad >= CRNN["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        proba = torch.cat([torch.softmax(model(Xt[te[s:s + 256]]), 1) for s in range(0, len(te), 256)]).numpy()
    return proba, dict(epochs_run=ep + 1, best_epoch=best_ep + 1, fit_s=round(time.perf_counter() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("results")
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--protocols", nargs="+", default=["grouped"])
    ap.add_argument("--repeats", nargs="+", type=int, default=REPEATS)
    args = ap.parse_args()
    data, res = Path(args.data), Path(args.results)
    (res / "preds").mkdir(parents=True, exist_ok=True); (res / "runs").mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(data / "clips.csv", dtype={"pid": str})
    y = m.y.to_numpy()
    for cid in args.configs:
        X = {"C2": "F30_full", "C5": "F30_full", "C6": "mel_short", "P1": "panns_emb"}.get(cid)
        X = np.load(data / f"{X}.npy") if X else m.device.to_numpy().reshape(-1, 1)
        for proto in args.protocols:
            for r in args.repeats:
                out = res / "preds" / f"{cid}__{proto}__r{r}.csv"
                if out.exists():
                    print(f"{cid} {proto} r{r}: done, skipping"); continue
                rows, preds = [], []
                f = m[f"fold_{proto}_r{r}"].to_numpy()
                for k in range(N_FOLDS):
                    tr, te = np.flatnonzero(f != k), np.flatnonzero(f == k)
                    seed = r * 10 + k
                    t0 = time.perf_counter()
                    if cid == "C6":
                        proba, info = run_crnn_fold(X, y, m.pid.to_numpy(), tr, te, seed)
                    else:
                        pipe = classical(cid, seed).fit(X[tr], y[tr])
                        proba = np.zeros((len(te), len(CLASSES)))
                        proba[:, pipe.classes_] = pipe.predict_proba(X[te])
                        info = dict(fit_s=round(time.perf_counter() - t0, 2))
                    p = proba.argmax(1)
                    rows.append({"config": cid, "protocol": proto, "repeat": r, "fold": k, "seed": seed,
                                 **score(y[te], p), **info})
                    preds.append(pred_frame(m, te, r, k, y[te], p, proba))
                    print(f"{cid} {proto} r{r} f{k}: macro recall {rows[-1]['macro_recall']:.3f} {info}", flush=True)
                pd.DataFrame(rows).to_csv(res / "runs" / f"{cid}__{proto}__r{r}.csv", index=False)
                pd.concat(preds).to_csv(out, index=False)


if __name__ == "__main__":
    main()
