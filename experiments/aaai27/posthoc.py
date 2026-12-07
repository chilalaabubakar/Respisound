"""Post hoc, clinically oriented analyses over the committed out-of-fold predictions.

Reads only experiments/results/preds/*.csv and experiments/data/manifest.csv from the
camera-ready-revision branch. No model is refit. Everything here is NOT pre-registered.
Usage: python -I posthoc.py <repo_root> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
PRED = ROOT / "experiments/results/preds"
CLASSES = ["asthma", "bronchial", "copd", "healthy", "pneumonia"]
PCOLS = [f"p_{c}" for c in CLASSES]
CONFIGS = {"C2": "SVM", "C5": "RF", "C6": "CRNN 1.5 s (shipped)", "C7": "CRNN 6.0 s"}
MINORITY = {("asthma", 44100), ("bronchial", 4000), ("pneumonia", 4000)}
TIERS = [(0.80, "High"), (0.55, "Moderate"), (0.0, "Low")]  # backend/main.py compute_uncertainty

man = pd.read_csv(ROOT / "experiments/data/manifest.csv")[["file_id", "label", "native_sr", "patient_group"]]


def load(cfg):
    df = pd.concat(pd.read_csv(PRED / f"{cfg}__grouped__r{r}.csv") for r in range(5))
    df = df.merge(man, on="file_id", how="left")
    assert df.label.notna().all() and len(df) == 5 * 1211, cfg
    assert (df.y_true.map(dict(enumerate(CLASSES))) == df.label).all()
    P = df[PCOLS].to_numpy()
    df["conf"] = P.max(1)
    df["correct"] = df.y_true == df.y_pred
    df["minority"] = [(l, s) in MINORITY for l, s in zip(df.label, df.native_sr)]
    return df


def macro_recall(y, p):
    present = np.unique(y)
    return float(np.mean([(p[y == k] == k).mean() for k in present]))


def ece(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return e


def ms(vals):
    a = np.asarray(vals, float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1))}


def tier(c):
    for t, name in TIERS:
        if c >= t:
            return name


res = {}
data = {c: load(c) for c in CONFIGS}

# 1. Calibration + 2. app confidence tiers + 3. shortcut errors vs confidence
for cfg, df in data.items():
    r = {"macro_recall_pooled": [], "accuracy": [], "ece": [], "brier": [], "mean_conf": []}
    tiers = {n: {"share": [], "acc": []} for _, n in TIERS}
    sc = {"minority_err": [], "majority_err": [], "minority_err_high": [], "majority_err_high": [],
          "minority_err_conf": [], "majority_err_conf": []}
    for rep, d in df.groupby("repeat"):
        y, p = d.y_true.to_numpy(), d.y_pred.to_numpy()
        P = d[PCOLS].to_numpy()
        onehot = np.eye(5)[y]
        r["macro_recall_pooled"].append(macro_recall(y, p))
        r["accuracy"].append(d.correct.mean())
        r["ece"].append(ece(d.conf.to_numpy(), d.correct.to_numpy()))
        r["brier"].append(((P - onehot) ** 2).sum(1).mean())
        r["mean_conf"].append(d.conf.mean())
        tv = d.conf.map(tier)
        for _, n in TIERS:
            m = tv == n
            tiers[n]["share"].append(m.mean())
            tiers[n]["acc"].append(d.correct[m].mean() if m.any() else np.nan)
        for grp, mask in (("minority", d.minority), ("majority", ~d.minority)):
            e = d[mask & ~d.correct]
            sc[f"{grp}_err"].append(1 - d.correct[mask].mean())
            sc[f"{grp}_err_high"].append((e.conf >= 0.80).mean())
            sc[f"{grp}_err_conf"].append(e.conf.mean())
    res[cfg] = {k: ms(v) for k, v in r.items()}
    res[cfg]["tiers"] = {n: {k: ms(v) for k, v in t.items()} for n, t in tiers.items()}
    res[cfg]["shortcut"] = {k: ms(v) for k, v in sc.items()}
    res[cfg]["n_minority_clips"] = int(df[df.repeat == 0].minority.sum())

# reliability diagram data (pooled over repeats)
rel = []
for cfg in ("C2", "C6"):
    d = data[cfg]
    edges = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(d.conf, edges[1:-1]), 0, 9)
    for b in range(10):
        m = idx == b
        if m.sum() >= 20:
            rel.append({"config": cfg, "bin": b, "conf": d.conf[m].mean(), "acc": d.correct[m].mean(), "n": int(m.sum())})
pd.DataFrame(rel).to_csv(OUT / "reliability.csv", index=False)

# 4. Selective prediction: defer lowest-confidence fraction to clinician
curve = []
for cfg, df in data.items():
    for rep, d in df.groupby("repeat"):
        d = d.sort_values("conf", ascending=False)
        n = len(d)
        n_err = (~d.correct).sum()
        n_min_err = (~d.correct & d.minority).sum()
        for defer in np.round(np.arange(0, 0.61, 0.05), 2):
            keep = d.iloc[: int(round(n * (1 - defer)))]
            dropped = d.iloc[int(round(n * (1 - defer))):]
            curve.append({
                "config": cfg, "repeat": rep, "defer": defer,
                "macro_recall": macro_recall(keep.y_true.to_numpy(), keep.y_pred.to_numpy()),
                "accuracy": keep.correct.mean(),
                "err_caught": (~dropped.correct).sum() / n_err,
                "minority_err_caught": (~dropped.correct & dropped.minority).sum() / n_min_err,
                "majority_err_caught": (~dropped.correct & ~dropped.minority).sum() / (n_err - n_min_err),
            })
cv = pd.DataFrame(curve)
cvs = cv.groupby(["config", "defer"]).agg(["mean", "std"]).drop(columns="repeat")
cvs.columns = ["_".join(c) for c in cvs.columns]
cvs.reset_index().to_csv(OUT / "selective.csv", index=False)

# 5. Model disagreement as a referral flag (SVM C2 vs each CRNN)
dis = {}
for a, b in (("C2", "C6"), ("C2", "C7"), ("C2", "C5")):
    out = {k: [] for k in ("flag_rate", "acc_agree", "acc_disagree", "err_caught", "minority_err_caught",
                           "majority_err_caught", "both_wrong_same_minority")}
    for rep in range(5):
        da = data[a][data[a].repeat == rep].set_index("file_id")
        db = data[b][data[b].repeat == rep].set_index("file_id").loc[da.index]
        agree = da.y_pred.to_numpy() == db.y_pred.to_numpy()
        corr = da.correct.to_numpy()  # error of the model that would be shown (a)
        mino = da.minority.to_numpy()
        out["flag_rate"].append(1 - agree.mean())
        out["acc_agree"].append(corr[agree].mean())
        out["acc_disagree"].append(corr[~agree].mean())
        out["err_caught"].append((~corr & ~agree).sum() / (~corr).sum())
        out["minority_err_caught"].append((~corr & ~agree & mino).sum() / (~corr & mino).sum())
        out["majority_err_caught"].append((~corr & ~agree & ~mino).sum() / (~corr & ~mino).sum())
        out["both_wrong_same_minority"].append((~corr & agree & mino).sum() / (~corr & mino).sum())
    dis[f"{a}_vs_{b}"] = {k: ms(v) for k, v in out.items()}
res["disagreement"] = dis

# 6. Patient-level aggregation: mean probability over a patient's clips
pat = {}
for cfg, df in data.items():
    clip_mr, pat_mr, pat_acc, n_pat = [], [], [], []
    for rep, d in df.groupby("repeat"):
        g = d.groupby("patient_group").agg({**{c: "mean" for c in PCOLS}, "y_true": "first"})
        yp = g[PCOLS].to_numpy().argmax(1)
        pat_mr.append(macro_recall(g.y_true.to_numpy(), yp))
        pat_acc.append((yp == g.y_true.to_numpy()).mean())
        clip_mr.append(macro_recall(d.y_true.to_numpy(), d.y_pred.to_numpy()))
        n_pat.append(len(g))
    pat[cfg] = {"clip_macro_recall": ms(clip_mr), "patient_macro_recall": ms(pat_mr),
                "patient_accuracy": ms(pat_acc), "n_patients": int(n_pat[0])}
res["patient_level"] = pat

# 7. Disease-vs-healthy screening view (argmax != healthy => flag)
scr = {}
H = CLASSES.index("healthy")
for cfg, df in data.items():
    o = {k: [] for k in ("sens_all", "spec_all", "sens_44k", "spec_44k", "sens_4k")}
    for rep, d in df.groupby("repeat"):
        dis_ = d.y_true != H
        flag = d.y_pred != H
        o["sens_all"].append(flag[dis_].mean())
        o["spec_all"].append((~flag[~dis_]).mean())
        hi = d.native_sr == 44100
        o["sens_44k"].append(flag[dis_ & hi].mean())
        o["spec_44k"].append((~flag[~dis_ & hi]).mean())
        o["sens_4k"].append(flag[dis_ & ~hi].mean())
    scr[cfg] = {k: ms(v) for k, v in o.items()}
res["screening"] = scr

# per-rate confusion of shipped config, pooled (for the paper's text)
d = data["C6"]
conf = pd.crosstab([d.label, d.native_sr], d.y_pred.map(dict(enumerate(CLASSES))), normalize="index").round(3)
conf.to_csv(OUT / "C6_confusion_by_rate.csv")

(OUT / "posthoc.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
print(cvs.reset_index()[["config", "defer", "macro_recall_mean", "accuracy_mean", "err_caught_mean",
                         "minority_err_caught_mean", "majority_err_caught_mean"]].round(3).to_string())
