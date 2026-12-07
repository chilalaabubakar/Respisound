"""Analysis of the ICBHI 2017 replication, mirroring Sections 4 and 5 of the paper.

Reads results/preds/*.csv and data/clips.csv. Prints a report and writes summary.json.
Usage: python -I analyze_icbhi.py <exp_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CLASSES = ["bronchiectasis", "bronchiolitis", "copd", "healthy", "pneumonia", "urti"]
P = [f"p_{c}" for c in CLASSES]
DELTA = 0.03
exp = Path(sys.argv[1])
m = pd.read_csv(exp / "data/clips.csv", dtype={"pid": str})
meta = m[["clip_id", "pid", "device", "label", "device_atypical"]]
out = {}


def load(cfg, proto="grouped"):
    fs = sorted((exp / "results/preds").glob(f"{cfg}__{proto}__r*.csv"))
    if len(fs) < 5:
        return None
    d = pd.concat(pd.read_csv(f) for f in fs).merge(meta, on="clip_id")
    d["conf"] = d[P].max(axis=1)
    d["ok"] = d.y_true == d.y_pred
    return d


def runs(cfg, proto="grouped"):
    fs = sorted((exp / "results/runs").glob(f"{cfg}__{proto}__r*.csv"))
    return pd.concat(pd.read_csv(f) for f in fs).sort_values(["repeat", "fold"]) if len(fs) == 5 else None


def ms(v):
    v = np.asarray(v, float)
    return float(v.mean()), float(v.std(ddof=1))


def corrected_t(a, b, ratio=0.25):
    d = a.macro_recall.to_numpy() - b.macro_recall.to_numpy()
    J = len(d); mean = d.mean()
    se = np.sqrt((1 / J + ratio) * d.var(ddof=1))
    tc = stats.t.ppf(0.975, J - 1)
    lo, hi = mean - tc * se, mean + tc * se
    verdict = ("A outperforms B" if lo > 0 else "B outperforms A") if (lo > 0 or hi < 0) else \
              ("comparable" if (-DELTA <= lo and hi <= DELTA) else "inconclusive")
    return mean, lo, hi, verdict


def ece(conf, ok, bins=15):
    idx = np.clip(np.digitize(conf, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    return sum((idx == b).mean() * abs(ok[idx == b].mean() - conf[idx == b].mean()) for b in range(bins) if (idx == b).any())


def macro_recall(y, p):
    return float(np.mean([(p[y == k] == k).mean() for k in np.unique(y)]))


cfgs = [c for c in ("C2", "C5", "C6", "P1", "B0") if runs(c) is not None]
print("== Macro recall (mean +/- SD over 25 runs)")
for c in cfgs:
    g = runs(c); cl = runs(c, "clip")
    row = {"grouped": ms(g.macro_recall)}
    line = f"  {c}: grouped {row['grouped'][0]:.3f} +/- {row['grouped'][1]:.3f}"
    if cl is not None:
        row["clip"] = ms(cl.macro_recall); row["gap_points"] = 100 * (row["clip"][0] - row["grouped"][0])
        line += f" | clip {row['clip'][0]:.3f} | gap {row['gap_points']:.1f} pts"
    row["per_class"] = {k: float(g[f"recall_{k}"].mean()) for k in CLASSES}
    out[c] = row
    print(line); print("     per-class:", {k: round(v, 2) for k, v in row["per_class"].items()})

print("\n== Paired comparisons, grouped (corrected resampled t-test)")
for a, b in [("C2", "C6"), ("C5", "C2"), ("C5", "C6"), ("P1", "C2"), ("P1", "C6"), ("C2", "B0"), ("C5", "B0"), ("C6", "B0"), ("P1", "B0")]:
    if a in cfgs and b in cfgs:
        mean, lo, hi, v = corrected_t(runs(a), runs(b))
        out[f"{a}-{b}"] = dict(diff=mean, lo=lo, hi=hi, verdict=v)
        print(f"  {a} - {b}: {100*mean:+.1f} pts [{100*lo:+.1f}, {100*hi:+.1f}]  {v.replace('A', a).replace('B', b) if 'outperforms' in v else v}")

print("\n== Where do device-atypical clips go? (pooled over repeats, share of clips)")
for c in [x for x in cfgs if x != "B0"]:
    d = load(c)
    for (lab, dev), sub in d[d.device_atypical].groupby(["label", "device"]):
        dist = sub.y_pred.map(dict(enumerate(CLASSES))).value_counts(normalize=True).round(2).to_dict()
        print(f"  {c} {lab}@{dev}: recall {sub.ok.mean():.2f} | predicted as {dist}")
    for dev, sub in d[(d.label == "copd")].groupby("device"):
        print(f"     {c} copd@{dev}: recall {sub.ok.mean():.2f} (clips {len(sub)//5}, patients {sub.pid.nunique()})")

print("\n== Safeguards on device-atypical vs other errors (mean over repeats)")
for c in [x for x in cfgs if x != "B0"]:
    d = load(c); r = {k: [] for k in ("ece", "err_atyp", "err_typ", "high_atyp", "high_typ", "conf_atyp", "conf_typ",
                                       "defer20_atyp", "defer20_typ", "mr_kept20")}
    for rep, s in d.groupby("repeat"):
        r["ece"].append(ece(s.conf.to_numpy(), s.ok.to_numpy()))
        a, t = s[s.device_atypical], s[~s.device_atypical]
        ea, et = a[~a.ok], t[~t.ok]
        r["err_atyp"].append(1 - a.ok.mean()); r["err_typ"].append(1 - t.ok.mean())
        r["high_atyp"].append((ea.conf >= 0.8).mean()); r["high_typ"].append((et.conf >= 0.8).mean())
        r["conf_atyp"].append(ea.conf.mean()); r["conf_typ"].append(et.conf.mean())
        s2 = s.sort_values("conf"); n_def = int(round(0.2 * len(s2)))
        dfr, kept = s2.iloc[:n_def], s2.iloc[n_def:]
        r["defer20_atyp"].append((~dfr.ok & dfr.device_atypical).sum() / (~s2.ok & s2.device_atypical).sum())
        r["defer20_typ"].append((~dfr.ok & ~dfr.device_atypical).sum() / (~s2.ok & ~s2.device_atypical).sum())
        r["mr_kept20"].append(macro_recall(kept.y_true.to_numpy(), kept.y_pred.to_numpy()))
    out[f"{c}_safeguards"] = {k: ms(v) for k, v in r.items()}
    f = lambda k: f"{np.mean(r[k]):.2f}"
    print(f"  {c}: ECE {f('ece')} | error rate atypical {f('err_atyp')} vs typical {f('err_typ')} | "
          f"errors High atypical {f('high_atyp')} vs other {f('high_typ')} | mean p of errors {f('conf_atyp')} vs {f('conf_typ')} | "
          f"20% deferral catches atypical {f('defer20_atyp')} vs other {f('defer20_typ')}")

if "C2" in cfgs and "C6" in cfgs:
    print("\n== SVM vs CRNN disagreement")
    r = {k: [] for k in ("flag", "caught_atyp", "caught_typ", "same_err_atyp")}
    a_all, b_all = load("C2"), load("C6")
    for rep in range(5):
        a = a_all[a_all.repeat == rep].set_index("clip_id"); b = b_all[b_all.repeat == rep].set_index("clip_id").loc[a.index]
        agree = a.y_pred.values == b.y_pred.values; wrong = ~a.ok.values; at = a.device_atypical.values
        r["flag"].append(1 - agree.mean())
        r["caught_atyp"].append((wrong & ~agree & at).sum() / (wrong & at).sum())
        r["caught_typ"].append((wrong & ~agree & ~at).sum() / (wrong & ~at).sum())
        r["same_err_atyp"].append((wrong & agree & at).sum() / (wrong & at).sum())
    out["disagreement_C2_C6"] = {k: ms(v) for k, v in r.items()}
    print("  ", {k: round(np.mean(v), 2) for k, v in r.items()})

(exp / "summary.json").write_text(json.dumps(out, indent=1))
