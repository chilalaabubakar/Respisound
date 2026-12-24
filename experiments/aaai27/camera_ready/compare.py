"""Paired model comparisons (corrected resampled t-test). Run from this folder: python compare.py"""
from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import t
H=Path(__file__).resolve().parent; R=str(H.parents[1])+"/"; W=str(H/"out")+"/"
def mr(d,col="y_pred"): return d.groupby(["repeat","fold"]).apply(lambda g:np.mean([(g[col][g.y_true==c]==c).mean() for c in np.unique(g.y_true)]),include_groups=False)
def rd(p): return pd.concat([pd.read_csv(p.format(r)) for r in range(5)])
def cmp(n,a,b):
    d=(a-b).values;m=d.mean();s=np.sqrt((1/25+1/4)*d.var(ddof=1))*t.ppf(.975,24);print(f"{n}: {100*m:+.1f} [{100*(m-s):.1f},{100*(m+s):.1f}]")
I={k:mr(pd.read_csv(W+f"preds/{f}_icbhi.csv")) for k,f in dict(svm="C2",rf="C5",ast="T1",dev="B0",age="AGE",da="B0AGE").items()}
P=R+"aaai27/icbhi/results/preds/"
I["crnn"]=mr(rd(P+"C6__grouped__r{}.csv")); I["panns"]=mr(rd(P+"P1__grouped__r{}.csv"))
ci=rd(W+"preds/C6emb_icbhi__r{}.csv"); ca=rd(W+"preds/C6emb_addv2__r{}.csv")
I["crnn2"]=mr(ci)
A={"crnn":mr(rd(R+"results/preds/C6__grouped__r{}.csv")),"crnn2":mr(ca)}
for n,D in(("ICBHI",I),("ADD",A)): print(n,{k:f"{v.mean():.3f}±{v.std(ddof=1):.3f}" for k,v in D.items()})
for a,b in [("dev","svm"),("dev","rf"),("dev","panns"),("dev","ast"),("crnn","dev"),("crnn2","dev"),("ast","svm"),("ast","panns"),("ast","crnn"),("ast","crnn2"),("crnn2","crnn"),("da","ast"),("da","crnn2"),("age","ast"),("age","crnn")]: cmp(a+"-"+b,I[a],I[b])
cmp("ADD crnn2-crnn",A["crnn2"],A["crnn"])
for n,d in(("ICBHI",ci),("ADD",ca)):
  b=mr(d)
  for w in("1p5","3p0","4p5"): x=mr(d,"pred_w"+w);print(n,w,round(x.mean(),3));cmp("  vs first",x,b)
