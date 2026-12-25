"""LaTeX body of the safeguard table from bootstrap.csv. Usage: python make_table.py bootstrap.csv"""
import sys
import pandas as pd
R = pd.read_csv(sys.argv[1])
B = [("ADD v2", "minority-rate", "ADD v2, minority-rate clips, \\emph{post hoc}"),
     ("ICBHI", "pre-specified", "ICBHI, device-atypical cells (COPD and pneumonia on Meditron), \\emph{pre-specified}"),
     ("ICBHI", "exploratory", "ICBHI, COPD on LittC2SE, \\emph{exploratory}")]
g = lambda x: ("$-$" if round(x) < 0 else "") + str(abs(round(x)))
def three(r, k):
    d, lo, hi = (100 * r[f"{k}_{s}"] for s in ("diff", "diff_lo", "diff_hi"))
    t, ci = g(d), f"[{g(lo)}, {g(hi)}]"
    if lo > 0 or hi < 0: t, ci = f"\\textbf{{\\boldmath {t}}}", f"\\textbf{{\\boldmath {ci}}}"
    return f"{round(100*r[k+'_in'])} & {round(100*r[k+'_out'])} & {t} & {ci}"
for i, (c, cell, title) in enumerate(B):
    d = R[(R.corpus == c) & (R.cell == cell)]
    own = d[(d.model == "CRNN retrained") & (d.detector == "own embedding")]
    x = d.iloc[0]
    print(("\\midrule\n" if i else "") + f"\\multicolumn{{15}}{{@{{}}l}}{{\\textbf{{{title.split(', ')[0]}}}, {title.split(', ',1)[1]} ({x.clips} clips, {x.units} patient{' groups' if c == 'ADD v2' else 's'})}}\\\\")
    for m in ("SVM", "RF", "CRNN", "CRNN-6", "PANNs", "AST"):
        e = d[d.model == m]
        if e.empty: continue
        r = e.iloc[0]
        det = three(own.iloc[0], "det") if m == "CRNN" and len(own) else three(r, "det")
        name = {"CRNN": "CRNN (shipped)", "PANNs": "PANNs probe", "AST": "AST probe"}.get(m, m) + ("$^\\dagger$" if r.errors_per_repeat * 0 + r.err_in * r.clips < 20 else "") + ("$^\\ddagger$" if m == "CRNN-6" else "")
        print(f"{name} & {round(100*r.err_in)} & {round(100*r.err_out)} & " + " & ".join(three(r, k) for k in ("high", "conf")) + f" & {det}\\\\")
