"""Copy the committed ADD v2 predictions with y_pred = the most probable displayed class.

For the SVM the harness stored y_pred from SVC.predict (used by the pre-specified Table 2) and
probabilities from Platt scaling; the two disagree on 5 to 6% of clips. A user sees the most
probable class, so every post hoc safeguard analysis is rerun on this copy with the original
posthoc.py and review_checks.py.

Usage: python -I displayed_class.py <repo> <copy_root>
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

src, dst = Path(sys.argv[1]) / "experiments", Path(sys.argv[2]) / "experiments"
(dst / "results/preds").mkdir(parents=True, exist_ok=True); (dst / "data").mkdir(exist_ok=True)
shutil.copy(src / "data/manifest.csv", dst / "data/manifest.csv")
P = [f"p_{c}" for c in ("asthma", "bronchial", "copd", "healthy", "pneumonia")]
for f in sorted((src / "results/preds").glob("*.csv")):
    d = pd.read_csv(f)
    if f.name.startswith(("C2__", "B2_C2__")): d["y_pred"] = d[P].to_numpy().argmax(1)
    d.to_csv(dst / "results/preds" / f.name, index=False)
