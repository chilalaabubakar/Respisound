"""Recompute ADD v2 F30 features with the harness's own functions and check C2 reproduces.

Imports load16k and f30 from experiments/extract_features.py (unchanged), reads the
committed manifest (row order and frozen folds), writes features to <out_dir>.

Usage: python -I add_features.py <repo>/experiments <audio_root> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np

exp_dir, audio_root, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
sys.path.insert(0, str(exp_dir))
import config as C                       # noqa: E402
from common import audio_paths, labels, load_manifest, score   # noqa: E402
from extract_features import f30, load16k                     # noqa: E402
from joblib import Parallel, delayed     # noqa: E402
from sklearn.pipeline import Pipeline    # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC              # noqa: E402

out.mkdir(parents=True, exist_ok=True)
m = load_manifest()
paths = audio_paths(m, audio_root)
X = np.stack(Parallel(n_jobs=4)(delayed(lambda p: f30(load16k(p)))(p) for p in paths))
np.save(out / "add_F30_full.npy", X)
m[["file_id"]].to_csv(out / "add_index.csv", index=False)
print("features:", X.shape)

# reproduction check: C2 (standardized RBF SVM) on the committed grouped folds
y = labels(m)
mr = []
for r in C.REPEATS:
    f = m[f"fold_grouped_r{r}"].to_numpy()
    for k in range(C.N_FOLDS):
        tr, te = np.flatnonzero(f != k), np.flatnonzero(f == k)
        pipe = Pipeline([("scale", StandardScaler()), ("clf", SVC(**C.SVM, random_state=r * 10 + k))]).fit(X[tr], y[tr])
        mr.append(score(y[te], pipe.predict(X[te]))["macro_recall"])
print(f"C2 reproduced: macro recall {np.mean(mr):.3f} +/- {np.std(mr, ddof=1):.3f} (paper: 0.779 +/- 0.034)")
