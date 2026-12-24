"""Camera-ready features for both corpora (reviewer requests; all post hoc).

For every 6 s clip (row order = committed manifest / committed clips_with_folds.csv):
  F30.npy            the paper's 30 features (sanity reference)
  F30_rmsnorm.npy    same, after scaling each clip to equal RMS (amplitude normalization)
  F30_win.npy        F30 on the windows starting at 0, 1.5, 3.0 and 4.5 s, shape (n, 4, 30)
  mel_win.npy        the CRNN's per-clip standardized log-Mel on the same windows, (n, 4, 128, 47)
  level.csv          clip RMS level (dBFS) and noise-floor proxy (10th minus 50th percentile frame level, dB)
Windows that run past the end of a shorter clip are zero-padded, as in the application.

Usage: python -I features.py addv2 <repo>/experiments <audio_root> <out_dir>
       python -I features.py icbhi <repo>/experiments <wav_dir>    <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

corpus, exp, audio, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
sys.path.insert(0, str(exp))
from extract_features import f30, load16k, logmel  # noqa: E402  (unchanged harness functions)

SR, STARTS = 16_000, (0.0, 1.5, 3.0, 4.5)


def one(y):
    rms = float(np.sqrt(np.mean(y ** 2)))
    wins = [y[int(s * SR):int((s + 1.5) * SR)] for s in STARTS]
    wins = [w if len(w) >= 2048 else np.pad(w, (0, 2048 - len(w))) for w in wins]
    frames = np.lib.stride_tricks.sliding_window_view(y, 1600)[::1600]
    lv = 10 * np.log10((frames ** 2).mean(1) + 1e-12)
    return (f30(y), f30(y * (0.05 / max(rms, 1e-8))), np.stack([f30(w) for w in wins]),
            np.stack([logmel(w, 1.5) for w in wins]).astype(np.float32),
            (20 * np.log10(max(rms, 1e-8)), np.percentile(lv, 10) - np.percentile(lv, 50)))


def rec_icbhi(fid, idx):
    y = load16k(str(audio / fid)); n = 6 * SR
    return [one(y[k * n:(k + 1) * n]) for k in idx]


out.mkdir(parents=True, exist_ok=True)
if corpus == "addv2":
    from common import audio_paths, load_manifest
    m = load_manifest(); ids = m.file_id
    res = Parallel(n_jobs=4)(delayed(lambda p: one(load16k(p)))(p) for p in audio_paths(m, audio))
else:
    m = pd.read_csv(exp / "aaai27/icbhi/clips_with_folds.csv"); ids = m.clip_id
    groups = [(f, g.clip_idx.tolist()) for f, g in m.groupby("file_id", sort=False)]
    res = [c for r in Parallel(n_jobs=4)(delayed(rec_icbhi)(f, i) for f, i in groups) for c in r]
    assert [i for f, g in m.groupby("file_id", sort=False) for i in g.clip_id] == ids.tolist()
for j, name in enumerate(("F30", "F30_rmsnorm", "F30_win", "mel_win")):
    np.save(out / f"{name}.npy", np.stack([r[j] for r in res]))
pd.DataFrame([r[4] for r in res], columns=["rms_dbfs", "floor_db"]).assign(id=ids.to_numpy()).to_csv(out / "level.csv", index=False)
print(corpus, len(res), "clips")
