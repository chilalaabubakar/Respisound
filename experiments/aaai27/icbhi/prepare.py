"""ICBHI 2017 replication: clips, features, device-atypical flags and frozen folds.

Features copy experiments/extract_features.py of the ADD v2 harness exactly
(16 kHz librosa load, F30 statistics, 1.5 s log-Mel 128x47).

Clips: each recording is cut into non-overlapping 6.0 s windows (the ADD v2 clip
length); a trailing remainder shorter than 6.0 s is dropped. Every recording is
at least 7.9 s long, so each yields at least one clip.

Classes: the six ICBHI diagnoses with at least 6 patients. Asthma (1 patient)
and LRTI (2 patients) are excluded because 5-fold patient-grouped CV cannot
place them in both training and test data.

Device-atypical rule (fixed before any model was trained): a recording is
device-atypical when its device accounts for < 25% of its class's recordings AND
its class accounts for < 50% of that device's recordings. On ADD v2 sampling
rates this rule selects exactly the three minority-rate cells used in the paper.

Usage: python -I prepare.py <recordings.csv> <wav_dir> <out_dir>
"""
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

TARGET_SR, N_MFCC, N_FFT, HOP, N_MELS = 16_000, 13, 2048, 512, 128
CLIP_S, SHORT_S = 6.0, 1.5
CLASSES = ["bronchiectasis", "bronchiolitis", "copd", "healthy", "pneumonia", "urti"]
N_FOLDS, REPEATS = 5, [0, 1, 2, 3, 4]


def load16k(path):
    y, _ = librosa.load(path, sr=TARGET_SR, mono=True)
    return y.astype(np.float32)


def fix_len(y, seconds):
    n = int(round(TARGET_SR * seconds))
    return np.pad(y, (0, max(0, n - len(y))))[:n]


def f30(y):
    mfcc = librosa.feature.mfcc(y=y, sr=TARGET_SR, n_mfcc=N_MFCC)
    rms = librosa.feature.rms(y=y)
    zcr = librosa.feature.zero_crossing_rate(y)
    return np.concatenate([mfcc.mean(1), mfcc.std(1),
                           [rms.mean(), rms.std(), zcr.mean(), zcr.std()]]).astype(np.float32)


def logmel(y, seconds):
    y = fix_len(y, seconds)
    mel = librosa.feature.melspectrogram(y=y, sr=TARGET_SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    lm = librosa.power_to_db(mel, ref=np.max)
    return ((lm - lm.mean()) / (lm.std() + 1e-6)).astype(np.float32)


def process(row, wav_dir):
    y = load16k(str(Path(wav_dir) / row["file_id"]))
    n = int(TARGET_SR * CLIP_S)
    out = []
    for k in range(len(y) // n):
        seg = y[k * n:(k + 1) * n]
        out.append(dict(clip_id=f"{row['file_id'][:-4]}__c{k}", file_id=row["file_id"], clip_idx=k,
                        f30=f30(seg), mel=logmel(seg, SHORT_S)))
    return out


def main():
    rec_csv, wav_dir, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    rec = pd.read_csv(rec_csv, dtype={"pid": str})
    rec["label"] = rec.label.str.lower()
    rec = rec[rec.label.isin(CLASSES)].reset_index(drop=True)

    # device-atypical flag, from recording counts only
    ct = pd.crosstab(rec.device, rec.label)
    share_in_class = ct / ct.sum(0)            # device share of each class's recordings
    share_in_device = ct.div(ct.sum(1), axis=0)  # class share of each device's recordings
    rec["device_atypical"] = [bool(share_in_class.loc[d, c] < 0.25 and share_in_device.loc[d, c] < 0.50)
                              for d, c in zip(rec.device, rec.label)]
    print("device-atypical cells (recordings):")
    print(rec[rec.device_atypical].groupby(["label", "device"]).agg(recordings=("file_id", "size"),
                                                                    patients=("pid", "nunique")))

    res = Parallel(n_jobs=4)(delayed(process)(r, wav_dir) for r in rec.to_dict("records"))
    clips = [c for r in res for c in r]
    meta = pd.DataFrame([{k: v for k, v in c.items() if k not in ("f30", "mel")} for c in clips])
    meta = meta.merge(rec[["file_id", "pid", "chest", "mode", "device", "label", "native_sr", "device_atypical"]],
                      on="file_id", how="left")
    meta["y"] = meta.label.map({c: i for i, c in enumerate(CLASSES)})
    np.save(out / "F30_full.npy", np.stack([c["f30"] for c in clips]))
    np.save(out / "mel_short.npy", np.stack([c["mel"] for c in clips]))

    # frozen folds: patient-grouped (primary) and clip-level (leakage reference)
    for r in REPEATS:
        f = np.empty(len(meta), dtype=int)
        for k, (_, te) in enumerate(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=r)
                                    .split(meta, meta.y, meta.pid)):
            f[te] = k
        meta[f"fold_grouped_r{r}"] = f
        g = np.empty(len(meta), dtype=int)
        for k, (_, te) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=r).split(meta, meta.y)):
            g[te] = k
        meta[f"fold_clip_r{r}"] = g
        # no patient may appear in two grouped folds
        assert meta.groupby("pid")[f"fold_grouped_r{r}"].nunique().max() == 1
    meta.to_csv(out / "clips.csv", index=False)

    print("\nclips:", len(meta), "| patients:", meta.pid.nunique())
    print("clips per class:", meta.label.value_counts().to_dict())
    print("patients per class:", meta.groupby("label").pid.nunique().to_dict())
    print("device-atypical clips:", int(meta.device_atypical.sum()),
          "from", meta[meta.device_atypical].pid.nunique(), "patients")
    for r in REPEATS:
        per = meta.groupby(f"fold_grouped_r{r}").apply(lambda d: d.groupby("label").pid.nunique().reindex(CLASSES).fillna(0).astype(int).tolist())
        if r == 0:
            print("repeat 0 patients per class per fold:", per.to_dict())


if __name__ == "__main__":
    main()
