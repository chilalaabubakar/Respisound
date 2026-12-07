# ICBHI 2017 replication

Source data: the ICBHI 2017 Respiratory Sound Database (Rocha et al., 2019). The official
download site's TLS certificate has expired (since November 2022), so the audio was taken
from the Hugging Face copy `CoughMamba/icbhi`, which keeps the original filenames.
`unpack.py` checks every filename against the official naming scheme and the totals
against the published description (920 recordings, 126 patients, 5.5 h, 4 devices).

Steps (no audio is stored in this folder):
1. `python -I unpack.py <parquet_dir> <wav_dir> recordings.csv`
2. `python -I prepare.py recordings.csv <wav_dir> data/`   (clips, features, device-atypical flags, frozen folds)
3. `python -I run_icbhi.py data results --configs C2 C5 B0 --protocols grouped clip`
4. `python -I run_icbhi.py data results --configs C6 --protocols grouped`   (CRNN, CPU, about 1.5 h)
5. `python -I analyze_icbhi.py .`

The device-atypical rule in `prepare.py` was fixed before any model was trained.

## Added analyses (all post hoc)
- `panns_embed.py`: frozen PANNs CNN14 (16 kHz, AudioSet) embeddings; weights from Zenodo record 3987831,
  loaded with strict=True.
- `run_icbhi.py --configs P1`: linear probe on the embeddings (same folds).
- `ood_test.py`: tied-covariance Mahalanobis detector vs confidence referral at 20%.
- `../cross_table.py`: the cross-corpus table in the paper (ADD v2 and ICBHI, one definition for every cell).
- `ece_disagree.py`: ECE (15 bins) and SVM-CRNN disagreement per cell, as reported in Section 6 (output in `ece_disagree_output.txt`).
- ADD v2 extensions (PANNs probe, detector) are in `../addv2_extensions/`; they need the ADD v2 audio
  (Kaggle) and reproduce the paper's C2 result exactly (macro recall 0.779 +/- 0.034).
