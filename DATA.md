# Data

No audio is stored in this repository. Neither corpus states a license that allows
redistribution, and together they are close to 3 GB. Download them from their sources:

| Corpus | Source | Used in |
|---|---|---|
| ADD v2 (1,211 clips, 5 classes) | Kaggle: `mohammedtawfikmusaed/asthma-detection-dataset-version-2` | Sections 4 and 5 |
| ICBHI 2017 (920 recordings, 126 patients) | Rocha et al., 2019. The official site's TLS certificate has expired, so we used the Hugging Face copy `CoughMamba/icbhi`, which keeps the original filenames | Section 6 |
| PANNs CNN14 16 kHz weights | Zenodo record 3987831, `Cnn14_16k_mAP=0.438.pth` | PANNs probe |

    kaggle datasets download -d mohammedtawfikmusaed/asthma-detection-dataset-version-2
    huggingface-cli download CoughMamba/icbhi --repo-type dataset --local-dir icbhi_raw

## What is committed

- `experiments/data/manifest.csv`: every ADD v2 file with label, patient group, native
  sampling rate, duration, checksum, duplicate links and the frozen folds (5 seeds,
  patient-grouped and clip-level). `manifest_report.txt` is the provenance audit.
- `experiments/results/`: per-run metrics and per-clip out-of-fold predictions for every
  pre-registered ADD v2 configuration.
- `experiments/aaai27/icbhi/recordings.csv` and `clips_with_folds.csv`: the ICBHI recordings
  (device, chest location, diagnosis), the 6 s clips and their frozen folds;
  `icbhi/results/`: per-run metrics and per-clip predictions for every ICBHI model.
- `experiments/aaai27/addv2_extensions/preds/`: PANNs probe predictions on ADD v2.

`icbhi/unpack.py` checks the downloaded ICBHI files against the official naming scheme and
the published totals before anything else runs.
