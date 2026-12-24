# Post hoc analyses and ICBHI 2017 replication

These analyses extend the pre-specified evaluation in `../` (plan: `ANALYSIS_PLAN.md`).
None of them is part of that plan (which was committed before the runs but not lodged with a registry). The ADD v2 analyses read the committed
out-of-fold predictions in `../results/preds` and refit nothing, except the PANNs probe and
the feature-space detector, which use the same frozen folds.

| Folder or file | What it does |
|---|---|
| `posthoc.py` | ADD v2 safeguards: calibration (ECE), confidence tiers, errors on minority-rate clips, deferral, SVM/CRNN/RF disagreement, patient-level aggregation, binary screening. Output: `out/posthoc.json`, `out/*.csv`. |
| `figs.py` | Reliability and deferral figure from `out/`. |
| `review_checks.py` | Groups with clips at both sampling rates, low-pass (1.8 kHz) rerun of the minority-rate check, agreement-conditioned recall. Output: `out/review_checks.txt`. |
| `addv2_extensions/` | ADD v2 features for the detector (`add_features.py`), PANNs linear probe (`add_probe.py`, predictions in `preds/`), Mahalanobis detector (`add_ood.py`). Needs the ADD v2 audio. |
| `icbhi/` | ICBHI 2017 replication: data checks, clips and frozen folds, SVM/RF/CRNN/PANNs/device-only models, safeguards, ECE and disagreement. See `icbhi/README.md`. |
| `cross_table.py` | Errors on source-atypical clips and the three safeguards, one definition for every cell, both corpora. Output: `cross_table.csv`. |
| `camera_ready/` | Analyses added for the camera-ready version, and corrections to the submission. See `camera_ready/README.md`. |

## Rerun from the committed predictions (no audio needed)

    python -I experiments/aaai27/posthoc.py . /tmp/posthoc_out          # matches out/posthoc.json
    python -I experiments/aaai27/review_checks.py experiments            # matches out/review_checks.txt
    python -I experiments/aaai27/icbhi/ece_disagree.py experiments/aaai27/icbhi   # matches icbhi/ece_disagree_output.txt

`cross_table.py`, the detector and the PANNs probe also need derived features (MFCC summaries
and PANNs embeddings), which are not committed; the docstring of each script names the script
that builds them.

## Data

- ADD v2: Kaggle "Asthma Detection Dataset Version 2" (not redistributed here).
- ICBHI 2017 (Rocha et al., 2019): the official download site's TLS certificate has expired,
  so the audio was taken from the Hugging Face copy `CoughMamba/icbhi`; `icbhi/unpack.py`
  checks filenames and totals against the published description. No audio is stored here.
- PANNs CNN14 16 kHz weights: Zenodo record 3987831 (`Cnn14_16k_mAP=0.438.pth`).

## Correction to the filename-code audit

The suffix regex in `../build_manifest.py` did not match asthma files whose class token is
`Wheezing` (238 of 288), so the report listed them as `?`. The regex now accepts `Wheezing`,
and the suffix table in `../data/manifest_report.txt` was
regenerated from the committed manifest with the same code: every asthma file carries one of
IE, IU, RL or RS (72 each). The letter S occurs in two classes (all 133 healthy files and 10
pneumonia files); every other code occurs in one class only. `ANALYSIS_PLAN.md` is left as
committed; its statement that no code is shared across classes overlooks S.
