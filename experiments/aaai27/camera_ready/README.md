# Camera-ready analyses (reviewer requests)

All analyses here are post hoc and were run after the decision, on the committed frozen folds.
The one pre-specified ICBHI safeguard test keeps its definition; only its intervals are new.

| File | What it does |
|---|---|
| `features.py` | 30 summary features (full clip, four 1.5 s windows, RMS-equalized clips), log-Mel windows, clip levels. Needs the audio. |
| `embed.py` | Frozen AST (`MIT/ast-finetuned-audioset-10-10-0.4593`) and PANNs CNN14 embeddings. Needs the audio. |
| `crnn_embed.py` | Retrains the shipped CRNN configuration on every fold and scores test clips with a Mahalanobis detector in the network's own 128-d recurrent state; also predicts on later 1.5 s windows. |
| `probes.py` | AST probe, window and loudness sensitivity, device/age/level-only baselines, ICBHI random-forest rerun. |
| `displayed_class.py` | Safeguard numbers with the displayed (most probable) class. |
| `bootstrap.py` | Patient-group bootstrap intervals for the safeguard table. Output: `out/bootstrap.csv`. |
| `compare.py` | Paired comparisons quoted in Sections 4 to 6. Output: `out/comparisons.txt`. |
| `make_table.py` | LaTeX body of Table 4 from `out/bootstrap.csv`. |
| `fig_deferral.py` | Figure 3 with bootstrap bands. |
| `latency_onecore.py` | Latency with one thread on one core. An emulation, not a measurement on clinic hardware. |

`out/` holds the outputs and out-of-fold predictions. Audio, embeddings and spectrograms are not committed.

## Corrections to the submission

1. **ICBHI random forest.** The predictions committed with the submission
   (`../icbhi/results/preds/C5__*`, macro recall 0.336 grouped, 0.844 clip-level) cannot be
   reproduced from `../icbhi/run_icbhi.py`, which gives 0.225 and 0.629 with scikit-learn 1.7.2 and
   1.8.0. The SVM reproduces exactly from the same script and features. Variants of class weighting,
   SMOTE, tree type, depth and leaf size did not recover the old values. The script and
   the old predictions entered the repository in one commit (`dfbde5a`), so no earlier version of the
   code is available to explain the difference. The paper uses the rerun
   (`out/preds/C5_icbhi.csv`); the old files are kept for the record.
2. **SVM class and confidence on ADD v2.** The submission took the class from `SVC.predict` and the
   confidence from Platt scaling. They disagree on 5 to 6% of clips. All safeguard analyses now use
   the most probable class; the pre-specified Tables 2 and 3 are unchanged.
3. **CRNN detector.** The submission scored CRNN inputs in the 30-feature space. The network's own
   recurrent state is used now. The weights were never saved, so the CRNN was retrained.
