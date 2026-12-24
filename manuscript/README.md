# Manuscript: AAAI-27 Bridge, AI for Medicine & Healthcare

"Recording Source Confounds Respiratory Sound Screening: Evidence from Two Corpora and an
Offline Tool for Low-Resource Clinics". Full paper, camera-ready version, AAAI-27 template,
8 pages plus references.

- `AIMedHealth_camera_ready.pdf`: the camera-ready PDF.
- `AIMedHealth_submission.pdf`: the submitted PDF.
- `CHANGES.md`: response to the reviewers, point by point.
- `main.tex`, `refs.bib`, `aaai2027.sty`, `aaai2027.bst`: source (style files from the AAAI-27 author kit).
- `figs/overview.tex`: TikZ source of Figure 1 (`overview.pdf`).
- `figs/deferral.pdf`: Figure 3, made by `experiments/aaai27/camera_ready/fig_deferral.py`.
- `figs/ui_*.png`: Figure 2, screenshots of the offline application (patient details removed).
- `ReproducibilityChecklist.tex`: from the AAAI-27 author kit.

Build:

    pdflatex main && bibtex main && pdflatex main && pdflatex main

Every number in the paper comes from the committed predictions and scripts:
Sections 4 and 5 from `experiments/results/` and `experiments/aaai27/`, Section 6 from
`experiments/aaai27/icbhi/`. See `experiments/aaai27/README.md` and `DATA.md`.
