# Camera-ready changes, point by point

Paper: "Recording Source Confounds Respiratory Sound Screening: Evidence from Two Corpora and an
Offline Tool for Low-Resource Clinics" (AAAI-27 Bridge, AI for Medicine & Healthcare; accepted).
Section, table and figure numbers refer to the camera-ready version. All added analyses are post hoc;
code and outputs are in `experiments/aaai27/camera_ready/`.

## Reviewer Cpe9

| Comment | Change |
|---|---|
| Discuss the diseases, their acoustic markers, and which are shared | New paragraph in Section 1: wheezes and crackles per disease, why neither is specific, timing and coarseness of crackles, spectral shifts, age effects. Sources: Bohadana 2014, Sarkar 2015, Murphy 2004, Jácome 2015, Malmberg 1994, Pasterkamp 1996. |
| Motivate zero-crossing rate, centroid, bandwidth; fit with Figure 1 | Section 4, "Features and models", motivates each model input. Centroid and bandwidth are display-only and enter no model; this is now stated there, in the Figure 2 caption, and Figure 1 shows which features feed which model. |
| Why 1.5 s and 6 s; breathing phase; protocol; forced or natural | "Analysis window" (Section 4): 1.5 s was inherited from the prototype, not chosen physiologically, and its phase is arbitrary. New test of four window positions. "Recording conditions" (Section 4) and Section 6 state what the corpora document. ADD v2 gives no breathing instructions, so phase and effort are unknown. |
| Amplitude normalization, comparable conditions, noise | "Recording conditions" and "Window and loudness" (Section 4): 18 dB spread of median level, undocumented denoising and amplification, new test with equal-RMS clips. |
| Demo mode must not return results | Removed from the application. It now reports that the model is unavailable, returns nothing and saves nothing. Section 3 also discloses that the submitted version did not store the demo label with the record. |
| Saved results vs. diagnoses; erroneous classifications | Results are labeled "unconfirmed screening" in the application, history and export. Section 7, "Results in patient records", lists four safeguards required before clinical use; only the label is implemented. |
| "Preregistered" | Replaced by "pre-specified" throughout. Section 4 gives the commit and date, states that no registry was used, and that earlier work on the same corpus preceded the plan. |

## Reviewer 1HpP

| Comment | Change |
|---|---|
| Group-level bootstrap intervals for Tables 4 and 5 | Tables 4 and 5 are merged into Table 4 with 95% patient-group bootstrap intervals (10,000 replicates) for every cell and difference; bands added to Figure 3. |
| Detector on the CRNN's own embeddings | Done; **it changes the claim.** In the CRNN's own feature space the detector refers 24% of source-related and 28% of other errors on ADD v2 (difference -4 points, 95% CI -12 to +4), against 9% and 21% with the 30 summary features used in the submission. Sections 5 and 9 are rewritten. The CRNN was retrained because its weights had not been saved. |
| Separate pre-specified from exploratory cells ("seven of nine") | The pooled count is removed. Table 4 and the text separate ADD v2 (post hoc), ICBHI pre-specified, and ICBHI exploratory. |
| Stronger acoustic baseline | AST (AudioSet transformer) added on both corpora, as frozen embeddings with a linear probe. It reached 0.80 macro recall on ADD v2 and 0.43 on ICBHI. On ICBHI the device-only model no longer beats every non-CRNN model: its difference from AST is inconclusive. Not fine-tuned. OPERA was not used because its pretraining data include ICBHI. |
| Device, site and population entanglement | New paragraph in Section 6 with an age-only and a device-plus-age baseline. |
| Figure 1: shipped CRNN, uncertainty, ICBHI, urgent label, pipeline | Redrawn accordingly. The "Urgent Referral" label no longer exists in the application, so the report box shows its replacement. |
| Inference time on low-end hardware | **Partly addressed.** One-thread, one-core server timing added (Section 3). No low-cost clinic device was available; stated as a limitation. |
| Release the plan with a commit hash | Commit `69ab10f` (28 September 2026) and repository link in Section 4. |
| Safeguard analysis as the core | Abstract, contributions and conclusion reordered around it. |
| SD over repeats is not sampling uncertainty | Section 5, "Uncertainty", and Section 8 state what each interval covers. |
| ICBHI not independent; 6 to 7 patients in three classes | Stated in Section 6. |
| No usability evaluation | Stated in Section 8; added to the evaluation path in Section 7. |
| Figure 2c: layer, upsampling, axis, color scale | Axes and color bars added in the application and figure; layer and upsampling in Section 3. |
| Figure 2a: alarm styling for a Moderate result; Figure 2b: entropy and margin | Changed in the application (Section 7, new Figure 2). One neutral color for every class; the per-class urgency labels are gone and the next step is "refer for clinical assessment", or "repeat or refer" in the Low tier; class-specific tests are options after confirmation; entropy and margin are replaced by plain wording and the next most likely class. Not tested with users. |

## Corrections the reviewers did not ask for

1. **ICBHI random forest.** The submitted value (0.34) could not be reproduced from the committed code;
   the rerun gives 0.22, and the clip-level gap is 40 points, not 51. The range over models is now
   40 to 52 points (was 44 to 52).
2. **SVM on ADD v2.** Class and displayed confidence came from two different rules that disagree on 5 to
   6% of clips. The safeguard analyses now use the displayed class (largest change: 63% to 60%).
3. **CRNN on ICBHI.** Retraining gave 0.43 macro recall (submission: 0.48; difference inconclusive). The exploratory *High* gap shrank from 34% vs 7% to 14% vs 7%. Both are reported in Section 6.
4. **Application.** "Key acoustic markers" were fixed text per class, not measurements, and were removed.
