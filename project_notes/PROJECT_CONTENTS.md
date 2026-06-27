# Project Contents

This package consolidates the final project materials prepared for submission and backup.

## Manuscript

- `manuscript/Reassessing_Near_Perfect_Phishing_Detection_Final.docx`
  - Final single-blind/identified-author manuscript.
  - Author block uses Xinmeng Yang and Adelaide University affiliation.
  - Review-mode wording has been aligned with identified-author submission.
  - The paper reports the real PhiUSIIL runs, corrected prefix protocol, feature-regime ablation, matched random controls, bootstrap intervals, empirical tail estimates, and validity limitations.

## Supplementary artifact

- `artifact/supplementary_artifact_final.zip`
  - Compact ZIP intended for direct upload as supplementary material.
  - Contains scripts, result files, figures, feature definitions, and reproducibility notes.
  - Uses clean submission filenames without internal version labels.

## Expanded reproducibility folder

- `reproducibility/scripts/`
  - `step0_inspect.py`: inspect raw columns and label distribution.
  - `step1_clean_audit.py`: URL cleaning, duplicate audit, and cleaned corpus creation.
  - `step2_build_benchmark.py`: severe 1:10 benchmark and feature-regime definitions.
  - `step3_cv.py`: random and Domain-disjoint five-fold validation.
  - `step4_ablation.py`: four feature-regime ablation and Friedman test.
  - `step5_prefix.py`: corrected prefix protocol.
  - `step6_controls_bootstrap.py`: earlier control diagnostic retained for traceability.
  - `step7_shift_stats.py`: prefix-group distribution-shift statistics.
  - `compute_benchmark_metrics.py`: metrics extraction and figure-generation metrics.
  - `matched_controls.py`: matched-control audit script.
  - `matched_controls_streaming.py`: strict 100-control matched baseline used in the final manuscript.

- `reproducibility/results/`
  - Feature-group definitions.
  - Real-run result summary.
  - Benchmark metrics.
  - Strict matched-control results and Domain-structure audit.

- `reproducibility/figures/`
  - Figures embedded in the manuscript.

## Integrity checks

- `SHA256SUMS.txt` lists SHA-256 hashes for all packaged files.

## Scope note

This package is submission-focused. It avoids obsolete drafts, temporary working files, and local runtime/vendor folders so that reviewers and readers see a clean, reproducible project rather than internal drafting history.
