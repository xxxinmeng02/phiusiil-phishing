# Supplementary Artifact

This artifact accompanies the manuscript:

**Reassessing Near-Perfect Phishing Detection: Validation Protocols, Feature Availability, and Prefix-Defined Shift on PhiUSIIL**

## Data

The PhiUSIIL CSV file is not included because the dataset is distributed by the UCI Machine Learning Repository.

Download the PhiUSIIL Phishing URL Dataset from:

`https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset`

Place the CSV file in the script directory and name it:

`PhiUSIIL_Phishing_URL_Dataset.csv`

## Environment

Recommended Python packages:

- pandas
- numpy
- scipy
- scikit-learn
- matplotlib

The experiments reported in the manuscript were run with fixed random seeds starting at 2026. Intermediate files use pickle format (`.pkl`) to avoid requiring `pyarrow`.

## Main scripts

Run the numbered scripts in order:

1. `step0_inspect.py` - inspect raw columns and label distribution.
2. `step1_clean_audit.py` - URL cleaning, duplicate audit, and cleaned corpus creation.
3. `step2_build_benchmark.py` - severe 1:10 benchmark and feature-regime definitions.
4. `step3_cv.py` - random and Domain-disjoint five-fold validation.
5. `step4_ablation.py` - four feature-regime ablation and Friedman test.
6. `step5_prefix.py` - corrected prefix protocol.
7. `step6_controls_bootstrap.py` - earlier control diagnostic retained for traceability.
8. `step7_shift_stats.py` - prefix-group distribution-shift statistics.
9. `matched_controls_streaming.py` - strict 100-control matched baseline used in the final manuscript.

## Included result files

- `results/real_run_results.md` - step-by-step real-run summary.
- `results/benchmark_metrics.json` - fold, ablation, prefix, and figure-generation metrics used by the manuscript.
- `results/matched_control_streaming.json` - strict matched-control MCC values and Domain-structure audit.
- `results/feature_groups.json` - URL-basic, URL-engineered, Source-only, and Full feature lists.
- `figures/*.png` - generated figures embedded in the manuscript.

## Reproducibility notes

The manuscript does not claim external-dataset or temporal validation. The prefix experiment is an internal subcorpus stress test under a shared train-to-test prior-shift setting. The bootstrap intervals in the paper are based on resampling matched-control MCC values and do not represent full uncertainty over all possible prefix splits.
