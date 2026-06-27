# Final_EI_Phishing_v6 — PhiUSIIL from-zero real run results

Run date: 2026-06-25  
Working directory: `work/from_zero_run_v6_20260625/scripts`  
Original dataset used: `work/data/phiusiil/PhiUSIIL_Phishing_URL_Dataset.csv`  
Python for model steps: `E:/vscode/python.exe` (Python 3.13.7; pandas 3.0.1; numpy 2.4.3; scipy 1.18.0; sklearn 1.9.0)

Note: the original scripts required parquet/pyarrow. The local environment did not have pyarrow, so the scripts were adapted to use pickle (`.pkl`) for intermediate files. The experiment logic, sampling seeds, feature definitions, and model settings were not changed. The feature grouping template was manually corrected against the real PhiUSIIL column names.

## Step 0 — Raw data inspection

- Raw shape: 235,795 rows × 56 columns
- Labels:
  - legitimate (`label=1`): 134,850
  - phishing (`label=0`): 100,945
- Required columns present:
  - `FILENAME`, `URL`, `Domain`, `TLD`, `URLSimilarityIndex`, `TLDLegitimateProb`, `URLCharProb`, `label`

## Step 1 — Cleaning audit

- Original rows: 235,795
- Exact-string duplicate excess rows: 425
- Additional normalized duplicate rows: 1,164
- Conflicting-label rows removed: 2, involving 1 conflicting normalized URL
- Total removed: 1,591
- Cleaned rows: 234,204
- Cleaned label counts:
  - phishing: 99,355
  - legitimate: 134,849
- Unique domains after cleaning: 220,085

Important paper correction: if the paper currently says `425 + 1,165 + 1`, replace it with `425 + 1,164 + 2`. The total remains 1,591.

## Step 2 — Severe 1:10 benchmark and feature regimes

- Severe benchmark rows: 148,334
- Phishing: 13,485
- Legitimate: 134,849
- Unique domains: 147,186

Feature regime sizes after manual calibration:

| Regime | Columns |
|---|---:|
| URL-basic | 19 |
| URL-engineered | 22 |
| Source-only | 28 |
| Full | 50 |

Important paper correction: replace `148,333 / 13,484 / 147,260 domains` with `148,334 / 13,485 / 147,186 domains`.

## Step 3 — Random vs. domain-disjoint five-fold validation

Three seeds were used: 2026, 2027, 2028.

| Feature regime | Random five-fold MCC | Domain five-fold MCC |
|---|---:|---:|
| URL-basic | 0.9944 ± 0.0010 | 0.9945 ± 0.0010 |
| Full | 0.9998 ± 0.0002 | 0.9999 ± 0.0001 |

Interpretation: random and domain-disjoint validation are almost identical, so domain overlap is not the main explanation. However, the real values are higher than the current paper placeholders.

## Step 4 — Feature ablation under random five-fold validation

| Feature regime | Mean MCC |
|---|---:|
| URL-basic | 0.9943 |
| URL-engineered | 0.9997 |
| Source-only | 0.9578 |
| Full | 0.9998 |

Friedman test:

- Q = 13.7755
- p = 0.00323

Important paper correction: replace `Q=13.56, p=0.00014` with `Q=13.7755, p=0.00323`.

## Step 5 — Prefix-defined holdout protocol

Phishing prefix groups:

- Alphabetic-prefix phishing: 45,362
- Numeric-prefix phishing: 53,993

Test set:

- phishing: 4,536
- legitimate: 45,360
- total: 49,896

Unused alphabetic-prefix phishing:

- 40,826

Domain-overlap removal from training:

- phishing removed: 2,780
- legitimate removed: 5

Final training set:

- phishing: 51,213
- legitimate: 89,484
- total: 140,697

Closure checks:

- phishing: 51,213 + 2,780 + 4,536 + 40,826 = 99,355
- legitimate: 89,484 + 5 + 45,360 = 134,849

Prefix-protocol performance:

| Feature regime | Prefix MCC | Recall |
|---|---:|---:|
| URL-basic | 0.9902 | 0.9910 |
| URL-engineered | 0.9965 | 0.9936 |
| Source-only | 0.9559 | 0.9863 |
| Full | 0.9993 | 0.9987 |

Important paper correction: the old story of a large URL-basic collapse to about 0.8942 is not supported by this real run. The result supports a small but measurable degradation under prefix-defined shift, while source-only remains the weakest regime.

## Step 6 — 100 matched random controls and bootstrap

| Regime | Prefix MCC | 100 random controls | ΔMCC | 95% CI | Empirical tail |
|---|---:|---:|---:|---:|---:|
| URL-basic | 0.9902 | 0.9945 ± 0.0008 | -0.0043 | [-0.0044, -0.0041] | 0.0099 |
| URL-engineered | 0.9965 | 0.9997 ± 0.0002 | -0.0032 | [-0.0032, -0.0032] | 0.0099 |

Important paper correction: replace the old large deltas (`-0.0845`, `-0.0267`) with the real small deltas above. The paper should describe the result as statistically consistent but practically modest degradation, not a severe collapse.

## Step 7 — Prefix group distribution shift

KS tests:

| Feature | KS D | p |
|---|---:|---:|
| URLLength | 0.512 | 0.00e+00 |
| URLSimilarityIndex | 0.448 | 0.00e+00 |
| NoOfSubDomain | 0.145 | 0.00e+00 |
| NoOfOtherSpecialCharsInURL | 0.599 | 0.00e+00 |
| TLDLegitimateProb | 0.142 | 0.00e+00 |

Binary/proportion feature:

| Feature | SMD | Alphabetic mean | Numeric mean |
|---|---:|---:|---:|
| IsHTTPS | -2.141 | 0.093 | 0.821 |

Interpretation: the prefix groups are measurably different. The correct claim is not that models collapse, but that near-perfect benchmark performance remains sensitive to a detectable prefix-defined distribution shift.

## Main writing implications for the next paper revision

1. Keep the main framing: near-perfect results need validation-protocol scrutiny.
2. Remove any claim that URL-basic drops to approximately 0.89; the real value is 0.9902.
3. Reframe the conclusion from “large degradation” to “small but systematic degradation under measurable shift.”
4. Emphasize that source-only is consistently weaker (`0.9578` random ablation; `0.9559` prefix), while Full remains near-perfect.
5. Update all tables, abstract numbers, and figure captions using these real outputs.
6. Explain why the stronger URL-basic performance is plausible: after correcting the feature list to 19 real URL-basic columns, the URL-only regime contains highly discriminative lexical/structural indicators.

