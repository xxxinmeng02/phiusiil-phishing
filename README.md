# Reassessing Near-Perfect Phishing Detection on PhiUSIIL

This repository/package contains the submission-ready manuscript and reproducibility materials for:

**Reassessing Near-Perfect Phishing Detection: Validation Protocols, Feature Availability, and Prefix-Defined Shift on PhiUSIIL**

Author:

Xinmeng Yang  
School of Computer Science and Information Technology  
Adelaide University  
Adelaide, Australia  
a1951998@adelaide.edu.au

## Package structure

```text
manuscript/
  Reassessing_Near_Perfect_Phishing_Detection_Final.docx

artifact/
  supplementary_artifact_final.zip

reproducibility/
  README.md
  requirements.txt
  scripts/
  results/
  figures/

project_notes/
  PROJECT_CONTENTS.md
  DATA_AVAILABILITY.md
  GITHUB_UPLOAD_INSTRUCTIONS.md
```

## What is included

- Final identified-author manuscript in DOCX format.
- Submission supplementary artifact as a ZIP file.
- Expanded reproducibility artifact containing scripts, result logs, feature lists, figures, and matched-control audit outputs.
- Notes describing project contents, dataset availability, and GitHub upload steps.
- SHA-256 checksum manifest for file integrity verification.

## What is not included

The original PhiUSIIL CSV dataset is not redistributed in this package. The dataset should be downloaded from the UCI Machine Learning Repository:

https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset

Place the CSV file where indicated in `reproducibility/README.md` before rerunning the scripts.

## Main reproducibility entry point

See:

```text
reproducibility/README.md
```

Run the numbered scripts in order after downloading the PhiUSIIL CSV file.

## Submission note

This package is designed for single-blind or identified-author submission. It intentionally contains author information.
