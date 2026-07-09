"""
Generate manuscript figures from stored result logs.

This helper is intentionally small: it regenerates the validation-protocol MCC
bar chart used in the CSCloud submission from results/v7_metrics.json.  It does
not require access to the original PhiUSIIL CSV because the reported fold-level
and prefix metrics are already retained in the artifact result logs.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "v7_metrics.json"
OUT = ROOT / "figures" / "fig3_mcc_protocols_v7.png"


def table_metric(metrics: dict, protocol: str, regime: str) -> float:
    return float(metrics["table4"][f"{protocol}|{regime}"]["mcc"]["mean"])


def main() -> None:
    metrics = json.loads(RESULTS.read_text(encoding="utf-8"))

    regimes = ["URL-basic", "URL-engineered", "Source-only", "Full"]
    keys = ["url_basic", "url_engineered", "source_only", "full"]

    random_vals = [
        table_metric(metrics, "Random 5-fold", "url_basic"),
        table_metric(metrics, "Random", "url_engineered"),
        table_metric(metrics, "Random", "source_only"),
        table_metric(metrics, "Random 5-fold", "full"),
    ]
    domain_vals = [
        table_metric(metrics, "Domain-group 5-fold", "url_basic"),
        table_metric(metrics, "Domain-group", "url_engineered"),
        table_metric(metrics, "Domain-group", "source_only"),
        table_metric(metrics, "Domain-group 5-fold", "full"),
    ]
    prefix_vals = [float(metrics["prefix"][k]["mcc"]) for k in keys]

    x = np.arange(len(regimes))
    width = 0.24

    fig, ax = plt.subplots(figsize=(7.4, 4.0), dpi=200)
    ax.bar(x - width, random_vals, width, label="Random 5-fold", color="#4C78A8")
    ax.bar(x, domain_vals, width, label="Domain 5-fold", color="#72B7B2")
    ax.bar(x + width, prefix_vals, width, label="Prefix holdout", color="#F58518")

    ax.set_title("MCC remains near ceiling under stricter validation protocols")
    ax.set_ylabel("MCC")
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, rotation=15, ha="right")
    ax.set_ylim(0.94, 1.001)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight")


if __name__ == "__main__":
    main()
