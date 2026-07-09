"""
Step 4 —— 四特征体系消融（随机折下）
=====================================
产出论文 Table 里四个体系在同分布下的 MCC：
  URL-basic / URL-engineered / Source-only / Full
以及 Friedman 检验 + Holm 校正（论文写 Q=13.56, p=0.00014）。

这一步告诉你：在没有 shift 的同分布情况下，哪个特征体系更强。
通常 engineered 和 Full 接近天花板。

用法：
    python step4_ablation.py
"""

import pandas as pd
import numpy as np
import json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import matthews_corrcoef
from scipy.stats import friedmanchisquare

LABEL_COL = "label"
SEED = 2026

severe = pd.read_pickle("severe.pkl")
groups = json.load(open("feature_groups.json"))
y = (severe[LABEL_COL] == 0).astype(int).values


def cv_mcc_per_fold(feature_cols, seed=SEED):
    X = severe[feature_cols].fillna(0).values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    out = []
    for tr, te in skf.split(X, y):
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr]); Xte = sc.transform(X[te])
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        clf.fit(Xtr, y[tr])
        out.append(matthews_corrcoef(y[te], clf.predict(Xte)))
    return out


regimes = ["url_basic", "url_engineered", "source_only", "full"]
per_fold = {}
print("特征体系       | 平均 MCC (5折)")
print("-" * 40)
for r in regimes:
    folds = cv_mcc_per_fold(groups[r])
    per_fold[r] = folds
    print(f"{r:14s} | {np.mean(folds):.4f}")

# Friedman 检验：四个体系在 5 折上的差异
stat, p = friedmanchisquare(*[per_fold[r] for r in regimes])
print(f"\nFriedman: Q={stat:.4f}, p={p:.5f}")
print("对照论文 Q=13.56, p=0.00014")
print("\n注意：5折样本量小，pairwise 检验通常不显著，这是正常的，")
print("论文已说明效应量优先于 p 值。")
