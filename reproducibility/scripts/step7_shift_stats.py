"""
Step 7 —— Prefix 两组的分布差异统计
====================================
产出论文里证明 prefix 划分是“真实分布偏移而非任意划分”的证据：
  - KS 检验 D 值 (论文写 URL长度 D=0.512, URLSimilarityIndex D=0.448)
  - 标准化均值差 SMD (论文写 HTTPS rate -2.141)

比较“字母前缀钓鱼组”和“数字前缀钓鱼组”在各特征上的分布。

用法：
    python step7_shift_stats.py
"""

import pandas as pd
import numpy as np
from scipy.stats import ks_2samp

LABEL_COL = "label"
FILENAME_COL = "FILENAME"

df = pd.read_pickle("cleaned.pkl")
phish = df[df[LABEL_COL] == 0].copy()

def first_char(fn):
    s = str(fn).strip()
    return s[0] if s else ""

phish["_fc"] = phish[FILENAME_COL].map(first_char)
alpha = phish[phish["_fc"].str.isalpha()]
numeric = phish[phish["_fc"].str.isdigit()]

# 选要检验的连续特征（按你 CSV 真实列名改）
features_to_test = [
    "URLLength", "URLSimilarityIndex", "NoOfSubDomain",
    "NoOfOtherSpecialCharsInURL", "TLDLegitimateProb",
]
binary_features = ["IsHTTPS"]   # HTTPS 是 0/1，用 SMD

print("连续特征的 KS 检验（D 越大、p 越小，分布差异越大）:")
print("-" * 55)
for f in features_to_test:
    if f not in df.columns:
        print(f"  {f}: 列不存在，跳过")
        continue
    a = alpha[f].dropna().values
    n = numeric[f].dropna().values
    D, p = ks_2samp(a, n)
    print(f"  {f}: D={D:.3f}, p={p:.2e}")

print("\n二值/比例特征的标准化均值差 SMD:")
print("-" * 55)
for f in binary_features:
    if f not in df.columns:
        print(f"  {f}: 列不存在，跳过")
        continue
    a = alpha[f].dropna().values
    n = numeric[f].dropna().values
    pooled_sd = np.sqrt((a.var() + n.var()) / 2)
    smd = (a.mean() - n.mean()) / pooled_sd if pooled_sd > 0 else 0
    print(f"  {f}: SMD={smd:.3f}  (字母组均值{a.mean():.3f} vs 数字组{n.mean():.3f})")

print("\n对照论文: URL长度 D=0.512, URLSimilarityIndex D=0.448, HTTPS SMD=-2.141")
print("用真实 D/SMD 替换论文。只要 D 够大、p 够小，就支持‘可测量的分布偏移’论点。")
