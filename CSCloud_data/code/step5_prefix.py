"""
Step 5 —— Prefix 协议（核心压力测试）
======================================
这是全文最关键、也最容易被审稿人盯的一步。产出：
  - 字母前缀钓鱼数 / 数字前缀钓鱼数
  - 测试集钓鱼/合法数
  - Domain 重叠过滤删了多少
  - 最终训练/测试集大小
  - closure check（样本流向闭合）
  - prefix 协议下 4 个体系的 MCC（论文写 0.8942 / 0.9716 / 0.9191 / 0.9954）

⚠️ 这一步用的是【清洗后的完整语料】(cleaned.parquet)，不是 severe benchmark，
因为论文明确说 prefix 划分在全部 99,355 钓鱼上做，以最大化测试集。

⚠️ FILENAME 列：按首字符是字母还是数字分组。如果你的 CSV 没有 FILENAME 列，
或者 FILENAME 不是这种结构，这个实验就做不了，要换一个 shift 定义，
论文相应部分也要重写。先确认你的 FILENAME 列真实样子。

用法：
    python step5_prefix.py
"""

import pandas as pd
import numpy as np
import json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import matthews_corrcoef, recall_score

LABEL_COL = "label"
DOMAIN_COL = "Domain"
FILENAME_COL = "FILENAME"
SEED = 2026

df = pd.read_pickle("cleaned.pkl")
groups = json.load(open("feature_groups.json"))

if FILENAME_COL not in df.columns:
    raise SystemExit(f"❌ 没有 {FILENAME_COL} 列，prefix 实验做不了，需换 shift 定义")

phish = df[df[LABEL_COL] == 0].copy()
legit = df[df[LABEL_COL] == 1].copy()

# ---- 按文件名首字符分组 ----
def first_char(fn):
    s = str(fn).strip()
    return s[0] if s else ""

phish["_fc"] = phish[FILENAME_COL].map(first_char)
alpha = phish[phish["_fc"].str.isalpha()]
numeric = phish[phish["_fc"].str.isdigit()]
print(f"字母前缀钓鱼: {len(alpha)}   (论文写 45,362)")
print(f"数字前缀钓鱼: {len(numeric)}   (论文写 53,993)")

# ---- 测试集：从字母前缀钓鱼里抽样，配 1:10 合法 ----
rng = np.random.RandomState(SEED)
n_test_phish = 4536          # 论文用的测试钓鱼数；你可按 len(alpha) 的比例重定
n_test_legit = n_test_phish * 10
test_phish = alpha.sample(n=min(n_test_phish, len(alpha)), random_state=SEED)
test_legit = legit.sample(n=min(n_test_legit, len(legit)), random_state=SEED)
print(f"测试钓鱼: {len(test_phish)}   测试合法: {len(test_legit)}")

unused_alpha = len(alpha) - len(test_phish)
print(f"未使用字母前缀钓鱼: {unused_alpha}")

# ---- 训练集：全部数字前缀钓鱼 + 剩余合法 ----
train_phish = numeric
train_legit = legit.drop(test_legit.index)

# ---- Domain 重叠过滤：删除训练里 Domain 出现在测试集的记录 ----
test_domains = set(pd.concat([test_phish, test_legit])[DOMAIN_COL])
tp_before, tl_before = len(train_phish), len(train_legit)
train_phish = train_phish[~train_phish[DOMAIN_COL].isin(test_domains)]
train_legit = train_legit[~train_legit[DOMAIN_COL].isin(test_domains)]
removed_phish = tp_before - len(train_phish)
removed_legit = tl_before - len(train_legit)
print(f"Domain重叠过滤删除: 钓鱼{removed_phish} + 合法{removed_legit}")
print(f"最终训练: 钓鱼{len(train_phish)} + 合法{len(train_legit)} = {len(train_phish)+len(train_legit)}")
print(f"最终测试: {len(test_phish)+len(test_legit)}")

# ---- closure check：所有钓鱼样本去向必须加起来等于总钓鱼数 ----
total_phish_check = len(train_phish) + removed_phish + len(test_phish) + unused_alpha
print(f"\nclosure(钓鱼): {len(train_phish)}+{removed_phish}+{len(test_phish)}+{unused_alpha}"
      f" = {total_phish_check}  应等于 {len(phish)}")
total_legit_check = len(train_legit) + removed_legit + len(test_legit)
print(f"closure(合法): {len(train_legit)}+{removed_legit}+{len(test_legit)}"
      f" = {total_legit_check}  应等于 {len(legit)}")

# ---- 跑 4 个体系 ----
train = pd.concat([train_phish, train_legit])
test = pd.concat([test_phish, test_legit])
ytr = (train[LABEL_COL] == 0).astype(int).values
yte = (test[LABEL_COL] == 0).astype(int).values

print("\n特征体系       | prefix协议 MCC | recall")
print("-" * 45)
for name in ["url_basic", "url_engineered", "source_only", "full"]:
    cols = groups[name]
    sc = StandardScaler()
    Xtr = sc.fit_transform(train[cols].fillna(0).values)
    Xte = sc.transform(test[cols].fillna(0).values)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    print(f"{name:14s} | {matthews_corrcoef(yte,pred):.4f} | {recall_score(yte,pred):.4f}")

print("\n对照论文: URL-basic 0.8942 / engineered 0.9716 / source 0.9191 / full 0.9954")
print("把真实数字和上面的样本流向数字抄进论文 prefix 段落和表。")

# 存测试集供 step6/step7 用
train.to_pickle("prefix_train.pkl")
test.to_pickle("prefix_test.pkl")
