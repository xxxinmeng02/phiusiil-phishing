"""
Step 3 —— 随机五折 + Domain 五折验证
=====================================
产出论文最核心的“否定性发现”数字：
  - 随机五折 Full MCC      (论文写 0.9969)
  - Domain 五折 Full MCC   (论文写 0.9968)
  - 随机五折 URL-basic MCC (论文写 0.9788 附近)
  - 每折的钓鱼/合法/domain 数

如果随机和 Domain 五折结果差不多 → 支持论文“Domain重叠不是主因”的论点。
如果差很多 → 论文结论要改，不能硬套。

这一步用固定的低容量 logistic probe（标准 scikit-learn LR）作为主模型，
保持和论文 Appendix B 一致。

用法：
    python step3_cv.py
"""

import pandas as pd
import numpy as np
import json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import matthews_corrcoef, recall_score

LABEL_COL = "label"
DOMAIN_COL = "Domain"
SEEDS = [2026, 2027, 2028]

severe = pd.read_pickle("severe.pkl")
groups = json.load(open("feature_groups.json"))

# phishing 作正类：把 label 0->1(phishing), 1->0(legit)
y = (severe[LABEL_COL] == 0).astype(int).values


def fit_eval(Xtr, ytr, Xte, yte):
    """固定低容量 logistic probe + 标准化 + 类别加权"""
    sc = StandardScaler()
    Xtr = sc.fit_transform(Xtr)
    Xte = sc.transform(Xte)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    return matthews_corrcoef(yte, pred), recall_score(yte, pred)


def random_cv(feature_cols, seeds=SEEDS):
    X = severe[feature_cols].fillna(0).values
    mccs, recalls = [], []
    for s in seeds:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
        for tr, te in skf.split(X, y):
            m, r = fit_eval(X[tr], y[tr], X[te], y[te])
            mccs.append(m); recalls.append(r)
    return np.mean(mccs), np.std(mccs), np.mean(recalls)


def domain_cv(feature_cols, seeds=SEEDS):
    """Domain-disjoint：同一 Domain 的所有记录必须在同一折。
    这里用简单的 greedy 分配：按 domain 分组后随机分到 5 折。"""
    X = severe[feature_cols].fillna(0).values
    domains = severe[DOMAIN_COL].values
    mccs, recalls = [], []
    for s in seeds:
        rng = np.random.RandomState(s)
        uniq = np.array(sorted(set(domains)))
        rng.shuffle(uniq)
        # greedy: 把每个 domain 轮流丢进当前最小的折
        fold_of_domain = {}
        fold_sizes = [0] * 5
        # 先算每个 domain 的记录数，按从大到小分配更均衡
        counts = severe.groupby(DOMAIN_COL).size()
        for d in uniq:
            f = int(np.argmin(fold_sizes))
            fold_of_domain[d] = f
            fold_sizes[f] += counts[d]
        fold_idx = np.array([fold_of_domain[d] for d in domains])
        for f in range(5):
            te = fold_idx == f
            tr = ~te
            m, r = fit_eval(X[tr], y[tr], X[te], y[te])
            mccs.append(m); recalls.append(r)
    return np.mean(mccs), np.std(mccs), np.mean(recalls)


print("特征体系     | 随机五折 MCC      | Domain五折 MCC")
print("-" * 60)
for name in ["url_basic", "full"]:
    cols = groups[name]
    rm, rs, rr = random_cv(cols)
    dm, ds, dr = domain_cv(cols)
    print(f"{name:12s} | {rm:.4f}±{rs:.4f} | {dm:.4f}±{ds:.4f}")

print("\n对照论文：随机Full≈0.9969, Domain Full≈0.9968, 随机URL-basic≈0.9788")
print("把真实数字抄进 Results 表和摘要。如果差很多，改结论别改数据。")
