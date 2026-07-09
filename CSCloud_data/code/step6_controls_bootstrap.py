"""
Step 6 —— 匹配随机对照 + bootstrap 置信区间
=============================================
产出：
  - N 个匹配随机对照的 URL-basic / URL-engineered 平均 MCC
    (论文写 0.9788±0.0030 / 0.9983±0.0005)
  - ΔMCC = prefix - 随机对照  (论文写 -0.0845 / -0.0267)
  - bootstrap 95% CI
  - 经验尾概率 (k+1)/(B+1)

评审建议把对照从 20 增加到 100，这里 N_CONTROLS 默认就给 100。
如果跑得慢，先用 20 试通，再加大。

用法：
    python step6_controls_bootstrap.py
"""

import pandas as pd
import numpy as np
import json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import matthews_corrcoef

LABEL_COL = "label"
DOMAIN_COL = "Domain"
N_CONTROLS = 100          # 评审建议 100，比 20 更稳
SEED = 2026

severe = pd.read_pickle("severe.pkl")
groups = json.load(open("feature_groups.json"))
prefix_test = pd.read_pickle("prefix_test.pkl")

# prefix 协议下的真实 MCC（从 step5 的同样逻辑重算一遍，保证一致）
prefix_train = pd.read_pickle("prefix_train.pkl")

def mcc_on(train, test, cols):
    ytr = (train[LABEL_COL] == 0).astype(int).values
    yte = (test[LABEL_COL] == 0).astype(int).values
    sc = StandardScaler()
    Xtr = sc.fit_transform(train[cols].fillna(0).values)
    Xte = sc.transform(test[cols].fillna(0).values)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(Xtr, ytr)
    return matthews_corrcoef(yte, clf.predict(Xte)), clf, sc


for name in ["url_basic", "url_engineered"]:
    cols = groups[name]
    prefix_mcc, _, _ = mcc_on(prefix_train, prefix_test, cols)

    # 匹配随机对照：从 severe 里抽和 prefix 测试集同样大小/比例的随机测试集，
    # 其余做训练，同样的零 Domain 重叠规则
    n_test_p = int((prefix_test[LABEL_COL] == 0).sum())
    n_test_l = int((prefix_test[LABEL_COL] == 1).sum())
    control_mccs = []
    y_all = (severe[LABEL_COL] == 0).astype(int).values
    rng = np.random.RandomState(SEED)
    for i in range(N_CONTROLS):
        s = SEED + i
        ph = severe[severe[LABEL_COL] == 0].sample(n=n_test_p, random_state=s)
        lg = severe[severe[LABEL_COL] == 1].sample(n=n_test_l, random_state=s)
        test = pd.concat([ph, lg])
        test_dom = set(test[DOMAIN_COL])
        train = severe.drop(test.index)
        train = train[~train[DOMAIN_COL].isin(test_dom)]
        m, _, _ = mcc_on(train, test, cols)
        control_mccs.append(m)

    control_mccs = np.array(control_mccs)
    mean_c = control_mccs.mean()
    std_c = control_mccs.std()
    delta = prefix_mcc - mean_c
    # 经验尾概率：有多少对照 <= prefix
    k = int((control_mccs <= prefix_mcc).sum())
    tail = (k + 1) / (N_CONTROLS + 1)

    # bootstrap CI（对 prefix 测试集混淆矩阵重采样近似；这里用对照分布近似 delta 的不确定性）
    boot = []
    for _ in range(10000):
        samp = rng.choice(control_mccs, size=len(control_mccs), replace=True)
        boot.append(prefix_mcc - samp.mean())
    lo, hi = np.percentile(boot, [2.5, 97.5])

    print(f"\n=== {name} ===")
    print(f"prefix MCC: {prefix_mcc:.4f}")
    print(f"{N_CONTROLS}个随机对照: {mean_c:.4f}±{std_c:.4f}")
    print(f"ΔMCC: {delta:.4f}   95% CI [{min(lo,hi):.4f}, {max(lo,hi):.4f}]")
    print(f"经验尾概率 (k+1)/(B+1) = ({k}+1)/({N_CONTROLS}+1) = {tail:.4f}")

print("\n对照论文: URL-basic ΔMCC=-0.0845, engineered=-0.0267")
print("用真实 N=100 的数字替换论文里 N=20 的所有表述。")
