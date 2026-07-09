"""
Step 9 —— 第二数据集特征体系划分 + 随机五折 + 严重不平衡重构
================================================================
按“是否需要网络/外部查询才能获得”把111个特征分两组：
  - lexical (本地词法/结构特征，仅从URL字符串本身可算，98个)：
      qty_*_url/domain/directory/file/params, length_url, domain_length,
      directory_length, file_length, params_length, tld_present_params,
      qty_params, email_in_url, domain_in_ip, server_client_domain,
      qty_vowels_domain, url_shortened
  - external (需要DNS/WHOIS/TLS握手/实际访问页面才能取得，13个)：
      time_response, domain_spf, asn_ip, time_domain_activation,
      time_domain_expiration, qty_ip_resolved, qty_nameservers,
      qty_mx_servers, ttl_hostname, tls_ssl_certificate, qty_redirects,
      url_google_index, domain_google_index
  - full = lexical + external

这组划分和 PhiUSIIL 里 URL-basic vs Source-only 的逻辑一致：
本地直接可算 vs. 需要额外查询开销，用来检验特征可用性结论是否只是
PhiUSIIL 这一个数据集的巧合。

同时构造一个 1:10 severe benchmark（对合法做保留、对钓鱼下采样），
与 PhiUSIIL 的重构逻辑一致，seed=2026。

用法：
    python step9_secondary_regimes_cv.py
"""
import pandas as pd
import numpy as np
import json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import matthews_corrcoef, recall_score
from scipy.stats import friedmanchisquare

LABEL_COL = "phishing"
SEEDS = [2026, 2027, 2028]

df = pd.read_pickle("vrbancic_cleaned.pkl")

external_cols = [
    "time_response", "domain_spf", "asn_ip", "time_domain_activation",
    "time_domain_expiration", "qty_ip_resolved", "qty_nameservers",
    "qty_mx_servers", "ttl_hostname", "tls_ssl_certificate", "qty_redirects",
    "url_google_index", "domain_google_index",
]
all_cols = [c for c in df.columns if c != LABEL_COL]
lexical_cols = [c for c in all_cols if c not in external_cols]

groups = {
    "lexical": lexical_cols,
    "external": external_cols,
    "full": all_cols,
}
print("===== 第二数据集特征体系规模 =====")
for name, cols in groups.items():
    print(f"  {name}: {len(cols)} 列")

with open("vrbancic_feature_groups.json", "w") as f:
    json.dump(groups, f, indent=2)

# ---- 自然分布下的随机五折（原始约 1:1.86） ----
def fit_eval(Xtr, ytr, Xte, yte):
    sc = StandardScaler()
    Xtr = sc.fit_transform(Xtr); Xte = sc.transform(Xte)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    return matthews_corrcoef(yte, pred), recall_score(yte, pred)

def random_cv(data, feature_cols, y, seeds=SEEDS):
    X = data[feature_cols].fillna(0).values
    mccs, recalls = [], []
    for s in seeds:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
        for tr, te in skf.split(X, y):
            m, r = fit_eval(X[tr], y[tr], X[te], y[te])
            mccs.append(m); recalls.append(r)
    return np.mean(mccs), np.std(mccs), np.mean(recalls), np.std(recalls)

y_natural = df[LABEL_COL].values
print("\n===== 自然分布 (1:1.86) 随机五折 MCC =====")
natural_results = {}
for name in ["lexical", "external", "full"]:
    m, s, r, rs = random_cv(df, groups[name], y_natural)
    natural_results[name] = dict(mcc_mean=m, mcc_std=s, recall_mean=r, recall_std=rs)
    print(f"  {name:10s} | MCC {m:.4f}±{s:.4f} | recall {r:.4f}±{rs:.4f}")

# ---- 构造 1:10 severe benchmark（合法保留全部，钓鱼下采样） ----
legit = df[df[LABEL_COL] == 0]
phish = df[df[LABEL_COL] == 1]
n_phish_keep = round(len(legit) / 10)
if n_phish_keep > len(phish):
    print(f"\n⚠️ 警告：合法样本数不足以支撑1:10且钓鱼样本用尽，"
          f"改为对合法下采样到钓鱼数x10")
    n_legit_keep = len(phish) * 10
    severe = pd.concat([legit.sample(n=n_legit_keep, random_state=2026), phish],
                        ignore_index=True)
else:
    phish_sample = phish.sample(n=n_phish_keep, random_state=2026)
    severe = pd.concat([legit, phish_sample], ignore_index=True)

n_severe_phish = int((severe[LABEL_COL] == 1).sum())
n_severe_legit = int((severe[LABEL_COL] == 0).sum())
print(f"\nsevere benchmark: 总{len(severe)}  钓鱼{n_severe_phish}  合法{n_severe_legit}"
      f"  比例1:{n_severe_legit/n_severe_phish:.2f}")
severe.to_pickle("vrbancic_severe.pkl")

y_severe = severe[LABEL_COL].values
print("\n===== 1:10 severe benchmark 随机五折 MCC =====")
severe_results = {}
per_fold_for_friedman = {}
for name in ["lexical", "external", "full"]:
    X = severe[groups[name]].fillna(0).values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    folds = []
    for tr, te in skf.split(X, y_severe):
        m, r = fit_eval(X[tr], y_severe[tr], X[te], y_severe[te])
        folds.append(m)
    per_fold_for_friedman[name] = folds
    m_mean, m_std = np.mean(folds), np.std(folds)
    severe_results[name] = dict(mcc_mean=m_mean, mcc_std=m_std)
    print(f"  {name:10s} | MCC {m_mean:.4f}±{m_std:.4f}")

stat, p = friedmanchisquare(*[per_fold_for_friedman[r] for r in ["lexical", "external", "full"]])
print(f"\nFriedman (severe benchmark, 3 regimes, 5 folds): Q={stat:.4f}, p={p:.5f}")

out = dict(
    n_original=88647, n_cleaned=len(df),
    natural_ratio_results=natural_results,
    severe_benchmark=dict(total=len(severe), phishing=n_severe_phish, legitimate=n_severe_legit),
    severe_results=severe_results,
    friedman=dict(Q=stat, p=p),
)
with open("../results/vrbancic_metrics.json", "w") as f:
    json.dump(out, f, indent=2, default=float)
print("\n已保存 ../results/vrbancic_metrics.json")
