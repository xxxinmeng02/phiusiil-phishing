"""
Step 8 —— 第二数据集清洗审计（Vrbancic et al. 2020）
=====================================================
数据来源：G. Vrbancic, I. Fister Jr., V. Podgorelec,
"Datasets for Phishing Websites Detection," Data in Brief, vol. 33, 2020.
官方仓库：https://github.com/GregaVrbancic/Phishing-Dataset (dataset_full.csv)

与 PhiUSIIL 不同：该数据集只提供数值特征，不保留原始 URL / Domain 字符串，
因此：
  - 可以做“完全重复行”审计（按全部特征+标签完全一致判重）
  - 不能做 domain-disjoint 划分（没有可用的域名字段），这是数据可用性
    带来的范围限制，如实写进 Threats to Validity，不强行模拟。

产出：清洗后的行数、去重数、类别分布，供后续 step9 使用。
"""
import pandas as pd

CSV_PATH = "../data/external/vrbancic_full.csv"
LABEL_COL = "phishing"  # 1 = phishing, 0 = legitimate

df = pd.read_csv(CSV_PATH)
n_original = len(df)
print(f"原始行数: {n_original}")

# ---- 完全重复行（全部111个特征+标签都相同），保留第一条 ----
dup_mask = df.duplicated(keep="first")
n_dup = int(dup_mask.sum())
df_clean = df[~dup_mask].copy()
print(f"完全重复行: {n_dup}")
print(f"清洗后行数: {len(df_clean)}")

n_phish = int((df_clean[LABEL_COL] == 1).sum())
n_legit = int((df_clean[LABEL_COL] == 0).sum())
print(f"  钓鱼(phishing=1): {n_phish}")
print(f"  合法(phishing=0): {n_legit}")
print(f"  比例约 1:{n_legit/n_phish:.2f}")

df_clean.to_pickle("vrbancic_cleaned.pkl")
print("\n已保存 vrbancic_cleaned.pkl")

print("\n===== 抄进跨数据集对比表的数字 =====")
print(f"Vrbancic Original | {n_original} | phishing {int((df[LABEL_COL]==1).sum())} | legit {int((df[LABEL_COL]==0).sum())}")
print(f"Vrbancic Cleaned  | {len(df_clean)} | phishing {n_phish} | legit {n_legit} | 删{n_dup}")
