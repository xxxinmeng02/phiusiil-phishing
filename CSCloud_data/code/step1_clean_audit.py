"""
Step 1 —— 数据清洗审计
=======================
产出论文 Table I 和正文里这些真实数字：
  - 原始行数
  - 完全重复 URL（exact-string duplicate）删了多少
  - 规范化后重复删了多少
  - 标签冲突删了多少
  - 三者相加 = 总删除数（论文现在写的是 1,591，你要看真实值）
  - 清洗后总数 / 钓鱼数 / 合法数 / 不同 Domain 数

把这一步的输出抄进论文 Table I 和 "Dataset Audit" 段落。
如果真实删除数不是 1,591、分解不是 425+1,165+1，就按真实值改论文。

用法：
    python step1_clean_audit.py
会同时存一个清洗后的文件 cleaned.parquet 给后面的脚本用。
"""

import pandas as pd

CSV_PATH = "PhiUSIIL_Phishing_URL_Dataset.csv"
LABEL_COL = "label"      # 0=phishing, 1=legitimate (论文里把 phishing 当正类)
URL_COL = "URL"
DOMAIN_COL = "Domain"

df = pd.read_csv(CSV_PATH)
n_original = len(df)
print(f"原始行数: {n_original}")

# ---- 1. 规范化 URL：小写、去空白、去末尾斜杠 ----
def normalize(u):
    return str(u).strip().lower().rstrip("/")

df["_url_raw"] = df[URL_COL].astype(str)
df["_url_norm"] = df["_url_raw"].map(normalize)

# ---- 2. 完全重复（原始字符串完全一样、标签一致），保留第一条 ----
# “excess rows” = 重复组里除第一条之外的多余行
exact_dup_mask = df.duplicated(subset=["_url_raw", LABEL_COL], keep="first")
n_exact_excess = int(exact_dup_mask.sum())
df1 = df[~exact_dup_mask].copy()
print(f"完全重复 URL 多余行: {n_exact_excess}")

# ---- 3. 规范化后又重复（原始不同但规范化后相同、标签一致），保留第一条 ----
norm_dup_mask = df1.duplicated(subset=["_url_norm", LABEL_COL], keep="first")
n_norm_excess = int(norm_dup_mask.sum())
df2 = df1[~norm_dup_mask].copy()
print(f"规范化后额外重复行: {n_norm_excess}")

# ---- 4. 标签冲突：同一个规范化 URL 同时出现两种标签，全部删除 ----
label_per_url = df2.groupby("_url_norm")[LABEL_COL].nunique()
conflict_urls = label_per_url[label_per_url > 1].index
conflict_mask = df2["_url_norm"].isin(conflict_urls)
n_conflict_rows = int(conflict_mask.sum())
df3 = df2[~conflict_mask].copy()
print(f"标签冲突删除行: {n_conflict_rows}  (涉及 {len(conflict_urls)} 个冲突 URL)")

# ---- 总删除 ----
n_removed = n_exact_excess + n_norm_excess + n_conflict_rows
print("-" * 50)
print(f"总删除行数: {n_removed}   (论文现在写 1,591，对比真实值)")
print(f"清洗后行数: {len(df3)}   (= {n_original} - {n_removed})")

# ---- 清洗后构成 ----
n_phish = int((df3[LABEL_COL] == 0).sum())
n_legit = int((df3[LABEL_COL] == 1).sum())
n_domains = int(df3[DOMAIN_COL].nunique())
print(f"  钓鱼(label=0): {n_phish}")
print(f"  合法(label=1): {n_legit}")
print(f"  不同 Domain 数: {n_domains}   (论文写 220,085)")

# ---- 存盘给后面用 ----
df3 = df3.drop(columns=["_url_raw"])  # 保留 _url_norm
df3.to_pickle("cleaned.pkl")
print("\n已保存 cleaned.pkl 供后续脚本使用")

print("\n===== 抄进论文 Table I 的数字 =====")
print(f"Original CSV  | {n_original} | 钓鱼{int((df[LABEL_COL]==0).sum())} | 合法{int((df[LABEL_COL]==1).sum())}")
print(f"After audit   | {len(df3)} | {n_phish} | {n_legit} | 删{n_removed}; {n_domains} domains")
print(f"分解: 完全重复{n_exact_excess} + 规范化重复{n_norm_excess} + 标签冲突{n_conflict_rows} = {n_removed}")
