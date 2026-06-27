"""
Step 2 —— 构造 1:10 严重不平衡 benchmark + 定义四个特征体系
=============================================================
产出：
  - severe benchmark 的真实行数、钓鱼/合法数、不同 Domain 数
    (论文写 148,333 / 13,484 / 134,849 / 147,260 domains)
  - 四个特征体系的列清单（URL-basic / URL-engineered / Source-only / Full）

⚠️ 重要：哪些列算 URL-basic、哪些算 engineered、哪些算 source-only，
必须根据你真实 CSV 的列名来分。下面给的是一个“模板分法”，
你必须打开 step0 的列名输出，手动把每一列归到正确的组里。
这是整个实验最需要你人工判断的一步，不能照搬。

用法：
    python step2_build_benchmark.py
存盘 severe.parquet 和 feature_groups.json 供后面用。
"""

import pandas as pd
import json

LABEL_COL = "label"
DOMAIN_COL = "Domain"
SEED = 2026

df = pd.read_pickle("cleaned.pkl")

# ---- 构造严重 benchmark：保留全部合法，钓鱼下采样到 1:10 ----
legit = df[df[LABEL_COL] == 1]
phish = df[df[LABEL_COL] == 0]
n_phish_keep = round(len(legit) / 10)        # 1:10
phish_sample = phish.sample(n=n_phish_keep, random_state=SEED)
severe = pd.concat([legit, phish_sample], ignore_index=True)

print(f"severe benchmark 行数: {len(severe)}   (论文写 148,333)")
print(f"  钓鱼: {len(phish_sample)}   (论文写 13,484)")
print(f"  合法: {len(legit)}   (论文写 134,849)")
print(f"  不同 Domain 数: {severe[DOMAIN_COL].nunique()}   (论文写 147,260)")
print("  ^^^^ 这个 domain 数就是 Table I 严重benchmark那行要填的真实值")

severe.to_pickle("severe.pkl")

# ================== 特征分组（必须人工核对！）==================
# 打开 step0 输出的列名，把每一列归类。下面是“模板”，按 PhiUSIIL
# 常见列名预填，但你必须逐列确认你的 CSV 真的有这些列、名字一样。

# 标识符列：绝不能当特征（会泄漏）
identifier_cols = ["FILENAME", "URL", "Domain", "TLD", "Title", "_url_norm"]

# URL-basic：访问前直接可算的词法/结构特征（不依赖参考分布）
url_basic = [
    "URLLength", "DomainLength", "IsDomainIP", "TLDLength",
    "NoOfSubDomain", "HasObfuscation", "NoOfObfuscatedChar",
    "ObfuscationRatio", "NoOfLettersInURL", "LetterRatioInURL",
    "NoOfDegitsInURL", "DegitRatioInURL", "NoOfEqualsInURL",
    "NoOfQMarkInURL", "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL", "SpacialCharRatioInURL",
    "IsHTTPS", "CharContinuationRate",
]

# URL-engineered：依赖参考分布或语料统计的“工程化”URL 特征
url_engineered_extra = [
    "URLSimilarityIndex", "TLDLegitimateProb", "URLCharProb",
]

# Source-only：页面源代码 / HTML 特征
source_only = [
    "LineOfCode", "LargestLineLength", "HasTitle", "DomainTitleMatchScore",
    "URLTitleMatchScore", "HasFavicon", "Robots", "IsResponsive",
    "NoOfURLRedirect", "NoOfSelfRedirect", "HasDescription",
    "NoOfPopup", "NoOfiFrame", "HasExternalFormSubmit", "HasSocialNet",
    "HasSubmitButton", "HasHiddenFields", "HasPasswordField",
    "Bank", "Pay", "Crypto", "HasCopyrightInfo", "NoOfImage",
    "NoOfCSS", "NoOfJS", "NoOfSelfRef", "NoOfEmptyRef", "NoOfExternalRef",
]

# ---- 自动过滤：只保留真实存在于 CSV 的列 ----
def keep_existing(cols):
    return [c for c in cols if c in severe.columns]

groups = {
    "url_basic": keep_existing(url_basic),
    "url_engineered": keep_existing(url_basic + url_engineered_extra),
    "source_only": keep_existing(source_only),
    "full": keep_existing(url_basic + url_engineered_extra + source_only),
}

print("\n===== 各特征体系实际列数（论文写 19/22/28/50）=====")
for name, cols in groups.items():
    print(f"  {name}: {len(cols)} 列")

# 列出 CSV 里有但没被归类的列，提醒你别漏
all_assigned = set(identifier_cols + groups["full"] + [LABEL_COL])
unassigned = [c for c in severe.columns if c not in all_assigned]
if unassigned:
    print("\n⚠️ 以下列还没归类，请手动决定它们属于哪个组（或当标识符丢弃）:")
    for c in unassigned:
        print(f"    {c}")

with open("feature_groups.json", "w") as f:
    json.dump(groups, f, indent=2)
print("\n已保存 feature_groups.json")
