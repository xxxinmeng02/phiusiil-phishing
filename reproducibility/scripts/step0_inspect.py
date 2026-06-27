"""
Step 0 —— 先看真实数据长什么样
=================================
这一步不做任何实验，只是确认你下载的 CSV 真实的样子：
行数、列名、标签分布。

为什么重要：论文里写的列名（FILENAME / URL / Domain / TLD /
URLSimilarityIndex 等）必须和你实际下载的 CSV 对得上。如果对不上，
后面所有脚本里的列名都要按真实情况改。

用法：
    1. 把下载的 CSV 改名或修改下面的 CSV_PATH
    2. python step0_inspect.py
    3. 把屏幕输出（尤其是“列名”那一行）发给我，我据此校准后续脚本
"""

import pandas as pd

# ============ 改成你的真实文件名 ============
CSV_PATH = "PhiUSIIL_Phishing_URL_Dataset.csv"
# ==========================================

df = pd.read_csv(CSV_PATH)

print("=" * 60)
print("真实行数 / 列数:", df.shape)
print("=" * 60)
print("\n所有列名:")
for i, col in enumerate(df.columns):
    print(f"  [{i}] {col}  (dtype={df[col].dtype})")

print("\n" + "=" * 60)
# 标签列在 PhiUSIIL 里通常叫 'label'，0=phishing 1=legitimate
# 如果你的列名不是 'label'，把下面这个改掉
LABEL_COL = "label"
if LABEL_COL in df.columns:
    print(f"标签列 '{LABEL_COL}' 分布:")
    print(df[LABEL_COL].value_counts())
else:
    print(f"⚠️ 没找到列 '{LABEL_COL}'，请在列名列表里找到真实的标签列")

print("\n" + "=" * 60)
print("前 3 行预览（转成字典方便看）:")
for row in df.head(3).to_dict("records"):
    print(row)
    print("-" * 40)

# 检查论文依赖的关键列是否存在
print("\n" + "=" * 60)
print("论文需要的关键列是否存在:")
needed = ["FILENAME", "URL", "Domain", "TLD", "URLSimilarityIndex",
          "TLDLegitimateProb", "URLCharProb", "label"]
for col in needed:
    mark = "✅ 有" if col in df.columns else "❌ 缺(后面要处理)"
    print(f"  {col}: {mark}")
