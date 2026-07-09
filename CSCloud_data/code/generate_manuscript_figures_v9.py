"""
Step 10 —— 重新生成全部图表为矢量图（SVG）
=============================================
覆盖原有 fig1-fig8（PNG位图）+ 新增 fig9（跨数据集对比）+ fig10（框架流程图）
全部输出 SVG，保持与原图一致的配色（Vega 10 配色: #4C78A8/#72B7B2/#F58518/#E45756）。

fig5/fig6/fig7 的混淆矩阵与系数，直接用已复现的真实 pkl 重新计算，
不是从旧 PNG 反推，确保矢量图里的数字和正文表格一致。
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix

C_BLUE = "#4C78A8"
C_TEAL = "#72B7B2"
C_ORANGE = "#F58518"
C_RED = "#E45756"
C_GRAY = "#54585A"

OUT = "../figures"
plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ============================================================
# Fig 1 — 数据清洗与严重不平衡benchmark构成（PhiUSIIL）
# ============================================================
def fig1():
    stages = ["Original\nCSV", "After URL\naudit", "Severe\nbenchmark"]
    phish = [100945, 99355, 13485]
    legit = [134850, 134849, 134849]
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.bar(x - 0.18, phish, 0.36, label="Phishing", color=C_ORANGE)
    ax.bar(x + 0.18, legit, 0.36, label="Legitimate", color=C_BLUE)
    ax.set_xticks(x); ax.set_xticklabels(stages)
    ax.set_ylabel("Record count")
    ax.set_title("PhiUSIIL: cleaning and severe-imbalance reconstruction")
    for i, (p, l) in enumerate(zip(phish, legit)):
        ax.text(i - 0.18, p + 2000, f"{p:,}", ha="center", fontsize=8)
        ax.text(i + 0.18, l + 2000, f"{l:,}", ha="center", fontsize=8)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_class_distribution_v9.svg")
    plt.close(fig)

# ============================================================
# Fig 2 — Prefix协议样本流向图
# ============================================================
def fig2():
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    ax.axis("off")

    def box(cx, cy, w, h, text, color, fontsize=8.6):
        b = FancyBboxPatch((cx - w/2, cy - h/2), w, h,
                            boxstyle="round,pad=0.02,rounding_size=0.05",
                            linewidth=1.2, edgecolor=color, facecolor=color+"22")
        ax.add_patch(b)
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize)
        return cx, cy, w, h

    def arrow(b0, b1, side0="right", side1="left"):
        x0, y0, w0, h0 = b0
        x1, y1, w1, h1 = b1
        p0 = {"right": (x0+w0/2, y0), "left": (x0-w0/2, y0),
              "top": (x0, y0+h0/2), "bottom": (x0, y0-h0/2)}[side0]
        p1 = {"right": (x1+w1/2, y1), "left": (x1-w1/2, y1),
              "top": (x1, y1+h1/2), "bottom": (x1, y1-h1/2)}[side1]
        a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11,
                             color=C_GRAY, linewidth=1.1,
                             connectionstyle="arc3,rad=0.0")
        ax.add_patch(a)

    # Column 1: cleaned corpus
    b_phish = box(1.0, 3.6, 1.9, 0.9, "Phishing\n(cleaned)\nN = 99,355", C_ORANGE)
    b_legit = box(1.0, 1.0, 1.9, 0.9, "Legitimate\n(cleaned)\nN = 134,849", C_BLUE)

    # Column 2: prefix split
    b_alpha = box(3.6, 4.3, 2.0, 0.8, "Alphabetic-prefix\nN = 45,362", C_ORANGE, 8.2)
    b_num = box(3.6, 2.7, 2.0, 0.8, "Numeric-prefix\nN = 53,993", C_ORANGE, 8.2)
    arrow(b_phish, b_alpha, "top", "left")
    arrow(b_phish, b_num, "bottom", "left")

    # Column 3: test / unused / train-phish
    b_test_p = box(6.2, 4.6, 2.0, 0.8, "Test phishing\nN = 4,536", C_RED, 8.2)
    b_unused = box(6.2, 3.55, 2.0, 0.8, "Unused alphabetic\nN = 40,826", C_GRAY, 7.6)
    arrow(b_alpha, b_test_p, "right", "left")
    arrow(b_alpha, b_unused, "bottom", "left")

    b_filter = box(6.2, 2.4, 2.2, 0.8, "Domain-overlap filter\n\u22122,780 phishing", C_RED, 7.8)
    arrow(b_num, b_filter, "right", "left")

    b_train_p = box(6.2, 1.15, 2.0, 0.8, "Train phishing\nN = 51,213", C_TEAL, 8.2)
    arrow(b_filter, b_train_p, "bottom", "top")

    # Legitimate side
    b_legit_split = box(3.6, 1.0, 2.4, 1.0,
                         "Test legit. N = 45,360\nTrain legit. N = 89,484\n(\u22125 domain overlap)",
                         C_BLUE, 7.8)
    arrow(b_legit, b_legit_split, "right", "left")

    # Final outcome box
    b_final = box(8.6, 2.85, 2.1, 1.6,
                  "Final test\nN = 49,896 (1:10)\n\nFinal train\nN = 140,697\n(\u22481:1.75)\n\nZero URL/Domain\noverlap", C_GRAY, 7.6)
    arrow(b_test_p, b_final, "right", "top")
    arrow(b_train_p, b_final, "right", "bottom")
    arrow(b_legit_split, b_final, "right", "left")

    ax.set_xlim(-0.1, 9.8); ax.set_ylim(0.2, 5.2)
    ax.set_title("Domain-disjoint prefix-protocol sample flow (real counts)", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_prefix_flow_v9.svg")
    plt.close(fig)

# ============================================================
# Fig 3 & 4 — MCC / Recall across protocols
# ============================================================
def fig3_4():
    regimes = ["URL-basic", "URL-engineered", "Source-only", "Full"]
    random_mcc = [0.9944, 0.9997, None, 0.9998]
    domain_mcc = [0.9945, None, None, 0.9999]
    prefix_mcc = [0.9902, 0.9965, 0.9559, 0.9993]
    ablation_mcc = [0.9943, 0.9997, 0.9578, 0.9998]  # seed-2026 common folds (random)

    # use the seed-2026 common-fold numbers for random/domain bars where the
    # 3-seed number is unavailable (engineered/source only have seed-2026 only)
    random_vals = [0.9944, 0.9997, 0.9578, 0.9998]
    domain_vals = [0.9945, 0.9997, 0.9577, 0.9999]

    x = np.arange(len(regimes)); w = 0.26
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.bar(x - w, random_vals, w, label="Random 5-fold", color=C_BLUE)
    ax.bar(x, domain_vals, w, label="Domain-disjoint 5-fold", color=C_TEAL)
    ax.bar(x + w, prefix_mcc, w, label="Prefix holdout", color=C_ORANGE)
    ax.set_xticks(x); ax.set_xticklabels(regimes, rotation=12, ha="right")
    ax.set_ylabel("MCC"); ax.set_ylim(0.94, 1.001)
    ax.set_title("MCC across validation protocols and feature regimes")
    ax.legend(frameon=False, ncol=3, loc="lower left", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig3_mcc_protocols_v9.svg")
    plt.close(fig)

    recall_random = [0.9927, 0.9994, 0.9957, 0.9998]
    recall_domain = [0.9927, 0.9994, 0.9957, 0.9998]
    recall_prefix = [0.9910, 0.9936, 0.9863, 0.9987]
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.bar(x - w, recall_random, w, label="Random 5-fold", color=C_BLUE)
    ax.bar(x, recall_domain, w, label="Domain-disjoint 5-fold", color=C_TEAL)
    ax.bar(x + w, recall_prefix, w, label="Prefix holdout", color=C_ORANGE)
    ax.set_xticks(x); ax.set_xticklabels(regimes, rotation=12, ha="right")
    ax.set_ylabel("Phishing recall"); ax.set_ylim(0.97, 1.001)
    ax.set_title("Phishing recall across validation protocols and feature regimes")
    ax.legend(frameon=False, ncol=3, loc="lower left", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig4_recall_v9.svg")
    plt.close(fig)

# ============================================================
# Fig 5 — Confusion matrix, domain-disjoint, URL-basic (real recompute)
# ============================================================
def fit_eval_cm(Xtr, ytr, Xte, yte):
    sc = StandardScaler()
    Xtr = sc.fit_transform(Xtr); Xte = sc.transform(Xte)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    return confusion_matrix(yte, pred, labels=[0, 1]), clf, sc

def draw_cm(cm, title, fname):
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i,j]:,}", ha="center", va="center",
                    color="white" if cm[i,j] > cm.max()/2 else "black", fontsize=11)
    ax.set_xticks([0,1]); ax.set_xticklabels(["Legit.", "Phishing"])
    ax.set_yticks([0,1]); ax.set_yticklabels(["Legit.", "Phishing"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(fname)
    plt.close(fig)

def fig5():
    severe = pd.read_pickle("severe.pkl")
    groups = json.load(open("feature_groups.json"))
    y = (severe["label"] == 0).astype(int).values
    domains = severe["Domain"].values
    X = severe[groups["url_basic"]].fillna(0).values
    rng = np.random.RandomState(2026)
    uniq = np.array(sorted(set(domains))); rng.shuffle(uniq)
    counts = severe.groupby("Domain").size()
    fold_sizes = [0]*5; fold_of_domain = {}
    for d in uniq:
        f = int(np.argmin(fold_sizes)); fold_of_domain[d] = f; fold_sizes[f]+=counts[d]
    fold_idx = np.array([fold_of_domain[d] for d in domains])
    cm_total = np.zeros((2,2), dtype=int)
    for f in range(5):
        te = fold_idx==f; tr=~te
        cm, _, _ = fit_eval_cm(X[tr], y[tr], X[te], y[te])
        cm_total += cm
    draw_cm(cm_total, "Domain-disjoint 5-fold, URL-basic\n(pooled confusion matrix)",
            f"{OUT}/fig5_cm_domain_urlbasic_v9.svg")

# ============================================================
# Fig 6 — Confusion matrix, prefix holdout, URL-basic (real recompute)
# ============================================================
def fig6():
    train = pd.read_pickle("prefix_train.pkl")
    test = pd.read_pickle("prefix_test.pkl")
    groups = json.load(open("feature_groups.json"))
    ytr = (train["label"]==0).astype(int).values
    yte = (test["label"]==0).astype(int).values
    cols = groups["url_basic"]
    cm, _, _ = fit_eval_cm(train[cols].fillna(0).values, ytr, test[cols].fillna(0).values, yte)
    draw_cm(cm, "Prefix holdout, URL-basic\n(1:10 test)", f"{OUT}/fig6_cm_prefix_urlbasic_v9.svg")

# ============================================================
# Fig 7 — Coefficients, Full, prefix-trained model (real recompute)
# ============================================================
def fig7():
    train = pd.read_pickle("prefix_train.pkl")
    groups = json.load(open("feature_groups.json"))
    ytr = (train["label"]==0).astype(int).values
    cols = groups["full"]
    sc = StandardScaler()
    Xtr = sc.fit_transform(train[cols].fillna(0).values)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(Xtr, ytr)
    coefs = clf.coef_[0]
    order = np.argsort(np.abs(coefs))[::-1][:12]
    names = [cols[i] for i in order]
    vals = [coefs[i] for i in order]
    colors = [C_ORANGE if v>0 else C_BLUE for v in vals]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    y_pos = np.arange(len(names))
    ax.barh(y_pos, vals, color=colors)
    ax.set_yticks(y_pos); ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Standardized logistic-regression coefficient")
    ax.set_title("Largest coefficients, Full prefix-trained model\n(orange = increases phishing probability)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig7_coefficients_v9.svg")
    plt.close(fig)

# ============================================================
# Fig 8 — Training wall-clock cost by regime (real recompute, 1 fold)
# ============================================================
def fig8():
    import time
    severe = pd.read_pickle("severe.pkl")
    groups = json.load(open("feature_groups.json"))
    y = (severe["label"]==0).astype(int).values
    times = {}
    for name in ["url_basic", "url_engineered", "source_only", "full"]:
        X = severe[groups[name]].fillna(0).values
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
        tr, te = next(skf.split(X, y))
        sc = StandardScaler(); Xtr = sc.fit_transform(X[tr])
        t0 = time.time()
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        clf.fit(Xtr, y[tr])
        times[name] = time.time()-t0
    names = ["URL-basic", "URL-engineered", "Source-only", "Full"]
    vals = [times["url_basic"], times["url_engineered"], times["source_only"], times["full"]]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.bar(names, vals, color=[C_BLUE, C_TEAL, C_RED, C_ORANGE])
    ax.set_ylabel("Training wall-clock time (s)")
    ax.set_title("Fixed-probe training cost by feature regime\n(single fold, logistic regression)", fontsize=9.5)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig8_training_time_v9.svg")
    plt.close(fig)

# ============================================================
# Fig 9 — NEW: Cross-dataset comparison (PhiUSIIL vs Vrbancic)
# ============================================================
def fig9():
    vr = json.load(open("../results/vrbancic_metrics.json"))
    labels = ["PhiUSIIL\n(random 5-fold)", "Vrbancic\u2019 20\n(random 5-fold,\nnatural ratio)",
              "PhiUSIIL\n(1:10 severe)", "Vrbancic\u2019 20\n(1:10 severe)"]
    lexical_like = [0.9944, vr["natural_ratio_results"]["lexical"]["mcc_mean"],
                    0.9944, vr["severe_results"]["lexical"]["mcc_mean"]]
    full_like = [0.9998, vr["natural_ratio_results"]["full"]["mcc_mean"],
                 0.9998, vr["severe_results"]["full"]["mcc_mean"]]
    x = np.arange(4); w = 0.32
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.bar(x - w/2, lexical_like, w, label="Lexical / URL-basic features", color=C_BLUE)
    ax.bar(x + w/2, full_like, w, label="Full feature set", color=C_ORANGE)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("MCC"); ax.set_ylim(0, 1.05)
    ax.axhline(1.0, color="gray", linewidth=0.6, linestyle="--")
    ax.set_title("Cross-dataset comparison: PhiUSIIL ceiling does not\nreplicate on an independent phishing-URL corpus")
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    for i,(l,f) in enumerate(zip(lexical_like, full_like)):
        ax.text(i-w/2, l+0.02, f"{l:.3f}", ha="center", fontsize=7.5)
        ax.text(i+w/2, f+0.02, f"{f:.3f}", ha="center", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig9_cross_dataset_comparison_v9.svg")
    plt.close(fig)

# ============================================================
# Fig 10 — NEW: Framework / pipeline diagram
# ============================================================
def fig10():
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    ax.axis("off"); ax.set_xlim(0,10); ax.set_ylim(0,4)
    stages = [
        ("1. Conflict-aware\nURL cleaning", C_BLUE),
        ("2. Severe 1:10\nbenchmark +\nfeature regimes", C_TEAL),
        ("3. Random vs.\ndomain-disjoint\nvalidation", C_ORANGE),
        ("4. Prefix holdout +\n100 matched\ncontrols", C_RED),
        ("5. Coefficient\ndiagnostic +\ncross-dataset check", C_GRAY),
    ]
    w = 1.7; gap = 0.35; x = 0.2
    for text, color in stages:
        b = FancyBboxPatch((x, 1.3), w, 1.6, boxstyle="round,pad=0.03,rounding_size=0.08",
                            linewidth=1.2, edgecolor=color, facecolor=color+"22")
        ax.add_patch(b)
        ax.text(x+w/2, 2.1, text, ha="center", va="center", fontsize=8.3)
        if x+w+gap < 9.5:
            arr = FancyArrowPatch((x+w+0.03, 2.1), (x+w+gap-0.03, 2.1),
                                   arrowstyle="-|>", mutation_scale=12, color=C_GRAY)
            ax.add_patch(arr)
        x += w+gap
    ax.text(5.1, 0.55, "Output: reproducible benchmark-auditing protocol for phishing URL detectors\n"
                        "(cleaning log, feature-availability ablation, protocol-sensitivity report, cross-dataset generalization check)",
            ha="center", fontsize=8, style="italic")
    ax.set_title("Trustworthy security-analytics auditing framework (pipeline overview)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig10_framework_pipeline_v9.svg")
    plt.close(fig)


if __name__ == "__main__":
    fig1(); print("fig1 done")
    fig2(); print("fig2 done")
    fig3_4(); print("fig3/4 done")
    fig5(); print("fig5 done")
    fig6(); print("fig6 done")
    fig7(); print("fig7 done")
    fig8(); print("fig8 done")
    fig9(); print("fig9 done")
    fig10(); print("fig10 done")
    print("\n全部矢量图已生成到 ../figures/")
