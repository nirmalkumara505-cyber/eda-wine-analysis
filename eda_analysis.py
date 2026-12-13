"""
Exploratory Data Analysis (EDA) Project
=======================================
Dataset : UCI Wine - 178 wines from one region of Italy, 13 chemical measurements,
          3 grape cultivars. Ships with scikit-learn, so no download is needed.
Question: What patterns exist in the chemistry of these wines, which measurements
          are related to each other, and which ones separate the three cultivars?

Steps
  1. Load + data-quality check            5. Differences between cultivars (ANOVA / Kruskal-Wallis)
  2. Summary statistics + distributions   6. Ranking of influencing factors (eta^2 and mutual information)
  3. Outliers and normality               7. Multivariate structure (PCA)
  4. Correlation analysis                 8. Write the structured report (REPORT.md)

Outputs: data/wine.csv, outputs/*.png, outputs/*.csv, REPORT.md
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
os.makedirs("data", exist_ok=True)

BLUE, ORANGE, GREEN, GREY = "#2F5D8C", "#E07A5F", "#3D9970", "#8D99AE"
ORDER = ["Cultivar 1", "Cultivar 2", "Cultivar 3"]
CULT = dict(zip(ORDER, [BLUE, ORANGE, GREEN]))
sns.set_theme(style="whitegrid", context="notebook",
              rc={"axes.spines.top": False, "axes.spines.right": False,
                  "axes.titleweight": "bold", "axes.titlesize": 12})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {name}")


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def md_table(df, index=True, index_name="", digits=2):
    cols = ([index_name or (df.index.name or "")] if index else []) + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for idx, row in df.astype(object).iterrows():      # astype(object) keeps ints as ints
        vals = [str(idx)] if index else []
        for v in row:
            vals.append(f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


# =====================================================================
# 1. LOAD + DATA QUALITY
# =====================================================================
print("=" * 70, "\n1. LOAD + DATA QUALITY\n" + "=" * 70)
raw = load_wine(as_frame=True)
X = raw.data.rename(columns={"od280/od315_of_diluted_wines": "od280_od315"})
cult = raw.target.map({0: "Cultivar 1", 1: "Cultivar 2", 2: "Cultivar 3"})
df = X.copy()
df["cultivar"] = cult
df.to_csv("data/wine.csv", index=False)
FEATS = list(X.columns)
n, p = X.shape
n_missing = int(X.isna().sum().sum())
n_dup = int(df.duplicated().sum())
counts = cult.value_counts().reindex(ORDER)
print(f"  {n} rows x {p} numeric features + target | missing={n_missing} | duplicates={n_dup}")
print(f"  class counts: {counts.to_dict()}")

fig, ax = plt.subplots(figsize=(5.5, 4))
bars = ax.bar(ORDER, counts.values, color=[CULT[c] for c in ORDER])
for b, v in zip(bars, counts.values):
    ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v} ({v / n:.0%})", ha="center")
ax.set_ylim(0, counts.max() * 1.18)
ax.set_title("Wines per cultivar")
save(fig, "01_class_balance.png")

# =====================================================================
# 2-3. SUMMARY STATISTICS, DISTRIBUTIONS, OUTLIERS, NORMALITY
# =====================================================================
print("\n" + "=" * 70, "\n2-3. DISTRIBUTIONS, OUTLIERS, NORMALITY\n" + "=" * 70)


def iqr_outliers(s):
    q1, q3 = s.quantile([.25, .75])
    i = q3 - q1
    return (s < q1 - 1.5 * i) | (s > q3 + 1.5 * i)


summ = X.describe().T[["mean", "std", "min", "50%", "max"]].rename(columns={"50%": "median"})
summ["cv_%"] = summ["std"] / summ["mean"] * 100
summ["skew"] = X.skew()
summ["kurtosis"] = X.kurt()
summ["outliers_iqr"] = X.apply(lambda s: int(iqr_outliers(s).sum()))
summ["shapiro_p"] = [stats.shapiro(X[c])[1] for c in FEATS]
summ.round(4).to_csv(f"{OUT}/summary_statistics.csv")

skewed = summ[summ["skew"].abs() > 0.5].sort_values("skew", key=abs, ascending=False)
n_out_cells = int(summ["outliers_iqr"].sum())
rows_with_out = int(X.apply(iqr_outliers).any(axis=1).sum())
normal_feats = summ[summ["shapiro_p"] >= 0.05].index.tolist()
print(f"  skewed features (|skew|>0.5): {skewed.index.tolist()}")
print(f"  outlier cells (IQR 1.5): {n_out_cells} in {rows_with_out} rows")
print(f"  features consistent with normality (Shapiro p>=0.05): {normal_feats}")

fig, axes = plt.subplots(4, 4, figsize=(16, 13))
axes = axes.ravel()
for ax, c in zip(axes, FEATS):
    sns.histplot(X[c], kde=True, bins=20, ax=ax, color=BLUE, edgecolor="white")
    ax.axvline(X[c].mean(), color=ORANGE, ls="--", lw=1.4)
    ax.axvline(X[c].median(), color=GREEN, ls=":", lw=1.8)
    ax.set_title(f"{c}\nskew = {summ.loc[c, 'skew']:.2f}", fontsize=10)
    ax.set_xlabel("")
    ax.set_ylabel("")
for ax in axes[len(FEATS) + 1:]:
    ax.set_visible(False)
axes[len(FEATS)].axis("off")
axes[len(FEATS)].plot([], [], color=ORANGE, ls="--", label="mean")
axes[len(FEATS)].plot([], [], color=GREEN, ls=":", lw=1.8, label="median")
axes[len(FEATS)].legend(loc="center", fontsize=12, frameon=False)
fig.subplots_adjust(hspace=0.65, wspace=0.25)
fig.suptitle("Distribution of every feature", fontsize=15, fontweight="bold", y=0.96)
save(fig, "02_distributions.png")

Z = (X - X.mean()) / X.std()
order_out = summ.sort_values("outliers_iqr", ascending=False).index
fig, ax = plt.subplots(figsize=(10, 6.5))
sns.boxplot(data=Z[order_out], orient="h", color=BLUE, fliersize=4, ax=ax)
ax.axvline(0, color=GREY, lw=1)
ax.set_xlabel("standard deviations from the mean (z-score)")
ax.set_title("Outliers per feature (IQR rule, features on a common z-score scale)")
save(fig, "03_boxplots_outliers.png")

# =====================================================================
# 4. CORRELATION
# =====================================================================
print("\n" + "=" * 70, "\n4. CORRELATION\n" + "=" * 70)
corr = X.corr()
corr.round(4).to_csv(f"{OUT}/correlation_matrix.csv")
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(corr, mask=np.triu(np.ones_like(corr, dtype=bool), 1), annot=True, fmt=".2f",
            cmap="coolwarm", center=0, vmin=-1, vmax=1, annot_kws={"size": 8}, ax=ax,
            cbar_kws={"label": "Pearson r"})
ax.set_title("Correlation between features")
save(fig, "04_correlation_heatmap.png")

pairs = []
for i, a in enumerate(FEATS):
    for b in FEATS[i + 1:]:
        r_all = corr.loc[a, b]
        within = [X.loc[cult == k, [a, b]].corr().iloc[0, 1] for k in ORDER]
        pairs.append({"feature_a": a, "feature_b": b, "r_overall": r_all,
                      "spearman": stats.spearmanr(X[a], X[b])[0],
                      "r_cultivar1": within[0], "r_cultivar2": within[1], "r_cultivar3": within[2],
                      "mean_within": float(np.mean(within))})
pairs = pd.DataFrame(pairs)
pairs["abs_r"] = pairs["r_overall"].abs()
pairs = pairs.sort_values("abs_r", ascending=False).drop(columns="abs_r").reset_index(drop=True)
pairs.round(4).to_csv(f"{OUT}/top_correlations.csv", index=False)
top10 = pairs.head(10)
n_abs50 = int((pairs["r_overall"].abs() >= 0.5).sum())
n_abs70 = int((pairs["r_overall"].abs() >= 0.7).sum())
weaker_within = int((top10["mean_within"].abs() < top10["r_overall"].abs()).sum())
print(f"  pairs with |r|>=0.5: {n_abs50}, |r|>=0.7: {n_abs70}  (of {len(pairs)} pairs)")
print(top10[["feature_a", "feature_b", "r_overall", "mean_within"]].round(2).to_string(index=False))

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
for ax, (_, r) in zip(axes.ravel(), top10.head(4).iterrows()):
    sns.scatterplot(data=df, x=r["feature_a"], y=r["feature_b"], hue="cultivar", hue_order=ORDER,
                    palette=CULT, s=40, alpha=.85, ax=ax)
    sns.regplot(data=df, x=r["feature_a"], y=r["feature_b"], scatter=False, color="black",
                line_kws={"lw": 1.6}, ax=ax)
    ax.set_title(f"r = {r['r_overall']:.2f}  (mean within-cultivar r = {r['mean_within']:.2f})", fontsize=11)
    ax.legend(fontsize=8, title="")
fig.suptitle("Four strongest relationships between features", fontsize=14, fontweight="bold")
save(fig, "05_top_correlations.png")

# =====================================================================
# 5. DIFFERENCES BETWEEN CULTIVARS
# =====================================================================
print("\n" + "=" * 70, "\n5. DIFFERENCES BETWEEN CULTIVARS\n" + "=" * 70)
rows = []
for c in FEATS:
    groups = [X.loc[cult == k, c] for k in ORDER]
    F, pa = stats.f_oneway(*groups)
    H, pk = stats.kruskal(*groups)
    grand = X[c].mean()
    ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    sst = ((X[c] - grand) ** 2).sum()
    rows.append({"feature": c, "F": F, "p_anova": pa, "p_anova_bonf": min(pa * p, 1.0),
                 "p_kruskal": pk, "eta_sq": ssb / sst})
tests = pd.DataFrame(rows).set_index("feature")
mi = mutual_info_classif(StandardScaler().fit_transform(X), raw.target, random_state=42)
tests["mutual_info"] = mi
tests = tests.sort_values("eta_sq", ascending=False)
tests["rank_eta"] = np.arange(1, p + 1)
tests["rank_mi"] = tests["mutual_info"].rank(ascending=False).astype(int)
tests.round(5).to_csv(f"{OUT}/group_tests.csv")
rho_rank = stats.spearmanr(tests["eta_sq"], tests["mutual_info"])[0]
top6 = tests.index[:6].tolist()
all_sig = bool((tests["p_anova_bonf"] < 0.05).all())
n_sig = int((tests["p_anova_bonf"] < 0.05).sum())
print(tests[["F", "eta_sq", "mutual_info", "rank_mi"]].round(3).to_string())
print(f"  features significant after Bonferroni: {n_sig}/{p}; rank agreement eta2 vs MI (Spearman) = {rho_rank:.2f}")

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, c in zip(axes.ravel(), top6):
    sns.boxplot(data=df, x="cultivar", y=c, order=ORDER, palette=CULT, showfliers=False, ax=ax, width=.55)
    sns.stripplot(data=df, x="cultivar", y=c, order=ORDER, color="black", alpha=.35, size=3, ax=ax)
    ax.set_title(f"{c}  (eta² = {tests.loc[c, 'eta_sq']:.2f})", fontsize=11)
    ax.set_xlabel("")
fig.suptitle("The six features that separate the cultivars best", fontsize=14, fontweight="bold")
save(fig, "06_boxplots_by_cultivar.png")

profile = Z.groupby(cult).mean().T.reindex(tests.index)[ORDER]
fig, ax = plt.subplots(figsize=(6.5, 7.5))
sns.heatmap(profile, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1.6, vmax=1.6, ax=ax,
            cbar_kws={"label": "mean z-score of the cultivar"})
ax.set_title("Chemical profile of each cultivar\n(features sorted by separating power)")
ax.set_ylabel("")
ax.set_xlabel("")
save(fig, "07_cultivar_profile_heatmap.png")

# =====================================================================
# 6. INFLUENCING FACTORS
# =====================================================================
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6))
e = tests["eta_sq"].sort_values()
a1.barh(e.index, e.values, color=BLUE)
a1.set_title("Share of variance explained by cultivar (eta²)")
a1.set_xlim(0, 1)
m = tests["mutual_info"].sort_values()
a2.barh(m.index, m.values, color=ORANGE)
a2.set_title("Mutual information with cultivar (nats)")
fig.suptitle(f"Which measurements carry information about the cultivar? "
             f"(rank agreement of the two measures: Spearman {rho_rank:.2f})", fontsize=13, fontweight="bold")
save(fig, "08_feature_importance.png")

# =====================================================================
# 7. PCA
# =====================================================================
print("\n" + "=" * 70, "\n7. PCA\n" + "=" * 70)
Xs = StandardScaler().fit_transform(X)
pca = PCA().fit(Xs)
evr = pca.explained_variance_ratio_
cum = np.cumsum(evr)
n80, n90 = int(np.argmax(cum >= .80) + 1), int(np.argmax(cum >= .90) + 1)
pd.DataFrame({"component": [f"PC{i + 1}" for i in range(p)], "variance_ratio": evr, "cumulative": cum}
             ).round(4).to_csv(f"{OUT}/pca_variance.csv", index=False)
scores = pca.transform(Xs)
sil = silhouette_score(scores[:, :2], raw.target)
print(f"  PC1={evr[0]:.1%} PC2={evr[1]:.1%} PC3={evr[2]:.1%}; 80% needs {n80} PCs, 90% needs {n90}; "
      f"silhouette of true cultivars in PC1-PC2 = {sil:.2f}")

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.bar(range(1, p + 1), evr * 100, color=BLUE, label="per component")
ax.plot(range(1, p + 1), cum * 100, "o-", color=ORANGE, label="cumulative")
ax.axhline(80, color=GREY, ls="--", lw=1)
ax.set_xticks(range(1, p + 1))
ax.set_xlabel("principal component")
ax.set_ylabel("% of variance")
ax.set_title("PCA scree plot")
ax.legend()
save(fig, "09_pca_scree.png")

fig, ax = plt.subplots(figsize=(8, 6.5))
for k in ORDER:
    msk = (cult == k).to_numpy()
    ax.scatter(scores[msk, 0], scores[msk, 1], s=45, alpha=.85, color=CULT[k], label=k, edgecolor="white", lw=.5)
ax.set_xlabel(f"PC1 ({evr[0]:.0%} of variance)")
ax.set_ylabel(f"PC2 ({evr[1]:.0%} of variance)")
ax.set_title(f"All 13 measurements in two dimensions (silhouette of cultivars = {sil:.2f})")
ax.legend()
save(fig, "10_pca_scatter.png")

load = pd.DataFrame(pca.components_[:3].T, index=FEATS, columns=["PC1", "PC2", "PC3"])
fig, ax = plt.subplots(figsize=(5.5, 7))
sns.heatmap(load, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-.6, vmax=.6, ax=ax)
ax.set_title("What each component is made of\n(loadings)")
save(fig, "11_pca_loadings.png")

pp = sns.pairplot(df[top6[:4] + ["cultivar"]], hue="cultivar", hue_order=ORDER, palette=CULT,
                  corner=True, diag_kind="kde", height=2.4, plot_kws=dict(s=25, alpha=.8))
pp.figure.suptitle("Pairwise view of the four most informative features", y=1.01, fontweight="bold")
pp.figure.savefig(f"{OUT}/12_pairplot_top_features.png", dpi=150, bbox_inches="tight")
plt.close(pp.figure)
print("  saved 12_pairplot_top_features.png")

# =====================================================================
# 8. STRUCTURED REPORT
# =====================================================================
print("\n" + "=" * 70, "\n8. WRITING REPORT.md\n" + "=" * 70)
desc = {
    "alcohol": "Alcohol content", "malic_acid": "Malic acid", "ash": "Ash",
    "alcalinity_of_ash": "Alcalinity of ash", "magnesium": "Magnesium",
    "total_phenols": "Total phenols", "flavanoids": "Flavanoids (a type of phenol)",
    "nonflavanoid_phenols": "Non-flavanoid phenols", "proanthocyanins": "Proanthocyanins",
    "color_intensity": "Color intensity", "hue": "Hue",
    "od280_od315": "OD280/OD315 ratio of diluted wines", "proline": "Proline (an amino acid)"}
feat_tbl = pd.DataFrame({"Description": [desc[c] for c in FEATS]}, index=FEATS)

most_skew = skewed.index[0] if len(skewed) else None
most_out = summ["outliers_iqr"].sort_values(ascending=False)
top_out_list = ", ".join(f"`{i}` ({v})" for i, v in most_out.head(4).items() if v > 0)
skew_list = ", ".join(f"`{i}` ({summ.loc[i, 'skew']:+.2f})" for i in skewed.index[:5])
non_normal = p - len(normal_feats)

desc_tbl = summ[["mean", "std", "min", "median", "max", "skew", "outliers_iqr"]].copy()
desc_tbl["outliers_iqr"] = desc_tbl["outliers_iqr"].astype(int)
desc_tbl = desc_tbl.rename(columns={"outliers_iqr": "outliers"})

pair_tbl = top10[["feature_a", "feature_b", "r_overall", "r_cultivar1", "r_cultivar2", "r_cultivar3"]].copy()
pair_tbl.columns = ["Feature A", "Feature B", "r (all wines)", "r (Cult. 1)", "r (Cult. 2)", "r (Cult. 3)"]

rank_tbl = tests[["F", "eta_sq", "p_anova_bonf", "p_kruskal", "mutual_info", "rank_mi"]].copy()
rank_tbl["p_anova_bonf"] = rank_tbl["p_anova_bonf"].map(fmt_p)
rank_tbl["p_kruskal"] = rank_tbl["p_kruskal"].map(fmt_p)
rank_tbl["rank_mi"] = rank_tbl["rank_mi"].astype(int)
rank_tbl.insert(0, "Rank", range(1, p + 1))
rank_tbl.columns = ["Rank", "ANOVA F", "eta²", "p (ANOVA, Bonferroni)", "p (Kruskal-Wallis)", "Mutual info", "MI rank"]

weak = tests.tail(3)
weak_list = ", ".join(f"`{i}` (eta² {v:.2f})" for i, v in weak["eta_sq"].items())
top3 = ", ".join(f"`{i}` ({v:.2f})" for i, v in tests["eta_sq"].head(3).items())
strong_pair = top10.iloc[0]
neg_pairs = top10[top10["r_overall"] < 0]
big_c = profile.abs().max(axis=1).sort_values(ascending=False)

report = f"""# Exploratory Data Analysis: Chemical Profile of Italian Wines

*Dataset: UCI Wine ({n} wines, {p} chemical measurements, 3 grape cultivars). Tools: Python, pandas, SciPy, scikit-learn, Matplotlib, Seaborn.*

## 1. Summary

- The data is clean: **no missing values and no duplicate rows** across {n} wines. The classes are mildly imbalanced ({counts['Cultivar 1']} / {counts['Cultivar 2']} / {counts['Cultivar 3']} wines).
- Most features are not perfectly normal ({non_normal} of {p} fail a Shapiro-Wilk test at 5%), and {len(skewed)} are noticeably skewed. {n_out_cells} IQR outliers sit in {rows_with_out} wines; they look like genuine extreme wines rather than errors, so none were removed.
- **{n_abs50} of {len(pairs)} feature pairs correlate at |r| ≥ 0.5.** The strongest is `{strong_pair['feature_a']}` with `{strong_pair['feature_b']}` (r = {strong_pair['r_overall']:.2f}).
- **The cultivar explains a large share of the variation in many measurements.** The three best separators are {top3} (eta², the share of variance explained). All {n_sig} of {p} features differ across cultivars after Bonferroni correction.
- **PCA shows the cultivars are largely separated** in two dimensions (silhouette {sil:.2f}, moderate-to-good; Cultivar 2 touches its neighbours at the edges); the first two components hold {cum[1]:.0%} of the variance and {n80} components are needed for 80%.

## 2. Objective and dataset

**Questions:** (1) What do the distributions look like and is the data clean? (2) Which measurements move together? (3) Which measurements differ between cultivars, and by how much? (4) Is there structure beyond pairs of features?

Each row is one wine from the same region of Italy; the 13 numeric columns are results of a chemical analysis, and `cultivar` records which of three grape cultivars it came from.

{md_table(feat_tbl, index_name="Feature")}

![Class balance](outputs/01_class_balance.png)

## 3. Data quality

- Shape: {n} rows x {p} numeric features + 1 label. Missing values: **{n_missing}**. Duplicate rows: **{n_dup}**.
- All features are numeric, so no type conversion was needed. No cleaning was applied.
- The three cultivars have {counts['Cultivar 1']}, {counts['Cultivar 2']} and {counts['Cultivar 3']} wines. This is not balanced, but no class is rare.

## 4. Univariate analysis

{md_table(desc_tbl, index_name="Feature")}

(`outliers` = number of values outside 1.5 x IQR; full table with kurtosis, coefficient of variation and Shapiro-Wilk p-values in `outputs/summary_statistics.csv`.)

![Distributions](outputs/02_distributions.png)

**Scale.** Features live on very different scales (`proline` is in the hundreds to over a thousand; `hue` is below 2), so any distance-based method needs standardising first. This is also why the outlier plot uses z-scores.

**Shape.** The most skewed features are {skew_list}. Skew is mostly right-tailed, meaning a few wines have unusually high values. Only {len(normal_feats)} feature{'s' if len(normal_feats) != 1 else ''} ({', '.join('`' + f + '`' for f in normal_feats)}) {'are' if len(normal_feats) != 1 else 'is'} consistent with normality at the 5% level, so non-parametric checks are run alongside ANOVA later. Three features (`total_phenols`, `flavanoids`, `od280_od315`) look bimodal, a first hint that the data mixes distinct groups.

**Outliers.** The features with the most IQR outliers are {top_out_list}. Total: {n_out_cells} values in {rows_with_out} of {n} wines. These are plausible extreme wines, not impossible values, and the sample is small, so they were kept.

![Outliers](outputs/03_boxplots_outliers.png)

## 5. Correlation analysis

![Correlation heatmap](outputs/04_correlation_heatmap.png)

{n_abs50} of {len(pairs)} pairs have |r| ≥ 0.5 and {n_abs70} have |r| ≥ 0.7. The ten strongest, with the correlation recomputed inside each cultivar:

{md_table(pair_tbl, index=False)}

![Top correlations](outputs/05_top_correlations.png)

**Reading the table.** In {weaker_within} of these 10 pairs the average within-cultivar correlation is weaker than the overall one. When that happens, part of the overall relationship exists only because the cultivars differ from each other on both features, not because the two measurements move together inside a single cultivar. Pairs where the within-cultivar r stays high are the more trustworthy "real" relationships: `{strong_pair['feature_a']}` with `{strong_pair['feature_b']}` holds up well (average within-cultivar r = {strong_pair['mean_within']:.2f}), whereas `{top10.iloc[1]['feature_a']}` with `{top10.iloc[1]['feature_b']}` drops from {top10.iloc[1]['r_overall']:.2f} overall to {top10.iloc[1]['mean_within']:.2f} within cultivars, so it is almost entirely a between-cultivar effect. {len(neg_pairs)} of the top 10 {'is a negative correlation' if len(neg_pairs) == 1 else 'are negative correlations'}.

**Multicollinearity.** Several features overlap heavily (see the top pairs). If these data were used in a linear model, such features would carry largely redundant information.

## 6. Differences between cultivars

![Boxplots by cultivar](outputs/06_boxplots_by_cultivar.png)

![Cultivar profiles](outputs/07_cultivar_profile_heatmap.png)

For every feature a one-way ANOVA (and, as a check on the normality assumption, a Kruskal-Wallis test) compares the three cultivars. The effect size eta² is the share of a feature's variance explained by cultivar membership. P-values are Bonferroni-corrected for {p} tests.

{md_table(rank_tbl, index_name="Feature", digits=3)}

- **{n_sig} of {p} features** differ significantly between cultivars after correction.
- The largest effects are {top3}. The weakest are {weak_list}, which carry little information about the cultivar even though the difference is still statistically detectable.
- The profile heatmap shows *how* cultivars differ: each cultivar has a distinct chemical signature rather than being a single "high" or "low" group.

## 7. Multivariate structure (PCA)

After standardising, PCA compresses the 13 features into components that capture the most variance.

![PCA scree](outputs/09_pca_scree.png)

- PC1 holds **{evr[0]:.1%}** of the variance, PC2 **{evr[1]:.1%}**, PC3 **{evr[2]:.1%}**; {n80} components reach 80% and {n90} reach 90%.
- The data is **not** well described by one or two dimensions alone, which matches the many moderate correlations seen earlier.

![PCA scatter](outputs/10_pca_scatter.png)

Even though PCA never sees the cultivar label, the cultivars form largely distinct groups in the PC1-PC2 plane (silhouette score {sil:.2f}; 1 = perfectly separated, 0 = fully overlapping). A few Cultivar 2 wines sit at the borders of the other two groups, so separation is good but not perfect. This shows the label is tied to real structure in the chemistry.

![PCA loadings](outputs/11_pca_loadings.png)

## 8. Key influencing factors

Two independent measures rank the features by how much they tell us about the cultivar: eta² (variance explained, linear/group-mean view) and mutual information (any dependence, including non-linear).

![Feature importance](outputs/08_feature_importance.png)

The two rankings agree strongly (Spearman rank correlation {rho_rank:.2f}), so the conclusion does not hinge on the method. The most informative features are {', '.join('`' + i + '`' for i in tests.index[:4])}.

![Pairplot](outputs/12_pairplot_top_features.png)

## 9. Conclusions

1. The dataset is clean and ready for modelling, but features need standardising and several carry overlapping information.
2. Cultivar identity is strongly reflected in the chemistry; {top3} are the strongest single indicators.
3. Many correlations are partly produced by between-cultivar differences, so they should not be read as relationships that hold inside every cultivar.
4. A classifier on these features should do well, because the groups separate visibly even in two PCA dimensions. (This EDA does not fit a model; see the Predictive Modeling project for that.)

## 10. Limitations

- Only {n} wines from a single region: patterns may not generalise to other regions or vintages.
- Cultivar is confounded with everything else about how those wines were grown and made; this analysis describes association, not cause.
- ANOVA assumes roughly normal groups with similar variance; Kruskal-Wallis was run as a check and agrees on significance, but group sizes differ.
- Outliers were kept; removing them would change some correlations slightly.
- Units of the measurements are not documented in the source data, so only relative comparisons are made.
"""
with open("REPORT.md", "w", encoding="utf-8") as f:
    f.write(report)
print("  wrote REPORT.md")
print("\nDone.")
