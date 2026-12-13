# Exploratory Data Analysis: Chemical Profile of Italian Wines

*Dataset: UCI Wine (178 wines, 13 chemical measurements, 3 grape cultivars). Tools: Python, pandas, SciPy, scikit-learn, Matplotlib, Seaborn.*

## 1. Summary

- The data is clean: **no missing values and no duplicate rows** across 178 wines. The classes are mildly imbalanced (59 / 71 / 48 wines).
- Most features are not perfectly normal (12 of 13 fail a Shapiro-Wilk test at 5%), and 5 are noticeably skewed. 21 IQR outliers sit in 17 wines; they look like genuine extreme wines rather than errors, so none were removed.
- **14 of 78 feature pairs correlate at |r| ≥ 0.5.** The strongest is `total_phenols` with `flavanoids` (r = 0.86).
- **The cultivar explains a large share of the variation in many measurements.** The three best separators are `flavanoids` (0.73), `proline` (0.70), `od280_od315` (0.68) (eta², the share of variance explained). All 13 of 13 features differ across cultivars after Bonferroni correction.
- **PCA shows the cultivars are largely separated** in two dimensions (silhouette 0.53, moderate-to-good; Cultivar 2 touches its neighbours at the edges); the first two components hold 55% of the variance and 5 components are needed for 80%.

## 2. Objective and dataset

**Questions:** (1) What do the distributions look like and is the data clean? (2) Which measurements move together? (3) Which measurements differ between cultivars, and by how much? (4) Is there structure beyond pairs of features?

Each row is one wine from the same region of Italy; the 13 numeric columns are results of a chemical analysis, and `cultivar` records which of three grape cultivars it came from.

| Feature | Description |
|---|---|
| alcohol | Alcohol content |
| malic_acid | Malic acid |
| ash | Ash |
| alcalinity_of_ash | Alcalinity of ash |
| magnesium | Magnesium |
| total_phenols | Total phenols |
| flavanoids | Flavanoids (a type of phenol) |
| nonflavanoid_phenols | Non-flavanoid phenols |
| proanthocyanins | Proanthocyanins |
| color_intensity | Color intensity |
| hue | Hue |
| od280_od315 | OD280/OD315 ratio of diluted wines |
| proline | Proline (an amino acid) |

![Class balance](outputs/01_class_balance.png)

## 3. Data quality

- Shape: 178 rows x 13 numeric features + 1 label. Missing values: **0**. Duplicate rows: **0**.
- All features are numeric, so no type conversion was needed. No cleaning was applied.
- The three cultivars have 59, 71 and 48 wines. This is not balanced, but no class is rare.

## 4. Univariate analysis

| Feature | mean | std | min | median | max | skew | outliers |
|---|---|---|---|---|---|---|---|
| alcohol | 13.00 | 0.81 | 11.03 | 13.05 | 14.83 | -0.05 | 0 |
| malic_acid | 2.34 | 1.12 | 0.74 | 1.87 | 5.80 | 1.04 | 3 |
| ash | 2.37 | 0.27 | 1.36 | 2.36 | 3.23 | -0.18 | 3 |
| alcalinity_of_ash | 19.49 | 3.34 | 10.60 | 19.50 | 30.00 | 0.21 | 4 |
| magnesium | 99.74 | 14.28 | 70.00 | 98.00 | 162.00 | 1.10 | 4 |
| total_phenols | 2.30 | 0.63 | 0.98 | 2.35 | 3.88 | 0.09 | 0 |
| flavanoids | 2.03 | 1.00 | 0.34 | 2.13 | 5.08 | 0.03 | 0 |
| nonflavanoid_phenols | 0.36 | 0.12 | 0.13 | 0.34 | 0.66 | 0.45 | 0 |
| proanthocyanins | 1.59 | 0.57 | 0.41 | 1.56 | 3.58 | 0.52 | 2 |
| color_intensity | 5.06 | 2.32 | 1.28 | 4.69 | 13.00 | 0.87 | 4 |
| hue | 0.96 | 0.23 | 0.48 | 0.96 | 1.71 | 0.02 | 1 |
| od280_od315 | 2.61 | 0.71 | 1.27 | 2.78 | 4.00 | -0.31 | 0 |
| proline | 746.89 | 314.91 | 278.00 | 673.50 | 1680.00 | 0.77 | 0 |

(`outliers` = number of values outside 1.5 x IQR; full table with kurtosis, coefficient of variation and Shapiro-Wilk p-values in `outputs/summary_statistics.csv`.)

![Distributions](outputs/02_distributions.png)

**Scale.** Features live on very different scales (`proline` is in the hundreds to over a thousand; `hue` is below 2), so any distance-based method needs standardising first. This is also why the outlier plot uses z-scores.

**Shape.** The most skewed features are `magnesium` (+1.10), `malic_acid` (+1.04), `color_intensity` (+0.87), `proline` (+0.77), `proanthocyanins` (+0.52). Skew is mostly right-tailed, meaning a few wines have unusually high values. Only 1 feature (`alcalinity_of_ash`) is consistent with normality at the 5% level, so non-parametric checks are run alongside ANOVA later. Three features (`total_phenols`, `flavanoids`, `od280_od315`) look bimodal, a first hint that the data mixes distinct groups.

**Outliers.** The features with the most IQR outliers are `magnesium` (4), `alcalinity_of_ash` (4), `color_intensity` (4), `malic_acid` (3). Total: 21 values in 17 of 178 wines. These are plausible extreme wines, not impossible values, and the sample is small, so they were kept.

![Outliers](outputs/03_boxplots_outliers.png)

## 5. Correlation analysis

![Correlation heatmap](outputs/04_correlation_heatmap.png)

14 of 78 pairs have |r| ≥ 0.5 and 2 have |r| ≥ 0.7. The ten strongest, with the correlation recomputed inside each cultivar:

| Feature A | Feature B | r (all wines) | r (Cult. 1) | r (Cult. 2) | r (Cult. 3) |
|---|---|---|---|---|---|
| total_phenols | flavanoids | 0.86 | 0.80 | 0.77 | 0.24 |
| flavanoids | od280_od315 | 0.79 | -0.09 | 0.58 | -0.43 |
| total_phenols | od280_od315 | 0.70 | 0.05 | 0.48 | 0.20 |
| flavanoids | proanthocyanins | 0.65 | 0.55 | 0.50 | 0.41 |
| alcohol | proline | 0.64 | 0.36 | 0.04 | -0.09 |
| total_phenols | proanthocyanins | 0.61 | 0.37 | 0.38 | 0.62 |
| hue | od280_od315 | 0.57 | -0.31 | -0.05 | 0.36 |
| malic_acid | hue | -0.56 | -0.42 | -0.41 | 0.08 |
| alcohol | color_intensity | 0.55 | 0.41 | 0.27 | 0.35 |
| flavanoids | hue | 0.54 | 0.01 | -0.03 | -0.29 |

![Top correlations](outputs/05_top_correlations.png)

**Reading the table.** In 10 of these 10 pairs the average within-cultivar correlation is weaker than the overall one. When that happens, part of the overall relationship exists only because the cultivars differ from each other on both features, not because the two measurements move together inside a single cultivar. Pairs where the within-cultivar r stays high are the more trustworthy "real" relationships: `total_phenols` with `flavanoids` holds up well (average within-cultivar r = 0.60), whereas `flavanoids` with `od280_od315` drops from 0.79 overall to 0.02 within cultivars, so it is almost entirely a between-cultivar effect. 1 of the top 10 is a negative correlation.

**Multicollinearity.** Several features overlap heavily (see the top pairs). If these data were used in a linear model, such features would carry largely redundant information.

## 6. Differences between cultivars

![Boxplots by cultivar](outputs/06_boxplots_by_cultivar.png)

![Cultivar profiles](outputs/07_cultivar_profile_heatmap.png)

For every feature a one-way ANOVA (and, as a check on the normality assumption, a Kruskal-Wallis test) compares the three cultivars. The effect size eta² is the share of a feature's variance explained by cultivar membership. P-values are Bonferroni-corrected for 13 tests.

| Feature | Rank | ANOVA F | eta² | p (ANOVA, Bonferroni) | p (Kruskal-Wallis) | Mutual info | MI rank |
|---|---|---|---|---|---|---|---|
| flavanoids | 1 | 233.926 | 0.728 | <0.001 | <0.001 | 0.668 | 1 |
| proline | 2 | 207.920 | 0.704 | <0.001 | <0.001 | 0.577 | 2 |
| od280_od315 | 3 | 189.972 | 0.685 | <0.001 | <0.001 | 0.516 | 4 |
| alcohol | 4 | 135.078 | 0.607 | <0.001 | <0.001 | 0.474 | 5 |
| color_intensity | 5 | 120.664 | 0.580 | <0.001 | <0.001 | 0.548 | 3 |
| hue | 6 | 101.317 | 0.537 | <0.001 | <0.001 | 0.466 | 6 |
| total_phenols | 7 | 93.733 | 0.517 | <0.001 | <0.001 | 0.402 | 7 |
| malic_acid | 8 | 36.943 | 0.297 | <0.001 | <0.001 | 0.282 | 9 |
| alcalinity_of_ash | 9 | 35.772 | 0.290 | <0.001 | <0.001 | 0.238 | 10 |
| proanthocyanins | 10 | 30.271 | 0.257 | <0.001 | <0.001 | 0.305 | 8 |
| nonflavanoid_phenols | 11 | 27.575 | 0.240 | <0.001 | <0.001 | 0.121 | 12 |
| ash | 12 | 13.313 | 0.132 | <0.001 | <0.001 | 0.079 | 13 |
| magnesium | 13 | 12.430 | 0.124 | <0.001 | <0.001 | 0.213 | 11 |

- **13 of 13 features** differ significantly between cultivars after correction.
- The largest effects are `flavanoids` (0.73), `proline` (0.70), `od280_od315` (0.68). The weakest are `nonflavanoid_phenols` (eta² 0.24), `ash` (eta² 0.13), `magnesium` (eta² 0.12), which carry little information about the cultivar even though the difference is still statistically detectable.
- The profile heatmap shows *how* cultivars differ: each cultivar has a distinct chemical signature rather than being a single "high" or "low" group.

## 7. Multivariate structure (PCA)

After standardising, PCA compresses the 13 features into components that capture the most variance.

![PCA scree](outputs/09_pca_scree.png)

- PC1 holds **36.2%** of the variance, PC2 **19.2%**, PC3 **11.1%**; 5 components reach 80% and 8 reach 90%.
- The data is **not** well described by one or two dimensions alone, which matches the many moderate correlations seen earlier.

![PCA scatter](outputs/10_pca_scatter.png)

Even though PCA never sees the cultivar label, the cultivars form largely distinct groups in the PC1-PC2 plane (silhouette score 0.53; 1 = perfectly separated, 0 = fully overlapping). A few Cultivar 2 wines sit at the borders of the other two groups, so separation is good but not perfect. This shows the label is tied to real structure in the chemistry.

![PCA loadings](outputs/11_pca_loadings.png)

## 8. Key influencing factors

Two independent measures rank the features by how much they tell us about the cultivar: eta² (variance explained, linear/group-mean view) and mutual information (any dependence, including non-linear).

![Feature importance](outputs/08_feature_importance.png)

The two rankings agree strongly (Spearman rank correlation 0.95), so the conclusion does not hinge on the method. The most informative features are `flavanoids`, `proline`, `od280_od315`, `alcohol`.

![Pairplot](outputs/12_pairplot_top_features.png)

## 9. Conclusions

1. The dataset is clean and ready for modelling, but features need standardising and several carry overlapping information.
2. Cultivar identity is strongly reflected in the chemistry; `flavanoids` (0.73), `proline` (0.70), `od280_od315` (0.68) are the strongest single indicators.
3. Many correlations are partly produced by between-cultivar differences, so they should not be read as relationships that hold inside every cultivar.
4. A classifier on these features should do well, because the groups separate visibly even in two PCA dimensions. (This EDA does not fit a model; see the Predictive Modeling project for that.)

## 10. Limitations

- Only 178 wines from a single region: patterns may not generalise to other regions or vintages.
- Cultivar is confounded with everything else about how those wines were grown and made; this analysis describes association, not cause.
- ANOVA assumes roughly normal groups with similar variance; Kruskal-Wallis was run as a check and agrees on significance, but group sizes differ.
- Outliers were kept; removing them would change some correlations slightly.
- Units of the measurements are not documented in the source data, so only relative comparisons are made.
