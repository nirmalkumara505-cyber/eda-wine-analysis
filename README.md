# Exploratory Data Analysis (EDA) Project

An exploratory analysis of the UCI Wine dataset: 178 Italian wines, 13 chemical measurements, 3 grape cultivars. The goal is to find patterns, relationships and the factors that best distinguish the cultivars, and to present them as a structured report.

**Read the full report: [REPORT.md](REPORT.md)** (also available as `REPORT.pdf`).

## Questions answered

1. Is the data clean, and what do the distributions look like?
2. Which measurements are correlated, and do those relationships hold inside each cultivar?
3. Which measurements differ between cultivars, and how strongly?
4. Is there structure beyond pairs of features (PCA)?

## Methods

| Step | Technique |
|---|---|
| Data quality | missing values, duplicates, class balance |
| Univariate | summary statistics, skewness, histograms with KDE, Shapiro-Wilk normality test, IQR outliers |
| Correlation | Pearson and Spearman, heatmap, **within-cultivar correlations** to separate real relationships from group effects |
| Group differences | one-way ANOVA with Bonferroni correction, Kruskal-Wallis check, effect size (eta²) |
| Influencing factors | eta² and mutual information, compared by rank correlation |
| Multivariate | PCA (scree, scores, loadings), silhouette score |

## Headline findings

- The data is clean (no missing values, no duplicates); 21 outlier values in 17 wines were kept as genuine extremes.
- 14 of 78 feature pairs have |r| ≥ 0.5. The strongest is `total_phenols` vs `flavanoids` (r = 0.86), and it holds inside the cultivars; the second strongest, `flavanoids` vs `od280_od315` (r = 0.79), nearly vanishes within cultivars (0.02), so it is mostly a between-cultivar effect.
- All 13 features differ between cultivars after correction. The strongest separators are `flavanoids` (eta² 0.73), `proline` (0.70) and `od280_od315` (0.68). Eta² and mutual information rank features almost identically (Spearman 0.95).
- The cultivars are largely separated in the first two principal components (silhouette 0.53), which hold 55% of the variance.

## Project structure

```
.
├── eda_analysis.py      # full analysis; regenerates everything below
├── REPORT.md            # structured written report with all figures
├── REPORT.pdf           # same report as a PDF
├── requirements.txt
├── data/
│   └── wine.csv
└── outputs/
    ├── 01_...12_*.png   # 12 figures
    └── *.csv            # summary statistics, correlations, group tests, PCA variance
```

## How to run

```bash
pip install -r requirements.txt
python eda_analysis.py
```

This rewrites `data/wine.csv`, all figures and tables in `outputs/`, and `REPORT.md`. The dataset ships with scikit-learn, so nothing needs downloading.

## Tools

Python, pandas, NumPy, SciPy, scikit-learn, Matplotlib, Seaborn.
