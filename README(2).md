# WJ-Financial-Correlation-Networks

**Unified Weighted Jaccard Framework for Financial Correlation Network Analysis**

*Data-Defined Architecture, Baselines, Regimes, and Crisis Transmitter Identification in S&P 500 Constituent Stocks*

---

**Author:** Drake H. Harbert  
**Affiliation:** Inner Architecture LLC, Canton, OH 44721, United States  
**ORCID:** [0009-0007-7740-3616](https://orcid.org/0009-0007-7740-3616)  
**Contact:** Drake@innerarchitecturellc.com  
**Institution:** [github.com/innerarchitecturellc](https://github.com/innerarchitecturellc)

---

## Abstract

A single metric — the weighted Jaccard (WJ) similarity index — defines every analytical component of a financial correlation network framework: regime detection, architecture discovery, baseline construction, and stock-level vulnerability measurement. Applied to 478 individual S&P 500 constituent stocks (114,003 pairwise correlations, 2003–2025), the framework:

- Algorithmically detects four crisis episodes, including COVID-crisis onset **114 trading days before conventional dating**
- Discovers six natural correlation clusters (silhouette = 0.228) agreeing with GICS at only **ARI = 0.195**
- Identifies a four-stock crisis epicenter independently by two methods (**z = 2.64, p = 0.004**)
- Constructs a data-defined baseline from 4,053 normal-state trading days spanning 20 years
- Confirms 100% epicenter co-clustering stability (500/500 bootstrap iterations)
- Establishes that fingerprint reorganization measures structural correlation change, not return vulnerability

Zero externally imposed parameters. One metric throughout.

## Environment

| Requirement | Specification |
|-------------|---------------|
| Platform | Google Colaboratory (free tier) |
| RAM | 12 GB |
| Storage | Google Drive (mounted at `/content/drive`) |
| Language | Python 3.10+ |
| Data | Yahoo Finance (yfinance), fja05680/sp500 (MIT license) |

### Dependencies

```
numpy
pandas
scipy
scikit-learn
yfinance
matplotlib
pyarrow
```

All available in the default Colab environment. No additional installation required.

## Pipeline Execution

Run sequentially. Each pipeline caches all outputs to Google Drive; subsequent pipelines load from cache.

```
Pipeline_01_Data_Acquisition.py          ~10 min     Data download, filtering, returns
Pipeline_02_WJ_Native_Framework.py       ~45 min     Complete unified analysis
Pipeline_03_Robustness.py                ~60 min     13 robustness tests
Pipeline_04_Bulletproofing.py            ~15 min     6 reviewer vulnerability tests
```

**Total reproducibility time: ~130 minutes on free Colab.**

All random number generation uses fixed seeds (`SEED = 42`) for exact reproducibility.

---

## Pipeline 01 — Data Acquisition

Downloads and prepares the complete dataset.

- Historical S&P 500 constituent membership (point-in-time, 1996–2026)
- Daily adjusted closing prices for all 986 unique tickers via Yahoo Finance
- Quality filtering: ≥80% coverage, non-zero variance, ≤5% missing post-fill
- Daily log returns computation
- Survivorship-aware universe construction

**Output:** `sp500_returns_final.parquet` — 478 stocks × 5,785 trading days

## Pipeline 02 — WJ-Native Framework

The complete unified methodology in 10 phases:

| Phase | Analysis | Key Output |
|-------|----------|------------|
| 1 | Rolling WJ trajectory | 264 windows, 252-day rolling, 21-day step |
| 2 | WJ-native regime detection | 4 crisis episodes, COVID 114-day lead |
| 3 | WJ-native baseline construction | 4,053 normal-state days pooled across 20 years |
| 4 | WJ fingerprint clustering | K=6, silhouette=0.228 |
| 5 | Fingerprint reorganization | 1 − WJ(fp_baseline, fp_crisis) for all stocks |
| 6 | Natural threshold discovery | Gap + profile clustering → convergent 4-stock group |
| 7 | Cascade decomposition | 21 interfaces, mean τ = 0.803 |
| 8 | Persistent stock identification | 13 stocks (9 current S&P 500 members) |
| 9 | Permutation null models | Regime (5,000), stock (1,000), natural group (1,000) |
| 10 | Figures | Trajectory, top 30, distribution |

## Pipeline 03 — Robustness Suite

Thirteen independent robustness analyses:

| Test | Method | Key Result |
|------|--------|------------|
| S1 | Alternative baseline (Post-COVID) | τ = 0.714 with primary cascade |
| S2 | Sample size matching (n=232) | max ΔWJ = 0.063 |
| S3 | Forbes–Rigobon volatility adjustment | 33–46% reorganization persists |
| S4 | Window length sensitivity (126–756 days) | GFC spread = 0.159 |
| S5 | Cascade stability (full pairwise τ) | Mean τ = 0.780, 28/28 significant |
| S6 | Binary Jaccard threshold sensitivity | BJ spread = 0.593; WJ invariant |
| S7 | Signed WJ variant | ρ = 0.976, τ = 0.929 |
| S8 | Alternative clustering (K-means, spectral) | ARI = 0.564, 0.327 |
| S9 | Bootstrap cluster stability (500 iter) | 500/500 (100%) co-clustering |
| S10 | Enhanced permutations (5,000) | All p < 0.001 |
| S11 | Portfolio drawdown test | Structural risk ≠ return risk |
| S12 | Confounder regression | Reorg ~ beta + vol: R² = 0.543 |
| S13 | Imposed vs native baseline comparison | ρ = 0.652 |

## Pipeline 04 — Bulletproofing

Six tests addressing specific reviewer vulnerabilities:

| Test | Question | Result |
|------|----------|--------|
| B1 | Survivorship bias? | 8 bankruptcies, 1 crisis-era exit — minimal, conservative |
| B2 | Metric artifact? | R² = 0.654; epicenter residuals t = 5.10, p = 0.015 — NOT artifact |
| B3 | All low-baseline stocks? | 9 stocks with bl < 0.15; epicenter p = 0.008, effect = 1.000 |
| B4 | Signed WJ epicenter? | EHC rank 1, PCG rank 2; EP/CVG magnitude-dominant |
| B5 | Non-stationarity? | ρ = 0.354 overall; 3/4 epicenter in top 4 both eras |
| B6 | Economic mechanism? | EHC R² jump rank 1/478 (+0.436, 22.6×) |

---

## Key Results Summary

| Finding | Value |
|---------|-------|
| Stocks analyzed | 478 individual S&P 500 constituents |
| Pairwise correlations | 114,003 |
| Study period | January 2003 – December 2025 |
| WJ-native clusters | K = 6 (silhouette = 0.228) |
| GICS agreement | ARI = 0.195 |
| Crisis episodes detected | 4 (algorithmically) |
| COVID early warning | 114 trading days before conventional dating |
| Natural epicenter | 4 stocks (EHC, EP, CVG, PCG) |
| Epicenter significance | z = 2.64, p = 0.004 |
| Epicenter artifact test | Residuals t = 5.10, p = 0.015 |
| Bootstrap co-clustering | 500/500 (100%) |
| Cascade stability | τ = 0.803 (all significant) |
| Persistent amplifiers | 13 stocks (9 current S&P 500) |

## Directory Structure

After running all four pipelines, Google Drive contains:

```
financial_wj_fundamental/
├── data/
│   └── sp500_returns_final.parquet
├── cache/
│   ├── raw_prices.parquet
│   ├── sp500_historical_constituents.csv
│   ├── sp500_current_gics.csv
│   └── failed_tickers.json
├── results/
│   ├── wj_native_baseline/
│   │   ├── native_baseline_corr.parquet
│   │   ├── trajectory_with_states.csv
│   │   ├── detected_regimes.csv
│   │   ├── fp_reorganization_native.csv
│   │   ├── cascade_native.csv
│   │   ├── persistent_native.csv
│   │   └── null_models.csv
│   ├── wj_native_clustering/
│   │   └── wj_native_clusters.csv
│   ├── wj_native_threshold/
│   │   └── natural_group.csv
│   ├── robustness/
│   └── bulletproofing/
│       ├── B1_survivorship_categories.json
│       ├── B2_artifact_test.csv
│       ├── B3_low_baseline_control.csv
│       ├── B4_signed_rankings.csv
│       └── B6_factor_r2.csv
├── figures/
│   ├── Fig1_trajectory.png / .pdf
│   ├── Fig2_top30.png / .pdf
│   ├── Fig3_distribution.png / .pdf
│   └── FigBP1_artifact_test.png / .pdf
└── rolling_wj_trajectory.csv
```

## Methodology

See [`WJ_METHODOLOGY_FIRST_PRINCIPLES.md`](WJ_METHODOLOGY_FIRST_PRINCIPLES.md) for the foundational framework:

> **Adapt the industry to the methodology. Never adapt the methodology to the industry.**

Categories are findings, not inputs. The fundamental measurable unit is the individual stock — not ETFs, indices, or sector classifications. WJ defines detection, clustering, regime identification, baseline construction, and vulnerability measurement. Nothing imposed from outside at any step.

## Related Work

This repository is part of a cross-domain WJ research program:

| Domain | Repository | Status |
|--------|-----------|--------|
| **Finance** | This repository | Submitted |
| **Industrial** | [WJ-Correlation-Network-Health-Indicator](https://github.com/nwharbert8-ui/WJ-Correlation-Network-Health-Indicator) | Under review (RESS) |
| **Genomics** | [sigma-receptor-divergence](https://github.com/nwharbert8-ui/sigma-receptor-divergence) | Multiple manuscripts |

## License

MIT License. See [LICENSE](LICENSE).

## Citation

```bibtex
@article{harbert2026wj_finance,
  author  = {Harbert, Drake H.},
  title   = {Unified Weighted Jaccard Framework for Financial Correlation 
             Network Analysis: Data-Defined Architecture, Baselines, Regimes, 
             and Crisis Transmitter Identification in {S\&P} 500 Constituent Stocks},
  year    = {2026},
  note    = {Inner Architecture LLC. Submitted to Quantitative Finance},
  url     = {https://github.com/nwharbert8-ui/WJ-Financial-Correlation-Networks}
}
```
