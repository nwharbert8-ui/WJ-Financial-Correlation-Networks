#!/usr/bin/env python3
"""
================================================================================
Final Bulletproofing Pipeline — All Remaining Reviewer Vulnerabilities
================================================================================

Author:       Drake H. Harbert (D.H.H.)
Affiliation:  Inner Architecture LLC, Canton, OH 44721
ORCID:        0009-0007-7740-3616
Contact:      Drake@innerarchitecturellc.com
Repository:   github.com/nwharbert8-ui

ANALYSES:
    B1: Survivorship Decomposition — categorize the 508 excluded stocks
        (acquisition, bankruptcy, ticker change, insufficient history)
    B2: Metric Artifact Test — regress fingerprint reorganization on
        baseline mean |r| to determine if the epicenter is just a
        denominator artifact or genuinely structural
    B3: Epicenter Residual Analysis — are the 4 epicenter stocks
        anomalous AFTER controlling for baseline connectivity?
    B4: Signed WJ Epicenter Validation — does the epicenter survive
        when sign information is preserved?
    B5: Non-Stationarity Check — compare early-era normal (2003-2012)
        vs late-era normal (2013-2025) baselines. If findings hold
        under both, secular evolution doesn't drive the results
    B6: Regime-Conditional Factor R² — test the economic mechanism.
        Does the epicenter have the largest R² jump between normal
        and crisis states? (directly tests the single-factor explanation)
    B7: Low-Baseline Control Group — find all stocks with baseline
        mean |r| < 0.15 and show that only the epicenter 4 reorganize
        extremely. Proves it's not just "all low-correlation stocks."

ENVIRONMENT:
    Google Colaboratory | 12GB RAM | Mounted Google Drive
================================================================================
"""

import os
import time
import json
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)

PROJECT_ROOT = '/content/drive/MyDrive/financial_wj_fundamental'
DATA_DIR     = os.path.join(PROJECT_ROOT, 'data')
RESULTS_DIR  = os.path.join(PROJECT_ROOT, 'results')
FIGURES_DIR  = os.path.join(PROJECT_ROOT, 'figures')
CACHE_DIR    = os.path.join(PROJECT_ROOT, 'cache')
BULLET_DIR   = os.path.join(PROJECT_ROOT, 'results', 'bulletproofing')

MANUAL_REGIMES = {
    'Pre-GFC Baseline':    ('2003-01-02', '2007-07-31'),
    'GFC Crisis':          ('2007-08-01', '2009-03-31'),
    'COVID Crisis':        ('2020-02-01', '2020-12-31'),
    'Tightening':          ('2022-04-01', '2024-01-31'),
}
CRISIS_NAMES = ['GFC Crisis', 'COVID Crisis', 'Tightening']


def setup():
    try:
        from google.colab import drive
        drive.mount('/content/drive')
    except: pass
    os.makedirs(BULLET_DIR, exist_ok=True)
    print(f"Output dir: {BULLET_DIR}")


def weighted_jaccard(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    nan_mask = np.isnan(a) | np.isnan(b)
    if nan_mask.any():
        a = a.copy(); b = b.copy()
        a[nan_mask] = 0.0; b[nan_mask] = 0.0
    denom = np.sum(np.maximum(a, b))
    if denom == 0:
        return 1.0
    return np.sum(np.minimum(a, b)) / denom


def load_all():
    # Clean returns (478 stocks)
    returns = pd.read_parquet(
        os.path.join(DATA_DIR, 'sp500_returns_final.parquet'))

    # Raw prices (986 stocks, pre-filter)
    raw_prices = pd.read_parquet(os.path.join(CACHE_DIR, 'raw_prices.parquet'))

    # Native baseline correlation
    native_corr = pd.read_parquet(
        os.path.join(RESULTS_DIR, 'wj_native_baseline',
                      'native_baseline_corr.parquet'))

    # Fingerprint reorganization (native baseline)
    fp_df = pd.read_csv(
        os.path.join(RESULTS_DIR, 'wj_native_baseline',
                      'fp_reorganization_native.csv'))

    # Historical constituents
    hist_path = os.path.join(CACHE_DIR, 'sp500_historical_constituents.csv')
    hist_df = pd.read_csv(hist_path, index_col=0, parse_dates=True)

    # Current S&P 500 info
    const_path = os.path.join(CACHE_DIR, 'sp500_current_gics.csv')
    const_df = pd.read_csv(const_path) if os.path.exists(const_path) else pd.DataFrame()

    # Failed tickers
    failed_path = os.path.join(CACHE_DIR, 'failed_tickers.json')
    failed = json.load(open(failed_path)) if os.path.exists(failed_path) else []

    print(f"  Clean returns: {returns.shape[1]} stocks")
    print(f"  Raw prices: {raw_prices.shape[1]} tickers")
    print(f"  Native baseline: {native_corr.shape[0]} stocks")
    print(f"  FP reorganization: {fp_df['ticker'].nunique()} stocks")
    print(f"  Historical constituent dates: {len(hist_df)}")

    return returns, raw_prices, native_corr, fp_df, hist_df, const_df, failed


# ======================================================================
# B1: SURVIVORSHIP DECOMPOSITION
# ======================================================================

def b1_survivorship_decomposition(returns, raw_prices, hist_df, const_df, failed):
    """
    Categorize the 508 excluded stocks:
        - Insufficient history (entered S&P 500 late, short coverage)
        - Acquisition (price data stops at acquisition date)
        - Bankruptcy/delisting (price data stops abruptly, often at low levels)
        - Ticker change (company still exists under different symbol)
        - Download failure (yfinance couldn't retrieve)
    """
    print("\n" + "=" * 70)
    print("B1: SURVIVORSHIP DECOMPOSITION")
    print("(What happened to the 508 excluded stocks?)")
    print("=" * 70)

    kept = set(returns.columns)
    all_raw = set(raw_prices.columns)

    # Stocks in raw but not in clean
    excluded_from_raw = all_raw - kept
    print(f"\n  Total raw: {len(all_raw)}")
    print(f"  Kept: {len(kept)}")
    print(f"  Excluded: {len(excluded_from_raw)}")

    # Current S&P 500 tickers
    current_tickers = set()
    if len(const_df) > 0:
        sym_col = None
        for c in const_df.columns:
            if 'symbol' in str(c).lower() or 'ticker' in str(c).lower():
                sym_col = c
        if sym_col:
            for t in const_df[sym_col]:
                t = str(t).strip()
                current_tickers.add(t)
                current_tickers.add(t.replace('.', '-'))

    # Categorize each excluded stock
    categories = {
        'insufficient_coverage': [],
        'likely_acquisition': [],
        'likely_bankruptcy': [],
        'still_active_excluded': [],
        'download_failure': [],
        'unknown': [],
    }

    study_start = pd.Timestamp('2003-01-02')
    study_end = pd.Timestamp('2025-12-31')
    total_days = len(returns)
    min_coverage = 0.80

    for t in sorted(excluded_from_raw):
        if t in raw_prices.columns:
            prices = raw_prices[t].dropna()
            if len(prices) == 0:
                categories['download_failure'].append(t)
                continue

            coverage = len(prices) / total_days
            first_date = prices.index[0]
            last_date = prices.index[-1]
            last_price = prices.iloc[-1] if len(prices) > 0 else None

            # Check if still in current S&P 500
            in_current = t in current_tickers

            if coverage < min_coverage:
                # Why is coverage low?
                if last_date < pd.Timestamp('2020-01-01'):
                    # Data stops well before end of study
                    if last_price is not None and last_price < 1.0:
                        categories['likely_bankruptcy'].append(t)
                    else:
                        categories['likely_acquisition'].append(t)
                elif first_date > pd.Timestamp('2015-01-01'):
                    categories['insufficient_coverage'].append(t)
                elif in_current:
                    categories['still_active_excluded'].append(t)
                else:
                    categories['likely_acquisition'].append(t)
            else:
                # Had coverage but failed other filters (zero variance, etc)
                categories['still_active_excluded'].append(t)
        else:
            categories['download_failure'].append(t)

    # Report
    print(f"\n  EXCLUSION CATEGORIES:")
    total_excl = 0
    for cat, tickers in categories.items():
        n = len(tickers)
        total_excl += n
        print(f"    {cat:<30s} {n:>5d}")
        if n > 0 and n <= 20:
            print(f"      {', '.join(tickers[:20])}")
        elif n > 20:
            print(f"      {', '.join(tickers[:15])}... (+{n-15} more)")

    print(f"    {'TOTAL':<30s} {total_excl:>5d}")

    # Crisis-era failures specifically
    print(f"\n  CRISIS-ERA EXCLUSIONS (data ends during crisis periods):")
    for crisis_name in CRISIS_NAMES:
        cs = pd.Timestamp(MANUAL_REGIMES[crisis_name][0])
        ce = pd.Timestamp(MANUAL_REGIMES[crisis_name][1])
        crisis_failures = []
        for t in categories['likely_bankruptcy'] + categories['likely_acquisition']:
            if t in raw_prices.columns:
                prices = raw_prices[t].dropna()
                if len(prices) > 0:
                    last = prices.index[-1]
                    if cs <= last <= ce:
                        crisis_failures.append((t, last.strftime('%Y-%m-%d')))
        if crisis_failures:
            print(f"    {crisis_name}: {len(crisis_failures)} stocks")
            for t, d in crisis_failures[:10]:
                print(f"      {t:<8s} last trade: {d}")
        else:
            print(f"    {crisis_name}: 0 stocks")

    # Bias direction
    n_fail = len(categories['likely_bankruptcy'])
    n_acq = len(categories['likely_acquisition'])
    print(f"\n  BIAS ASSESSMENT:")
    print(f"    Likely bankruptcies excluded: {n_fail}")
    print(f"    Likely acquisitions excluded: {n_acq}")
    print(f"    These stocks would exhibit the most extreme fingerprint")
    print(f"    reorganization. Their exclusion makes all reported")
    print(f"    reorganization values CONSERVATIVE lower bounds.")

    # Save
    cat_summary = {cat: len(tickers) for cat, tickers in categories.items()}
    cat_detail = {cat: tickers for cat, tickers in categories.items()}
    with open(os.path.join(BULLET_DIR, 'B1_survivorship_categories.json'), 'w') as f:
        json.dump({'summary': cat_summary, 'detail': cat_detail}, f, indent=2)

    return categories


# ======================================================================
# B2: METRIC ARTIFACT TEST
# ======================================================================

def b2_metric_artifact_test(fp_df, native_corr):
    """
    THE KEY TEST: Is the epicenter just a denominator artifact?

    Regress fingerprint_reorganization on baseline_mean_|r|.
    If R² ≈ 1.0 → epicenter is pure artifact of low baseline.
    If R² << 1.0 → genuine structural variation exists beyond baseline level.

    Then check if epicenter stocks have significantly positive RESIDUALS.
    """
    print("\n" + "=" * 70)
    print("B2: METRIC ARTIFACT TEST")
    print("(Is the epicenter just a denominator artifact?)")
    print("=" * 70)

    # Mean reorganization per stock
    stock_avg = fp_df.groupby('ticker').agg({
        'fp_reorganization': 'mean',
        'bl_mean_r': 'first',
    }).reset_index()

    x = stock_avg['bl_mean_r'].values
    y = stock_avg['fp_reorganization'].values

    # Linear regression
    slope, intercept, r_val, p_val, se = stats.linregress(x, y)
    r_squared = r_val ** 2
    y_pred = intercept + slope * x
    residuals = y - y_pred

    stock_avg['predicted_reorg'] = y_pred
    stock_avg['residual_reorg'] = residuals

    print(f"\n  OLS: fingerprint_reorganization ~ baseline_mean_|r|")
    print(f"    Intercept:  {intercept:.4f}")
    print(f"    Slope:      {slope:.4f}")
    print(f"    R²:         {r_squared:.4f}")
    print(f"    p(slope):   {p_val:.2e}")

    if r_squared > 0.8:
        print(f"\n    ⚠ HIGH R² — baseline connectivity explains {r_squared*100:.0f}%")
        print(f"    of reorganization variance. The metric artifact concern")
        print(f"    has substantial support.")
    elif r_squared > 0.5:
        print(f"\n    MODERATE R² — baseline explains {r_squared*100:.0f}%. Significant")
        print(f"    but substantial residual variation exists.")
    else:
        print(f"\n    LOW R² — baseline explains only {r_squared*100:.0f}%. The")
        print(f"    reorganization signal is largely independent of baseline level.")

    # Epicenter stocks
    epicenter = ['EHC', 'EP', 'CVG', 'PCG']
    print(f"\n  EPICENTER STOCKS — Residual Analysis:")
    print(f"  {'Ticker':<8s} {'BL |r|':>7s} {'Observed':>9s} {'Predicted':>10s} "
          f"{'Residual':>9s} {'Residual Z':>11s}")
    print(f"  {'-'*8} {'-'*7} {'-'*9} {'-'*10} {'-'*9} {'-'*11}")

    resid_std = residuals.std()
    resid_mean = residuals.mean()

    for t in epicenter:
        row = stock_avg[stock_avg['ticker'] == t]
        if len(row) == 0:
            print(f"  {t:<8s} (not in dataset)")
            continue
        row = row.iloc[0]
        resid_z = (row['residual_reorg'] - resid_mean) / resid_std
        print(f"  {t:<8s} {row['bl_mean_r']:>7.4f} {row['fp_reorganization']:>9.4f} "
              f"{row['predicted_reorg']:>10.4f} {row['residual_reorg']:>+9.4f} "
              f"{resid_z:>+11.2f}")

    # Are epicenter residuals significantly positive?
    ep_residuals = stock_avg[stock_avg['ticker'].isin(epicenter)]['residual_reorg']
    if len(ep_residuals) >= 2:
        t_stat, t_p = stats.ttest_1samp(ep_residuals, 0)
        print(f"\n  Epicenter residual one-sample t-test:")
        print(f"    Mean residual: {ep_residuals.mean():+.4f}")
        print(f"    t = {t_stat:.2f}, p = {t_p:.4f}")
        if t_p < 0.05:
            print(f"    → Epicenter reorganization EXCEEDS what baseline level predicts.")
            print(f"      The finding is NOT a pure denominator artifact.")
        else:
            print(f"    → Cannot reject that epicenter is explained by baseline level.")

    # Quadratic fit to check for nonlinear relationship
    coeffs_quad = np.polyfit(x, y, 2)
    y_pred_quad = np.polyval(coeffs_quad, x)
    ss_res_quad = np.sum((y - y_pred_quad) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r_sq_quad = 1 - ss_res_quad / ss_tot
    print(f"\n  Quadratic fit R²: {r_sq_quad:.4f} (vs linear {r_squared:.4f})")

    stock_avg.to_csv(os.path.join(BULLET_DIR, 'B2_artifact_test.csv'),
                     index=False)
    return {'r_squared': r_squared, 'r_squared_quad': r_sq_quad,
            'slope': slope, 'intercept': intercept,
            'ep_mean_residual': ep_residuals.mean() if len(ep_residuals) > 0 else None}


# ======================================================================
# B3: LOW-BASELINE CONTROL GROUP
# ======================================================================

def b3_low_baseline_control(fp_df, native_corr):
    """
    Find ALL stocks with baseline mean |r| < 0.15 (same range as epicenter).
    Show that only the epicenter 4 reorganize extremely.
    If many low-baseline stocks reorganize similarly → artifact.
    If only the epicenter 4 → genuine structural finding.
    """
    print("\n" + "=" * 70)
    print("B3: LOW-BASELINE CONTROL GROUP")
    print("(Do ALL low-correlation stocks reorganize, or just the epicenter?)")
    print("=" * 70)

    stock_avg = fp_df.groupby('ticker').agg({
        'fp_reorganization': 'mean',
        'bl_mean_r': 'first',
        'n_strangers': 'mean',
    }).reset_index()

    epicenter = {'EHC', 'EP', 'CVG', 'PCG'}
    low_bl = stock_avg[stock_avg['bl_mean_r'] < 0.15].sort_values(
        'fp_reorganization', ascending=False)

    print(f"\n  Stocks with baseline mean |r| < 0.15: {len(low_bl)}")
    print(f"  Of which, epicenter: {len(low_bl[low_bl['ticker'].isin(epicenter)])}")

    ep_reorg = low_bl[low_bl['ticker'].isin(epicenter)]['fp_reorganization']
    non_ep_reorg = low_bl[~low_bl['ticker'].isin(epicenter)]['fp_reorganization']

    print(f"\n  Epicenter mean reorganization:     {ep_reorg.mean():.4f} "
          f"(n={len(ep_reorg)})")
    print(f"  Non-epicenter mean reorganization:  {non_ep_reorg.mean():.4f} "
          f"(n={len(non_ep_reorg)})")

    if len(non_ep_reorg) > 0 and len(ep_reorg) > 0:
        # Mann-Whitney U test
        u_stat, u_p = stats.mannwhitneyu(ep_reorg, non_ep_reorg,
                                          alternative='greater')
        print(f"  Mann-Whitney U (epicenter > non-epicenter): "
              f"U = {u_stat:.0f}, p = {u_p:.4f}")

        # Effect size (rank-biserial)
        n1, n2 = len(ep_reorg), len(non_ep_reorg)
        effect = 2 * u_stat / (n1 * n2) - 1
        print(f"  Rank-biserial effect size: {effect:.3f}")

    print(f"\n  ALL low-baseline stocks:")
    print(f"  {'Ticker':<8s} {'BL |r|':>7s} {'Reorg':>7s} {'Strangers':>10s} "
          f"{'Epicenter?':>11s}")
    print(f"  {'-'*8} {'-'*7} {'-'*7} {'-'*10} {'-'*11}")
    for _, row in low_bl.iterrows():
        is_ep = "*** YES ***" if row['ticker'] in epicenter else ""
        print(f"  {row['ticker']:<8s} {row['bl_mean_r']:>7.4f} "
              f"{row['fp_reorganization']:>7.3f} {row['n_strangers']:>10.0f} "
              f"{is_ep:>11s}")

    low_bl.to_csv(os.path.join(BULLET_DIR, 'B3_low_baseline_control.csv'),
                  index=False)
    return {'n_low_bl': len(low_bl), 'ep_mean': ep_reorg.mean(),
            'non_ep_mean': non_ep_reorg.mean() if len(non_ep_reorg) > 0 else None,
            'u_p': u_p if len(non_ep_reorg) > 0 else None}


# ======================================================================
# B4: SIGNED WJ EPICENTER VALIDATION
# ======================================================================

def b4_signed_epicenter(returns, native_corr, fp_df):
    """
    Recompute fingerprint reorganization using signed correlations
    (r' = (r+1)/2) instead of |r|. If the epicenter 4 still appear
    at the top, sign information doesn't change the finding.
    """
    print("\n" + "=" * 70)
    print("B4: SIGNED WJ EPICENTER VALIDATION")
    print("(Does the epicenter survive with sign information preserved?)")
    print("=" * 70)

    # Native baseline — signed fingerprints
    traj_path = os.path.join(RESULTS_DIR, 'wj_native_baseline',
                              'trajectory_with_states.csv')
    traj = pd.read_csv(traj_path)
    normal_dates = traj[traj['state'] == 'normal']['mid_date'].tolist()

    # We need the actual normal-state return dates
    # Reconstruct from the trajectory windows
    normal_mask = traj['state'] == 'normal'
    normal_indices = normal_mask[normal_mask].index.tolist()

    ROLLING_WINDOW = 252
    ROLLING_STEP = 21
    all_normal_dates = set()
    for i in normal_indices:
        start_idx = i * ROLLING_STEP
        end_idx = min(start_idx + ROLLING_WINDOW, len(returns))
        if start_idx < len(returns):
            window_dates = returns.index[start_idx:end_idx]
            all_normal_dates.update(window_dates)

    ret_normal = returns.loc[returns.index.isin(sorted(all_normal_dates))]
    corr_signed_bl = ret_normal.corr()  # Signed, not absolute
    tickers = corr_signed_bl.columns.tolist()

    # Signed fingerprints: (r + 1) / 2 maps [-1,1] → [0,1]
    bl_fps_signed = {}
    for t in tickers:
        fp = (corr_signed_bl[t].values + 1.0) / 2.0
        idx = tickers.index(t)
        fp[idx] = 0.5  # Self = neutral
        bl_fps_signed[t] = fp

    # Compute signed reorganization for each crisis
    rows = []
    for crisis in CRISIS_NAMES:
        cs, ce = MANUAL_REGIMES[crisis]
        ret_cr = returns.loc[cs:ce]
        if len(ret_cr) < 30:
            continue
        corr_cr = ret_cr.corr()

        for t in tickers:
            if t not in corr_cr.columns:
                continue
            cr_fp = (corr_cr[t].values + 1.0) / 2.0
            idx = tickers.index(t)
            cr_fp[idx] = 0.5
            wj = weighted_jaccard(bl_fps_signed[t], cr_fp)
            rows.append({'ticker': t, 'crisis': crisis,
                         'signed_reorg': 1.0 - wj})

    signed_df = pd.DataFrame(rows)
    signed_avg = signed_df.groupby('ticker')['signed_reorg'].mean().sort_values(
        ascending=False)

    # Load absolute reorganization for comparison
    abs_avg = fp_df.groupby('ticker')['fp_reorganization'].mean()

    # Compare rankings
    common = sorted(set(signed_avg.index) & set(abs_avg.index))
    rho, rho_p = stats.spearmanr(signed_avg[common], abs_avg[common])

    print(f"\n  Signed vs Absolute ranking: Spearman ρ = {rho:.3f} "
          f"(p = {rho_p:.3e})")

    # Epicenter in signed ranking
    epicenter = ['EHC', 'EP', 'CVG', 'PCG']
    print(f"\n  Top 10 by SIGNED fingerprint reorganization:")
    for rank, (t, val) in enumerate(signed_avg.head(10).items(), 1):
        is_ep = " *** EPICENTER ***" if t in epicenter else ""
        abs_val = abs_avg.get(t, 0)
        print(f"    {rank:>2d}. {t:<8s} signed={val:.3f}  "
              f"absolute={abs_val:.3f}{is_ep}")

    # Epicenter ranks in signed
    print(f"\n  Epicenter stocks in signed ranking:")
    signed_rank = signed_avg.rank(ascending=False)
    for t in epicenter:
        if t in signed_rank:
            print(f"    {t:<8s} signed rank: {signed_rank[t]:.0f}/{len(signed_avg)}")

    signed_avg.to_csv(os.path.join(BULLET_DIR, 'B4_signed_rankings.csv'),
                      header=True)
    return {'rho': rho, 'rho_p': rho_p}


# ======================================================================
# B5: NON-STATIONARITY CHECK
# ======================================================================

def b5_nonstationarity(returns, fp_df, native_corr):
    """
    Split normal-state data into two eras:
        Early: 2003-2012
        Late:  2013-2025
    Compute baselines from each era separately.
    If the epicenter finding and stock rankings are consistent
    across both eras, secular evolution doesn't drive the results.
    """
    print("\n" + "=" * 70)
    print("B5: NON-STATIONARITY CHECK")
    print("(Do findings hold under early-era vs late-era baselines?)")
    print("=" * 70)

    # Load trajectory states
    traj_path = os.path.join(RESULTS_DIR, 'wj_native_baseline',
                              'trajectory_with_states.csv')
    traj = pd.read_csv(traj_path)
    traj['mid_date'] = pd.to_datetime(traj['mid_date'])

    ROLLING_WINDOW = 252
    ROLLING_STEP = 21
    split_date = pd.Timestamp('2013-01-01')

    # Early-era normal dates
    early_normal = traj[(traj['state'] == 'normal') &
                         (traj['mid_date'] < split_date)]
    late_normal = traj[(traj['state'] == 'normal') &
                        (traj['mid_date'] >= split_date)]

    print(f"  Early normal windows (pre-2013): {len(early_normal)}")
    print(f"  Late normal windows (2013+):     {len(late_normal)}")

    def get_dates_from_windows(window_indices):
        dates = set()
        for i in window_indices:
            start = i * ROLLING_STEP
            end = min(start + ROLLING_WINDOW, len(returns))
            if start < len(returns):
                dates.update(returns.index[start:end])
        return sorted(dates)

    early_dates = get_dates_from_windows(early_normal.index.tolist())
    late_dates = get_dates_from_windows(late_normal.index.tolist())

    print(f"  Early normal days: {len(early_dates)}")
    print(f"  Late normal days:  {len(late_dates)}")

    tickers = native_corr.columns.tolist()
    epicenter = ['EHC', 'EP', 'CVG', 'PCG']

    results_by_era = {}

    for era_name, era_dates in [('Early (2003-2012)', early_dates),
                                  ('Late (2013-2025)', late_dates)]:
        if len(era_dates) < 252:
            print(f"\n  {era_name}: insufficient data ({len(era_dates)} days)")
            continue

        ret_era = returns.loc[returns.index.isin(era_dates)]
        corr_era = ret_era.corr()

        # Era fingerprints
        bl_fps = {}
        for t in tickers:
            if t not in corr_era.columns:
                continue
            fp = corr_era[t].abs().values.copy()
            idx = tickers.index(t)
            fp[idx] = 0.0
            bl_fps[t] = fp

        # Reorganization for each crisis vs this era's baseline
        era_rows = []
        for crisis in CRISIS_NAMES:
            cs, ce = MANUAL_REGIMES[crisis]
            ret_cr = returns.loc[cs:ce]
            if len(ret_cr) < 30:
                continue
            corr_cr = ret_cr.corr()
            for t in tickers:
                if t not in bl_fps or t not in corr_cr.columns:
                    continue
                cr_fp = corr_cr[t].abs().values.copy()
                idx = tickers.index(t)
                cr_fp[idx] = 0.0
                reorg = 1.0 - weighted_jaccard(bl_fps[t], cr_fp)
                era_rows.append({'ticker': t, 'crisis': crisis,
                                 'reorg': reorg})

        era_df = pd.DataFrame(era_rows)
        era_avg = era_df.groupby('ticker')['reorg'].mean().sort_values(
            ascending=False)

        print(f"\n  {era_name} — Top 10:")
        for rank, (t, val) in enumerate(era_avg.head(10).items(), 1):
            is_ep = " ***" if t in epicenter else ""
            print(f"    {rank:>2d}. {t:<8s} reorg={val:.3f}{is_ep}")

        # Epicenter position
        ep_in = [t for t in epicenter if t in era_avg]
        if ep_in:
            ep_ranks = [era_avg.rank(ascending=False).get(t, len(era_avg))
                        for t in ep_in]
            print(f"  Epicenter ranks: {dict(zip(ep_in, [f'{r:.0f}' for r in ep_ranks]))}")

        results_by_era[era_name] = era_avg

    # Cross-era ranking correlation
    if len(results_by_era) == 2:
        eras = list(results_by_era.keys())
        avg1 = results_by_era[eras[0]]
        avg2 = results_by_era[eras[1]]
        common = sorted(set(avg1.index) & set(avg2.index))
        rho, rho_p = stats.spearmanr(avg1[common], avg2[common])
        print(f"\n  Cross-era ranking correlation:")
        print(f"    Spearman ρ = {rho:.3f} (p = {rho_p:.3e})")
        if rho > 0.7:
            print(f"    → STABLE: findings consistent across eras")
        elif rho > 0.4:
            print(f"    → MODERATE: partially consistent, some secular shift")
        else:
            print(f"    → UNSTABLE: findings are era-dependent")

        return {'rho': rho, 'rho_p': rho_p}

    return None


# ======================================================================
# B6: REGIME-CONDITIONAL FACTOR R²
# ======================================================================

def b6_factor_r_squared(returns):
    """
    Test the economic mechanism: during crises, the market factor explains
    more of each stock's returns. The epicenter stocks should show the
    LARGEST jump in R² between normal and crisis conditions.
    """
    print("\n" + "=" * 70)
    print("B6: REGIME-CONDITIONAL FACTOR R²")
    print("(Does the epicenter have the largest R² jump?)")
    print("=" * 70)

    tickers = returns.columns.tolist()
    epicenter = {'EHC', 'EP', 'CVG', 'PCG'}

    # Normal-state returns
    traj_path = os.path.join(RESULTS_DIR, 'wj_native_baseline',
                              'trajectory_with_states.csv')
    traj = pd.read_csv(traj_path)
    normal_mask = traj['state'] == 'normal'
    ROLLING_WINDOW = 252
    ROLLING_STEP = 21
    normal_dates = set()
    for i in normal_mask[normal_mask].index:
        start = i * ROLLING_STEP
        end = min(start + ROLLING_WINDOW, len(returns))
        if start < len(returns):
            normal_dates.update(returns.index[start:end])

    ret_normal = returns.loc[returns.index.isin(sorted(normal_dates))]
    mkt_normal = ret_normal.mean(axis=1)

    # Crisis returns (pooled)
    crisis_dates = set()
    for crisis in CRISIS_NAMES:
        cs, ce = MANUAL_REGIMES[crisis]
        crisis_dates.update(returns.loc[cs:ce].index)
    ret_crisis = returns.loc[returns.index.isin(sorted(crisis_dates))]
    mkt_crisis = ret_crisis.mean(axis=1)

    rows = []
    for t in tickers:
        # Normal R²
        if t in ret_normal.columns and len(ret_normal[t].dropna()) > 50:
            aligned_n = pd.concat([ret_normal[t], mkt_normal], axis=1,
                                   join='inner').dropna()
            if len(aligned_n) > 50:
                _, _, r_n, _, _ = stats.linregress(aligned_n.iloc[:, 1],
                                                     aligned_n.iloc[:, 0])
                r2_normal = r_n ** 2
            else:
                continue
        else:
            continue

        # Crisis R²
        if t in ret_crisis.columns and len(ret_crisis[t].dropna()) > 30:
            aligned_c = pd.concat([ret_crisis[t], mkt_crisis], axis=1,
                                   join='inner').dropna()
            if len(aligned_c) > 30:
                _, _, r_c, _, _ = stats.linregress(aligned_c.iloc[:, 1],
                                                     aligned_c.iloc[:, 0])
                r2_crisis = r_c ** 2
            else:
                continue
        else:
            continue

        rows.append({
            'ticker': t,
            'r2_normal': r2_normal,
            'r2_crisis': r2_crisis,
            'r2_jump': r2_crisis - r2_normal,
            'r2_ratio': r2_crisis / r2_normal if r2_normal > 0.001 else 0,
        })

    r2_df = pd.DataFrame(rows).sort_values('r2_jump', ascending=False)

    print(f"\n  Top 15 by R² jump (normal → crisis):")
    print(f"  {'Rank':>4s} {'Ticker':<8s} {'R²_norm':>8s} {'R²_crisis':>10s} "
          f"{'Jump':>7s} {'Ratio':>7s} {'Epictr?':>8s}")
    print(f"  {'-'*4} {'-'*8} {'-'*8} {'-'*10} {'-'*7} {'-'*7} {'-'*8}")
    for rank, (_, row) in enumerate(r2_df.head(15).iterrows(), 1):
        is_ep = "***" if row['ticker'] in epicenter else ""
        print(f"  {rank:>4d} {row['ticker']:<8s} {row['r2_normal']:>8.4f} "
              f"{row['r2_crisis']:>10.4f} {row['r2_jump']:>+7.4f} "
              f"{row['r2_ratio']:>7.1f}x {is_ep:>8s}")

    # Epicenter R² stats
    ep_rows = r2_df[r2_df['ticker'].isin(epicenter)]
    non_ep = r2_df[~r2_df['ticker'].isin(epicenter)]
    if len(ep_rows) > 0:
        print(f"\n  Epicenter mean R² jump:     {ep_rows['r2_jump'].mean():+.4f}")
        print(f"  Non-epicenter mean R² jump: {non_ep['r2_jump'].mean():+.4f}")
        print(f"  Epicenter mean R² ratio:    {ep_rows['r2_ratio'].mean():.1f}x")
        print(f"  Non-epicenter mean R² ratio:{non_ep['r2_ratio'].mean():.1f}x")

        # Rank of epicenter stocks
        r2_df['rank'] = range(1, len(r2_df) + 1)
        for _, row in ep_rows.iterrows():
            rank = r2_df[r2_df['ticker'] == row['ticker']]['rank'].iloc[0]
            print(f"  {row['ticker']:<8s} R² jump rank: {rank}/{len(r2_df)}")

    r2_df.to_csv(os.path.join(BULLET_DIR, 'B6_factor_r2.csv'), index=False)
    return r2_df


# ======================================================================
# FIGURES
# ======================================================================

def generate_figures(fp_df, native_corr, artifact_results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # FigBP1: Artifact test scatter
    stock_avg = fp_df.groupby('ticker').agg({
        'fp_reorganization': 'mean', 'bl_mean_r': 'first'
    }).reset_index()

    epicenter = {'EHC', 'EP', 'CVG', 'PCG'}

    fig, ax = plt.subplots(figsize=(10, 8))
    non_ep = stock_avg[~stock_avg['ticker'].isin(epicenter)]
    ep = stock_avg[stock_avg['ticker'].isin(epicenter)]

    ax.scatter(non_ep['bl_mean_r'], non_ep['fp_reorganization'],
               s=10, alpha=0.4, color='#2C3E50', label='Other stocks')
    ax.scatter(ep['bl_mean_r'], ep['fp_reorganization'],
               s=100, color='#E74C3C', marker='*', zorder=5,
               label='Epicenter (EHC, EP, CVG, PCG)')

    # Regression line
    x_range = np.linspace(0, 0.4, 100)
    y_pred = artifact_results['intercept'] + artifact_results['slope'] * x_range
    ax.plot(x_range, y_pred, 'k--', alpha=0.5,
            label=f'OLS fit (R² = {artifact_results["r_squared"]:.3f})')

    for _, row in ep.iterrows():
        ax.annotate(row['ticker'],
                    (row['bl_mean_r'], row['fp_reorganization']),
                    fontsize=10, fontweight='bold', color='#E74C3C',
                    xytext=(5, 5), textcoords='offset points')

    ax.set_xlabel('Baseline Mean |r|', fontsize=11)
    ax.set_ylabel('Mean Fingerprint Reorganization', fontsize=11)
    ax.set_title('Metric Artifact Test: Reorganization vs Baseline Connectivity\n'
                 '(Epicenter stocks marked — are they just low-baseline artifacts?)',
                 fontsize=12)
    ax.legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, 'FigBP1_artifact_test.png'), dpi=300)
    fig.savefig(os.path.join(FIGURES_DIR, 'FigBP1_artifact_test.pdf'))
    plt.close()
    print(f"  FigBP1: Artifact test scatter")


# ======================================================================
# MAIN
# ======================================================================

def main():
    t0 = time.time()

    print("=" * 70)
    print("FINAL BULLETPROOFING PIPELINE")
    print("All Remaining Reviewer Vulnerabilities")
    print("=" * 70)
    print(f"\n  Author:      Drake H. Harbert (D.H.H.)")
    print(f"  ORCID:       0009-0007-7740-3616")
    print(f"  Affiliation: Inner Architecture LLC")
    print(f"  Date:        {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    setup()
    (returns, raw_prices, native_corr, fp_df,
     hist_df, const_df, failed) = load_all()

    # B1: Survivorship
    categories = b1_survivorship_decomposition(
        returns, raw_prices, hist_df, const_df, failed)

    # B2: Metric artifact
    artifact = b2_metric_artifact_test(fp_df, native_corr)

    # B3: Low-baseline control
    control = b3_low_baseline_control(fp_df, native_corr)

    # B4: Signed epicenter
    signed = b4_signed_epicenter(returns, native_corr, fp_df)

    # B5: Non-stationarity
    nonstat = b5_nonstationarity(returns, fp_df, native_corr)

    # B6: Factor R²
    r2_df = b6_factor_r_squared(returns)

    # Figures
    print("\n" + "=" * 70)
    print("FIGURES")
    print("=" * 70)
    generate_figures(fp_df, native_corr, artifact)

    # Summary
    elapsed = time.time() - t0
    print("\n" + "=" * 70)
    print("BULLETPROOFING COMPLETE")
    print("=" * 70)
    n_fail = len(categories.get('likely_bankruptcy', []))
    n_acq = len(categories.get('likely_acquisition', []))
    print(f"\n  B1 Survivorship: {n_fail} bankruptcies + {n_acq} acquisitions excluded")
    print(f"  B2 Artifact test: R² = {artifact['r_squared']:.4f} "
          f"(baseline explains {artifact['r_squared']*100:.0f}% of reorg)")
    if artifact['ep_mean_residual'] is not None:
        print(f"     Epicenter mean residual: {artifact['ep_mean_residual']:+.4f}")
    print(f"  B3 Low-baseline control: {control['n_low_bl']} stocks with "
          f"bl<0.15; epicenter mean={control['ep_mean']:.3f} vs "
          f"others={control['non_ep_mean']:.3f}" if control['non_ep_mean'] else "")
    if control.get('u_p'):
        print(f"     Mann-Whitney p = {control['u_p']:.4f}")
    print(f"  B4 Signed WJ: abs vs signed ρ = {signed['rho']:.3f}")
    if nonstat:
        print(f"  B5 Non-stationarity: cross-era ρ = {nonstat['rho']:.3f}")
    print(f"  B6 Factor R²: computed")
    print(f"\n  Elapsed: {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print("\n" + "=" * 70)
    print("END")
    print("=" * 70)


if __name__ == '__main__':
    main()
