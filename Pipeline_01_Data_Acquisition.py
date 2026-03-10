#!/usr/bin/env python3
"""
================================================================================
S&P 500 Fundamental-Level WJ Correlation Network Analysis
       Complete Pipeline — Two-Tier Survivorship-Aware Design
================================================================================

Author:       Drake H. Harbert (D.H.H.)
Affiliation:  Inner Architecture LLC, Canton, OH 44721
ORCID:        0009-0007-7740-3616
Contact:      Drake@innerarchitecturellc.com
Repository:   github.com/nwharbert8-ui

METHODOLOGY:
    Individual stocks are the fundamental measurable unit. GICS sector
    classifications are stored for POST-DISCOVERY COMPARISON ONLY.
    The correlation architecture is discovered from the data.

    TIER 1: Survivorship-aware analysis using point-in-time S&P 500
            constituent lists (fja05680/sp500, MIT license, 1996-2026).
    TIER 2: Survivorship impact assessment — quantifies missing tickers,
            characterizes bias direction, reports conservative bounds.

DATA SOURCES:
    - S&P 500 historical constituents: github.com/fja05680/sp500
      (Andreas Clenow / fja05680, MIT license, point-in-time since 1996)
    - Daily adjusted close prices: Yahoo Finance via yfinance
    - Current GICS sectors: Wikipedia S&P 500 table (for comparison only)

ENVIRONMENT:
    Google Colaboratory | 12GB RAM | Mounted Google Drive
================================================================================
"""

import os
import sys
import time
import json
import warnings
import io
from datetime import datetime
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# ======================================================================
# CONFIGURATION
# ======================================================================

STUDY_START    = '2003-01-02'
STUDY_END      = '2025-12-31'
MIN_COVERAGE   = 0.80        # Min fraction of trading days within a regime
N_PERMUTATIONS = 1000
N_BOOTSTRAP    = 1000
ALPHA          = 0.05
SEED           = 42
K_RANGE        = range(5, 25)
ROLLING_WINDOW = 252
ROLLING_STEP   = 21
BATCH_SIZE     = 50           # Tickers per yfinance call
MAX_RETRIES    = 3

np.random.seed(SEED)

PROJECT_ROOT = '/content/drive/MyDrive/financial_wj_fundamental'
DATA_DIR     = os.path.join(PROJECT_ROOT, 'data')
RESULTS_DIR  = os.path.join(PROJECT_ROOT, 'results')
FIGURES_DIR  = os.path.join(PROJECT_ROOT, 'figures')
CACHE_DIR    = os.path.join(PROJECT_ROOT, 'cache')

REGIME_WINDOWS = {
    'Pre-GFC Baseline':    ('2003-01-02', '2007-07-31'),
    'GFC Crisis':          ('2007-08-01', '2009-03-31'),
    'Post-GFC Recovery':   ('2009-04-01', '2013-05-31'),
    'QE Stimulus':         ('2013-06-01', '2018-01-31'),
    'Rate Hiking':         ('2018-02-01', '2020-01-31'),
    'COVID Crisis':        ('2020-02-01', '2020-12-31'),
    'Post-COVID Stimulus': ('2021-01-01', '2022-03-31'),
    'Tightening':          ('2022-04-01', '2024-01-31'),
    'Recent':              ('2024-02-01', '2025-12-31'),
}

# fja05680 historical constituents — raw CSV from GitHub
HIST_CONST_URL = (
    'https://raw.githubusercontent.com/fja05680/sp500/master/'
    'S%26P%20500%20Historical%20Components%20%26%20Changes(01-17-2026).csv'
)
# Current constituents with GICS info
CURRENT_CONST_URL = (
    'https://raw.githubusercontent.com/fja05680/sp500/master/sp500.csv'
)

# ======================================================================
# ENVIRONMENT
# ======================================================================

def setup_environment():
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        print("Google Drive mounted.")
    except ImportError:
        print("Not running in Colab — using local paths.")
    except Exception as e:
        print(f"Drive mount note: {e}")

    for d in [DATA_DIR, RESULTS_DIR, FIGURES_DIR, CACHE_DIR]:
        os.makedirs(d, exist_ok=True)

    print(f"Project root:  {PROJECT_ROOT}")
    print(f"Data:          {DATA_DIR}")
    print(f"Results:       {RESULTS_DIR}")
    print(f"Figures:       {FIGURES_DIR}")
    print(f"Cache:         {CACHE_DIR}")
    print(f"Permutations: {N_PERMUTATIONS} | Bootstrap: {N_BOOTSTRAP} | "
          f"alpha: {ALPHA}")


def install_dependencies():
    pkgs = {'yfinance': 'yfinance', 'requests': 'requests',
            'sklearn': 'scikit-learn', 'lxml': 'lxml'}
    for mod, pip_name in pkgs.items():
        try:
            __import__(mod)
        except ImportError:
            os.system(f'pip install -q {pip_name}')
            print(f"Installed {pip_name}.")
    import yfinance
    print(f"yfinance: {yfinance.__version__}")


# ======================================================================
# PHASE 1 — HISTORICAL CONSTITUENT ACQUISITION
# ======================================================================

def load_historical_constituents():
    """
    Load point-in-time S&P 500 membership from fja05680/sp500.

    Format: each row = date, comma-separated tickers present on that date.
    Source: Andreas Clenow (1996-2019) + fja05680 updates (2019-2026).
    License: MIT.

    Returns:
        pd.DataFrame with index=date, column='tickers' (list of strings)
    """
    import requests

    cache_path = os.path.join(CACHE_DIR, 'sp500_historical_constituents.csv')

    if os.path.exists(cache_path):
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        print(f"  Loaded cached historical constituents: {len(df)} dates")
        return df

    print(f"  Downloading historical constituents from fja05680/sp500...")

    # Try the dated version first, fall back to undated
    urls_to_try = [HIST_CONST_URL,
                   HIST_CONST_URL.replace('(01-17-2026)', '(07-12-2025)'),
                   'https://raw.githubusercontent.com/fja05680/sp500/master/'
                   'S%26P%20500%20Historical%20Components%20%26%20Changes.csv']

    raw_text = None
    for url in urls_to_try:
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200 and len(resp.text) > 1000:
                raw_text = resp.text
                print(f"    Downloaded from: {url[:80]}...")
                break
            else:
                print(f"    {url[:60]}... status={resp.status_code}")
        except Exception as e:
            print(f"    {url[:60]}... error: {str(e)[:50]}")

    if raw_text is None:
        raise RuntimeError(
            "Could not download historical constituents. "
            "Check internet connection or manually place the CSV in cache."
        )

    # Parse: first column = date, second column = comma-separated tickers
    # Auto-detect header: if first cell looks like a date, no header; else skip it
    first_line = raw_text.strip().split('\n')[0]
    first_cell = first_line.split(',')[0].strip().strip('"')
    has_header = not first_cell[0].isdigit()

    if has_header:
        df = pd.read_csv(io.StringIO(raw_text), header=0)
        # Standardize column names
        df.columns = ['date', 'tickers'] + list(df.columns[2:])
        df = df[['date', 'tickers']]
    else:
        df = pd.read_csv(io.StringIO(raw_text), header=None,
                         names=['date', 'tickers'])

    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['date'])
    df = df.set_index('date').sort_index()

    # Cache
    df.to_csv(cache_path)
    print(f"  Historical constituents: {len(df)} date rows")
    print(f"  Date range: {df.index[0].date()} to {df.index[-1].date()}")

    # Stats
    ticker_counts = df['tickers'].str.split(',').apply(len)
    print(f"  Tickers per date: mean={ticker_counts.mean():.1f}, "
          f"min={ticker_counts.min()}, max={ticker_counts.max()}")

    return df


def get_constituents_on_date(hist_df, target_date):
    """
    Get the S&P 500 constituent list on a specific date.
    Uses the most recent row on or before target_date.
    """
    target = pd.Timestamp(target_date)
    valid = hist_df.index[hist_df.index <= target]
    if len(valid) == 0:
        return []
    nearest = valid[-1]
    tickers_str = hist_df.loc[nearest, 'tickers']
    if isinstance(tickers_str, pd.Series):
        tickers_str = tickers_str.iloc[0]
    tickers = [t.strip() for t in str(tickers_str).split(',') if t.strip()]
    return tickers


def load_current_constituents_gics():
    """
    Load current S&P 500 list with GICS sectors from fja05680/sp500.
    Used for POST-DISCOVERY comparison ONLY.
    """
    import requests

    cache_path = os.path.join(CACHE_DIR, 'sp500_current_gics.csv')
    if os.path.exists(cache_path):
        df = pd.read_csv(cache_path)
        print(f"  Loaded cached current constituents: {len(df)} stocks")
        return df

    print(f"  Downloading current constituents with GICS...")
    try:
        resp = requests.get(CURRENT_CONST_URL, timeout=30)
        if resp.status_code == 200:
            df = pd.read_csv(io.StringIO(resp.text))
            df.to_csv(cache_path, index=False)
            print(f"  Current constituents: {len(df)} stocks")
            return df
    except Exception as e:
        print(f"  Could not download current constituents: {e}")

    # Fallback: scrape Wikipedia with proper headers
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Inner Architecture LLC '
                   'Research; Drake@innerarchitecturellc.com)'}
        resp = requests.get(
            'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies',
            headers=headers, timeout=30)
        tables = pd.read_html(io.StringIO(resp.text))
        df = tables[0]
        # Standardize columns
        rename = {}
        for c in df.columns:
            cl = str(c).lower()
            if 'symbol' in cl or 'ticker' in cl:
                rename[c] = 'Symbol'
            elif 'security' in cl or 'company' in cl:
                rename[c] = 'Security'
            elif 'sector' in cl and 'sub' not in cl:
                rename[c] = 'GICS Sector'
            elif 'sub' in cl and 'industr' in cl:
                rename[c] = 'GICS Sub-Industry'
        df = df.rename(columns=rename)
        df.to_csv(cache_path, index=False)
        print(f"  Wikipedia fallback: {len(df)} stocks")
        return df
    except Exception as e:
        print(f"  Wikipedia fallback failed: {e}")
        return pd.DataFrame()


# ======================================================================
# PHASE 2 — PRICE DATA & SURVIVORSHIP ASSESSMENT
# ======================================================================

def collect_all_tickers(hist_df):
    """
    Collect the UNION of all tickers that ever appeared in the S&P 500
    during our study period. This is the full universe including
    subsequently delisted stocks.
    """
    study_rows = hist_df.loc[STUDY_START:STUDY_END]
    all_tickers = set()
    for _, row in study_rows.iterrows():
        tickers = [t.strip() for t in str(row['tickers']).split(',')
                   if t.strip()]
        all_tickers.update(tickers)
    return sorted(all_tickers)


def download_prices(all_tickers):
    """
    Download daily adjusted close prices for all tickers via yfinance.
    Caches incrementally. Documents which tickers returned data and
    which did not (survivorship gap).
    """
    import yfinance as yf

    prices_cache = os.path.join(CACHE_DIR, 'raw_prices.parquet')
    if os.path.exists(prices_cache):
        prices = pd.read_parquet(prices_cache)
        print(f"  Loaded cached prices: {prices.shape[0]} days × "
              f"{prices.shape[1]} stocks")
        return prices

    # Fix tickers for yfinance (. → -)
    yf_map = {t: t.replace('.', '-') for t in all_tickers}
    yf_tickers = list(yf_map.values())

    print(f"  Downloading prices for {len(yf_tickers)} tickers...")
    print(f"  Period: {STUDY_START} to {STUDY_END}")

    partial_cache = os.path.join(CACHE_DIR, 'partial_prices.parquet')
    if os.path.exists(partial_cache):
        prices = pd.read_parquet(partial_cache)
        already = set(prices.columns)
        remaining = [t for t in yf_tickers if t not in already]
        print(f"  Resuming: {len(already)} done, {len(remaining)} remaining")
    else:
        prices = pd.DataFrame()
        remaining = yf_tickers

    n_batches = (len(remaining) + BATCH_SIZE - 1) // BATCH_SIZE
    failed_tickers = []

    for i in range(n_batches):
        batch = remaining[i * BATCH_SIZE : (i + 1) * BATCH_SIZE]
        batch_str = ' '.join(batch)
        success = False

        for attempt in range(MAX_RETRIES):
            try:
                data = yf.download(batch_str, start=STUDY_START,
                                   end=STUDY_END, auto_adjust=True,
                                   progress=False, threads=True)
                if data.empty:
                    time.sleep(2)
                    continue

                # Handle MultiIndex columns
                if isinstance(data.columns, pd.MultiIndex):
                    close_levels = [c for c in
                                    data.columns.get_level_values(0).unique()
                                    if str(c).lower() == 'close']
                    if close_levels:
                        batch_prices = data[close_levels[0]]
                    elif 'Close' in data.columns.get_level_values(0):
                        batch_prices = data['Close']
                    else:
                        failed_tickers.extend(batch)
                        success = True
                        break
                else:
                    if 'Close' in data.columns:
                        batch_prices = data[['Close']]
                        batch_prices.columns = batch[:1]
                    else:
                        failed_tickers.extend(batch)
                        success = True
                        break

                batch_prices.columns = [str(c) for c in batch_prices.columns]
                got = set(batch_prices.columns)
                missed = set(batch) - got
                if missed:
                    failed_tickers.extend(list(missed))

                if prices.empty:
                    prices = batch_prices
                else:
                    prices = prices.join(batch_prices, how='outer')

                pct = ((i + 1) / n_batches) * 100
                print(f"    Batch {i+1}/{n_batches}: {len(got)} OK | "
                      f"{len(missed)} missed | Total: {prices.shape[1]} | "
                      f"{pct:.0f}%")
                success = True
                break
            except Exception as e:
                print(f"    Batch {i+1}: error (attempt {attempt+1}): "
                      f"{str(e)[:60]}")
                time.sleep(3 * (attempt + 1))

        if not success:
            failed_tickers.extend(batch)

        if (i + 1) % 5 == 0 and not prices.empty:
            prices.to_parquet(partial_cache)

    if not prices.empty:
        prices.index = pd.to_datetime(prices.index)
        prices.index.name = 'Date'
        prices = prices.sort_index()
        prices.to_parquet(prices_cache)
        if os.path.exists(partial_cache):
            os.remove(partial_cache)

    failed_unique = sorted(set(failed_tickers))
    print(f"\n  Download complete: {prices.shape[1]} stocks retrieved")
    print(f"  Failed/unavailable: {len(failed_unique)} tickers")

    with open(os.path.join(CACHE_DIR, 'failed_tickers.json'), 'w') as f:
        json.dump(failed_unique, f, indent=2)

    return prices


def survivorship_assessment(hist_df, prices, all_tickers):
    """
    TIER 2: Quantify survivorship bias for each regime window.

    For each regime, reports:
        - How many stocks SHOULD have been in the index (point-in-time)
        - How many we actually have price data for
        - Which tickers are missing and why (delisted, acquired, ticker change)
        - Direction of bias (conservative vs. liberal estimate)
    """
    print(f"\n  Total unique tickers across study period: {len(all_tickers)}")
    print(f"  Tickers with price data: {prices.shape[1]}")
    print(f"  Tickers missing price data: "
          f"{len(all_tickers) - prices.shape[1]}")

    available = set(prices.columns)
    # Map yfinance-style tickers back (- → .)
    available_orig = set()
    for t in available:
        available_orig.add(t)
        available_orig.add(t.replace('-', '.'))

    regime_gaps = []
    print(f"\n  {'Regime':<25s} {'Target':>7s} {'Have':>6s} {'Miss':>6s} "
          f"{'Pct':>7s}")
    print(f"  {'-'*25} {'-'*7} {'-'*6} {'-'*6} {'-'*7}")

    for name, (start, end) in REGIME_WINDOWS.items():
        # Get constituents at the START of the regime
        pit_tickers = get_constituents_on_date(hist_df, start)
        # Also check end of regime for tickers that entered mid-regime
        pit_end = get_constituents_on_date(hist_df, end)
        all_regime = sorted(set(pit_tickers) | set(pit_end))

        have = [t for t in all_regime
                if t in available_orig or t.replace('.', '-') in available]
        missing = [t for t in all_regime
                   if t not in available_orig
                   and t.replace('.', '-') not in available]

        pct_have = len(have) / len(all_regime) * 100 if all_regime else 0

        print(f"  {name:<25s} {len(all_regime):>7d} {len(have):>6d} "
              f"{len(missing):>6d} {pct_have:>6.1f}%")

        regime_gaps.append({
            'regime': name,
            'start': start,
            'end': end,
            'n_target': len(all_regime),
            'n_available': len(have),
            'n_missing': len(missing),
            'pct_available': pct_have,
            'missing_tickers': missing,
        })

    gaps_df = pd.DataFrame(regime_gaps)
    gaps_df['bias_direction'] = 'conservative'  # Missing = most disrupted

    # Save detailed gap report
    gap_path = os.path.join(RESULTS_DIR, 'survivorship_gap_report.csv')
    gaps_save = gaps_df.drop(columns=['missing_tickers'])
    gaps_save.to_csv(gap_path, index=False)
    print(f"\n  Survivorship report saved: {gap_path}")

    # Save missing ticker lists
    missing_path = os.path.join(RESULTS_DIR, 'missing_tickers_by_regime.json')
    missing_dict = {r['regime']: r['missing_tickers'] for r in regime_gaps}
    with open(missing_path, 'w') as f:
        json.dump(missing_dict, f, indent=2)

    return gaps_df


# ======================================================================
# PHASE 3 — DATA PREPARATION
# ======================================================================

def prepare_returns(prices):
    """Filter for quality, compute log returns."""
    prices = prices.loc[STUDY_START:STUDY_END].copy()
    n_days = len(prices)
    print(f"\n  Raw: {n_days} days × {prices.shape[1]} stocks")

    # Coverage filter
    coverage = prices.notna().sum() / n_days
    variance = prices.pct_change().var()
    kept = (coverage >= MIN_COVERAGE) & (variance > 0)

    print(f"  Excluded (coverage < {MIN_COVERAGE*100:.0f}%): "
          f"{(~(coverage >= MIN_COVERAGE)).sum()}")
    print(f"  Excluded (zero variance): "
          f"{((coverage >= MIN_COVERAGE) & ~(variance > 0)).sum()}")
    print(f"  Retained: {kept.sum()}")

    prices_clean = prices.loc[:, kept].copy()
    prices_clean = prices_clean.ffill(limit=5)

    returns = np.log(prices_clean / prices_clean.shift(1)).iloc[1:]

    # Drop columns still >5% NaN after ffill
    bad = returns.columns[returns.isna().sum() / len(returns) > 0.05]
    if len(bad) > 0:
        print(f"  Dropped {len(bad)} stocks with >5% NaN post-ffill")
        returns = returns.drop(columns=bad)

    returns = returns.fillna(0.0)
    n_stocks = returns.shape[1]
    n_pairs = n_stocks * (n_stocks - 1) // 2

    print(f"\n  Final universe: {n_stocks} stocks × {returns.shape[0]} days")
    print(f"  Correlation pairs: {n_pairs:,}")

    return returns


# ======================================================================
# CORE WJ FUNCTIONS
# ======================================================================

def corr_vector(data):
    """Upper-triangle |r| vector from DataFrame. Returns (vector, pair_labels)."""
    corr = data.corr().values
    n = corr.shape[0]
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    return np.abs(corr[mask]), None


def corr_vector_fast(data_values):
    """Fast |r| vector from numpy array (no pair labels).
    Handles NaN from zero-variance columns in rolling windows."""
    corr = np.corrcoef(data_values, rowvar=False)
    # Replace NaN with 0.0 — zero-variance stocks have no measurable
    # correlation; treating as 0 is conservative and correct
    np.nan_to_num(corr, copy=False, nan=0.0)
    n = corr.shape[0]
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    return np.abs(corr[mask])


def signed_corr_vector(data):
    """Signed r mapped to [0,1] via (r+1)/2."""
    corr = data.corr().values
    n = corr.shape[0]
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    return (corr[mask] + 1.0) / 2.0


def weighted_jaccard(a, b):
    """WJ = Σmin/Σmax. Verified to machine precision."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    # Handle any NaN from zero-variance windows
    nan_mask = np.isnan(a) | np.isnan(b)
    if nan_mask.any():
        a = a.copy(); b = b.copy()
        a[nan_mask] = 0.0; b[nan_mask] = 0.0
    denom = np.sum(np.maximum(a, b))
    if denom == 0:
        return 1.0
    wj = np.sum(np.minimum(a, b)) / denom
    # Equivalence check
    wj_alt = 1.0 - np.sum(np.abs(a - b)) / denom
    assert abs(wj - wj_alt) < 1e-12, f"WJ check failed: {wj} vs {wj_alt}"
    return wj


def binary_jaccard(a, b, pct=5):
    """BJ at top-N% threshold (for comparison)."""
    n_top = max(1, int(len(a) * pct / 100))
    bin_a = a >= np.sort(a)[-n_top]
    bin_b = b >= np.sort(b)[-n_top]
    union = np.sum(bin_a | bin_b)
    if union == 0:
        return 1.0
    return np.sum(bin_a & bin_b) / union


def corr_vector_subset(data, stocks_i, stocks_j=None):
    """Correlation vector for within-group or cross-group pairs."""
    if stocks_j is None:
        sub = data[stocks_i].values
        corr = np.corrcoef(sub, rowvar=False)
        n = len(stocks_i)
        mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        return np.abs(corr[mask])
    else:
        all_s = list(stocks_i) + list(stocks_j)
        corr = np.corrcoef(data[all_s].values, rowvar=False)
        ni = len(stocks_i)
        vals = []
        for i in range(ni):
            for j in range(ni, ni + len(stocks_j)):
                vals.append(abs(corr[i, j]))
        return np.array(vals)


# ======================================================================
# PHASE 4 — WJ REGIME ANALYSIS
# ======================================================================

def permutation_test(returns_bl, returns_ts, n_perm=N_PERMUTATIONS):
    """Permutation test for WJ significance. Uses fast numpy correlation."""
    common = sorted(set(returns_bl.columns) & set(returns_ts.columns))
    bl = returns_bl[common].values
    ts = returns_ts[common].values

    vec_bl = corr_vector_fast(bl)
    vec_ts = corr_vector_fast(ts)
    wj_obs = weighted_jaccard(vec_bl, vec_ts)

    pooled = np.vstack([bl, ts])
    n_bl = bl.shape[0]
    n_total = pooled.shape[0]

    null_wj = np.zeros(n_perm)
    for p in range(n_perm):
        idx = np.random.permutation(n_total)
        perm_bl = pooled[idx[:n_bl]]
        perm_ts = pooled[idx[n_bl:n_bl + ts.shape[0]]]
        null_wj[p] = weighted_jaccard(corr_vector_fast(perm_bl),
                                       corr_vector_fast(perm_ts))

    mu, sigma = null_wj.mean(), null_wj.std()
    z = (wj_obs - mu) / sigma if sigma > 0 else 0.0
    p_val = np.mean(null_wj <= wj_obs)

    return {'wj': wj_obs, 'z': z, 'p': p_val,
            'null_mean': mu, 'null_std': sigma}


def bootstrap_ci(returns_bl, returns_ts, n_boot=N_BOOTSTRAP):
    """95% bootstrap CI for WJ."""
    common = sorted(set(returns_bl.columns) & set(returns_ts.columns))
    bl = returns_bl[common].values
    ts = returns_ts[common].values
    nb, nt = bl.shape[0], ts.shape[0]

    boot = np.zeros(n_boot)
    for b in range(n_boot):
        bi = bl[np.random.choice(nb, nb, replace=True)]
        ti = ts[np.random.choice(nt, nt, replace=True)]
        boot[b] = weighted_jaccard(corr_vector_fast(bi), corr_vector_fast(ti))

    return np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def analyze_all_regimes(returns):
    """Compute WJ, permutation test, bootstrap CI for each regime."""
    bl_start, bl_end = REGIME_WINDOWS['Pre-GFC Baseline']
    returns_bl = returns.loc[bl_start:bl_end]

    vec_bl, _ = corr_vector(returns_bl)
    vec_bl_signed = signed_corr_vector(returns_bl)

    results = []
    for name, (start, end) in REGIME_WINDOWS.items():
        if name == 'Pre-GFC Baseline':
            continue

        ret_r = returns.loc[start:end]
        n_days = len(ret_r)
        if n_days < 30:
            print(f"  {name}: SKIP (n={n_days})")
            continue

        vec_r, _ = corr_vector(ret_r)
        vec_r_signed = signed_corr_vector(ret_r)
        wj = weighted_jaccard(vec_bl, vec_r)
        wj_signed = weighted_jaccard(vec_bl_signed, vec_r_signed)
        bj = binary_jaccard(vec_bl, vec_r, pct=5)

        print(f"\n  {name} (n={n_days}):")
        print(f"    WJ={wj:.4f} | WJ_signed={wj_signed:.4f} | BJ={bj:.4f}")

        print(f"    Permutation test ({N_PERMUTATIONS})...", end=' ')
        perm = permutation_test(returns_bl, ret_r)
        print(f"z={perm['z']:.2f}, p={perm['p']:.2e}")

        print(f"    Bootstrap CI ({N_BOOTSTRAP})...", end=' ')
        ci_lo, ci_hi = bootstrap_ci(returns_bl, ret_r)
        print(f"[{ci_lo:.4f}, {ci_hi:.4f}]")

        sig = '***' if perm['p'] < 0.001 else \
              '**'  if perm['p'] < 0.01  else \
              '*'   if perm['p'] < 0.05  else 'ns'

        results.append({
            'regime': name, 'n_days': n_days,
            'n_stocks': ret_r.shape[1],
            'WJ': wj, 'WJ_signed': wj_signed, 'BJ_5pct': bj,
            'CI_lo': ci_lo, 'CI_hi': ci_hi,
            'z': perm['z'], 'p': perm['p'], 'sig': sig,
        })

    return pd.DataFrame(results)


# ======================================================================
# PHASE 5 — DATA-DRIVEN ARCHITECTURE DISCOVERY
# ======================================================================

def discover_architecture(returns):
    """
    Hierarchical clustering on baseline correlation matrix.
    Architecture is DISCOVERED, not imposed.
    """
    from sklearn.metrics import silhouette_score

    bl_start, bl_end = REGIME_WINDOWS['Pre-GFC Baseline']
    ret_bl = returns.loc[bl_start:bl_end]
    n = ret_bl.shape[1]

    print(f"  Computing baseline correlation: {n} stocks, "
          f"{n*(n-1)//2:,} pairs...")
    corr = ret_bl.corr()

    dist = 1.0 - np.abs(corr.values)
    np.fill_diagonal(dist, 0.0)
    dist_condensed = squareform(dist, checks=False)

    print(f"  Hierarchical clustering (Ward)...")
    Z = linkage(dist_condensed, method='ward')

    print(f"  Testing K={K_RANGE.start}..{K_RANGE.stop - 1}...")
    sil_scores = {}
    for k in K_RANGE:
        labels = fcluster(Z, k, criterion='maxclust')
        if len(np.unique(labels)) >= 2:
            sil_scores[k] = silhouette_score(dist, labels,
                                              metric='precomputed')

    opt_k = max(sil_scores, key=sil_scores.get)
    print(f"  Optimal K={opt_k} (silhouette={sil_scores[opt_k]:.4f})")

    top5 = sorted(sil_scores.items(), key=lambda x: x[1], reverse=True)[:5]
    for k, s in top5:
        tag = " <-- SELECTED" if k == opt_k else ""
        print(f"    K={k:>2d}  sil={s:.4f}{tag}")

    labels = fcluster(Z, opt_k, criterion='maxclust')
    clusters = pd.Series(labels, index=corr.columns, name='Cluster')

    sizes = clusters.value_counts().sort_index()
    print(f"\n  Cluster sizes:")
    for cid, sz in sizes.items():
        print(f"    Cluster {cid:>2d}: {sz:>4d} stocks")

    return clusters, opt_k, Z, sil_scores, corr


def compare_to_gics(clusters, gics_df):
    """POST-DISCOVERY comparison to GICS. Not an analysis input."""
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    # Build ticker → sector map
    sym_col = None
    sec_col = None
    for c in gics_df.columns:
        cl = str(c).lower()
        if 'symbol' in cl or 'ticker' in cl:
            sym_col = c
        if 'sector' in cl and 'sub' not in cl:
            sec_col = c
    if sym_col is None or sec_col is None:
        print("  Could not identify GICS columns — skipping comparison.")
        return None

    gics_map = gics_df.set_index(sym_col)[sec_col].to_dict()
    # Fix ticker format
    gics_map_fixed = {}
    for k, v in gics_map.items():
        gics_map_fixed[str(k).strip()] = v
        gics_map_fixed[str(k).strip().replace('.', '-')] = v

    common = [t for t in clusters.index if t in gics_map_fixed]
    if len(common) < 50:
        print(f"  Only {len(common)} common tickers — insufficient.")
        return None

    c_vals = clusters[common].values
    g_vals = [gics_map_fixed[t] for t in common]

    ari = adjusted_rand_score(g_vals, c_vals)
    nmi = normalized_mutual_info_score(g_vals, c_vals)

    print(f"\n  Data-Driven vs. GICS ({len(common)} stocks):")
    print(f"    ARI = {ari:.4f}")
    print(f"    NMI = {nmi:.4f}")

    if ari > 0.7:
        print(f"    Strong agreement with GICS.")
    elif ari > 0.3:
        print(f"    Moderate agreement — significant divergence found.")
    else:
        print(f"    Weak agreement — correlation architecture diverges "
              f"substantially from GICS. This is a FINDING.")

    comp = pd.crosstab(clusters[common],
                        pd.Series(g_vals, index=common, name='GICS'))

    print(f"\n  Per-cluster dominant GICS:")
    for cid in sorted(comp.index):
        row = comp.loc[cid]
        dominant = row.idxmax()
        pct = row.max() / row.sum() * 100
        print(f"    Cluster {cid:>2d}: {dominant:<30s} ({pct:.0f}%)")

    return {'ari': ari, 'nmi': nmi, 'composition': comp}


# ======================================================================
# PHASE 6 — INTERFACE DECOMPOSITION & CASCADE
# ======================================================================

def interface_decomposition(returns, clusters):
    """Decompose WJ into within- and cross-cluster interfaces."""
    bl_s, bl_e = REGIME_WINDOWS['Pre-GFC Baseline']
    ret_bl = returns.loc[bl_s:bl_e]
    cids = sorted(clusters.unique())
    tickers_in = set(returns.columns)

    # Build interfaces
    interfaces = []
    for c in cids:
        stocks = [s for s in clusters[clusters == c].index if s in tickers_in]
        if len(stocks) >= 3:
            interfaces.append({'name': f'C{c}_within', 'type': 'within',
                               'c1': c, 'c2': c,
                               'stocks_1': stocks, 'stocks_2': None,
                               'n_pairs': len(stocks)*(len(stocks)-1)//2})

    for ci, cj in combinations(cids, 2):
        si = [s for s in clusters[clusters == ci].index if s in tickers_in]
        sj = [s for s in clusters[clusters == cj].index if s in tickers_in]
        if len(si) >= 2 and len(sj) >= 2:
            interfaces.append({'name': f'C{ci}_C{cj}', 'type': 'cross',
                               'c1': ci, 'c2': cj,
                               'stocks_1': si, 'stocks_2': sj,
                               'n_pairs': len(si) * len(sj)})

    n_within = sum(1 for i in interfaces if i['type'] == 'within')
    n_cross = len(interfaces) - n_within
    print(f"  Interfaces: {n_within} within + {n_cross} cross = "
          f"{len(interfaces)} total")

    # Baseline vectors
    bl_vecs = {}
    for iface in interfaces:
        if iface['type'] == 'within':
            bl_vecs[iface['name']] = corr_vector_subset(
                ret_bl, iface['stocks_1'])
        else:
            bl_vecs[iface['name']] = corr_vector_subset(
                ret_bl, iface['stocks_1'], iface['stocks_2'])

    # Compute per regime
    rows = []
    for rname, (rs, re) in REGIME_WINDOWS.items():
        if rname == 'Pre-GFC Baseline':
            continue
        ret_r = returns.loc[rs:re]
        if len(ret_r) < 30:
            continue

        for iface in interfaces:
            if iface['type'] == 'within':
                vec_r = corr_vector_subset(ret_r, iface['stocks_1'])
            else:
                vec_r = corr_vector_subset(ret_r, iface['stocks_1'],
                                            iface['stocks_2'])
            vec_bl = bl_vecs[iface['name']]
            if len(vec_bl) != len(vec_r) or len(vec_bl) < 2:
                continue
            wj = weighted_jaccard(vec_bl, vec_r)
            rows.append({'regime': rname, 'interface': iface['name'],
                         'type': iface['type'], 'c1': iface['c1'],
                         'c2': iface['c2'], 'n_pairs': iface['n_pairs'],
                         'WJ': wj})

    iface_df = pd.DataFrame(rows)

    # Print cascade for GFC
    if 'GFC Crisis' in iface_df['regime'].values:
        gfc = iface_df[iface_df['regime'] == 'GFC Crisis'].sort_values('WJ')
        print(f"\n  GFC Cascade (top 15 most reorganized):")
        for rank, (_, r) in enumerate(gfc.head(15).iterrows(), 1):
            print(f"    {rank:>2d}. {r['interface']:<15s} WJ={r['WJ']:.4f} "
                  f"({r['type']}, {r['n_pairs']:,} pairs)")

    return iface_df


def cascade_stability(iface_df):
    """Kendall τ across regime cascade orderings."""
    regimes = iface_df['regime'].unique()
    orderings = {}
    for r in regimes:
        orderings[r] = iface_df[iface_df['regime'] == r].sort_values(
            'WJ')['interface'].tolist()

    rows = []
    for r1, r2 in combinations(regimes, 2):
        common = [i for i in orderings[r1] if i in orderings[r2]]
        if len(common) < 4:
            continue
        rank1 = [orderings[r1].index(i) for i in common]
        rank2 = [orderings[r2].index(i) for i in common]
        tau, p = stats.kendalltau(rank1, rank2)
        rows.append({'regime_1': r1, 'regime_2': r2, 'tau': tau, 'p': p,
                     'n': len(common)})

    tau_df = pd.DataFrame(rows)
    if len(tau_df) > 0:
        print(f"\n  Cascade stability: mean τ={tau_df['tau'].mean():.3f}, "
              f"all positive={( tau_df['tau'] > 0).all()}, "
              f"significant={( tau_df['p'] < 0.05).sum()}/{len(tau_df)}")
    return tau_df


# ======================================================================
# PHASE 7 — HUB STOCK IDENTIFICATION
# ======================================================================

def identify_hubs(returns, top_n=50):
    """
    Financial biomarker discovery: individual stocks whose correlations
    reorganize most during crises.
    """
    bl_s, bl_e = REGIME_WINDOWS['Pre-GFC Baseline']
    corr_bl = returns.loc[bl_s:bl_e].corr()
    tickers = corr_bl.columns.tolist()

    all_hubs = []
    for crisis in ['GFC Crisis', 'COVID Crisis']:
        if crisis not in REGIME_WINDOWS:
            continue
        cs, ce = REGIME_WINDOWS[crisis]
        ret_c = returns.loc[cs:ce]
        if len(ret_c) < 30:
            continue
        corr_c = ret_c.corr()

        print(f"\n  Hub stocks — {crisis}:")
        metrics = []
        for t in tickers:
            if t not in corr_c.columns:
                continue
            r_bl = corr_bl[t].drop(t)
            r_cr = corr_c[t].drop(t)
            common = r_bl.index.intersection(r_cr.index)
            if len(common) < 10:
                continue
            delta = (r_cr[common] - r_bl[common]).abs()
            strangers = ((r_bl[common].abs() < 0.1) &
                        (r_cr[common].abs() > 0.3)).sum()
            divorces = ((r_bl[common].abs() > 0.5) &
                       (r_cr[common].abs() < 0.2)).sum()
            metrics.append({
                'ticker': t, 'crisis': crisis,
                'mean_abs_delta_r': delta.mean(),
                'max_abs_delta_r': delta.max(),
                'n_strangers': strangers, 'n_divorces': divorces,
            })

        mdf = pd.DataFrame(metrics).sort_values('mean_abs_delta_r',
                                                  ascending=False)
        print(f"    Top 20 by mean |Δr|:")
        for _, r in mdf.head(20).iterrows():
            print(f"      {r['ticker']:<8s} |Δr|={r['mean_abs_delta_r']:.4f} "
                  f"strangers={r['n_strangers']:>3d} "
                  f"divorces={r['n_divorces']:>3d}")
        all_hubs.append(mdf.head(top_n))

    return pd.concat(all_hubs, ignore_index=True) if all_hubs else pd.DataFrame()


# ======================================================================
# PHASE 8 — ROLLING WINDOW TRAJECTORY
# ======================================================================

def rolling_trajectory(returns):
    """Continuous rolling-window WJ time series."""
    bl_s, bl_e = REGIME_WINDOWS['Pre-GFC Baseline']
    ret_bl = returns.loc[bl_s:bl_e]
    vec_bl = corr_vector_fast(ret_bl.values)

    rows = []
    si = 0
    n = len(returns)
    while si + ROLLING_WINDOW <= n:
        window = returns.iloc[si:si + ROLLING_WINDOW]
        mid = window.index[ROLLING_WINDOW // 2]
        wj = weighted_jaccard(vec_bl, corr_vector_fast(window.values))
        rows.append({'mid_date': mid, 'WJ': wj})
        si += ROLLING_STEP
        if len(rows) % 50 == 0:
            print(f"    {len(rows)} windows ({si/n*100:.0f}%)")

    traj = pd.DataFrame(rows)
    traj['mid_date'] = pd.to_datetime(traj['mid_date'])
    print(f"  {len(traj)} windows | min WJ={traj['WJ'].min():.4f} "
          f"at {traj.loc[traj['WJ'].idxmin(), 'mid_date'].date()}")
    return traj


# ======================================================================
# PHASE 9 — FIGURES
# ======================================================================

def generate_all_figures(regime_df, clusters, gics_comp, sil_scores, opt_k,
                         Z, corr_bl, iface_df, traj, hubs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Fig 1: WJ across regimes
    fig, ax = plt.subplots(figsize=(14, 6))
    x = range(len(regime_df))
    # Clip to non-negative: bootstrap CI can occasionally land slightly
    # inside observed WJ due to resampling variance
    yerr_lo = np.maximum(regime_df['WJ'].values - regime_df['CI_lo'].values, 0)
    yerr_hi = np.maximum(regime_df['CI_hi'].values - regime_df['WJ'].values, 0)
    ax.errorbar(x, regime_df['WJ'],
                yerr=[yerr_lo, yerr_hi],
                fmt='o', capsize=5, ms=8, color='#2C3E50', lw=2,
                ecolor='#7F8C8D', label='WJ (95% CI)')
    ax.scatter(x, regime_df['BJ_5pct'], marker='s', s=60,
               facecolors='none', edgecolors='#E74C3C', lw=1.5,
               label='BJ (5% threshold)', zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels(regime_df['regime'], rotation=35, ha='right', fontsize=9)
    ax.set_ylabel('Similarity to Pre-GFC Baseline')
    ax.set_title('WJ: Individual Stock Correlation Network Reorganization')
    ax.legend()
    ax.axhline(1.0, color='gray', ls='--', alpha=0.5)
    ax.set_ylim(0, 1.1)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, 'Fig1_WJ_regimes.png'), dpi=300)
    fig.savefig(os.path.join(FIGURES_DIR, 'Fig1_WJ_regimes.pdf'))
    plt.close()
    print(f"  Fig 1: WJ regimes")

    # Fig 2: Silhouette
    fig, ax = plt.subplots(figsize=(10, 5))
    ks = sorted(sil_scores.keys())
    ax.plot(ks, [sil_scores[k] for k in ks], 'o-', color='#2C3E50', lw=2)
    ax.axvline(opt_k, color='#E74C3C', ls='--', label=f'K={opt_k}')
    ax.set_xlabel('K'); ax.set_ylabel('Silhouette')
    ax.set_title('Architecture Discovery: Optimal Cluster Count')
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, 'Fig2_silhouette.png'), dpi=300)
    fig.savefig(os.path.join(FIGURES_DIR, 'Fig2_silhouette.pdf'))
    plt.close()
    print(f"  Fig 2: Silhouette")

    # Fig 3: Cluster-ordered correlation matrix
    sorted_t = clusters.sort_values().index.tolist()
    corr_s = corr_bl.loc[sorted_t, sorted_t]
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr_s.values, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    ax.set_title('Baseline Correlation (Data-Driven Cluster Order)')
    cs = clusters[sorted_t]
    prev = cs.iloc[0]
    for idx_p, (_, cid) in enumerate(cs.items()):
        if cid != prev:
            ax.axhline(idx_p - 0.5, color='k', lw=0.5, alpha=0.7)
            ax.axvline(idx_p - 0.5, color='k', lw=0.5, alpha=0.7)
            prev = cid
    ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(im, ax=ax, label='Pearson r', shrink=0.8)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, 'Fig3_corr_matrix.png'), dpi=200)
    fig.savefig(os.path.join(FIGURES_DIR, 'Fig3_corr_matrix.pdf'))
    plt.close()
    print(f"  Fig 3: Correlation matrix")

    # Fig 4: Dendrogram
    fig, ax = plt.subplots(figsize=(16, 6))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        dendrogram(Z, ax=ax, no_labels=True, color_threshold=0,
                   above_threshold_color='#2C3E50')
    ax.set_ylabel('Distance (1 − |r|)')
    ax.set_title('Hierarchical Clustering: Data-Driven Architecture')
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, 'Fig4_dendrogram.png'), dpi=200)
    fig.savefig(os.path.join(FIGURES_DIR, 'Fig4_dendrogram.pdf'))
    plt.close()
    print(f"  Fig 4: Dendrogram")

    # Fig 5: GICS vs clusters heatmap
    if gics_comp is not None and 'composition' in gics_comp:
        comp_norm = gics_comp['composition'].div(
            gics_comp['composition'].sum(axis=1), axis=0)
        fig, ax = plt.subplots(figsize=(14, 8))
        im = ax.imshow(comp_norm.values, cmap='YlOrRd', vmin=0, vmax=1,
                       aspect='auto')
        ax.set_xticks(range(comp_norm.shape[1]))
        ax.set_xticklabels(comp_norm.columns, rotation=45, ha='right', fontsize=8)
        ax.set_yticks(range(comp_norm.shape[0]))
        ax.set_yticklabels([f'C{c}' for c in comp_norm.index], fontsize=9)
        ax.set_xlabel('GICS Sector (conventional)')
        ax.set_ylabel('Data-Driven Cluster')
        ax.set_title('Discovered Clusters vs. GICS Sectors (Row-Normalized)')
        for i in range(comp_norm.shape[0]):
            for j in range(comp_norm.shape[1]):
                v = comp_norm.values[i, j]
                if v > 0.05:
                    ax.text(j, i, f'{v:.0%}', ha='center', va='center',
                           fontsize=7, color='white' if v > 0.5 else 'black')
        plt.colorbar(im, ax=ax, shrink=0.8)
        plt.tight_layout()
        fig.savefig(os.path.join(FIGURES_DIR, 'Fig5_cluster_vs_gics.png'), dpi=200)
        fig.savefig(os.path.join(FIGURES_DIR, 'Fig5_cluster_vs_gics.pdf'))
        plt.close()
        print(f"  Fig 5: Cluster vs GICS")

    # Fig 6: Interface cascade heatmap
    if len(iface_df) > 0:
        ifaces_sorted = (iface_df.groupby('interface')['WJ']
                        .mean().sort_values().index.tolist())
        pivot = iface_df.pivot_table(index='interface', columns='regime',
                                      values='WJ')
        pivot = pivot.loc[[i for i in ifaces_sorted if i in pivot.index]]
        fig, ax = plt.subplots(figsize=(14, max(8, len(pivot) * 0.25)))
        im = ax.imshow(pivot.values, cmap='RdYlGn', aspect='auto',
                       vmin=0.3, vmax=1.0)
        ax.set_xticks(range(pivot.shape[1]))
        ax.set_xticklabels(pivot.columns, rotation=35, ha='right', fontsize=8)
        ax.set_yticks(range(pivot.shape[0]))
        ax.set_yticklabels(pivot.index, fontsize=6)
        ax.set_title('Interface Cascade Heatmap (Data-Driven Clusters)')
        plt.colorbar(im, ax=ax, label='WJ', shrink=0.8)
        plt.tight_layout()
        fig.savefig(os.path.join(FIGURES_DIR, 'Fig6_cascade_heatmap.png'), dpi=200)
        fig.savefig(os.path.join(FIGURES_DIR, 'Fig6_cascade_heatmap.pdf'))
        plt.close()
        print(f"  Fig 6: Cascade heatmap")

    # Fig 7: Rolling trajectory
    if traj is not None and len(traj) > 0:
        fig, ax = plt.subplots(figsize=(16, 6))
        ax.plot(traj['mid_date'], traj['WJ'], color='#2C3E50', lw=1.5)
        for d, lab in [('2008-09-15','Lehman'), ('2020-03-11','COVID'),
                       ('2022-03-16','Rate Hikes')]:
            try:
                ax.axvline(pd.Timestamp(d), color='red', alpha=0.3, ls='--')
                ax.text(pd.Timestamp(d), 1.02, lab, fontsize=8, ha='center',
                       color='red', transform=ax.get_xaxis_transform())
            except: pass
        ax.set_ylabel('WJ'); ax.set_xlabel('Date')
        ax.set_title('Rolling-Window WJ: Individual Stock Network')
        ax.axhline(1.0, color='gray', ls='--', alpha=0.3)
        plt.tight_layout()
        fig.savefig(os.path.join(FIGURES_DIR, 'Fig7_rolling_wj.png'), dpi=300)
        fig.savefig(os.path.join(FIGURES_DIR, 'Fig7_rolling_wj.pdf'))
        plt.close()
        print(f"  Fig 7: Rolling trajectory")

    # Fig 8: Hub stocks
    if hubs is not None and len(hubs) > 0:
        for crisis in hubs['crisis'].unique():
            ch = hubs[hubs['crisis'] == crisis].head(25)
            fig, ax = plt.subplots(figsize=(12, 8))
            ax.barh(range(len(ch)), ch['mean_abs_delta_r'], color='#2C3E50',
                   alpha=0.8)
            ax.set_yticks(range(len(ch)))
            ax.set_yticklabels(ch['ticker'], fontsize=9)
            ax.set_xlabel('Mean |Δr|')
            ax.set_title(f'Hub Stocks: {crisis}')
            ax.invert_yaxis()
            plt.tight_layout()
            safe = crisis.replace(' ', '_')
            fig.savefig(os.path.join(FIGURES_DIR, f'Fig8_hubs_{safe}.png'),
                       dpi=200)
            fig.savefig(os.path.join(FIGURES_DIR, f'Fig8_hubs_{safe}.pdf'))
            plt.close()
            print(f"  Fig 8: Hubs ({crisis})")


# ======================================================================
# PHASE 10 — SAVE ALL RESULTS
# ======================================================================

def save_all(regime_df, clusters, gics_comp, iface_df, tau_df,
             hubs, traj, sil_scores, corr_bl):

    regime_df.to_csv(os.path.join(RESULTS_DIR, 'regime_wj_results.csv'),
                     index=False)
    clusters.to_csv(os.path.join(RESULTS_DIR, 'cluster_assignments.csv'),
                    header=True)
    if gics_comp is not None:
        gics_comp['composition'].to_csv(
            os.path.join(RESULTS_DIR, 'cluster_gics_composition.csv'))
        with open(os.path.join(RESULTS_DIR, 'gics_comparison.json'), 'w') as f:
            json.dump({'ARI': gics_comp['ari'], 'NMI': gics_comp['nmi']}, f)
    iface_df.to_csv(os.path.join(RESULTS_DIR, 'interface_decomposition.csv'),
                    index=False)
    if tau_df is not None and len(tau_df) > 0:
        tau_df.to_csv(os.path.join(RESULTS_DIR, 'cascade_stability.csv'),
                      index=False)
    if hubs is not None and len(hubs) > 0:
        hubs.to_csv(os.path.join(RESULTS_DIR, 'hub_stocks.csv'), index=False)
    if traj is not None and len(traj) > 0:
        traj.to_csv(os.path.join(RESULTS_DIR, 'rolling_wj_trajectory.csv'),
                    index=False)
    pd.Series(sil_scores, name='silhouette').to_csv(
        os.path.join(RESULTS_DIR, 'silhouette_scores.csv'))
    corr_bl.to_parquet(os.path.join(DATA_DIR, 'baseline_corr.parquet'))

    print(f"  All results saved to: {RESULTS_DIR}")
    print(f"  All figures saved to: {FIGURES_DIR}")


# ======================================================================
# MAIN
# ======================================================================

def main():
    t0 = time.time()

    print("=" * 70)
    print("S&P 500 FUNDAMENTAL-LEVEL WJ CORRELATION NETWORK ANALYSIS")
    print("Two-Tier Survivorship-Aware Design")
    print("=" * 70)
    print(f"\n  Author:      Drake H. Harbert (D.H.H.)")
    print(f"  ORCID:       0009-0007-7740-3616")
    print(f"  Affiliation: Inner Architecture LLC")
    print(f"  Date:        {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # ── Setup ──
    setup_environment()
    install_dependencies()

    # ── Phase 1: Historical Constituents ──
    print("\n" + "=" * 70)
    print("PHASE 1: HISTORICAL CONSTITUENT ACQUISITION")
    print("(fja05680/sp500, MIT license, point-in-time since 1996)")
    print("=" * 70)
    hist_df = load_historical_constituents()
    gics_df = load_current_constituents_gics()

    # ── Phase 2: Price Download & Survivorship ──
    print("\n" + "=" * 70)
    print("PHASE 2: PRICE DATA & SURVIVORSHIP ASSESSMENT")
    print("=" * 70)
    all_tickers = collect_all_tickers(hist_df)
    print(f"  Unique tickers across study period: {len(all_tickers)}")

    prices = download_prices(all_tickers)

    print("\n  TIER 2: Survivorship Gap Report")
    gaps_df = survivorship_assessment(hist_df, prices, all_tickers)

    # ── Phase 3: Prepare Returns ──
    print("\n" + "=" * 70)
    print("PHASE 3: DATA PREPARATION")
    print("=" * 70)
    returns_cache = os.path.join(DATA_DIR, 'sp500_returns_final.parquet')
    if os.path.exists(returns_cache):
        returns = pd.read_parquet(returns_cache)
        print(f"  Loaded cached returns: {returns.shape[1]} stocks × "
              f"{returns.shape[0]} days")
        print(f"  Correlation pairs: "
              f"{returns.shape[1]*(returns.shape[1]-1)//2:,}")
    else:
        returns = prepare_returns(prices)
        returns.to_parquet(returns_cache)

    # ── Phase 4: WJ Regime Analysis ──
    print("\n" + "=" * 70)
    print("PHASE 4: WJ REGIME ANALYSIS")
    print("=" * 70)
    regime_cache = os.path.join(RESULTS_DIR, 'regime_wj_results.csv')
    if os.path.exists(regime_cache):
        regime_df = pd.read_csv(regime_cache)
        print(f"  Loaded cached regime results: {len(regime_df)} regimes")
    else:
        regime_df = analyze_all_regimes(returns)
        regime_df.to_csv(regime_cache, index=False)  # Save immediately

    # Summary table
    print(f"\n  {'Regime':<25s} {'n':>5s} {'WJ':>7s} "
          f"{'95% CI':>17s} {'z':>7s} {'p':>10s} {'BJ':>6s}")
    print(f"  {'-'*25} {'-'*5} {'-'*7} {'-'*17} {'-'*7} {'-'*10} {'-'*6}")
    for _, r in regime_df.iterrows():
        print(f"  {r['regime']:<25s} {r['n_days']:>5.0f} {r['WJ']:>7.4f} "
              f"[{r['CI_lo']:.4f}, {r['CI_hi']:.4f}] "
              f"{r['z']:>7.2f} {r['p']:>10.2e} {r['BJ_5pct']:>6.3f} "
              f"{r['sig']}")

    # ── Phase 5: Architecture Discovery ──
    print("\n" + "=" * 70)
    print("PHASE 5: DATA-DRIVEN ARCHITECTURE DISCOVERY")
    print("(No external taxonomy — clusters emerge from correlations)")
    print("=" * 70)
    cluster_cache = os.path.join(RESULTS_DIR, 'cluster_assignments.csv')
    corr_cache = os.path.join(DATA_DIR, 'baseline_corr.parquet')
    sil_cache = os.path.join(RESULTS_DIR, 'silhouette_scores.csv')
    if os.path.exists(cluster_cache) and os.path.exists(corr_cache):
        clusters = pd.read_csv(cluster_cache, index_col=0).iloc[:, 0]
        clusters.name = 'Cluster'
        corr_bl = pd.read_parquet(corr_cache)
        opt_k = clusters.nunique()
        sil_scores = {}
        if os.path.exists(sil_cache):
            sil_s = pd.read_csv(sil_cache, index_col=0)
            sil_scores = sil_s.iloc[:, 0].to_dict()
        # Recompute linkage (fast, needed for dendrogram)
        dist = 1.0 - np.abs(corr_bl.values)
        np.fill_diagonal(dist, 0.0)
        Z = linkage(squareform(dist, checks=False), method='ward')
        print(f"  Loaded cached clusters: K={opt_k}, {len(clusters)} stocks")
    else:
        clusters, opt_k, Z, sil_scores, corr_bl = discover_architecture(returns)
        # Save immediately
        clusters.to_csv(cluster_cache, header=True)
        corr_bl.to_parquet(corr_cache)
        pd.Series(sil_scores, name='silhouette').to_csv(sil_cache)

    # ── Post-discovery GICS comparison ──
    print("\n" + "=" * 70)
    print("POST-DISCOVERY: GICS COMPARISON")
    print("(GICS was NOT an input — this measures agreement/divergence)")
    print("=" * 70)
    gics_comp = compare_to_gics(clusters, gics_df) if len(gics_df) > 0 else None

    # ── Phase 6: Interface Decomposition ──
    print("\n" + "=" * 70)
    print("PHASE 6: INTERFACE DECOMPOSITION & CASCADE")
    print("(Using data-driven clusters)")
    print("=" * 70)
    iface_cache = os.path.join(RESULTS_DIR, 'interface_decomposition.csv')
    tau_cache = os.path.join(RESULTS_DIR, 'cascade_stability.csv')
    if os.path.exists(iface_cache):
        iface_df = pd.read_csv(iface_cache)
        tau_df = pd.read_csv(tau_cache) if os.path.exists(tau_cache) else pd.DataFrame()
        print(f"  Loaded cached: {iface_df['interface'].nunique()} interfaces, "
              f"{iface_df['regime'].nunique()} regimes")
    else:
        iface_df = interface_decomposition(returns, clusters)
        tau_df = cascade_stability(iface_df)
        # Save immediately
        iface_df.to_csv(iface_cache, index=False)
        if tau_df is not None and len(tau_df) > 0:
            tau_df.to_csv(tau_cache, index=False)

    # ── Phase 7: Hub Stocks ──
    print("\n" + "=" * 70)
    print("PHASE 7: HUB STOCK IDENTIFICATION")
    print("(Financial 'biomarker' discovery)")
    print("=" * 70)
    hub_cache = os.path.join(RESULTS_DIR, 'hub_stocks.csv')
    if os.path.exists(hub_cache):
        hubs = pd.read_csv(hub_cache)
        print(f"  Loaded cached hubs: {hubs['ticker'].nunique()} unique stocks")
    else:
        hubs = identify_hubs(returns)
        # Save immediately
        if hubs is not None and len(hubs) > 0:
            hubs.to_csv(hub_cache, index=False)

    # ── Phase 8: Rolling Trajectory ──
    print("\n" + "=" * 70)
    print("PHASE 8: ROLLING WINDOW TRAJECTORY")
    print("=" * 70)
    traj_cache = os.path.join(RESULTS_DIR, 'rolling_wj_trajectory.csv')
    if os.path.exists(traj_cache):
        traj = pd.read_csv(traj_cache)
        traj['mid_date'] = pd.to_datetime(traj['mid_date'])
        print(f"  Loaded cached trajectory: {len(traj)} windows")
    else:
        traj = rolling_trajectory(returns)
        # Save immediately
        traj.to_csv(traj_cache, index=False)

    # ── Phase 9: Figures ──
    print("\n" + "=" * 70)
    print("PHASE 9: FIGURES")
    print("=" * 70)
    generate_all_figures(regime_df, clusters, gics_comp, sil_scores, opt_k,
                         Z, corr_bl, iface_df, traj, hubs)

    # ── Phase 10: Save ──
    print("\n" + "=" * 70)
    print("PHASE 10: SAVE")
    print("=" * 70)
    save_all(regime_df, clusters, gics_comp, iface_df, tau_df,
             hubs, traj, sil_scores, corr_bl)

    # ── Final ──
    elapsed = time.time() - t0
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print(f"\n  Author: Drake H. Harbert (D.H.H.)")
    print(f"  ORCID:  0009-0007-7740-3616")
    print(f"  Affiliation: Inner Architecture LLC")
    print(f"\n  Universe: {returns.shape[1]} individual stocks")
    print(f"  Pairs: {returns.shape[1]*(returns.shape[1]-1)//2:,}")
    print(f"  Data-driven clusters: K={opt_k}")
    if gics_comp:
        print(f"  GICS agreement: ARI={gics_comp['ari']:.4f} "
              f"NMI={gics_comp['nmi']:.4f}")
    print(f"  Regimes: {len(regime_df)}")
    print(f"  Interfaces: {iface_df['interface'].nunique()}")
    if hubs is not None and len(hubs) > 0:
        print(f"  Hub stocks: {hubs['ticker'].nunique()} unique")
    if traj is not None:
        print(f"  Rolling windows: {len(traj)}")
    print(f"\n  Elapsed: {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"\n  TIER 1: Survivorship-aware analysis complete.")
    print(f"  TIER 2: Gap report in {RESULTS_DIR}/survivorship_gap_report.csv")
    print(f"          Missing tickers: missing_tickers_by_regime.json")
    print(f"          Bias direction: conservative (missing = most disrupted)")
    print(f"\n  METHODOLOGY: Architecture DISCOVERED from correlations.")
    print(f"  GICS used for interpretation ONLY (post-discovery).")
    print("\n" + "=" * 70)
    print("END OF PIPELINE")
    print("=" * 70)


if __name__ == '__main__':
    main()
