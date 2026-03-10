#!/usr/bin/env python3
"""
================================================================================
PIPELINE 02 — WJ-NATIVE FRAMEWORK: COMPLETE UNIFIED ANALYSIS
================================================================================

Author:       Drake H. Harbert (D.H.H.)
Affiliation:  Inner Architecture LLC, Canton, OH 44721
ORCID:        0009-0007-7740-3616
Contact:      Drake@innerarchitecturellc.com

REQUIRES: Pipeline_01_Data_Acquisition.py outputs

PHASES:
    Phase 1:  Rolling WJ Trajectory (264 windows)
    Phase 2:  WJ-Native Regime Detection (threshold, minima, CUSUM)
    Phase 3:  WJ-Native Baseline Construction (pool normal-state data)
    Phase 4:  WJ Fingerprint Clustering (K=6, silhouette=0.228)
    Phase 5:  Fingerprint Reorganization vs Native Baseline
    Phase 6:  Natural Threshold Discovery (gap + profile clustering)
    Phase 7:  Cascade Decomposition vs Native Baseline
    Phase 8:  Persistent High-Reorganization Stock Identification
    Phase 9:  Permutation Null Models (regime + stock + natural group)
    Phase 10: Figures

One metric. Five analytical levels. Zero external impositions.

ENVIRONMENT:
    Google Colaboratory | 12GB RAM | Mounted Google Drive
================================================================================
"""

import os, time, json, warnings
from datetime import datetime
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import argrelextrema
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.cluster.vq import kmeans2

warnings.filterwarnings('ignore')
SEED = 42
np.random.seed(SEED)

PROJECT   = '/content/drive/MyDrive/financial_wj_fundamental'
DATA_DIR  = os.path.join(PROJECT, 'data')
CACHE_DIR = os.path.join(PROJECT, 'cache')
RES_DIR   = os.path.join(PROJECT, 'results')
FIG_DIR   = os.path.join(PROJECT, 'figures')

ROLLING_WINDOW = 252
ROLLING_STEP   = 21

MANUAL_REGIMES = {
    'Pre-GFC Baseline':    ('2003-01-02','2007-07-31'),
    'GFC Crisis':          ('2007-08-01','2009-03-31'),
    'Post-GFC Recovery':   ('2009-04-01','2013-05-31'),
    'QE Stimulus':         ('2013-06-01','2018-01-31'),
    'Rate Hiking':         ('2018-02-01','2020-01-31'),
    'COVID Crisis':        ('2020-02-01','2020-12-31'),
    'Post-COVID Stimulus': ('2021-01-01','2022-03-31'),
    'Tightening':          ('2022-04-01','2024-01-31'),
    'Recent':              ('2024-02-01','2025-12-31'),
}
CRISIS_NAMES = ['GFC Crisis', 'COVID Crisis', 'Tightening']

# ── Helpers ──────────────────────────────────────────────────────────

def setup():
    try:
        from google.colab import drive
        drive.mount('/content/drive')
    except: pass
    for d in [RES_DIR, FIG_DIR,
              os.path.join(RES_DIR, 'wj_native_baseline'),
              os.path.join(RES_DIR, 'wj_native_clustering'),
              os.path.join(RES_DIR, 'wj_native_threshold')]:
        os.makedirs(d, exist_ok=True)

def weighted_jaccard(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m = np.isnan(a) | np.isnan(b)
    if m.any():
        a = a.copy(); b = b.copy()
        a[m] = 0.; b[m] = 0.
    d = np.sum(np.maximum(a, b))
    return np.sum(np.minimum(a, b)) / d if d > 0 else 1.0

def corr_vector(vals):
    c = np.corrcoef(vals, rowvar=False)
    np.nan_to_num(c, copy=False, nan=0.0)
    n = c.shape[0]
    mask = np.triu(np.ones((n,n), dtype=bool), k=1)
    return np.abs(c[mask])

def load_returns():
    r = pd.read_parquet(os.path.join(DATA_DIR, 'sp500_returns_final.parquet'))
    print(f"  Returns: {r.shape[1]} stocks × {r.shape[0]} days")
    return r

def load_gics():
    p = os.path.join(CACHE_DIR, 'sp500_current_gics.csv')
    if not os.path.exists(p): return {}, {}, set()
    df = pd.read_csv(p)
    gics, names, current = {}, {}, set()
    sym = next((c for c in df.columns if 'symbol' in c.lower() or 'ticker' in c.lower()), None)
    sec = next((c for c in df.columns if 'sector' in c.lower() and 'sub' not in c.lower()), None)
    nm  = next((c for c in df.columns if 'security' in c.lower() or 'name' in c.lower()), None)
    if sym:
        for _, row in df.iterrows():
            t = str(row[sym]).strip()
            for f in [t, t.replace('.','-')]:
                current.add(f)
                if sec: gics[f] = str(row[sec])
                if nm: names[f] = str(row[nm])
    return gics, names, current


# ══════════════════════════════════════════════════════════════════════
# PHASE 1: ROLLING WJ TRAJECTORY
# ══════════════════════════════════════════════════════════════════════

def phase1_trajectory(returns):
    cache = os.path.join(RES_DIR, 'rolling_wj_trajectory.csv')
    if os.path.exists(cache):
        traj = pd.read_csv(cache)
        traj['mid_date'] = pd.to_datetime(traj['mid_date'])
        print(f"  Phase 1 cached: {len(traj)} windows")
        return traj

    print("\n  Phase 1: Rolling WJ Trajectory")
    n = len(returns)
    ref_vals = returns.iloc[:ROLLING_WINDOW].values
    ref_vec = corr_vector(ref_vals)

    rows = []
    i = 0
    while i + ROLLING_WINDOW <= n:
        w = returns.iloc[i:i+ROLLING_WINDOW]
        vec = corr_vector(w.values)
        wj = weighted_jaccard(ref_vec, vec)
        mid = w.index[ROLLING_WINDOW // 2]
        rows.append({'window': len(rows), 'mid_date': mid, 'WJ': wj})
        i += ROLLING_STEP

    traj = pd.DataFrame(rows)
    traj.to_csv(cache, index=False)
    print(f"    {len(traj)} windows computed")
    return traj


# ══════════════════════════════════════════════════════════════════════
# PHASE 2: WJ-NATIVE REGIME DETECTION
# ══════════════════════════════════════════════════════════════════════

def phase2_regime_detection(traj):
    print("\n  Phase 2: WJ-Native Regime Detection")
    wj = traj['WJ'].values
    dates = traj['mid_date'].values
    mu, sigma = wj.mean(), wj.std()

    states = np.where(wj < mu - 2*sigma, 'severe_crisis',
             np.where(wj < mu - sigma, 'mild_crisis',
             np.where(wj < mu, 'stress', 'normal')))
    traj['state'] = states

    # Crisis episodes
    eps = []
    in_cr = False
    for i in range(len(wj)):
        if wj[i] < mu - sigma and not in_cr:
            in_cr = True; start = i
        elif wj[i] >= mu - sigma and in_cr:
            in_cr = False
            eps.append({
                'start': pd.Timestamp(dates[start]),
                'end': pd.Timestamp(dates[i-1]),
                'min_wj': wj[start:i].min(),
                'min_date': pd.Timestamp(dates[start + np.argmin(wj[start:i])]),
                'n_windows': i - start,
            })
    if in_cr:
        eps.append({
            'start': pd.Timestamp(dates[start]),
            'end': pd.Timestamp(dates[-1]),
            'min_wj': wj[start:].min(),
            'min_date': pd.Timestamp(dates[start + np.argmin(wj[start:])]),
            'n_windows': len(wj) - start,
        })

    n_norm = (states == 'normal').sum()
    print(f"    Normal: {n_norm}/{len(wj)} ({n_norm/len(wj)*100:.1f}%)")
    print(f"    Crisis episodes: {len(eps)}")
    for i, e in enumerate(eps, 1):
        print(f"      {i}. {e['start'].strftime('%Y-%m-%d')} – "
              f"{e['end'].strftime('%Y-%m-%d')}  min WJ={e['min_wj']:.4f}")

    # Compare to manual
    for name, (s, e) in MANUAL_REGIMES.items():
        if 'Crisis' not in name: continue
        ms = pd.Timestamp(s)
        for ep in eps:
            if ep['start'] <= pd.Timestamp(e) and ep['end'] >= ms:
                lead = (ms - ep['start']).days
                print(f"    {name}: WJ onset {'%+d days' % lead}")

    pd.DataFrame(eps).to_csv(
        os.path.join(RES_DIR, 'wj_native_baseline', 'detected_regimes.csv'),
        index=False)
    traj.to_csv(
        os.path.join(RES_DIR, 'wj_native_baseline', 'trajectory_with_states.csv'),
        index=False)
    return traj, eps


# ══════════════════════════════════════════════════════════════════════
# PHASE 3: WJ-NATIVE BASELINE CONSTRUCTION
# ══════════════════════════════════════════════════════════════════════

def phase3_native_baseline(returns, traj):
    cache = os.path.join(RES_DIR, 'wj_native_baseline', 'native_baseline_corr.parquet')
    if os.path.exists(cache):
        corr_native = pd.read_parquet(cache)
        print(f"  Phase 3 cached: {corr_native.shape[0]} stocks")
        return corr_native

    print("\n  Phase 3: WJ-Native Baseline Construction")
    normal_dates = set()
    normal_idx = traj[traj['state'] == 'normal'].index.tolist()
    for i in normal_idx:
        s = i * ROLLING_STEP
        e = min(s + ROLLING_WINDOW, len(returns))
        if s < len(returns):
            normal_dates.update(returns.index[s:e])

    ret_norm = returns.loc[returns.index.isin(sorted(normal_dates))]
    corr_native = ret_norm.corr()

    print(f"    Normal-state days: {len(normal_dates)}")
    print(f"    Mean |r|: {np.abs(corr_native.values[np.triu_indices(len(corr_native),1)]).mean():.4f}")

    corr_native.to_parquet(cache)
    return corr_native


# ══════════════════════════════════════════════════════════════════════
# PHASE 4: WJ FINGERPRINT CLUSTERING
# ══════════════════════════════════════════════════════════════════════

def phase4_clustering(corr_native):
    cache = os.path.join(RES_DIR, 'wj_native_clustering', 'wj_native_clusters.csv')
    if os.path.exists(cache):
        cl = pd.read_csv(cache, index_col=0).iloc[:,0]
        print(f"  Phase 4 cached: K={cl.nunique()}")
        return cl

    print("\n  Phase 4: WJ Fingerprint Clustering")
    tickers = corr_native.columns.tolist()
    n = len(tickers)
    abs_corr = corr_native.abs()

    # WJ fingerprint similarity matrix
    wj_sim = np.ones((n, n))
    for i in range(n):
        fp_i = abs_corr.iloc[i].values.copy(); fp_i[i] = 0.
        for j in range(i+1, n):
            fp_j = abs_corr.iloc[j].values.copy(); fp_j[j] = 0.
            w = weighted_jaccard(fp_i, fp_j)
            wj_sim[i,j] = w; wj_sim[j,i] = w
        if (i+1) % 50 == 0:
            print(f"    {i+1}/{n}")

    dist = np.maximum(1.0 - wj_sim, 0.)
    np.fill_diagonal(dist, 0.)
    dist = (dist + dist.T) / 2.

    Z = linkage(squareform(dist, checks=False), method='ward')

    # Silhouette scan
    from sklearn.metrics import silhouette_score
    best_k, best_s = 6, -1
    for k in range(5, 25):
        labels = fcluster(Z, k, criterion='maxclust')
        if len(set(labels)) < 2: continue
        s = silhouette_score(dist, labels, metric='precomputed')
        if s > best_s:
            best_s = s; best_k = k

    labels = fcluster(Z, best_k, criterion='maxclust')
    clusters = pd.Series(labels, index=tickers, name='WJ_Cluster')

    print(f"    K={best_k}, silhouette={best_s:.4f}")
    for c in sorted(clusters.unique()):
        print(f"    Cluster {c}: {(clusters==c).sum()} stocks")

    clusters.to_csv(cache)

    # GICS comparison
    gics, _, _ = load_gics()
    if gics:
        from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
        matched = [(clusters[t], gics[t]) for t in clusters.index if t in gics]
        if matched:
            ari = adjusted_rand_score([m[0] for m in matched], [m[1] for m in matched])
            nmi = normalized_mutual_info_score([m[0] for m in matched], [m[1] for m in matched])
            print(f"    GICS: ARI={ari:.3f}, NMI={nmi:.3f}")

    return clusters


# ══════════════════════════════════════════════════════════════════════
# PHASE 5: FINGERPRINT REORGANIZATION
# ══════════════════════════════════════════════════════════════════════

def phase5_reorganization(returns, corr_native):
    cache = os.path.join(RES_DIR, 'wj_native_baseline', 'fp_reorganization_native.csv')
    if os.path.exists(cache):
        fp = pd.read_csv(cache)
        print(f"  Phase 5 cached: {fp['ticker'].nunique()} stocks × {fp['crisis'].nunique()} crises")
        return fp

    print("\n  Phase 5: Fingerprint Reorganization vs Native Baseline")
    tickers = corr_native.columns.tolist()

    bl_fps = {}
    for t in tickers:
        fp = corr_native[t].abs().values.copy()
        fp[tickers.index(t)] = 0.
        bl_fps[t] = fp

    rows = []
    for crisis in CRISIS_NAMES:
        cs, ce = MANUAL_REGIMES[crisis]
        ret_cr = returns.loc[cs:ce]
        if len(ret_cr) < 30: continue
        corr_cr = ret_cr.corr()
        print(f"    {crisis} (n={len(ret_cr)})")

        for t in tickers:
            if t not in corr_cr.columns: continue
            cr_fp = corr_cr[t].abs().values.copy()
            cr_fp[tickers.index(t)] = 0.
            wj = weighted_jaccard(bl_fps[t], cr_fp)

            bl_mean = corr_native[t].drop(t).abs().mean()
            cr_mean = corr_cr[t].drop(t, errors='ignore').abs().mean()

            bl_o = corr_native[t].drop(t)
            cr_o = corr_cr[t].drop(t, errors='ignore')
            ci = bl_o.index.intersection(cr_o.index)
            strangers = ((bl_o[ci].abs() < 0.1) & (cr_o[ci].abs() > 0.3)).sum()

            rows.append({
                'ticker': t, 'crisis': crisis,
                'fp_wj': wj, 'fp_reorganization': 1. - wj,
                'bl_mean_r': bl_mean, 'cr_mean_r': cr_mean,
                'n_strangers': strangers,
            })

    fp = pd.DataFrame(rows)
    fp.to_csv(cache, index=False)

    # Top 5 per crisis
    for crisis in CRISIS_NAMES:
        sub = fp[fp['crisis']==crisis].nlargest(5, 'fp_reorganization')
        print(f"    {crisis} top 5:")
        for _, r in sub.iterrows():
            print(f"      {r['ticker']:<8s} reorg={r['fp_reorganization']:.3f}")

    return fp


# ══════════════════════════════════════════════════════════════════════
# PHASE 6: NATURAL THRESHOLD DISCOVERY
# ══════════════════════════════════════════════════════════════════════

def phase6_threshold(fp_df):
    print("\n  Phase 6: Natural Threshold Discovery")
    avg = fp_df.groupby('ticker')['fp_reorganization'].mean().sort_values(ascending=False)
    vals = avg.values
    tks = avg.index.tolist()

    # Gap analysis
    gaps = np.abs(np.diff(vals))
    top_idx = np.argmax(gaps)
    gap_n = top_idx + 1
    gap_tickers = tks[:gap_n]

    print(f"    Largest gap at position {gap_n}: {gaps[top_idx]:.4f}")
    print(f"    Boundary: {vals[top_idx]:.4f} → {vals[top_idx+1]:.4f}")
    print(f"    Stocks above: {gap_tickers}")

    # WJ profile clustering on top 50
    top50 = avg.head(50).index.tolist()
    profiles = {}
    for t in top50:
        p = []
        for crisis in CRISIS_NAMES:
            sub = fp_df[(fp_df['ticker']==t) & (fp_df['crisis']==crisis)]
            p.append(sub['fp_reorganization'].iloc[0] if len(sub)>0 else 0.)
        profiles[t] = np.array(p)

    n50 = len(top50)
    sim = np.ones((n50, n50))
    for i in range(n50):
        for j in range(i+1, n50):
            w = weighted_jaccard(profiles[top50[i]], profiles[top50[j]])
            sim[i,j] = w; sim[j,i] = w

    d50 = np.maximum(1. - sim, 0.); np.fill_diagonal(d50, 0.)
    d50 = (d50 + d50.T) / 2.
    Z = linkage(squareform(d50, checks=False), method='ward')
    mg = np.diff(Z[:,2])
    nat_k = max(2, min(10, n50 - np.argmax(mg) - 1))

    labels = fcluster(Z, nat_k, criterion='maxclust')
    pc = pd.Series(labels, index=top50)

    # Find cluster with highest mean reorg
    best_cid = max(pc.unique(), key=lambda c: avg[pc[pc==c].index].mean())
    wj_group = pc[pc==best_cid].index.tolist()

    print(f"    WJ profile clustering: K={nat_k}")
    print(f"    Top cluster: {len(wj_group)} stocks — {wj_group}")
    print(f"    Mean reorg: {avg[wj_group].mean():.3f}")

    # Convergence check
    if set(gap_tickers) == set(wj_group):
        print(f"    ✓ CONVERGENT: both methods found same {len(wj_group)} stocks")
    else:
        overlap = set(gap_tickers) & set(wj_group)
        print(f"    Overlap: {len(overlap)}/{max(len(gap_tickers),len(wj_group))}")

    # Save
    pd.Series(wj_group, name='ticker').to_csv(
        os.path.join(RES_DIR, 'wj_native_threshold', 'natural_group.csv'),
        index=False)

    return wj_group, gap_tickers, avg


# ══════════════════════════════════════════════════════════════════════
# PHASE 7: CASCADE DECOMPOSITION
# ══════════════════════════════════════════════════════════════════════

def phase7_cascade(returns, corr_native, clusters):
    print("\n  Phase 7: Cascade Decomposition vs Native Baseline")
    cids = sorted(clusters.unique())
    tickers_in = set(returns.columns)

    interfaces = []
    for c in cids:
        stks = [s for s in clusters[clusters==c].index if s in tickers_in]
        if len(stks) >= 3:
            interfaces.append({'name': f'WJ{c}_within', 'type': 'within',
                               's1': stks, 's2': None})
    for ci, cj in combinations(cids, 2):
        si = [s for s in clusters[clusters==ci].index if s in tickers_in]
        sj = [s for s in clusters[clusters==cj].index if s in tickers_in]
        if len(si)>=2 and len(sj)>=2:
            interfaces.append({'name': f'WJ{ci}_WJ{cj}', 'type': 'cross',
                               's1': si, 's2': sj})

    def get_vec(corr_df, iface):
        if iface['type'] == 'within':
            sub = corr_df.loc[iface['s1'], iface['s1']].values
            np.nan_to_num(sub, copy=False, nan=0.)
            n = sub.shape[0]
            return np.abs(sub[np.triu_indices(n, 1)])
        else:
            all_s = iface['s1'] + iface['s2']
            sub = corr_df.loc[all_s, all_s].values
            np.nan_to_num(sub, copy=False, nan=0.)
            ni = len(iface['s1'])
            return np.array([abs(sub[i,j]) for i in range(ni)
                            for j in range(ni, ni+len(iface['s2']))])

    bl_vecs = {i['name']: get_vec(corr_native, i) for i in interfaces}

    rows = []
    for rname in CRISIS_NAMES:
        cs, ce = MANUAL_REGIMES[rname]
        ret_r = returns.loc[cs:ce]
        if len(ret_r) < 30: continue
        corr_r = ret_r.corr()
        for iface in interfaces:
            vr = get_vec(corr_r, iface)
            vb = bl_vecs[iface['name']]
            if len(vb) != len(vr) or len(vb) < 2: continue
            rows.append({'regime': rname, 'interface': iface['name'],
                         'type': iface['type'],
                         'WJ': weighted_jaccard(vb, vr)})

    idf = pd.DataFrame(rows)

    # Cascade stability
    regs = idf['regime'].unique()
    ords = {r: idf[idf['regime']==r].sort_values('WJ')['interface'].tolist()
            for r in regs}
    taus = []
    for r1, r2 in combinations(regs, 2):
        common = [i for i in ords[r1] if i in ords[r2]]
        if len(common) >= 4:
            rk1 = [ords[r1].index(i) for i in common]
            rk2 = [ords[r2].index(i) for i in common]
            tau, p = stats.kendalltau(rk1, rk2)
            taus.append(tau)

    mean_tau = np.mean(taus) if taus else 0.
    print(f"    Interfaces: {len(interfaces)}")
    print(f"    Cascade stability: mean τ = {mean_tau:.3f}")

    # GFC cascade top 5
    if 'GFC Crisis' in idf['regime'].values:
        gfc = idf[idf['regime']=='GFC Crisis'].sort_values('WJ').head(5)
        print(f"    GFC top 5:")
        for _, r in gfc.iterrows():
            print(f"      {r['interface']:<18s} WJ={r['WJ']:.4f}")

    idf.to_csv(os.path.join(RES_DIR, 'wj_native_baseline', 'cascade_native.csv'),
               index=False)
    return idf, mean_tau


# ══════════════════════════════════════════════════════════════════════
# PHASE 8: PERSISTENT STOCKS
# ══════════════════════════════════════════════════════════════════════

def phase8_persistent(fp_df, current_sp500, names):
    print("\n  Phase 8: Persistent High-Reorganization Stocks")
    n = fp_df['ticker'].nunique()
    top_n = int(n * 0.10)

    top_sets = {}
    for crisis in CRISIS_NAMES:
        sub = fp_df[fp_df['crisis']==crisis]
        top_sets[crisis] = set(sub.nlargest(top_n, 'fp_reorganization')['ticker'])

    persistent = top_sets[CRISIS_NAMES[0]]
    for crisis in CRISIS_NAMES[1:]:
        persistent &= top_sets[crisis]

    rows = []
    for t in sorted(persistent):
        sd = fp_df[fp_df['ticker']==t]
        rows.append({
            'ticker': t,
            'company': names.get(t, '?')[:30],
            'mean_reorg': sd['fp_reorganization'].mean(),
            'bl_mean_r': sd['bl_mean_r'].iloc[0],
            'in_current': t in current_sp500,
        })

    pdf = pd.DataFrame(rows).sort_values('mean_reorg', ascending=False)
    n_curr = pdf['in_current'].sum()
    print(f"    Persistent: {len(pdf)} ({n_curr} current, {len(pdf)-n_curr} ghost)")
    for _, r in pdf.iterrows():
        cur = "YES" if r['in_current'] else "no"
        print(f"      {r['ticker']:<8s} {r['company']:<30s} "
              f"reorg={r['mean_reorg']:.3f} {cur}")

    pdf.to_csv(os.path.join(RES_DIR, 'wj_native_baseline', 'persistent_native.csv'),
               index=False)
    return pdf


# ══════════════════════════════════════════════════════════════════════
# PHASE 9: PERMUTATION NULL MODELS
# ══════════════════════════════════════════════════════════════════════

def phase9_null_models(returns, corr_native, natural_group):
    print("\n  Phase 9: Permutation Null Models")
    tickers = corr_native.columns.tolist()
    mask = np.triu(np.ones(corr_native.shape, dtype=bool), k=1)
    vec_native = np.abs(corr_native.values[mask])

    # 9A: Regime-level (5,000 permutations)
    print("\n    9A: Regime-level (5,000 permutations)")
    for rname in CRISIS_NAMES:
        cs, ce = MANUAL_REGIMES[rname]
        ret_r = returns.loc[cs:ce]
        if len(ret_r) < 30: continue
        vec_r = corr_vector(ret_r.values)
        wj_obs = weighted_jaccard(vec_native, vec_r)

        common = sorted(set(returns.columns))
        bl_vals = returns.loc[returns.index.isin(
            sorted(set(returns.index)))].values  # full dataset for pooling
        n_bl = len(returns.loc[MANUAL_REGIMES['Pre-GFC Baseline'][0]:
                                MANUAL_REGIMES['Pre-GFC Baseline'][1]])
        pooled = returns[common].values
        n_tot = pooled.shape[0]
        n_r = len(ret_r)

        null_wj = np.zeros(5000)
        for p in range(5000):
            idx = np.random.permutation(n_tot)
            p1 = pooled[idx[:n_bl]]
            p2 = pooled[idx[n_bl:n_bl+n_r]]
            null_wj[p] = weighted_jaccard(corr_vector(p1), corr_vector(p2))

        mu, sig = null_wj.mean(), null_wj.std()
        z = (wj_obs - mu) / sig if sig > 0 else 0
        pv = np.mean(null_wj <= wj_obs)
        print(f"      {rname}: WJ={wj_obs:.4f}, z={z:.2f}, p={pv:.2e}")

    # 9B: Stock-level mean (1,000 permutations)
    print("\n    9B: Stock-level fingerprint reorganization (1,000 permutations)")
    bl_fps = {}
    for t in tickers:
        fp = corr_native[t].abs().values.copy()
        fp[tickers.index(t)] = 0.
        bl_fps[t] = fp

    crisis_sizes = [len(returns.loc[MANUAL_REGIMES[c][0]:MANUAL_REGIMES[c][1]])
                     for c in CRISIS_NAMES]

    obs_reorgs = []
    for cname in CRISIS_NAMES:
        cs, ce = MANUAL_REGIMES[cname]
        corr_cr = returns.loc[cs:ce].corr()
        for t in tickers:
            if t not in corr_cr.columns: continue
            cr_fp = corr_cr[t].abs().values.copy()
            cr_fp[tickers.index(t)] = 0.
            obs_reorgs.append(1. - weighted_jaccard(bl_fps[t], cr_fp))

    obs_mean = np.mean(obs_reorgs)
    n_total = len(returns)
    null_means = np.zeros(1000)

    for p in range(1000):
        perm_reorgs = []
        for cs_size in crisis_sizes:
            start = np.random.randint(0, max(1, n_total - cs_size))
            fake = returns.iloc[start:start+cs_size]
            if len(fake) < 30: continue
            fc = fake.corr()
            for t in tickers:
                if t not in fc.columns: continue
                cr_fp = fc[t].abs().values.copy()
                cr_fp[tickers.index(t)] = 0.
                perm_reorgs.append(1. - weighted_jaccard(bl_fps[t], cr_fp))
        if perm_reorgs:
            null_means[p] = np.mean(perm_reorgs)
        if (p+1) % 200 == 0:
            print(f"        {p+1}/1000")

    z_m = (obs_mean - null_means.mean()) / null_means.std() if null_means.std()>0 else 0
    p_m = np.mean(null_means >= obs_mean)
    print(f"      Full market: obs={obs_mean:.4f}, z={z_m:.2f}, p={p_m:.4f}")

    # 9C: Natural group (1,000 permutations)
    print(f"\n    9C: Natural group ({len(natural_group)} stocks, 1,000 permutations)")
    grp = [t for t in natural_group if t in bl_fps]
    obs_grp = []
    for cname in CRISIS_NAMES:
        cs, ce = MANUAL_REGIMES[cname]
        corr_cr = returns.loc[cs:ce].corr()
        for t in grp:
            if t not in corr_cr.columns: continue
            cr_fp = corr_cr[t].abs().values.copy()
            cr_fp[tickers.index(t)] = 0.
            obs_grp.append(1. - weighted_jaccard(bl_fps[t], cr_fp))

    obs_grp_mean = np.mean(obs_grp)
    null_grp = np.zeros(1000)

    for p in range(1000):
        pg = []
        for cs_size in crisis_sizes:
            start = np.random.randint(0, max(1, n_total - cs_size))
            fake = returns.iloc[start:start+cs_size]
            if len(fake) < 30: continue
            fc = fake.corr()
            for t in grp:
                if t not in fc.columns: continue
                cr_fp = fc[t].abs().values.copy()
                cr_fp[tickers.index(t)] = 0.
                pg.append(1. - weighted_jaccard(bl_fps[t], cr_fp))
        if pg:
            null_grp[p] = np.mean(pg)
        if (p+1) % 200 == 0:
            print(f"        {p+1}/1000")

    z_g = (obs_grp_mean - null_grp.mean()) / null_grp.std() if null_grp.std()>0 else 0
    p_g = np.mean(null_grp >= obs_grp_mean)
    print(f"      Natural group: obs={obs_grp_mean:.4f}, z={z_g:.2f}, p={p_g:.4f}")

    results = {'market_z': z_m, 'market_p': p_m,
               'group_z': z_g, 'group_p': p_g}
    pd.DataFrame([results]).to_csv(
        os.path.join(RES_DIR, 'wj_native_baseline', 'null_models.csv'),
        index=False)
    return results


# ══════════════════════════════════════════════════════════════════════
# PHASE 10: FIGURES
# ══════════════════════════════════════════════════════════════════════

def phase10_figures(traj, fp_df, avg, natural_group, names, current):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Fig1: Trajectory with states
    fig, ax = plt.subplots(figsize=(16,6))
    colors = {'normal':'#27AE60','stress':'#F39C12',
              'mild_crisis':'#E67E22','severe_crisis':'#E74C3C'}
    for st, col in colors.items():
        m = traj['state']==st
        ax.scatter(traj.loc[m,'mid_date'], traj.loc[m,'WJ'],
                   c=col, s=15, alpha=.7, label=st.replace('_',' ').title())
    ax.axhline(traj['WJ'].mean(), color='gray', ls='--', alpha=.5)
    ax.set_ylabel('WJ'); ax.set_title('WJ Trajectory: Data-Defined Regime States')
    ax.legend(fontsize=8); plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'Fig1_trajectory.png'), dpi=300)
    fig.savefig(os.path.join(FIG_DIR, 'Fig1_trajectory.pdf'))
    plt.close(); print("    Fig1: Trajectory")

    # Fig2: Top 30 stocks
    curr = avg[avg.index.isin(current)]
    top30 = curr.head(30)
    fig, ax = plt.subplots(figsize=(12,10))
    labels = [f"{t} ({names.get(t,'')[:20]})" for t in top30.index]
    t90 = curr.quantile(0.9)
    cols = ['#E74C3C' if v>t90 else '#2C3E50' for v in top30.values]
    ax.barh(range(len(top30)), top30.values, color=cols, alpha=.8)
    ax.set_yticks(range(len(top30))); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel('Mean Fingerprint Reorganization')
    ax.set_title('Top 30 Current S&P 500 by Fingerprint Reorganization')
    ax.invert_yaxis(); plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'Fig2_top30.png'), dpi=200)
    fig.savefig(os.path.join(FIG_DIR, 'Fig2_top30.pdf'))
    plt.close(); print("    Fig2: Top 30")

    # Fig3: Reorg distribution
    fig, ax = plt.subplots(figsize=(12,5))
    ax.hist(avg.values, bins=80, color='#2C3E50', alpha=.8, edgecolor='white')
    ax.axvline(avg.median(), color='red', ls='--', label=f'Median={avg.median():.3f}')
    ax.set_xlabel('Mean Fingerprint Reorganization'); ax.set_ylabel('Count')
    ax.set_title('Distribution of Fingerprint Reorganization (478 Stocks)')
    # Mark natural group
    for t in natural_group:
        if t in avg:
            ax.axvline(avg[t], color='#E74C3C', alpha=.5, lw=2)
    ax.legend(); plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'Fig3_distribution.png'), dpi=300)
    fig.savefig(os.path.join(FIG_DIR, 'Fig3_distribution.pdf'))
    plt.close(); print("    Fig3: Distribution")


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def main():
    t0 = time.time()
    print("=" * 70)
    print("PIPELINE 02 — WJ-NATIVE FRAMEWORK: COMPLETE UNIFIED ANALYSIS")
    print("=" * 70)
    print(f"  Author: Drake H. Harbert | ORCID: 0009-0007-7740-3616")
    print(f"  Date:   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  WJ for detection → clustering → regimes → baseline → vulnerability\n")

    setup()
    returns = load_returns()
    gics, names, current = load_gics()

    traj = phase1_trajectory(returns)
    traj, episodes = phase2_regime_detection(traj)
    corr_native = phase3_native_baseline(returns, traj)
    clusters = phase4_clustering(corr_native)
    fp_df = phase5_reorganization(returns, corr_native)
    natural_group, gap_group, avg = phase6_threshold(fp_df)
    cascade_df, mean_tau = phase7_cascade(returns, corr_native, clusters)
    persistent = phase8_persistent(fp_df, current, names)
    null_results = phase9_null_models(returns, corr_native, natural_group)

    print("\n  Phase 10: Figures")
    phase10_figures(traj, fp_df, avg, natural_group, names, current)

    elapsed = time.time() - t0
    print("\n" + "=" * 70)
    print("COMPLETE")
    print("=" * 70)
    print(f"  Trajectory: {len(traj)} windows")
    print(f"  Crisis episodes: {len(episodes)}")
    print(f"  Clusters: K={clusters.nunique()}")
    print(f"  Cascade stability: τ = {mean_tau:.3f}")
    print(f"  Natural group: {len(natural_group)} stocks — {natural_group}")
    print(f"  Null model (market): z={null_results['market_z']:.2f}, p={null_results['market_p']:.4f}")
    print(f"  Null model (group):  z={null_results['group_z']:.2f}, p={null_results['group_p']:.4f}")
    print(f"  Persistent stocks: {len(persistent)}")
    print(f"  Elapsed: {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print("=" * 70)

if __name__ == '__main__':
    main()
