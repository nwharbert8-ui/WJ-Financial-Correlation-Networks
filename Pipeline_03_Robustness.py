#!/usr/bin/env python3
"""
================================================================================
PIPELINE 03 — ROBUSTNESS SUITE
================================================================================

Author:       Drake H. Harbert (D.H.H.)
Affiliation:  Inner Architecture LLC, Canton, OH 44721
ORCID:        0009-0007-7740-3616
Contact:      Drake@innerarchitecturellc.com

REQUIRES: Pipeline_01 + Pipeline_02 outputs

TESTS:
    S1:  Alternative baseline (Post-COVID Stimulus)
    S2:  Sample size matching (n=232)
    S3:  Forbes-Rigobon volatility adjustment
    S4:  Window length sensitivity (126-756 days)
    S5:  Cascade stability (Ward-based, full pairwise τ)
    S6:  Multi-threshold binary Jaccard (1-25%)
    S7:  Signed WJ variant
    S8:  Alternative clustering (K-means, spectral)
    S9:  Bootstrap cluster stability (500 iterations)
    S10: Enhanced permutations (5,000)
    S11: Portfolio drawdown test
    S12: Confounder regression (reorg ~ beta + vol + sector)
    S13: Imposed vs native baseline ranking comparison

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
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster

warnings.filterwarnings('ignore')
SEED = 42
np.random.seed(SEED)

PROJECT   = '/content/drive/MyDrive/financial_wj_fundamental'
DATA_DIR  = os.path.join(PROJECT, 'data')
CACHE_DIR = os.path.join(PROJECT, 'cache')
RES_DIR   = os.path.join(PROJECT, 'results')
FIG_DIR   = os.path.join(PROJECT, 'figures')
ROB_DIR   = os.path.join(PROJECT, 'results', 'robustness')

REGIMES = {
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

def setup():
    try:
        from google.colab import drive
        drive.mount('/content/drive')
    except: pass
    os.makedirs(ROB_DIR, exist_ok=True)

def weighted_jaccard(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m = np.isnan(a)|np.isnan(b)
    if m.any(): a=a.copy(); b=b.copy(); a[m]=0.; b[m]=0.
    d = np.sum(np.maximum(a,b))
    return np.sum(np.minimum(a,b))/d if d>0 else 1.

def corr_vector(vals):
    c = np.corrcoef(vals, rowvar=False)
    np.nan_to_num(c, copy=False, nan=0.)
    n=c.shape[0]; mask=np.triu(np.ones((n,n),dtype=bool),k=1)
    return np.abs(c[mask])

def load_data():
    returns = pd.read_parquet(os.path.join(DATA_DIR,'sp500_returns_final.parquet'))
    native_corr = pd.read_parquet(
        os.path.join(RES_DIR,'wj_native_baseline','native_baseline_corr.parquet'))
    clusters = pd.read_csv(
        os.path.join(RES_DIR,'wj_native_clustering','wj_native_clusters.csv'),
        index_col=0).iloc[:,0]
    fp_df = pd.read_csv(
        os.path.join(RES_DIR,'wj_native_baseline','fp_reorganization_native.csv'))

    const_path = os.path.join(CACHE_DIR,'sp500_current_gics.csv')
    gics, current = {}, set()
    if os.path.exists(const_path):
        df = pd.read_csv(const_path)
        sym = next((c for c in df.columns if 'symbol' in c.lower()),None)
        sec = next((c for c in df.columns if 'sector' in c.lower() and 'sub' not in c.lower()),None)
        if sym:
            for _,row in df.iterrows():
                t=str(row[sym]).strip()
                for f in [t,t.replace('.','-')]:
                    current.add(f)
                    if sec: gics[f]=str(row[sec])

    print(f"  Returns: {returns.shape}")
    return returns, native_corr, clusters, fp_df, gics, current


# ── S1: Alternative Baseline ──

def s1_alt_baseline(returns):
    print("\n  S1: Alternative Baseline (Post-COVID Stimulus)")
    bl_s, bl_e = REGIMES['Post-COVID Stimulus']
    ret_bl = returns.loc[bl_s:bl_e]
    vec_bl = corr_vector(ret_bl.values)
    for rname in CRISIS_NAMES:
        cs,ce = REGIMES[rname]
        ret_r = returns.loc[cs:ce]
        if len(ret_r)<30: continue
        vec_r = corr_vector(ret_r.values)
        wj = weighted_jaccard(vec_bl, vec_r)
        print(f"    {rname}: WJ={wj:.4f}")


# ── S2: Sample Size Matching ──

def s2_sample_match(returns):
    print("\n  S2: Sample Size Matching (n=232)")
    bl_s,bl_e = REGIMES['Pre-GFC Baseline']
    ret_bl = returns.loc[bl_s:bl_e]
    n_min = 232
    idx_bl = np.random.choice(len(ret_bl), n_min, replace=False)
    vec_bl = corr_vector(ret_bl.iloc[idx_bl].values)
    for rname in ['GFC Crisis','COVID Crisis','Tightening']:
        cs,ce = REGIMES[rname]
        ret_r = returns.loc[cs:ce]
        if len(ret_r)<30: continue
        idx_r = np.random.choice(len(ret_r), min(n_min,len(ret_r)), replace=False)
        vec_r = corr_vector(ret_r.iloc[idx_r].values)
        wj = weighted_jaccard(vec_bl, vec_r)
        print(f"    {rname}: WJ={wj:.4f}")


# ── S3: Forbes-Rigobon ──

def s3_forbes_rigobon(returns):
    print("\n  S3: Forbes-Rigobon Volatility Adjustment")
    bl_s,bl_e = REGIMES['Pre-GFC Baseline']
    ret_bl = returns.loc[bl_s:bl_e]
    corr_bl = ret_bl.corr()
    vec_bl = np.abs(corr_bl.values[np.triu_indices(len(corr_bl),1)])

    for rname in CRISIS_NAMES:
        cs,ce = REGIMES[rname]
        ret_r = returns.loc[cs:ce]
        if len(ret_r)<30: continue
        corr_r = ret_r.corr()

        vol_bl = ret_bl.std()
        vol_r = ret_r.std()
        delta = ((vol_r/vol_bl)**2 - 1).clip(lower=0)

        tickers = corr_r.columns.tolist()
        n = len(tickers)
        adj_vals = []
        raw_vals = []
        for i in range(n):
            for j in range(i+1,n):
                rij = corr_r.iloc[i,j]
                di = delta.get(tickers[i],0); dj = delta.get(tickers[j],0)
                d_avg = (di+dj)/2
                adj = rij / np.sqrt(1 + d_avg*(1-rij**2)) if (1+d_avg*(1-rij**2))>0 else rij
                adj_vals.append(abs(adj))
                raw_vals.append(abs(rij))

        wj_raw = weighted_jaccard(vec_bl, np.array(raw_vals))
        wj_adj = weighted_jaccard(vec_bl, np.array(adj_vals))
        print(f"    {rname}: raw={wj_raw:.4f} → adj={wj_adj:.4f} (Δ={wj_adj-wj_raw:+.4f})")


# ── S4: Window Sensitivity ──

def s4_window_sensitivity(returns):
    print("\n  S4: Window Length Sensitivity")
    for w in [126, 252, 504, 756]:
        bl_end = REGIMES['Pre-GFC Baseline'][1]
        bl_start_idx = max(0, returns.index.get_loc(returns.loc[:bl_end].index[-1]) - w)
        ret_bl = returns.iloc[bl_start_idx:bl_start_idx+w]
        if len(ret_bl)<w: ret_bl = returns.iloc[:w]
        vec_bl = corr_vector(ret_bl.values)
        vals = []
        for rname in ['GFC Crisis','COVID Crisis']:
            cs,ce = REGIMES[rname]
            ret_r = returns.loc[cs:ce]
            if len(ret_r)<30: continue
            vec_r = corr_vector(ret_r.values)
            wj = weighted_jaccard(vec_bl, vec_r)
            vals.append(wj)
            print(f"    w={w}: {rname} WJ={wj:.4f}")


# ── S5: Cascade Stability (Ward) ──

def s5_cascade_stability(returns, native_corr, clusters):
    print("\n  S5: Cascade Stability")
    cids = sorted(clusters.unique())
    tickers_in = set(returns.columns)

    interfaces = []
    for c in cids:
        stks=[s for s in clusters[clusters==c].index if s in tickers_in]
        if len(stks)>=3: interfaces.append({'name':f'C{c}_w','s1':stks,'s2':None,'type':'w'})
    for ci,cj in combinations(cids,2):
        si=[s for s in clusters[clusters==ci].index if s in tickers_in]
        sj=[s for s in clusters[clusters==cj].index if s in tickers_in]
        if len(si)>=2 and len(sj)>=2:
            interfaces.append({'name':f'C{ci}_{cj}','s1':si,'s2':sj,'type':'x'})

    def get_vec(corr,iface):
        if iface['type']=='w':
            sub=corr.loc[iface['s1'],iface['s1']].values
            np.nan_to_num(sub,copy=False,nan=0.)
            n=sub.shape[0]; return np.abs(sub[np.triu_indices(n,1)])
        else:
            all_s=iface['s1']+iface['s2']
            sub=corr.loc[all_s,all_s].values
            np.nan_to_num(sub,copy=False,nan=0.)
            ni=len(iface['s1'])
            return np.array([abs(sub[i,j]) for i in range(ni) for j in range(ni,ni+len(iface['s2']))])

    bl_vecs={i['name']:get_vec(native_corr,i) for i in interfaces}
    orderings={}
    for rname,(_s,_e) in REGIMES.items():
        if rname=='Pre-GFC Baseline': continue
        ret_r=returns.loc[_s:_e]
        if len(ret_r)<30: continue
        corr_r=ret_r.corr()
        iface_wj=[]
        for iface in interfaces:
            vr=get_vec(corr_r,iface); vb=bl_vecs[iface['name']]
            if len(vb)==len(vr) and len(vb)>=2:
                iface_wj.append((iface['name'],weighted_jaccard(vb,vr)))
        iface_wj.sort(key=lambda x:x[1])
        orderings[rname]=[x[0] for x in iface_wj]

    taus=[]
    for r1,r2 in combinations(orderings.keys(),2):
        common=[i for i in orderings[r1] if i in orderings[r2]]
        if len(common)>=4:
            rk1=[orderings[r1].index(i) for i in common]
            rk2=[orderings[r2].index(i) for i in common]
            tau,p=stats.kendalltau(rk1,rk2)
            taus.append({'r1':r1,'r2':r2,'tau':tau,'p':p})

    tau_df=pd.DataFrame(taus)
    print(f"    Mean τ = {tau_df['tau'].mean():.3f}")
    print(f"    All positive: {(tau_df['tau']>0).all()}")
    print(f"    Significant: {(tau_df['p']<0.05).sum()}/{len(tau_df)}")


# ── S6: Binary Jaccard Sensitivity ──

def s6_binary_jaccard(returns):
    print("\n  S6: Binary Jaccard Threshold Sensitivity")
    bl_s,bl_e = REGIMES['Pre-GFC Baseline']
    ret_bl = returns.loc[bl_s:bl_e]; corr_bl = ret_bl.corr()

    cs,ce = REGIMES['GFC Crisis']
    ret_cr = returns.loc[cs:ce]; corr_cr = ret_cr.corr()

    for thresh in [0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.25]:
        n = corr_bl.shape[0]; mask = np.triu(np.ones((n,n),dtype=bool),k=1)
        bl_bin = (np.abs(corr_bl.values[mask]) > thresh).astype(float)
        cr_bin = (np.abs(corr_cr.values[mask]) > thresh).astype(float)
        bj = weighted_jaccard(bl_bin, cr_bin)
        print(f"    thresh={thresh:.2f}: BJ={bj:.4f}")


# ── S7: Signed WJ ──

def s7_signed_wj(returns):
    print("\n  S7: Signed WJ Variant")
    bl_s,bl_e = REGIMES['Pre-GFC Baseline']
    ret_bl = returns.loc[bl_s:bl_e]; corr_bl = ret_bl.corr()
    n=corr_bl.shape[0]; mask=np.triu(np.ones((n,n),dtype=bool),k=1)
    vec_bl_signed = (corr_bl.values[mask]+1)/2

    wj_abs=[]; wj_signed=[]
    for rname,(_s,_e) in REGIMES.items():
        if rname=='Pre-GFC Baseline': continue
        ret_r=returns.loc[_s:_e]
        if len(ret_r)<30: continue
        corr_r=ret_r.corr()
        vec_r_abs = np.abs(corr_r.values[mask])
        vec_bl_abs = np.abs(corr_bl.values[mask])
        vec_r_signed = (corr_r.values[mask]+1)/2
        wj_a = weighted_jaccard(vec_bl_abs, vec_r_abs)
        wj_s = weighted_jaccard(vec_bl_signed, vec_r_signed)
        wj_abs.append(wj_a); wj_signed.append(wj_s)

    rho,p = stats.spearmanr(wj_abs, wj_signed)
    tau,tp = stats.kendalltau(wj_abs, wj_signed)
    print(f"    Spearman ρ = {rho:.3f} (p = {p:.3e})")
    print(f"    Kendall  τ = {tau:.3f} (p = {tp:.3e})")


# ── S8: Alternative Clustering ──

def s8_alt_clustering(returns, clusters):
    print("\n  S8: Alternative Clustering Methods")
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    from sklearn.cluster import SpectralClustering

    bl_s,bl_e = REGIMES['Pre-GFC Baseline']
    corr_bl = returns.loc[bl_s:bl_e].corr()
    dist = 1 - corr_bl.abs().values
    np.fill_diagonal(dist,0); dist=np.maximum(dist,0); dist=(dist+dist.T)/2

    k = clusters.nunique()
    # K-means
    from scipy.cluster.vq import kmeans2
    _, km_labels = kmeans2(dist, k, minit='points', seed=SEED)
    ari_km = adjusted_rand_score(clusters.values, km_labels)

    # Spectral
    sim = corr_bl.abs().values; np.fill_diagonal(sim,0)
    sc = SpectralClustering(k, affinity='precomputed', random_state=SEED)
    sp_labels = sc.fit_predict(sim)
    ari_sp = adjusted_rand_score(clusters.values, sp_labels)

    print(f"    Ward vs K-means: ARI = {ari_km:.3f}")
    print(f"    Ward vs Spectral: ARI = {ari_sp:.3f}")


# ── S9: Bootstrap Cluster Stability ──

def s9_bootstrap(returns, clusters, n_boot=500):
    print(f"\n  S9: Bootstrap Cluster Stability ({n_boot} iterations)")
    bl_s,bl_e = REGIMES['Pre-GFC Baseline']
    ret_bl = returns.loc[bl_s:bl_e]
    all_tickers = ret_bl.columns.tolist()
    n = len(all_tickers)
    n_sub = int(n * 0.90)
    opt_k = clusters.nunique()

    c1_tickers = sorted(clusters[clusters==1].index.tolist())
    c1_in = [t for t in c1_tickers if t in all_tickers]
    c1_intact = 0

    for b in range(n_boot):
        idx = np.random.choice(n, n_sub, replace=False)
        sub_t = [all_tickers[i] for i in idx]
        sub_ret = ret_bl[sub_t]
        corr = sub_ret.corr().abs()
        ns = len(sub_t)

        wj_sim = np.ones((ns,ns))
        for i in range(ns):
            fp_i=corr.iloc[i].values.copy(); fp_i[i]=0.
            for j in range(i+1,ns):
                fp_j=corr.iloc[j].values.copy(); fp_j[j]=0.
                w=weighted_jaccard(fp_i,fp_j); wj_sim[i,j]=w; wj_sim[j,i]=w

        d=np.maximum(1.-wj_sim,0.); np.fill_diagonal(d,0.); d=(d+d.T)/2.
        try:
            Z=linkage(squareform(d,checks=False),method='ward')
            labels=fcluster(Z,opt_k,criterion='maxclust')
        except: continue

        lmap=dict(zip(sub_t,labels))
        c1p=[t for t in c1_in if t in lmap]
        if len(c1p)>=2:
            if len(set(lmap[t] for t in c1p))==1:
                c1_intact+=1

        if (b+1)%100==0:
            print(f"    {b+1}/{n_boot} (C1 intact: {c1_intact})")

    print(f"    C1 co-clustering: {c1_intact}/{n_boot} ({c1_intact/n_boot*100:.1f}%)")


# ── S10: Enhanced Permutations (5,000) ──

def s10_enhanced_perms(returns):
    print("\n  S10: Enhanced Permutations (5,000)")
    bl_s,bl_e = REGIMES['Pre-GFC Baseline']
    ret_bl = returns.loc[bl_s:bl_e]
    vec_bl = corr_vector(ret_bl.values)

    for rname in CRISIS_NAMES:
        cs,ce = REGIMES[rname]
        ret_r = returns.loc[cs:ce]
        if len(ret_r)<30: continue
        vec_r = corr_vector(ret_r.values)
        wj_obs = weighted_jaccard(vec_bl, vec_r)

        common = sorted(set(ret_bl.columns)&set(ret_r.columns))
        pooled = np.vstack([ret_bl[common].values, ret_r[common].values])
        n_bl = len(ret_bl); n_tot = len(pooled)
        null = np.zeros(5000)
        for p in range(5000):
            idx = np.random.permutation(n_tot)
            null[p] = weighted_jaccard(
                corr_vector(pooled[idx[:n_bl]]),
                corr_vector(pooled[idx[n_bl:n_bl+len(ret_r)]]))

        z = (wj_obs-null.mean())/null.std() if null.std()>0 else 0
        pv = np.mean(null<=wj_obs)
        print(f"    {rname}: WJ={wj_obs:.4f}, z={z:.2f}, p={pv:.2e}")


# ── S11: Portfolio Test ──

def s11_portfolio(returns, fp_df, current):
    print("\n  S11: Portfolio Drawdown Test")
    avg = fp_df.groupby('ticker')['fp_reorganization'].mean()
    curr_avg = avg[avg.index.isin(current)]
    t90 = curr_avg.quantile(0.9)

    portfolios = {
        'All': curr_avg.index.tolist(),
        'Excl_Top10': curr_avg[curr_avg<=t90].index.tolist(),
        'Top10_Only': curr_avg[curr_avg>t90].index.tolist(),
    }

    for pname, tickers in portfolios.items():
        valid = [t for t in tickers if t in returns.columns]
        if len(valid)<5: continue
        port = returns[valid].mean(axis=1)
        cum = (1+port).cumprod()
        sharpe = port.mean()/port.std()*np.sqrt(252)
        print(f"    {pname} ({len(valid)} stocks): Sharpe={sharpe:.3f}")
        for cname in CRISIS_NAMES:
            cs,ce = REGIMES[cname]
            cr = port.loc[cs:ce]
            if len(cr)<10: continue
            dd = ((1+cr).cumprod()/(1+cr).cumprod().cummax()-1).min()
            print(f"      {cname}: DD={dd:.1%}")


# ── S12: Confounder Regression ──

def s12_confounders(returns, fp_df, native_corr, gics):
    print("\n  S12: Confounder Regression")
    traj_path = os.path.join(RES_DIR,'wj_native_baseline','trajectory_with_states.csv')
    traj = pd.read_csv(traj_path)
    normal_idx = traj[traj['state']=='normal'].index.tolist()
    ROLLING_WINDOW=252; ROLLING_STEP=21
    normal_dates=set()
    for i in normal_idx:
        s=i*ROLLING_STEP; e=min(s+ROLLING_WINDOW,len(returns))
        if s<len(returns): normal_dates.update(returns.index[s:e])

    ret_n = returns.loc[returns.index.isin(sorted(normal_dates))]
    mkt = ret_n.mean(axis=1)

    avg = fp_df.groupby('ticker').agg({'fp_reorganization':'mean','bl_mean_r':'first'}).reset_index()
    chars=[]
    for t in ret_n.columns:
        sr=ret_n[t].dropna()
        al=pd.concat([sr,mkt],axis=1,join='inner').dropna()
        if len(al)<100: continue
        slope,_,_,_,_ = stats.linregress(al.iloc[:,1],al.iloc[:,0])
        chars.append({'ticker':t,'beta':slope,'vol':sr.std()*np.sqrt(252)})

    cdf=pd.DataFrame(chars)
    merged=cdf.merge(avg,on='ticker')
    merged['sector']=merged['ticker'].map(gics).fillna('Unknown')

    # Reorg ~ bl_mean_r
    x=merged['bl_mean_r'].values; y=merged['fp_reorganization'].values
    slope,intercept,rv,pv,se=stats.linregress(x,y)
    print(f"    Reorg ~ bl_mean_r: R²={rv**2:.4f}")

    # Reorg ~ beta + vol
    X=np.column_stack([np.ones(len(merged)),merged['beta'].values,merged['vol'].values])
    coeffs=np.linalg.lstsq(X,y,rcond=None)[0]
    yp=X@coeffs; ss_res=np.sum((y-yp)**2); ss_tot=np.sum((y-y.mean())**2)
    r2=1-ss_res/ss_tot
    print(f"    Reorg ~ beta+vol: R²={r2:.4f}")

    # + sector
    sd=pd.get_dummies(merged['sector'],drop_first=True)
    Xf=np.column_stack([X,sd.values])
    cf=np.linalg.lstsq(Xf,y,rcond=None)[0]
    ss_res_f=np.sum((y-Xf@cf)**2); r2f=1-ss_res_f/ss_tot
    k1,k2=X.shape[1],Xf.shape[1]; n_obs=len(y)
    f_stat=((ss_res-ss_res_f)/(k2-k1))/(ss_res_f/(n_obs-k2)) if ss_res_f>0 and (n_obs-k2)>0 else 0
    f_p=1-stats.f.cdf(f_stat,k2-k1,n_obs-k2)
    print(f"    + sector: R²={r2f:.4f}, F={f_stat:.2f}, p={f_p:.4f}")


# ── S13: Imposed vs Native Baseline ──

def s13_baseline_comparison(fp_df, current):
    print("\n  S13: Imposed vs Native Baseline Ranking Comparison")
    imp_path = os.path.join(RES_DIR,'fingerprint_reorganization','current_sp500_ranked.csv')
    if not os.path.exists(imp_path):
        print("    Imposed baseline rankings not available")
        return
    imp = pd.read_csv(imp_path)
    nat = fp_df.groupby('ticker')['fp_reorganization'].mean().reset_index()
    nat.columns = ['ticker','reorg_native']
    merged = nat.merge(imp[['ticker','fp_reorganization']].rename(
        columns={'fp_reorganization':'reorg_imposed'}), on='ticker')
    rho,rho_p = stats.spearmanr(merged['reorg_native'],merged['reorg_imposed'])
    print(f"    Stocks: {len(merged)}")
    print(f"    Spearman ρ = {rho:.3f} (p = {rho_p:.3e})")


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def main():
    t0 = time.time()
    print("="*70)
    print("PIPELINE 03 — ROBUSTNESS SUITE")
    print("="*70)
    print(f"  Author: Drake H. Harbert | ORCID: 0009-0007-7740-3616")
    print(f"  Date:   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    setup()
    returns, native_corr, clusters, fp_df, gics, current = load_data()

    s1_alt_baseline(returns)
    s2_sample_match(returns)
    s3_forbes_rigobon(returns)
    s4_window_sensitivity(returns)
    s5_cascade_stability(returns, native_corr, clusters)
    s6_binary_jaccard(returns)
    s7_signed_wj(returns)
    s8_alt_clustering(returns, clusters)
    s9_bootstrap(returns, clusters, n_boot=500)
    s10_enhanced_perms(returns)
    s11_portfolio(returns, fp_df, current)
    s12_confounders(returns, fp_df, native_corr, gics)
    s13_baseline_comparison(fp_df, current)

    elapsed=time.time()-t0
    print(f"\n{'='*70}")
    print(f"ROBUSTNESS COMPLETE — {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"{'='*70}")

if __name__=='__main__':
    main()
