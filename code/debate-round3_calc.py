#!/usr/bin/env python3
"""辯論第三輪 T1/T2/T4 驗算（2026-12-24）。只算數字。seed 20261224。"""
import re, math, pathlib, json
import numpy as np, pandas as pd
from scipy import stats

rng = np.random.default_rng(20261224)
ROOT = pathlib.Path(__file__).resolve().parent.parent
base = ROOT/"data"

# ---- BOX tables per era (replicate settle.py) ----
src = (ROOT/"code/boxes/settle_2021-2024.py").read_text()
ns = {}
for chunk in re.findall(r"(BOX=\{.*?\n\}|BOX\.update\(\{.*?\n\}\)|STATION=\{.*?\})", src, re.S):
    exec(chunk, ns)
BOX_BASE = dict(ns["BOX"]); STATION = ns["STATION"]
src17 = (ROOT/"code/boxes/settle_2017-2020.py").read_text()
ns17 = {"BOX": dict(BOX_BASE)}
for chunk in re.findall(r"(BOX\.update\(\{.*?\n\}\))", src17, re.S):
    exec(chunk, ns17)
BOX17 = ns17["BOX"]
print("BOX keys base", len(BOX_BASE), "2017-20", len(BOX17))

def boxes_for(loc, BOX):
    if not isinstance(loc, str) or not loc: return []
    out = []; s = loc
    for k in sorted(BOX, key=len, reverse=True):
        if k in s:
            out.extend(BOX[k]); s = s.replace(k, " ")
    return out

# ---- claims ----
parts = []
for era, f in [('2017–2020','settlement_2017-2020.csv'),
               ('2021–2024','settlement_2021-2024.csv'),
               ('2025–2026','settlement_2025-2026.csv')]:
    x = pd.read_csv(base/f); x['era'] = era; parts.append(x)
d = pd.concat(parts, ignore_index=True)
d = d[(d.settleable==1)&(d.expired==1)&(d.dedup_keep==1)].copy().reset_index(drop=True)
d['hit'] = d.strict_hit.astype(int); d['p'] = d.strict_p
d['sig'] = pd.to_datetime(d.signature).dt.tz_localize('Asia/Taipei').dt.tz_convert('UTC')
print('n', len(d), 'hits', d.hit.sum(), 'exp', round(d.p.sum(),2))
for era,g in d.groupby('era'):
    print(era, len(g), int(g.hit.sum()), round(g.p.sum(),2), round(g.hit.sum()/g.p.sum(),3))

# ---- catalog ----
g = pd.read_csv(base/"usgs_global_m4_2015_2026.csv.gz"); tw = pd.read_csv(base/"usgs_taiwan_m2_2015_2026.csv")
cat = pd.concat([g,tw]).drop_duplicates("id")
cat["time"] = pd.to_datetime(cat["time"], utc=True)
cat = cat.sort_values("time").reset_index(drop=True)
ct = cat.time.values.astype('datetime64[s]').astype(float)/86400.0  # days epoch
clat, clon, cmag = cat.latitude.values, cat.longitude.values, cat.mag.values
CAT_LO = pd.Timestamp('2015-01-01', tz='UTC').timestamp()/86400
CAT_HI = pd.Timestamp('2026-12-21 23:59', tz='UTC').timestamp()/86400
print('catalog', len(cat), cat.time.min(), cat.time.max())

def spatial_mask(boxes):
    m = np.zeros(len(clat), bool)
    for a,b,c,dd in boxes:
        if c <= dd: m |= (clat>=a)&(clat<=b)&(clon>=c)&(clon<=dd)
        else: m |= (clat>=a)&(clat<=b)&((clon>=c)|(clon<=dd))
    return m

# per-claim qualifying event times (days), grouped by (era, location, magnitude)
d['sig_d'] = d.sig.values.astype('datetime64[s]').astype(float)/86400.0
ev_times = [None]*len(d)
for (era, loc, mag), idx in d.groupby(['era','location','magnitude']).groups.items():
    BOX = BOX17 if era=='2017–2020' else BOX_BASE
    m = spatial_mask(boxes_for(loc, BOX)) & (cmag >= mag)
    t = np.sort(ct[m])
    for i in idx: ev_times[i] = t

GROUPS = list(d.groupby(['era','location','magnitude']).groups.values())
def hits_at(shifts):
    out = np.zeros(len(d), bool)
    lo_all = d.sig_d.values + shifts; hi_all = lo_all + d.window_days.values
    for idx in GROUPS:
        idx = np.asarray(idx); t = ev_times[idx[0]]
        if len(t)==0: continue
        j = np.searchsorted(t, lo_all[idx])
        jj = np.minimum(j, len(t)-1)
        out[idx] = (j < len(t)) & (t[jj] <= hi_all[idx])
    return out

# validate replication at shift 0
h0 = hits_at(np.zeros(len(d)))
agree = (h0 == d.hit.values.astype(bool))
print(f"replication shift0: hits={h0.sum()} vs orig={d.hit.sum()} agree={agree.mean():.4f} disagree={np.where(~agree)[0].tolist()[:20]}")
if (~agree).sum():
    print(d.loc[~agree, ['era','signature','location','magnitude','window_days','hit']].to_string())

# ================= T1 time-shift null =================
NREP = 2000
win = d.window_days.values.astype(float); sigd = d.sig_d.values
eras = d.era.values
exp_by = {e: d.p[eras==e].sum() for e in ['2017–2020','2021–2024','2025–2026']}
exp_by['all'] = d.p.sum()
act_by = {e: int(d.hit[eras==e].sum()) for e in exp_by if e!='all'}
act_by['all'] = int(d.hit.sum())

def sample_shifts(idxs=None, pad_lo=0.0, pad_hi=0.0):
    idxs = np.arange(len(d)) if idxs is None else idxs
    w, sg = win[idxs], sigd[idxs]
    lo_mag = np.maximum(60.0, w+1)
    s = rng.uniform(lo_mag, 700) * rng.choice([-1,1], len(idxs))
    bad = (sg+s-pad_lo < CAT_LO) | (sg+w+s+pad_hi > CAT_HI)
    for _ in range(100):
        if not bad.any(): break
        s[bad] = rng.uniform(lo_mag[bad], 700) * rng.choice([-1,1], bad.sum())
        bad = (sg+s-pad_lo < CAT_LO) | (sg+w+s+pad_hi > CAT_HI)
    s[bad] = -np.minimum(700.0, sg[bad]-CAT_LO-pad_lo)
    return s

# matrix version: shifts (NREP x n), hits per group via searchsorted
def sample_shift_matrix(idxs, nrep, pad_lo=0.0, pad_hi=0.0):
    w, sg = win[idxs], sigd[idxs]
    lo_mag = np.maximum(60.0, w+1)
    S = rng.uniform(lo_mag, 700, (nrep, len(idxs))) * rng.choice([-1,1], (nrep, len(idxs)))
    bad = (sg+S-pad_lo < CAT_LO) | (sg+w+S+pad_hi > CAT_HI)
    for _ in range(100):
        if not bad.any(): break
        S[bad] = rng.uniform(np.broadcast_to(lo_mag,(nrep,len(idxs)))[bad], 700) * rng.choice([-1,1], bad.sum())
        bad = (sg+S-pad_lo < CAT_LO) | (sg+w+S+pad_hi > CAT_HI)
    return S

S = sample_shift_matrix(np.arange(len(d)), NREP)
H = np.zeros((NREP, len(d)), bool)
LO = sigd + S; HI = LO + win
for idx in GROUPS:
    idx = np.asarray(idx); t = ev_times[idx[0]]
    if len(t)==0: continue
    j = np.searchsorted(t, LO[:, idx]); jj = np.minimum(j, len(t)-1)
    H[:, idx] = (j < len(t)) & (t[jj] <= HI[:, idx])
null_hits = {}; shift_mean = {}
for e in exp_by:
    m = np.ones(len(d), bool) if e=='all' else eras==e
    null_hits[e] = H[:, m].sum(1).astype(float); shift_mean[e] = S[:, m].mean(1)
print('T1 done')
print("\n=== T1 ===")
t1 = {}
for e in ['2017–2020','2021–2024','2025–2026','all']:
    nh = null_hits[e]; pg_null = nh/exp_by[e]; act_pg = act_by[e]/exp_by[e]
    pct = (nh <= act_by[e]).mean()*100
    p_two = min(1.0, 2*min((nh<=act_by[e]).mean(), (nh>=act_by[e]).mean()))
    t1[e] = dict(n=int((eras==e).sum()) if e!='all' else len(d), act_hits=act_by[e],
                 exp=float(exp_by[e]), act_PG=float(act_pg),
                 null_hits_mean=float(nh.mean()), null_hits_sd=float(nh.std()),
                 null_PG_mean=float(pg_null.mean()), null_PG_sd=float(pg_null.std()),
                 null_PG_q025=float(np.percentile(pg_null,2.5)), null_PG_q975=float(np.percentile(pg_null,97.5)),
                 act_percentile=float(pct), p_two=float(p_two),
                 mean_shift=float(shift_mean[e].mean()))
    print(e, {k:(round(v,4) if isinstance(v,float) else v) for k,v in t1[e].items()})

# ================= T2 lag scan (2017-2024, short window) =================
# decluster catalog M>=5 (round2 definition: larger first, remove smaller within 30d/100km after)
sc = cat[cat.mag>=5.0].copy().reset_index(drop=True)
lat = np.radians(sc.latitude.values); lon = np.radians(sc.longitude.values)
tt = sc.time.values.astype('datetime64[s]').astype(float); mg = sc.mag.values
removed = np.zeros(len(sc), bool)
for i in np.argsort(-mg):
    if removed[i]: continue
    dt = (tt-tt[i])/86400; cand = np.where((dt>0)&(dt<=30)&~removed)[0]
    if len(cand)==0: continue
    dp = lat[cand]-lat[i]; dl = lon[cand]-lon[i]
    a = np.sin(dp/2)**2 + np.cos(lat[i])*np.cos(lat[cand])*np.sin(dl/2)**2
    removed[cand[2*6371*np.arcsin(np.sqrt(a))<=100]] = True
keep_ids = set(sc.id[~removed])
print('\ndecluster keep', len(keep_ids), 'of', len(sc))
cat['decl'] = cat.id.isin(keep_ids)
# events below M5 never qualify (claimed mag>=5.5 mostly; check)
print('claimed mag min', d.magnitude.min())
decl_mask_cat = cat.decl.values

ev_decl = [None]*len(d)
for (era, loc, mag), idx in d.groupby(['era','location','magnitude']).groups.items():
    BOX = BOX17 if era=='2017–2020' else BOX_BASE
    m = spatial_mask(boxes_for(loc, BOX)) & (cmag >= mag) & decl_mask_cat
    t = np.sort(ct[m])
    for i in idx: ev_decl[i] = t

SEL_POS = {}
def hits_decl_at(idxs, shifts):
    out = np.zeros(len(idxs), bool)
    lo_all = sigd[idxs] + shifts; hi_all = lo_all + win[idxs]
    pos = {v:k for k,v in enumerate(idxs)}
    for gidx in GROUPS:
        gg = [i for i in gidx if i in pos]
        if not gg: continue
        gg = np.asarray(gg); kk = np.array([pos[i] for i in gg]); t = ev_decl[gg[0]]
        if len(t)==0: continue
        j = np.searchsorted(t, lo_all[kk]); jj = np.minimum(j, len(t)-1)
        out[kk] = (j < len(t)) & (t[jj] <= hi_all[kk])
    return out

def rf(m):
    return 0.611 if m<6 else 0.630 if m<6.5 else 0.643 if m<7 else 0.664 if m<8 else 0.714
d['e_decl'] = d.p * d.magnitude.map(rf)

sel = np.where((eras!='2025–2026') & (win<=30))[0]
print('T2 sel n', len(sel), 'exp_decl', round(d.e_decl.values[sel].sum(),2))
DELTAS = [-30,-20,-10,0,10,15,20,30,45]
obs_pg = {}
for dt_ in DELTAS:
    h = hits_decl_at(sel, np.full(len(sel), float(dt_)))
    obs_pg[dt_] = float(h.sum()/d.e_decl.values[sel].sum())
    print(f'  dt={dt_:+d} hits={h.sum()} PG_decl={obs_pg[dt_]:.3f}')
# also non-declustered PG curve for reference
for dt_ in DELTAS:
    s = np.zeros(len(d)); s[sel] = dt_
    h = hits_at(s)[sel]
    print(f'  raw dt={dt_:+d} hits={h.sum()} PG={h.sum()/d.p.values[sel].sum():.3f}')

# max-statistic null: random base shift per claim, evaluate grid, max over dt>0 and over all dt
NREP2 = 1000
SB = sample_shift_matrix(sel, NREP2, pad_lo=30.0, pad_hi=45.0)
pos_of = {v:k for k,v in enumerate(sel)}
pg_mat = np.zeros((NREP2, len(DELTAS)))
for di, dt_ in enumerate(DELTAS):
    LO = sigd[sel] + SB + dt_; HI = LO + win[sel]
    Hh = np.zeros((NREP2, len(sel)), bool)
    for gidx in GROUPS:
        gg = [i for i in gidx if i in pos_of]
        if not gg: continue
        gg = np.asarray(gg); kk = np.array([pos_of[i] for i in gg]); t = ev_decl[gg[0]]
        if len(t)==0: continue
        j = np.searchsorted(t, LO[:, kk]); jj = np.minimum(j, len(t)-1)
        Hh[:, kk] = (j < len(t)) & (t[jj] <= HI[:, kk])
    pg_mat[:, di] = Hh.sum(1)/d.e_decl.values[sel].sum()
max_all = pg_mat.max(1)
max_pos = pg_mat[:, [i for i,x in enumerate(DELTAS) if x>0]].max(1)
print('T2 null done; null PG mean by dt', dict(zip(DELTAS, np.round(pg_mat.mean(0),3))))
obs_max_pos = max(v for k,v in obs_pg.items() if k>0)
obs_max_all = max(obs_pg.values())
print(f"T2 obs max PG dt>0={obs_max_pos:.3f} null95={np.percentile(max_pos,95):.3f} perm_p={(max_pos>=obs_max_pos).mean():.4f}")
print(f"T2 obs max PG all={obs_max_all:.3f} null95={np.percentile(max_all,95):.3f} perm_p={(max_all>=obs_max_all).mean():.4f}")
print(f"T2 null PG at single dt mean approx: max_pos mean={max_pos.mean():.3f}")

# ================= T4 decomposition =================
print("\n=== T4 ===")
d['lam'] = d.strict_lambda
b = 1.04
d['boxrate7'] = d.lam * 10**(b*(d.magnitude-7.0))   # spatial rate at M7 equiv
d['magfac'] = 10**(-b*(d.magnitude-7.0))
for era,g in d.groupby('era'):
    print(era, 'n',len(g),'mean_p',round(g.p.mean(),4),'win mean/med',round(g.window_days.mean(),1),g.window_days.median(),
          'mag mean/med',round(g.magnitude.mean(),2),g.magnitude.median(),
          'lam mean/med',round(g.lam.mean(),3),round(g.lam.median(),3),
          'boxrate7 mean/med',round(g.boxrate7.mean(),3),round(g.boxrate7.median(),3))
early = d[eras!='2025–2026']; late = d[eras=='2025–2026']
print('mean p early', early.p.mean(), 'late', late.p.mean(), 'ratio', late.p.mean()/early.p.mean())

def mean_p(win_, boxrate7_, magfac_):
    lam = boxrate7_*magfac_
    return np.mean(1-np.exp(-lam*win_/365.25))

# Shapley over 3 factors via random-matching swaps (Monte Carlo pairing)
factors = ['window_days','boxrate7','magfac']
E = {f: early[f].values for f in factors}; L = {f: late[f].values for f in factors}
# value function: mean p with factor subset from Late, rest Early; sample sizes matched by resampling to len(late)? 
# Use population means over resampled draws of size 20000 from each factor distribution (independent matching)
def V(subset, ndraw=40000, reps=30):
    vals = []
    for _ in range(reps):
        cols = {}
        for f in factors:
            srcv = L[f] if f in subset else E[f]
            cols[f] = rng.choice(srcv, ndraw, replace=True)
        vals.append(mean_p(cols['window_days'], cols['boxrate7'], cols['magfac']))
    return float(np.mean(vals))
from itertools import permutations
subsets = [set(), {'window_days'}, {'boxrate7'}, {'magfac'},
           {'window_days','boxrate7'}, {'window_days','magfac'}, {'boxrate7','magfac'},
           {'window_days','boxrate7','magfac'}]
Vv = {frozenset(s): V(s) for s in subsets}
for s,v in Vv.items(): print('V', sorted(s), round(v,4))
shap = {}
for f in factors:
    contrib = []
    for perm in permutations(factors):
        before = set(perm[:perm.index(f)])
        contrib.append(Vv[frozenset(before|{f})] - Vv[frozenset(before)])
    shap[f] = float(np.mean(contrib))
total = Vv[frozenset(factors)] - Vv[frozenset()]
print('Shapley total (model)', round(total,4), 'actual diff', round(late.p.mean()-early.p.mean(),4))
for f,v in shap.items(): print(f, round(v,4), f"{v/total*100:.1f}% of model diff")


# ---- T1 declustered sensitivity (same shift matrix S) ----
# ev_decl defined in T2 section; recompute null hits declustered, denominator sum e_decl
LO = sigd + S; HI = LO + win
Hd = np.zeros((NREP, len(d)), bool)
for idx in GROUPS:
    idx = np.asarray(idx); t = ev_decl[idx[0]]
    if len(t)==0: continue
    j = np.searchsorted(t, LO[:, idx]); jj = np.minimum(j, len(t)-1)
    Hd[:, idx] = (j < len(t)) & (t[jj] <= HI[:, idx])
print("\n=== T1 declustered ===")
for e in ['2017–2020','2021–2024','2025–2026','all']:
    m = np.ones(len(d), bool) if e=='all' else eras==e
    nh = Hd[:, m].sum(1); ed = d.e_decl.values[m].sum()
    # actual declustered hits at shift 0
    h0d = np.zeros(len(d), bool)
    for idx in GROUPS:
        idx = np.asarray(idx); t = ev_decl[idx[0]]
        if len(t)==0: continue
        lo = sigd[idx]; hi = lo + win[idx]
        j = np.searchsorted(t, lo); jj = np.minimum(j, len(t)-1)
        h0d[idx] = (j < len(t)) & (t[jj] <= hi)
    act = int(h0d[m].sum())
    print(e, 'act_decl_hits', act, 'exp_decl', round(float(ed),2), 'act_PG_decl', round(act/ed,3),
          'null_PG_mean', round(float(nh.mean()/ed),3), 'null_PG_sd', round(float(nh.std()/ed),3),
          'act_pct', round(float((nh<=act).mean()*100),2))

# ---- T4 quantile-mapping decomposition (preserve joint structure) ----
print("\n=== T4 quantile mapping ===")
def qmap(vals, ref):
    r = stats.rankdata(vals)/ (len(vals)+1)
    return np.quantile(ref, r)
late_idx = np.where(eras=='2025–2026')[0]
base_p = late.p.mean()
print('late mean p', round(base_p,4), 'early mean p', round(early.p.mean(),4))
for f in factors:
    mod = late.copy()
    mod[f] = qmap(late[f].values, early[f].values)
    lam = mod.boxrate7.values*mod.magfac.values if f!='window_days' else late.lam.values
    if f=='window_days':
        p_new = np.mean(1-np.exp(-late.lam.values*mod.window_days.values/365.25))
    elif f=='boxrate7':
        p_new = np.mean(1-np.exp(-mod.boxrate7.values*late.magfac.values*late.window_days.values/365.25))
    else:
        p_new = np.mean(1-np.exp(-late.boxrate7.values*mod.magfac.values*late.window_days.values/365.25))
    print(f, 'late factor -> early dist: mean p', round(float(p_new),4), 'change vs late', round(float(p_new-base_p),4))
# all three mapped
mod = late.copy()
for f in factors: mod[f] = qmap(late[f].values, early[f].values)
p_all = np.mean(1-np.exp(-mod.boxrate7.values*mod.magfac.values*mod.window_days.values/365.25))
print('all three mapped mean p', round(float(p_all),4))

json.dump(dict(t1=t1, t2_obs_pg={str(k):v for k,v in obs_pg.items()},
               t2=dict(sel_n=int(len(sel)), exp_decl=float(d.e_decl.values[sel].sum()),
                       obs_max_pos=float(obs_max_pos), null95_pos=float(np.percentile(max_pos,95)),
                       perm_p_pos=float((max_pos>=obs_max_pos).mean()),
                       obs_max_all=float(obs_max_all), null95_all=float(np.percentile(max_all,95)),
                       perm_p_all=float((max_all>=obs_max_all).mean())),
               t4_shapley=shap, t4_total_model=float(total)),
          open(ROOT/'code/results_t1-t4.json','w'), ensure_ascii=False, indent=1)
print('saved debate-round3_results.json')
