#!/usr/bin/env python3
"""辯論收官 T5/T6 驗算（2026-12-24）。只算數字。seed 20261224。
T5: 2025-2026 子集延遲掃描 + 留一測試。
T6: 2025-2026 整體區塊剛性平移 null + null 升高分解。
管線複製自 debate-round3_calc.py（shift=0 應複製 482 命中）。"""
import re, math, pathlib, json
import numpy as np, pandas as pd

rng = np.random.default_rng(20261224)
ROOT = pathlib.Path(__file__).resolve().parent.parent
base = ROOT/"data"

src = (ROOT/"code/boxes/settle_2021-2024.py").read_text()
ns = {}
for chunk in re.findall(r"(BOX=\{.*?\n\}|BOX\.update\(\{.*?\n\}\)|STATION=\{.*?\})", src, re.S):
    exec(chunk, ns)
BOX_BASE = dict(ns["BOX"])
src17 = (ROOT/"code/boxes/settle_2017-2020.py").read_text()
ns17 = {"BOX": dict(BOX_BASE)}
for chunk in re.findall(r"(BOX\.update\(\{.*?\n\}\))", src17, re.S):
    exec(chunk, ns17)
BOX17 = ns17["BOX"]

def boxes_for(loc, BOX):
    if not isinstance(loc, str) or not loc: return []
    out = []; s = loc
    for k in sorted(BOX, key=len, reverse=True):
        if k in s:
            out.extend(BOX[k]); s = s.replace(k, " ")
    return out

parts = []
for era, f in [('2017–2020','settlement_2017-2020.csv'),
               ('2021–2024','settlement_2021-2024.csv'),
               ('2025–2026','settlement_2025-2026.csv')]:
    x = pd.read_csv(base/f); x['era'] = era; parts.append(x)
d = pd.concat(parts, ignore_index=True)
d = d[(d.settleable==1)&(d.expired==1)&(d.dedup_keep==1)].copy().reset_index(drop=True)
d['hit'] = d.strict_hit.astype(int); d['p'] = d.strict_p
d['sig'] = pd.to_datetime(d.signature).dt.tz_localize('Asia/Taipei').dt.tz_convert('UTC')
d['sig_d'] = d.sig.values.astype('datetime64[s]').astype(float)/86400.0
win = d.window_days.values.astype(float); sigd = d.sig_d.values; eras = d.era.values

g = pd.read_csv(base/"usgs_global_m4_2015_2026.csv.gz"); tw = pd.read_csv(base/"usgs_taiwan_m2_2015_2026.csv")
cat = pd.concat([g,tw]).drop_duplicates("id")
cat["time"] = pd.to_datetime(cat["time"], utc=True)
cat = cat.sort_values("time").reset_index(drop=True)
ct = cat.time.values.astype('datetime64[s]').astype(float)/86400.0
clat, clon, cmag = cat.latitude.values, cat.longitude.values, cat.mag.values
CAT_LO = pd.Timestamp('2015-01-01', tz='UTC').timestamp()/86400
CAT_HI = pd.Timestamp('2026-12-21 23:59', tz='UTC').timestamp()/86400

def spatial_mask(boxes):
    m = np.zeros(len(clat), bool)
    for a,b,c,dd in boxes:
        if c <= dd: m |= (clat>=a)&(clat<=b)&(clon>=c)&(clon<=dd)
        else: m |= (clat>=a)&(clat<=b)&((clon>=c)|(clon<=dd))
    return m

# decluster (round2/3 definition)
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
cat['decl'] = cat.id.isin(keep_ids)
decl_mask_cat = cat.decl.values
print('decluster keep', len(keep_ids), 'of', len(sc))

def rf(m):
    return 0.611 if m<6 else 0.630 if m<6.5 else 0.643 if m<7 else 0.664 if m<8 else 0.714
d['e_decl'] = d.p * d.magnitude.map(rf)

GROUPS = list(d.groupby(['era','location','magnitude']).groups.values())
ev_times = [None]*len(d); ev_decl = [None]*len(d)
ev_ids = [None]*len(d); ev_decl_ids = [None]*len(d)
for (era, loc, mag), idx in d.groupby(['era','location','magnitude']).groups.items():
    BOX = BOX17 if era=='2017–2020' else BOX_BASE
    m = spatial_mask(boxes_for(loc, BOX)) & (cmag >= mag)
    t = np.sort(ct[m]); ids = cat.id.values[m][np.argsort(ct[m])]
    md = m & decl_mask_cat
    td = np.sort(ct[md]); idsd = cat.id.values[md][np.argsort(ct[md])]
    for i in idx:
        ev_times[i] = t; ev_ids[i] = ids; ev_decl[i] = td; ev_decl_ids[i] = idsd

def hits_matrix(idxs, S, decl=False):
    """S: (nrep, len(idxs)) shifts. Returns bool matrix."""
    idxs = np.asarray(idxs); nrep = S.shape[0]
    LO = sigd[idxs] + S; HI = LO + win[idxs]
    H = np.zeros((nrep, len(idxs)), bool)
    pos = {v:k for k,v in enumerate(idxs)}
    ev = ev_decl if decl else ev_times
    for gidx in GROUPS:
        gg = [i for i in gidx if i in pos]
        if not gg: continue
        gg = np.asarray(gg); kk = np.array([pos[i] for i in gg]); t = ev[gg[0]]
        if len(t)==0: continue
        j = np.searchsorted(t, LO[:, kk]); jj = np.minimum(j, len(t)-1)
        H[:, kk] = (j < len(t)) & (t[jj] <= HI[:, kk])
    return H

def hits_at(idxs, shift, decl=False):
    idxs = np.asarray(idxs)
    return hits_matrix(idxs, np.full((1, len(idxs)), float(shift)), decl)[0]

# replication check
h0 = hits_at(np.arange(len(d)), 0.0)
print('replication hits', int(h0.sum()), 'orig', int(d.hit.sum()),
      'agree', float((h0 == d.hit.values.astype(bool)).mean()))

def sample_shift_matrix(idxs, nrep, pad_lo=0.0, pad_hi=0.0):
    idxs = np.asarray(idxs); w, sg = win[idxs], sigd[idxs]
    lo_mag = np.maximum(60.0, w+1)
    S = rng.uniform(lo_mag, 700, (nrep, len(idxs))) * rng.choice([-1,1], (nrep, len(idxs)))
    bad = (sg+S-pad_lo < CAT_LO) | (sg+w+S+pad_hi > CAT_HI)
    for _ in range(100):
        if not bad.any(): break
        S[bad] = rng.uniform(np.broadcast_to(lo_mag,(nrep,len(idxs)))[bad], 700) * rng.choice([-1,1], bad.sum())
        bad = (sg+S-pad_lo < CAT_LO) | (sg+w+S+pad_hi > CAT_HI)
    return S

sel = np.where(eras=='2025–2026')[0]
print('sel n', len(sel), 'hits', int(d.hit.values[sel].sum()),
      'exp', round(float(d.p.values[sel].sum()),2),
      'exp_decl', round(float(d.e_decl.values[sel].sum()),2),
      'win med', float(np.median(win[sel])), 'win max', float(win[sel].max()))
h_decl0 = hits_at(sel, 0.0, decl=True)
print('decl hits sel', int(h_decl0.sum()), 'PG_decl', round(float(h_decl0.sum()/d.e_decl.values[sel].sum()),3))

results = {}

# ================= T5 lag scan 2025-2026 =================
DELTAS = [-30,-20,-10,0,10,15,20,30,45]
obs = {}
for dt_ in DELTAS:
    hd = hits_at(sel, float(dt_), decl=True); hr = hits_at(sel, float(dt_), decl=False)
    obs[dt_] = dict(hits_decl=int(hd.sum()), PG_decl=float(hd.sum()/d.e_decl.values[sel].sum()),
                    hits_raw=int(hr.sum()), PG_raw=float(hr.sum()/d.p.values[sel].sum()))
    print(f"T5 dt={dt_:+d} decl {hd.sum()} PG={obs[dt_]['PG_decl']:.3f} | raw {hr.sum()} PG={obs[dt_]['PG_raw']:.3f}")

NREP = 2000
SB = sample_shift_matrix(sel, NREP, pad_lo=30.0, pad_hi=45.0)
pgd = np.zeros((NREP, len(DELTAS))); pgr = np.zeros((NREP, len(DELTAS)))
for di, dt_ in enumerate(DELTAS):
    pgd[:, di] = hits_matrix(sel, SB+dt_, decl=True).sum(1)/d.e_decl.values[sel].sum()
    pgr[:, di] = hits_matrix(sel, SB+dt_, decl=False).sum(1)/d.p.values[sel].sum()
def maxstat(pg, obs_pg):
    out = {}
    for name, cols in [('all', list(range(len(DELTAS)))),
                       ('neg', [i for i,x in enumerate(DELTAS) if x<0]),
                       ('pos', [i for i,x in enumerate(DELTAS) if x>0])]:
        mx = pg[:, cols].max(1); o = max(obs_pg[DELTAS[i]] for i in cols)
        out[name] = dict(obs_max=float(o), null_mean=float(mx.mean()),
                         null95=float(np.percentile(mx,95)),
                         perm_p=float((mx>=o).mean()))
    return out
ms_decl = maxstat(pgd, {k:v['PG_decl'] for k,v in obs.items()})
ms_raw = maxstat(pgr, {k:v['PG_raw'] for k,v in obs.items()})
print('T5 maxstat decl', ms_decl)
print('T5 maxstat raw', ms_raw)
print('T5 null PG_decl mean by dt', dict(zip(DELTAS, np.round(pgd.mean(0),3))))
print('T5 null PG_raw mean by dt', dict(zip(DELTAS, np.round(pgr.mean(0),3))))
# percentile of obs at each dt vs its own null column
pct_dt = {str(dt_): float((pgd[:,i] <= obs[dt_]['PG_decl']).mean()*100)
          for i,dt_ in enumerate(DELTAS)}
print('T5 obs PG_decl percentile by dt', {k:round(v,1) for k,v in pct_dt.items()})
results['T5_lag'] = dict(obs={str(k):v for k,v in obs.items()}, maxstat_decl=ms_decl,
                         maxstat_raw=ms_raw, pct_dt_decl=pct_dt,
                         null_mean_decl={str(DELTAS[i]):float(pgd[:,i].mean()) for i in range(len(DELTAS))})

# ---- hit event attribution (raw + decl) ----
def first_event(i, decl=False):
    t = ev_decl[i] if decl else ev_times[i]
    ids = ev_decl_ids[i] if decl else ev_ids[i]
    lo, hi = sigd[i], sigd[i]+win[i]
    j = np.searchsorted(t, lo)
    if j < len(t) and t[j] <= hi:
        return ids[j], t[j]
    return None, None

attr_raw = {i: first_event(i, False) for i in sel}
attr_decl = {i: first_event(i, True) for i in sel}
hit_claims = [i for i in sel if attr_raw[i][0] is not None]
indep_events = sorted(set(attr_raw[i][0] for i in hit_claims))
print('T5 hit claims', len(hit_claims), 'independent raw events', len(indep_events))
ev_info = cat.set_index('id')
for eid in indep_events:
    r = ev_info.loc[eid]
    ncl = sum(1 for i in hit_claims if attr_raw[i][0]==eid)
    print('  event', eid, r['time'], 'M', r['mag'], 'claims', ncl)
decl_hit_claims = [i for i in sel if attr_decl[i][0] is not None]
indep_decl = sorted(set(attr_decl[i][0] for i in decl_hit_claims))
print('decl hit claims', len(decl_hit_claims), 'independent decl events', len(indep_decl))

# ---- Kamchatka leave-out ----
jul = cat[(cat.time>='2025-07-01')&(cat.time<'2025-08-15')].sort_values('mag', ascending=False)
print('top Jul-Aug2025 events:\n', jul.head(3)[['id','time','mag','latitude','longitude']].to_string())
kam = jul.iloc[0]; kam_d = kam['time'].timestamp()/86400
print('Kamchatka event', kam['id'], kam['time'], kam['mag'])

def subset_stats(idxs, label):
    idxs = np.asarray(idxs)
    hd = hits_at(idxs, 0.0, decl=True); hr = hits_at(idxs, 0.0, decl=False)
    ed = float(d.e_decl.values[idxs].sum()); er = float(d.p.values[idxs].sum())
    # independent-shift null (T1 style), decl + raw
    S = sample_shift_matrix(idxs, 2000)
    nh_d = hits_matrix(idxs, S, decl=True).sum(1)
    nh_r = hits_matrix(idxs, S, decl=False).sum(1)
    out = dict(label=label, n=int(len(idxs)),
               hits_decl=int(hd.sum()), exp_decl=ed, PG_decl=float(hd.sum()/ed),
               null_decl_mean_PG=float(nh_d.mean()/ed),
               pct_decl=float((nh_d<=hd.sum()).mean()*100),
               hits_raw=int(hr.sum()), exp_raw=er, PG_raw=float(hr.sum()/er),
               null_raw_mean_PG=float(nh_r.mean()/er),
               pct_raw=float((nh_r<=hr.sum()).mean()*100))
    print(label, {k:(round(v,3) if isinstance(v,float) else v) for k,v in out.items() if k!='label'})
    return out

# variant A: remove claims signed within +-30d of event
maskA = np.abs(sigd[sel]-kam_d) > 30
# variant B: remove claims whose window overlaps event+-30d
maskB = ~((sigd[sel] <= kam_d+30) & (sigd[sel]+win[sel] >= kam_d-30))
# variant C: remove claims whose raw hit event is Kamchatka (or decl hit event is Kamchatka)
maskC = np.array([attr_raw[i][0] != kam['id'] for i in sel])
print('Kamchatka variants removed: A(sig+-30d)', int((~maskA).sum()),
      'B(window overlaps ev+-30d)', int((~maskB).sum()),
      'C(hit=KAM)', int((~maskC).sum()))
kam_stats = {}
for name, mask in [('A_sig_pm30', maskA), ('B_win_overlap_pm30', maskB), ('C_hit_is_kam', maskC)]:
    kam_stats[name] = subset_stats(sel[mask], 'kam_'+name)
results['T5_kamchatka'] = dict(event_id=str(kam['id']), event_time=str(kam['time']),
                               event_mag=float(kam['mag']), variants=kam_stats)

# ---- leave-one independent event (raw attribution; decl PG recomputed) ----
# remove claims attributed to that event (raw), recompute decl PG; also numerator-only variant
loo_ev = []
for eid in indep_events:
    keep = np.array([i for i in sel if attr_raw[i][0] != eid])
    hd = hits_at(keep, 0.0, decl=True)
    loo_ev.append(dict(event=str(eid), time=str(ev_info.loc[eid,'time']),
                       mag=float(ev_info.loc[eid,'mag']),
                       n_claims_removed=int(len(sel)-len(keep)),
                       PG_decl=float(hd.sum()/d.e_decl.values[keep].sum()),
                       hits_decl=int(hd.sum())))
pg_loo = [x['PG_decl'] for x in loo_ev]
print('LOO event PG_decl range', round(min(pg_loo),3), round(max(pg_loo),3))
print('LOO worst:', min(loo_ev, key=lambda x:x['PG_decl']))
# decl-attribution version
loo_ev_d = []
for eid in indep_decl:
    keep = np.array([i for i in sel if attr_decl[i][0] != eid])
    hd = hits_at(keep, 0.0, decl=True)
    loo_ev_d.append(dict(event=str(eid), time=str(ev_info.loc[eid,'time']),
                         mag=float(ev_info.loc[eid,'mag']),
                         n_claims_removed=int(len(sel)-len(keep)),
                         PG_decl=float(hd.sum()/d.e_decl.values[keep].sum())))
pg_loo_d = [x['PG_decl'] for x in loo_ev_d]
print('LOO decl-event PG_decl range', round(min(pg_loo_d),3), round(max(pg_loo_d),3),
      'worst', min(loo_ev_d, key=lambda x:x['PG_decl']))

# ---- leave-one month (signature month) ----
months = pd.Series(d.sig.values[sel]).dt.strftime('%Y-%m')
loo_m = []
for mo in sorted(months.unique()):
    keep = sel[months.values != mo]
    hd = hits_at(keep, 0.0, decl=True); hr = hits_at(keep, 0.0, decl=False)
    loo_m.append(dict(month=mo, n_removed=int(len(sel)-len(keep)),
                      PG_decl=float(hd.sum()/d.e_decl.values[keep].sum()),
                      PG_raw=float(hr.sum()/d.p.values[keep].sum())))
print('LOO month PG_decl range', round(min(x['PG_decl'] for x in loo_m),3),
      round(max(x['PG_decl'] for x in loo_m),3))
print('LOO month worst', min(loo_m, key=lambda x:x['PG_decl']))
print('months:', [(x['month'], x['n_removed'], round(x['PG_decl'],2)) for x in loo_m])
results['T5_loo'] = dict(n_indep_raw=len(indep_events), n_indep_decl=len(indep_decl),
                         loo_event_range=[float(min(pg_loo)), float(max(pg_loo))],
                         loo_event_worst=min(loo_ev, key=lambda x:x['PG_decl']),
                         loo_decl_event_range=[float(min(pg_loo_d)), float(max(pg_loo_d))],
                         loo_decl_event_worst=min(loo_ev_d, key=lambda x:x['PG_decl']),
                         loo_month_range=[float(min(x['PG_decl'] for x in loo_m)),
                                          float(max(x['PG_decl'] for x in loo_m))],
                         loo_month_worst=min(loo_m, key=lambda x:x['PG_decl']),
                         loo_months=loo_m)

# ================= T6 rigid block shift =================
# single Delta for whole 2025-2026 sequence; |Delta| in [60,700], sign random;
# reject if any shifted window leaves catalog or block overlaps original block span
orig_lo, orig_hi = sigd[sel].min(), (sigd[sel]+win[sel]).max()
print('block span', pd.Timestamp(orig_lo*86400, unit='s', tz='UTC'),
      pd.Timestamp(orig_hi*86400, unit='s', tz='UTC'), 'days', round(float(orig_hi-orig_lo),1))
deltas = []
tries = 0
while len(deltas) < 2000 and tries < 200000:
    tries += 1
    dl = rng.uniform(60, 700) * rng.choice([-1,1])
    if sigd[sel].min()+dl < CAT_LO or (sigd[sel]+win[sel]).max()+dl > CAT_HI:
        continue
    deltas.append(dl)
deltas = np.array(deltas)
print('rigid deltas accepted', len(deltas), 'tries', tries,
      'mean', round(float(deltas.mean()),1), 'sd', round(float(deltas.std()),1),
      'frac neg', round(float((deltas<0).mean()),3),
      'min/max', round(float(deltas.min()),1), round(float(deltas.max()),1))
S_rigid = np.repeat(deltas[:,None], len(sel), axis=1)
nh_r = hits_matrix(sel, S_rigid, decl=False).sum(1)
nh_d = hits_matrix(sel, S_rigid, decl=True).sum(1)
act_r = int(d.hit.values[sel].sum()); act_d = int(h_decl0.sum())
er = float(d.p.values[sel].sum()); ed = float(d.e_decl.values[sel].sum())
def nullsumm(nh, act, exp):
    pg = nh/exp
    return dict(null_hits_mean=float(nh.mean()), null_hits_sd=float(nh.std()),
                null_PG_mean=float(pg.mean()), null_PG_sd=float(pg.std()),
                null_PG_q025=float(np.percentile(pg,2.5)), null_PG_q975=float(np.percentile(pg,97.5)),
                act_hits=int(act), act_PG=float(act/exp),
                act_percentile=float((nh<=act).mean()*100),
                p_ge=float((nh>=act).mean()))
t6_raw = nullsumm(nh_r, act_r, er); t6_decl = nullsumm(nh_d, act_d, ed)
print('T6 rigid raw', {k:round(v,3) if isinstance(v,float) else v for k,v in t6_raw.items()})
print('T6 rigid decl', {k:round(v,3) if isinstance(v,float) else v for k,v in t6_decl.items()})
# compare independent-shift null sd (T1 style) same subset
S_ind = sample_shift_matrix(sel, 2000)
nh_ind_r = hits_matrix(sel, S_ind, decl=False).sum(1)
nh_ind_d = hits_matrix(sel, S_ind, decl=True).sum(1)
print('T6 indep-shift comparison raw mean/sd PG', round(float(nh_ind_r.mean()/er),3),
      round(float(nh_ind_r.std()/er),3), 'pct', round(float((nh_ind_r<=act_r).mean()*100),2))
print('T6 indep-shift comparison decl mean/sd PG', round(float(nh_ind_d.mean()/ed),3),
      round(float(nh_ind_d.std()/ed),3), 'pct', round(float((nh_ind_d<=act_d).mean()*100),2))
results['T6_rigid'] = dict(nrep=int(len(deltas)), delta_mean=float(deltas.mean()),
                           delta_sd=float(deltas.std()), frac_neg=float((deltas<0).mean()),
                           raw=t6_raw, decl=t6_decl,
                           indep_raw=dict(mean_PG=float(nh_ind_r.mean()/er), sd_PG=float(nh_ind_r.std()/er),
                                          pct=float((nh_ind_r<=act_r).mean()*100)),
                           indep_decl=dict(mean_PG=float(nh_ind_d.mean()/ed), sd_PG=float(nh_ind_d.std()/ed),
                                           pct=float((nh_ind_d<=act_d).mean()*100)))

# ---- why null PG 1.108 (2025-26) > 0.848 (all era)? decomposition ----
# (a) landing-era activity: global catalog rates by year, raw & declustered
cat['year'] = cat.time.dt.year
for thr in [6.0, 6.5, 7.0]:
    rates = {}
    for y in range(2015, 2027):
        sub = cat[(cat.year==y)&(cat.mag>=thr)]
        rates[y] = (len(sub), int(sub.decl.sum()))
    base_rate = np.mean([rates[y][0] for y in range(2015,2025)])
    base_decl = np.mean([rates[y][1] for y in range(2015,2025)])
    print(f'global M>={thr} counts/yr raw/decl:', rates,
          '2015-24 mean', round(float(base_rate),1), round(float(base_decl),1))
# landing calendar distribution of T1-style independent shifts for sel
land_years = pd.Series(pd.to_datetime((sigd[sel]+S_ind).ravel()*86400, unit='s', utc=True)).dt.year
print('T1-style landing year dist (sel):', land_years.value_counts(normalize=True).sort_index().round(3).to_dict())
land_years_rigid = pd.Series(pd.to_datetime((sigd[sel]+S_rigid).ravel()*86400, unit='s', utc=True)).dt.year
print('rigid landing year dist:', land_years_rigid.value_counts(normalize=True).sort_index().round(3).to_dict())
# all-era landing dist
S_all = sample_shift_matrix(np.arange(len(d)), 500)
land_all = pd.Series(pd.to_datetime((sigd+S_all).ravel()*86400, unit='s', utc=True)).dt.year
print('all-era landing year dist:', land_all.value_counts(normalize=True).sort_index().round(3).to_dict())

# (b) counterfactuals: same claims, altered windows / landing era
# variant 1: sel claims, windows truncated to 10d, denominator recomputed from lambda
lam = d.strict_lambda.values
def null_pg_variant(idxs, win_override=None, shift_sampler=None, nrep=2000, decl=False):
    idxs = np.asarray(idxs)
    w = win[idxs] if win_override is None else np.full(len(idxs), float(win_override))
    p_new = 1-np.exp(-lam[idxs]*w/365.25)
    if decl:
        p_new = p_new * np.array([rf(m) for m in d.magnitude.values[idxs]])
    S = shift_sampler(idxs, nrep) if shift_sampler else sample_shift_matrix(idxs, nrep)
    # hits with overridden window: temporarily patch win global via manual matrix
    LO = sigd[idxs] + S; HI = LO + w
    H = np.zeros((nrep, len(idxs)), bool)
    pos = {v:k for k,v in enumerate(idxs)}
    ev = ev_decl if decl else ev_times
    for gidx in GROUPS:
        gg = [i for i in gidx if i in pos]
        if not gg: continue
        gg = np.asarray(gg); kk = np.array([pos[i] for i in gg]); t = ev[gg[0]]
        if len(t)==0: continue
        j = np.searchsorted(t, LO[:, kk]); jj = np.minimum(j, len(t)-1)
        H[:, kk] = (j < len(t)) & (t[jj] <= HI[:, kk])
    nh = H.sum(1)
    return float(nh.mean()/p_new.sum()), float(nh.std()/p_new.sum()), float(p_new.sum())

print('variant sel as-is raw null PG', [round(x,3) for x in null_pg_variant(sel)])
print('variant sel win=10d raw null PG', [round(x,3) for x in null_pg_variant(sel, win_override=10)])
print('variant sel win=25d raw null PG', [round(x,3) for x in null_pg_variant(sel, win_override=25)])
early_sel = np.where(eras=='2017–2020')[0]
sub_early = rng.choice(early_sel, 500, replace=False)
print('variant early500 as-is raw null PG', [round(x,3) for x in null_pg_variant(sub_early, nrep=1000)])
print('variant early500 win=25d raw null PG', [round(x,3) for x in null_pg_variant(sub_early, win_override=25, nrep=1000)])

# variant: force landing era. Shift sel claims so windows land in 2017-2020 vs 2023-2025
def landing_sampler(target_lo, target_hi):
    tlo = pd.Timestamp(target_lo, tz='UTC').timestamp()/86400
    thi = pd.Timestamp(target_hi, tz='UTC').timestamp()/86400
    def sampler(idxs, nrep):
        idxs = np.asarray(idxs); w, sg = win[idxs], sigd[idxs]
        # draw landing start uniform in [tlo, thi-w]
        land = rng.uniform(tlo, thi, (nrep, len(idxs)))
        land = np.minimum(land, thi - w)
        return land - sg
    return sampler
print('variant sel land 2017-2020 raw null PG',
      [round(x,3) for x in null_pg_variant(sel, shift_sampler=landing_sampler('2017-01-01','2020-12-31'))])
print('variant sel land 2023-2025 raw null PG',
      [round(x,3) for x in null_pg_variant(sel, shift_sampler=landing_sampler('2023-01-01','2025-12-31'))])
print('variant sel land 2015-2024 (lambda base era) raw null PG',
      [round(x,3) for x in null_pg_variant(sel, shift_sampler=landing_sampler('2015-01-01','2024-12-31'))])
print('variant early500 land 2023-2025 raw null PG',
      [round(x,3) for x in null_pg_variant(sub_early, shift_sampler=landing_sampler('2023-01-01','2025-12-31'), nrep=1000)])
print('variant early500 land 2017-2020 raw null PG',
      [round(x,3) for x in null_pg_variant(sub_early, shift_sampler=landing_sampler('2017-01-01','2020-12-31'), nrep=1000)])

# (c) Poisson-vs-clustering penalty vs mean p: theoretical check via declustered/raw event counts in boxes
# mean p by era and null PG by era (from T1): print
for e in ['2017–2020','2021–2024','2025–2026']:
    m = eras==e
    print(e, 'mean p', round(float(d.p.values[m].mean()),4),
          'mean lam', round(float(lam[m].mean()),3), 'med lam', round(float(np.median(lam[m])),3),
          'win med', float(np.median(win[m])), 'mag mean', round(float(d.magnitude.values[m].mean()),2))

json.dump(results, open(ROOT/'code/results_t5-t6.json','w'), ensure_ascii=False, indent=1)
print('saved debate-final_results.json')
