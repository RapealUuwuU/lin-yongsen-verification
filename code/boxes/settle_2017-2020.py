import pandas as pd, numpy as np, pathlib, math, re, json, sys
from datetime import timedelta
sys.path.insert(0,str(pathlib.Path(__file__).parent))
base=pathlib.Path(__file__).resolve().parent.parent.parent/"data"
# reuse BOX/STATION from 2021-2024 settle.py by exec of its definitions part
src=(base/"2021-2024/settle.py").read_text()
defs=src.split("def boxes_for")[0].split("cat=cat.sort_values")[1]
# simpler: exec only BOX/STATION assignments
ns={}
for chunk in re.findall(r"(BOX=\{.*?\n\}|BOX\.update\(\{.*?\n\}\)|STATION=\{.*?\})",src,re.S):
    exec(chunk,ns)
BOX=ns["BOX"]; STATION=ns["STATION"]
# --- era expansions (disclosed in report) ---
BOX.update({
"南日本":[(30,38.5,129,141)],"北日本":[(38.5,46,139,146)],"東日本":[(34,46,138,146)],
"西日本":[(31,38,129,137)],"中日本":[(34,38,136,141)],"本州":[(33,42,130,142)],
"四國":[(33,34.5,132,135)],"九州":[(30.5,34,129,132)],"南韓":[(34,39,126,130)],
"東台灣":[(21.8,25.3,120.8,122.5)],"南台灣":[(21.8,23.8,119.8,120.9)],"北台灣":[(24.5,25.5,120.8,122.5)],
"中台灣":[(23.5,24.6,120.2,121.6)],"中南台灣":[(21.8,24.2,119.8,121.3)],"西台灣":[(21.8,25.3,119.5,121.2)],
"南臺灣":[(21.8,23.8,119.8,120.9)],"台東外海":[(21.5,24,121,123)],"台東":[(21.8,23.6,120.7,121.7)],
"屏東":[(21.8,22.9,120.4,121.0)],"澎湖":[(23.2,23.8,119.3,119.8)],"南投":[(23.5,24.3,120.6,121.3)],
"台中":[(23.9,24.4,120.5,121.3)],"苗栗":[(24.3,24.8,120.7,121.2)],"雲林":[(23.5,23.9,120.1,120.8)],
"南宜蘭":[(24.3,24.7,121.5,122.0)],"北宜蘭":[(24.7,25.0,121.5,122.0)],"北花蓮":[(23.8,24.5,121.3,122.0)],
"蘇澳鎮":[(24.5,24.7,121.7,122.0)],"板橋":[(24.95,25.05,121.4,121.6)],"梨山":[(24.2,24.4,121.2,121.4)],
"蘭嶼":[(21.9,22.2,121.4,121.7)],"南澳鄉":[(24.3,24.6,121.6,122.0)],"大同鄉":[(24.5,24.8,121.3,121.7)],
"秀林鄉":[(23.9,24.3,121.2,121.8)],"鳳林鎮":[(23.6,23.9,121.3,121.7)],"埔里鎮":[(23.9,24.1,120.9,121.1)],
"馬里亞納群島":[(11,21,141,147)],"北馬里亞納群島":[(14,21,144,147)],"小笠原群島":[(26,28,141,143)],
"奄美大島":[(27.8,28.6,128.8,130)],"宮古島":[(24.6,25.0,125.1,125.5)],"青森":[(40.3,41.6,139.8,141.8)],
"千葉":[(34.6,36.1,139.6,140.9)],"茨城":[(35.7,37.0,139.7,141.0)],"長野":[(35.2,37.0,137.3,138.9)],
"熊本":[(32.1,33.2,129.9,131.3)],"鹿兒島":[(30.9,32.3,129.8,131.2)],"福岡":[(33.2,34.0,130.0,131.2)],
"大分":[(32.7,33.8,130.8,132.2)],"京都":[(34.7,35.8,135.0,136.0)],"廣島":[(34.1,35.0,131.9,133.4)],
"大阪":[(34.3,35.0,135.1,135.9)],"福島":[(36.8,38.0,139.2,141.2)],"佐渡":[(37.8,38.4,137.9,138.6)],
"千島群島":[(43,51,146,157)],"北菲律賓":[(13,19,119,123)],"馬尼拉":[(13.8,15.0,120.7,121.3)],
"達沃":[(5.5,8,124.5,127)],"蘇門答臘":[(-6,6,95,106)],"所羅門群島":[( -11,-5,155,163)],
"新克里多尼亞":[( -23,-19,163,168)],"印度":[(6,36,68,98)],"巴基斯坦":[(23,37,61,78)],
"伊拉克":[(29,38,38,49)],"韓國":[(34,39,126,130)],"中亞":[(35,55,46,88)],"新疆":[(34,49,73,97)],
"江蘇":[(30.7,35.2,116.3,122.0)],"上海":[(30.6,31.9,120.8,122.2)],"伊朗":[(24,40,44,64)],
"西伊朗":[(30,40,44,52)],"土耳其":[(36,42,26,45)],"北土耳其":[(39.5,42.3,26,45)],
"西土耳其":[(36,42,26,31)],"東土耳其":[(36,42,38,45)],"南土耳其":[(36,38.5,28,45)],
"伊斯坦堡":[(40.7,41.6,27.9,29.9)],"安卡拉":[(39.5,40.2,32.3,33.2)],"卡爾斯":[(39.8,41.0,42.5,44.0)],
"伊茲密爾":[(37.8,39.2,26.3,28.5)],"伊士麥":[(37.8,39.2,26.3,28.5)],"埃拉澤":[(38.3,39.0,39.0,40.0)],
"馬拉蒂亞":[(37.9,38.8,37.8,39.3)],"博盧":[(40.3,41.0,31.0,32.2)],"馬尼薩":[(38.3,39.3,27.3,29.0)],
"凡城":[(37.8,39.2,42.5,44.5)],"賓格爾":[(38.7,39.5,40.2,41.2)],"哈塔伊":[(35.8,36.9,35.8,36.8)],
"布爾薩":[(39.8,40.6,28.3,29.9)],"巴勒克西爾":[(39.0,40.2,26.8,28.7)],"安塔利亞":[(36.5,37.4,29.8,32.2)],
"西利夫里":[(40.9,41.3,27.9,28.5)],"西利布里亞":[(40.9,41.3,27.9,28.5)],"西里夫里":[(40.9,41.3,27.9,28.5)],
"錫諾普":[(41.8,42.2,34.8,35.5)],"佩什科比":[(37.0,37.6,30.3,31.0)],"薩蘭德":[(39.8,40.1,19.8,20.2)],
"黑海":[(40,47,27,42)],"地中海":[(30,46,-6,36)],"賽普勒斯":[(34.5,35.8,32,34.7)],
"克里特島":[(34.8,35.7,23.3,26.4)],"南希臘":[(34.8,38.5,19,24.5)],"羅得島":[(35.8,36.5,27.7,28.4)],
"墨西尼":[(36.8,37.6,21.5,22.4)],"保加利亞":[(41.2,44.2,22.3,28.7)],"羅馬尼亞":[(43.6,48.3,20.2,30.0)],
"烏克蘭":[(44,52.4,22,40.2)],"喬治亞":[(41,43.6,39.9,46.7)],"亞美尼亞":[(38.8,41.3,43.4,46.8)],
"巴統":[(41.5,41.8,41.5,41.9)],"北義大利":[(43.5,47.1,6.6,13.9)],"南義大利":[(37.8,42.0,14.5,18.6)],
"中義大利":[(41.2,44.0,10.0,14.8)],"英國":[(49.9,58.7,-8.2,1.8)],"格拉斯哥":[(55.7,56.0,-4.6,-4.1)],
"北歐":[(54,71,-25,32)],"非洲":[(-35,38,-18,52)],"南非":[(-35,-22,16,33)],"德本":[(-30.2,-29.5,30.6,31.3)],
"波札那":[(-27,-17,19.9,29.4)],"美國":[(18,72,-180,-66)],"北美洲":[(7,84,-168,-52)],
"加拿大":[(41,84,-141,-52)],"華盛頓州":[(45.5,49.1,-125,-116.9)],"猶他州":[(36.9,42.1,-114.1,-109.0)],
"加利福尼亞州":[(32,42.5,-125,-114)],"舊金山":[(37.2,38.3,-123,-122)],"洛杉磯":[(33,35,-119,-117)],
"瓜地馬拉":[(13.7,18.5,-92.3,-88.2)],"泰國":[(5.6,20.5,97.3,105.7)],"印度洋":[(-40,25,40,110)],
"西太平洋":[(-40,45,120,180),(-40,45,-180,-140)],"中途島":[(27.8,28.5,-178,-177)],
"奧克蘭":[( -37.2,-36.3,174.3,175.2)],"比利比諾":[(62,65,165,170)],"大洋城":[(59.5,60.2,150.3,151.0)],
"馬爾馬拉埃雷利西":[(40.8,41.1,27.7,28.0)],
})
KEYS=sorted(BOX,key=len,reverse=True)
def boxes_for(loc):
    if not isinstance(loc,str) or not loc: return []
    s=re.sub(r"不含[^\s、，,或）)]+"," ",loc)  # exclusion mentions are not targets
    out=[]
    for k in KEYS:
        if k in s:
            out.extend(BOX[k]); s=s.replace(k," ")
    return out

fc=pd.read_csv(base/"2017-2020/extraction_all.csv",encoding="utf-8")
fc=fc[fc.is_forecast==1].copy()
g=pd.read_csv(base/"usgs_global_m4_2015_2026.csv"); tw=pd.read_csv(base/"usgs_taiwan_m2_2015_2026.csv")
cat=pd.concat([g,tw]).drop_duplicates("id"); cat["time"]=pd.to_datetime(cat["time"],utc=True)
cat=cat.sort_values("time").reset_index(drop=True)
ct=cat["time"].values.astype("datetime64[ns]"); clat=cat["latitude"].values; clon=cat["longitude"].values
cmag=cat["mag"].values; cid=cat["id"].values
bmask=((cat["time"]>="2015-01-01")&(cat["time"]<"2025-01-01")).values
blat,blon,bmag=clat[bmask],clon[bmask],cmag[bmask]

def spatial(lat,lon,boxes):
    m=np.zeros(len(lat),bool)
    for a,b,c,d in boxes:
        if c<=d: m|=(lat>=a)&(lat<=b)&(lon>=c)&(lon<=d)
        else: m|=(lat>=a)&(lat<=b)&((lon>=c)|(lon<=d))
    return m

# cache boxes per location string; lambda per (location, threshold)
box_cache={loc:boxes_for(loc) for loc in fc.location.dropna().unique()}
lam_cache={}
def lam(loc,thr):
    key=(loc,thr)
    if key not in lam_cache:
        boxes=box_cache.get(loc,[])
        if not boxes: lam_cache[key]=0.0
        else:
            sel=bmag>=thr
            lam_cache[key]=float(spatial(blat[sel],blon[sel],boxes).sum())/10.0
    return lam_cache[key]

cutoff=np.datetime64(pd.Timestamp("2026-12-21 23:59",tz="Asia/Taipei").tz_convert("UTC").tz_localize(None))
results=[]
for _,row in fc.iterrows():
    sig=pd.Timestamp(row.signature,tz="Asia/Taipei").tz_convert("UTC").tz_localize(None)
    win=int(row.window_days); mag=float(row.magnitude)
    end=sig+timedelta(days=win)
    boxes=box_cache.get(row.location,[]) if isinstance(row.location,str) else []
    settleable=len(boxes)>0
    rec=dict(signature=row.signature,published=row.published,updated=row.updated,title=row.title,link=row.link,
        unit_idx=row.unit_idx,window_days=win,magnitude=mag,mag_upper=row.mag_upper,location=row.location,
        station=row.station,color=row.color,settleable=int(settleable),expired=int(np.datetime64(end)<=cutoff),
        edited_gt1d=int((pd.Timestamp(row.updated)-pd.Timestamp(row.published))>timedelta(days=1)))
    if settleable:
        for track,thr,extra in [("strict",mag,0),("loose",mag-1.0,7)]:
            t0=np.datetime64(sig); t1=np.datetime64(end+timedelta(days=extra))
            i0=np.searchsorted(ct,t0); i1=np.searchsorted(ct,t1,side="right")
            sl=slice(i0,i1)
            hit=spatial(clat[sl],clon[sl],boxes)&(cmag[sl]>=thr)
            hits=cid[sl][hit]
            rec[f"{track}_hit"]=int(len(hits)>0); rec[f"{track}_hit_ids"]=";".join(map(str,hits[:50]))
            rec[f"{track}_n_hit_events"]=len(hits)
            L=lam(row.location,thr)
            rec[f"{track}_lambda"]=L; rec[f"{track}_p"]=1-math.exp(-L*(win+extra)/365.25)
    results.append(rec)
res=pd.DataFrame(results)
res["sig_dt"]=pd.to_datetime(res.signature); res=res.sort_values(["sig_dt","published","unit_idx"]).reset_index(drop=True)
print("units",len(res),"settleable",res.settleable.sum(),"unsettled loc examples:")
print(res[res.settleable==0][["published","location","title"]].head(15).to_string())

# dedup (main track): same station+color+(mag,mag_upper), windows overlap, keep first.
# station missing: proxy key color+mag+location (disclosed, as 2021-2024 adaptation)
keep=np.ones(len(res),bool); kept_by_key={}
for i,r in res.iterrows():
    st=str(r.station) if pd.notna(r.station) and str(r.station)!="" else ""
    key=(st,str(r.color),r.magnitude,str(r.mag_upper)) if st else ("",str(r.color),r.magnitude,r.location)
    s1=r.sig_dt; e1=s1+timedelta(days=int(r.window_days))
    dup=False
    for (s2,e2) in kept_by_key.get(key,[]):
        if s1<=e2 and s2<=e1: dup=True; break
    if dup: keep[i]=False
    else: kept_by_key.setdefault(key,[]).append((s1,e1))
res["dedup_keep"]=keep.astype(int)
# same-day different-station same-location group sensitivity: within dedup-kept, same signature date
# + same location + same mag + same window, keep first only
gkeep=np.ones(len(res),bool); seen=set()
for i,r in res.iterrows():
    if not keep[i]: gkeep[i]=False; continue
    gk=(str(r.sig_dt.date()),r.location,r.magnitude,int(r.window_days))
    if gk in seen: gkeep[i]=False
    else: seen.add(gk)
res["group_keep"]=gkeep.astype(int)
res.to_csv(base/"2017-2020/settlement_all.csv",index=False)
print("dedup kept",keep.sum(),"group kept",gkeep.sum())

from scipy.stats import norm
def summarize(df,label):
    out={}; d=df[(df.settleable==1)&(df.expired==1)]
    for track in ["strict","loose"]:
        n=len(d); obs=int(d[f"{track}_hit"].sum()); exp=float(d[f"{track}_p"].sum())
        var=float((d[f"{track}_p"]*(1-d[f"{track}_p"])).sum())
        z=(obs-0.5-exp)/math.sqrt(var) if var>0 else 0
        pval=float(1-norm.cdf(z)) if obs>0 else 1.0
        uniq=set()
        for s in d[f"{track}_hit_ids"].dropna(): uniq.update([x for x in str(s).split(";") if x])
        out[track]=dict(n=n,obs=obs,expected=round(exp,2),hit_rate=round(obs/n,4) if n else None,
            mean_p=round(exp/n,4) if n else None,PG=round(obs/exp,3) if exp else None,p_value=pval,
            unique_hit_events_capped50=len(uniq))
        print(label,track,out[track])
    return out
summary={}
summary["dedup_main"]=summarize(res[res.dedup_keep==1],"dedup_main")
summary["post_compare"]=summarize(res,"post_compare")
summary["group_sensitivity"]=summarize(res[res.group_keep==1],"group")
summary["dedup_no_edited"]=summarize(res[(res.dedup_keep==1)&(res.edited_gt1d==0)],"dedup_no_edited")
summary["yearly_dedup"]={}
for y in [2017,2018,2019,2020]:
    d=res[(res.dedup_keep==1)&(res.sig_dt.dt.year==y)]
    summary["yearly_dedup"][str(y)]=summarize(d,f"dedup{y}")
summary["counts"]=dict(total_posts=11281,forecast_units=int(len(res)),
    settleable=int(res.settleable.sum()),unsettleable=int((res.settleable==0).sum()),
    dedup_kept=int(res.dedup_keep.sum()),group_kept=int(res.group_keep.sum()),
    edited_gt1d=int(res.edited_gt1d.sum()),
    mag_lt4=int((res.magnitude<4).sum()),mag_ge8=int((res.magnitude>=8).sum()),
    mag_ge9=int((res.magnitude>=9).sum()))
# decade merge 2017-2026 dedup
old=pd.read_csv(base/"2021-2024/settlement_2021_2026.csv")
old_d=old[old.dedup_keep==1]
new_d=res[(res.dedup_keep==1)&(res.settleable==1)&(res.expired==1)]
dec={}
for track in ["strict","loose"]:
    n=len(new_d)+len(old_d[(old_d.settleable==1)&(old_d.expired==1)])
    obs=int(new_d[f"{track}_hit"].sum()+old_d[(old_d.settleable==1)&(old_d.expired==1)][f"{track}_hit"].sum())
    exp=float(new_d[f"{track}_p"].sum()+old_d[(old_d.settleable==1)&(old_d.expired==1)][f"{track}_p"].sum())
    dec[track]=dict(n=int(n),obs=obs,expected=round(exp,2),PG=round(obs/exp,3))
summary["decade_2017_2026_dedup"]=dec
print("decade",dec)
(base/"2017-2020/summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=1))
print(json.dumps(summary["counts"],ensure_ascii=False))
print("mag median",res.magnitude.median(),"window median",res.window_days.median(),"mean",round(res.window_days.mean(),1))
print(res.groupby("magnitude").size().head(25))
