import pandas as pd, numpy as np, pathlib, math, re, json
from datetime import timedelta
base=pathlib.Path(__file__).resolve().parent.parent.parent/"data"
fc=pd.read_csv(base/"2021-2024/extraction_all.csv",encoding="utf-8")
fc=fc[fc.is_forecast==1].copy()
g=pd.read_csv(base/"usgs_global_m4_2015_2026.csv")
tw=pd.read_csv(base/"usgs_taiwan_m2_2015_2026.csv")
cat=pd.concat([g,tw]).drop_duplicates("id")
cat["time"]=pd.to_datetime(cat["time"],utc=True)
cat=cat.sort_values("time").reset_index(drop=True)
print("catalog",len(cat))

# boxes: keyword -> list of (latmin,latmax,lonmin,lonmax); lonmin>lonmax = dateline wrap
BOX={
"日本南部":[(30,38.5,129,141)],"日本北部":[(38.5,46,139,146)],"日本北海道":[(41,46,139,146)],"北海道":[(41,46,139,146)],
"日本":[(30,46,129,146)],"沖繩":[(24,28,122,132)],"與那國島":[(24,25,122.5,123.5)],"宮崎":[(31.3,32.9,130.6,132)],
"台灣東部":[(21.8,25.3,120.8,122.5)],"台灣西南部":[(21.8,23.8,119.8,120.9)],"台灣":[(21.5,25.5,119.5,122.5)],
"大陸":[(18,54,73,135)],"緬甸":[(9,29,92,102)],"尼泊爾":[(26,31,80,89)],"菲律賓":[(4,22,116,127)],
"印尼東北部":[( -2,6,119,142)],"印尼":[( -11,6,95,142)],"馬來西亞":[(0,8,99,120)],"東帝汶":[( -11,-8,124,132)],
"巴布亞紐幾內亞":[( -12,0,140,156)],"堪察加":[(50,61,156,163)],"千島":[(43,51,146,157)],
"阿拉斯加":[(51,72,-180,-129)],"俄羅斯":[(41,78,19,180),(60,70,-180,-169)],
"加州北部":[(37.5,42.5,-125,-120)],"加州南部":[(32,37.5,-121,-114)],"加州":[(32,42.5,-125,-114)],
"奧勒岡州":[(42,46.5,-125,-116.5)],"俄勒岡州":[(42,46.5,-125,-116.5)],"內華達州":[(35,42,-120,-114)],
"墨西哥南部":[(14,22,-106,-86)],"墨西哥":[(14,33,-119,-86)],"夏威夷":[(18,23,-161,-154)],
"哥倫比亞":[( -5,13,-80,-66)],"祕魯":[( -19,0,-82,-68)],"巴拿馬":[(7,10,-83,-77)],
"南美洲":[( -56,13,-82,-34)],"南太平洋":[( -30,0,150,-140)],"斐濟":[( -19,-15,176,-178)],
"義大利":[(35,47,6,19)],"希臘":[(34,42,19,30)],"土耳其":[(36,42,26,45)],"歐洲":[(35,71,-25,45)],
"非洲北部":[(15,38,-18,52)],"中美洲":[(7,19,-93,-77)],"索羅門":[( -11,-5,155,163)],
"萬那杜":[( -21,-12,166,171)],"東加":[( -22,-15,-176,-173)],"新喀里多尼亞":[( -23,-19,163,168)],
"西藏":[(26,37,78,97)],"青海":[(31,40,89,104)],"四川":[(26,35,97,109)],
"宜蘭縣":[(24.3,25.0,121.5,122.0)],"宜蘭":[(24.3,25.0,121.5,122.0)],"花蓮":[(23.0,24.5,121.0,122.0)],
"新北市":[(24.9,25.3,121.3,122.0)],"基隆":[(25.0,25.2,121.6,121.9)],"嘉義":[(23.2,23.7,120.3,120.8)],
"大埔":[(23.2,23.7,120.3,120.8)],"日喀則":[(27.5,30,85,90)],"開曼":[(19,20,-82,-79)],
"阿根廷":[( -56,-21,-74,-53)],"費拉":[(36.2,36.7,25.2,25.7)],"其他地點":[(-90,90,-180,180)],
}
BOX.update({
"智利":[(-56,-17,-76,-66)],"秘魯":[(-19,0,-82,-68)],"聖地牙哥":[(-34,-32,-71.5,-70)],
"拉古納斯":[(-7,-3,-78,-73)],"東京":[(34,37,138,141)],"福島":[(36.5,38,139.5,141.5)],
"密蘇里州":[(36,40.6,-95.8,-89)],"洛杉磯":[(33,35,-119,-117)],"台東":[(22,23.5,120.8,121.6)],
"南投":[(23.5,24.3,120.6,121.3)],"紐西蘭":[(-48,-33,165,179)],"阿爾巴尼亞":[(39.5,42.7,19,21.2)],
"克羅埃西亞":[(42,46.6,13,19.5)],"克羅西亞":[(42,46.6,13,19.5)],"伊朗":[(24,40,44,64)],
"奧勒岡":[(42,46.5,-125,-116.5)],"九州":[(30.5,34,129,132)],"北非":[(15,38,-18,52)],
"蒙古":[(41,52,87,120)],"尼加拉瓜":[(10.5,15.5,-88,-83)],"亞洲":[(5,78,25,180)],
"環太平洋":[(-90,90,-180,180)],"台北":[(24.9,25.3,121.4,121.7)],"新北":[(24.9,25.3,121.3,122.0)],
"桃園":[(24.7,25.2,121.0,121.5)],"新竹":[(24.6,25.0,120.9,121.3)],"高雄":[(22.4,23.2,120.1,120.9)],
"台南":[(22.8,23.4,120.0,120.7)],"達沃":[(5.5,8,124.5,127)],
})
KEYS=sorted(BOX,key=len,reverse=True)
STATION={"宜蘭站":(24.7,121.8),"舊金山站":(37.8,-122.4),"浙江站":(30.3,120.2),"馬切拉塔站":(43.3,13.45),"嘉義大埔站":(23.3,120.6)}
KEYS=sorted(BOX,key=len,reverse=True)

def boxes_for(loc):
    if not isinstance(loc,str) or not loc: return []
    out=[]; s=loc
    for k in KEYS:
        if k in s:
            out.extend(BOX[k]); s=s.replace(k," ")
    return out

def in_boxes(lat,lon,boxes):
    for a,b,c,d in boxes:
        if a<=lat<=b:
            if c<=d:
                if c<=lon<=d: return True
            else:
                if lon>=c or lon<=d: return True
    return False

def hav(lat1,lon1,lat2,lon2):
    R=6371; p1,p2=math.radians(lat1),math.radians(lat2)
    dp=math.radians(lat2-lat1); dl=math.radians(lon2-lon1)
    a=math.sin(dp/2)**2+math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2*R*math.asin(math.sqrt(a))

# precompute catalog arrays
ct=cat["time"].values; clat=cat["latitude"].values; clon=cat["longitude"].values; cmag=cat["mag"].values; cid=cat["id"].values
base_mask=(cat["time"]>="2015-01-01")&(cat["time"]<"2025-01-01")
bt,blat,blon,bmag=ct[base_mask.values],clat[base_mask.values],clon[base_mask.values],cmag[base_mask.values]

def spatial_mask(lat,lon,row):
    if pd.notna(row.radius_km) and row.center in STATION:
        sla,slo=STATION[row.center]
        # vectorized haversine
        p1=np.radians(sla); p2=np.radians(lat)
        dp=np.radians(lat-sla); dl=np.radians(lon-slo)
        a=np.sin(dp/2)**2+np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
        return 2*6371*np.arcsin(np.sqrt(a))<=float(row.radius_km)
    boxes=boxes_for(row.location)
    if not boxes: return np.zeros(len(lat),bool)
    m=np.zeros(len(lat),bool)
    for a,b,c,d in boxes:
        if c<=d: m|=(lat>=a)&(lat<=b)&(lon>=c)&(lon<=d)
        else: m|=(lat>=a)&(lat<=b)&((lon>=c)|(lon<=d))
    return m

cutoff=pd.Timestamp("2026-12-21 23:59",tz="Asia/Taipei").tz_convert("UTC")
results=[]
for _,row in fc.iterrows():
    sig=pd.Timestamp(row.signature,tz="Asia/Taipei").tz_convert("UTC")
    win=int(row.window_days); mag=float(row.magnitude)
    end=sig+timedelta(days=win)
    settleable = bool(row.location) if isinstance(row.location,str) else False
    expired = end<=cutoff
    rec=dict(signature=row.signature,published=row.published,updated=row.updated,title=row.title,link=row.link,
             window_days=win,magnitude=mag,location=row.location,station=row.station,color=row.color,
             settleable=int(settleable),expired=int(expired),
             edited_gt1d=int((pd.Timestamp(row.updated)-pd.Timestamp(row.published))>timedelta(days=1)))
    if settleable and expired:
        sm=spatial_mask(clat,clon,row); sb=spatial_mask(blat,blon,row)
        for track,thr,extra in [("strict",mag,0),("loose",mag-1.0,7)]:
            t0=np.datetime64(sig); t1=np.datetime64(end+timedelta(days=extra))
            hit_mask=sm&(cmag>=thr)&(ct>=t0)&(ct<=t1)
            hits=cid[hit_mask]
            rec[f"{track}_hit"]=int(len(hits)>0); rec[f"{track}_hit_ids"]=";".join(map(str,hits)); rec[f"{track}_n_hit_events"]=len(hits)
            lam=float(((bmag>=thr)&sb).sum())/10.0
            p=1-math.exp(-lam*(win+extra)/365.25)
            rec[f"{track}_lambda"]=lam; rec[f"{track}_p"]=p
    results.append(rec)
res=pd.DataFrame(results)
res.to_csv(base/"2021-2024/settlement_all.csv",index=False)
print(res[["settleable","expired"]].value_counts())
print("edited>1d among settleable expired:",res[(res.settleable==1)&(res.expired==1)].edited_gt1d.sum())

# dedup track: same station+color+mag, windows overlap, keep first (chronological by signature)
res["sig_dt"]=pd.to_datetime(res.signature)
res=res.sort_values("sig_dt").reset_index(drop=True)
keep=np.ones(len(res),bool)
kept=[]
for i,r in res.iterrows():
    dup=False
    for j in kept:
        k=res.loc[j]
        if r.color==k.color and r.magnitude==k.magnitude and str(r.color)!="nan" and r.color!="" and ((str(r.station)==str(k.station) and str(r.station) not in ("nan","")) or (str(r.station) in ("nan","") and str(k.station) in ("nan","") and r.location==k.location)):
            s1,e1=r.sig_dt,r.sig_dt+timedelta(days=int(r.window_days))
            s2,e2=k.sig_dt,k.sig_dt+timedelta(days=int(k.window_days))
            if s1<=e2 and s2<=e1: dup=True; break
    if dup: keep[i]=False
    else: kept.append(i)
res["dedup_keep"]=keep.astype(int)
res.to_csv(base/"2021-2024/settlement_all.csv",index=False)
print("dedup kept",keep.sum(),"of",len(res))

from scipy.stats import norm
def summarize(df,label):
    out={}
    d=df[(df.settleable==1)&(df.expired==1)]
    for track in ["strict","loose"]:
        n=len(d); obs=int(d[f"{track}_hit"].sum()); exp=float(d[f"{track}_p"].sum())
        var=float((d[f"{track}_p"]*(1-d[f"{track}_p"])).sum())
        # Poisson-binomial normal approx with continuity correction, one-sided P(X>=obs)
        z=(obs-0.5-exp)/math.sqrt(var) if var>0 else 0
        pval=float(1-norm.cdf(z)) if obs>0 else 1.0
        pg=(obs/n)/(exp/n) if exp>0 else float("nan")
        uniq=set()
        for s in d[f"{track}_hit_ids"].dropna():
            uniq.update([x for x in str(s).split(";") if x])
        out[track]=dict(n=n,obs=obs,expected=round(exp,2),hit_rate=round(obs/n,3) if n else None,
                        mean_p=round(exp/n,3) if n else None,PG=round(pg,2),p_value=pval,unique_hit_events=len(uniq))
        print(label,track,out[track])
    return out
summary={}
summary["main"]=summarize(res,"main")
summary["dedup"]=summarize(res[res.dedup_keep==1],"dedup")
summary["main_no_edited"]=summarize(res[res.edited_gt1d==0],"main_no_edited")
summary["dedup_no_edited"]=summarize(res[(res.dedup_keep==1)&(res.edited_gt1d==0)],"dedup_no_edited")
summary["counts"]=dict(total_posts=798,forecast_posts=int(len(fc)),settleable=int(res.settleable.sum()),
    expired_settleable=int(((res.settleable==1)&(res.expired==1)).sum()),
    pending=int(((res.settleable==1)&(res.expired==0)).sum()),
    unsettleable=int((res.settleable==0).sum()),
    dedup_kept=int(res.dedup_keep.sum()),
    edited_gt1d_expired=int(res[(res.settleable==1)&(res.expired==1)].edited_gt1d.sum()))
(base/"2021-2024/summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=1))
print(json.dumps(summary,ensure_ascii=False,indent=1))
# magnitude/window stats
print(res.groupby("magnitude").size())
print("mean window",res.window_days.mean(),"median",res.window_days.median())
