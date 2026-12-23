"""Turns the three downloads into the compact files that the experiments read (written to $FEDCORE_HOME/results).
Usage: python prepare_data.py StoreNet_Data.zip Ausgrid_solar_home_data.zip residential_data.zip"""
import sys,os,io,re,zipfile,numpy as np,pandas as pd
C=os.environ.get("FEDCORE_HOME",".")+"/results"; os.makedirs(C,exist_ok=True)
def storenet(p):
    z=zipfile.ZipFile(p); idx=pd.date_range("2020-01-01 00:00","2020-12-31 23:59",freq="min"); cols=["Discharge(Wh)","Charge(Wh)","Production(Wh)","Consumption(Wh)","Feed-in(Wh)","From grid(Wh)","State of Charge(%)"]; M=np.full((20,len(idx),7),np.nan,np.float32)
    for h in range(1,21):
        n=[x for x in z.namelist() if x.endswith(f"/H{h}_Wh.csv") and "__MACOSX" not in x][0]; d=pd.read_csv(z.open(n)); d.columns=[c.strip() for c in d.columns]; M[h-1]=d.set_index(pd.to_datetime(d["date"]))[cols].reindex(idx).to_numpy(np.float32)
    hr=M[:,:,:6].reshape(20,366,24,60,6); n_ok=(~np.isnan(hr[...,3])).sum(3); H=np.nansum(hr,3)/1000*60/np.maximum(n_ok,1)[...,None]; H[n_ok<30]=np.nan
    flat=np.nanstd(M[:,:,3].reshape(20,366,1440),2)<1e-3; ok=~(flat|(n_ok.min(2)<50)); np.savez_compressed(C+"/storenet.npz",H=H,ok=ok,soc=np.nanmean(M[:,:,6].reshape(20,366,24,60),3)); return H,ok
def ausgrid(p):
    z=zipfile.ZipFile(p); t0=pd.Timestamp("2010-07-01"); A={k:np.full((300,1096,48),np.nan,np.float32) for k in("GC","CL","GG")}; cap=np.zeros(300)
    for y in("2010-2011","2011-2012","2012-2013"):
        d=pd.read_csv(z.open([n for n in z.namelist() if n.endswith(f"Solar home {y}.csv")][0]),skiprows=1,low_memory=False); d.columns=[str(c).strip() for c in d.columns]; d=d[d["Customer"].notna()]; r=d["date"].astype(str)
        day=pd.to_datetime(r,format="%d-%b-%y",errors="coerce").fillna(pd.to_datetime(r,format="%d/%m/%Y",errors="coerce")); HH=[c for c in d.columns if ":" in c]; V=d[HH].apply(pd.to_numeric,errors="coerce").to_numpy(float); ci=d["Customer"].astype(int).values-1; di=(day-t0).dt.days.values; cap[ci]=d["Generator Capacity"].astype(float).values
        for k in A: m=d["Consumption Category"].values==k; A[k][ci[m],di[m]]=V[m]
    np.savez_compressed(C+"/ausgrid.npz",cap=cap,**A); return A,cap
def seil(p):
    z=zipfile.ZipFile(p); S={}
    for n in z.namelist():
        if n.lower().endswith(".csv") and "__MACOSX" not in n:
            d=pd.read_csv(io.BytesIO(z.read(n))); d.columns=[str(c).strip() for c in d.columns]; t=pd.to_datetime(d["TS"],unit="s",utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.floor("h"); w=d[["W1","W2","W3"]].apply(pd.to_numeric,errors="coerce").sum(axis=1,min_count=3)/1000; S[int(os.path.basename(n)[:-4])]=w.groupby(t.values).mean()
    A=pd.DataFrame(S).sort_index(axis=1); A=A.reindex(pd.date_range(A.index.min().normalize(),A.index.max().normalize()+pd.Timedelta(hours=23),freq="h")); np.savez_compressed(C+"/seil_hourly.npz",kwh=A.values.astype(np.float32),home=np.array(A.columns),start=str(A.index[0])); return A
if __name__=="__main__": storenet(sys.argv[1]); ausgrid(sys.argv[2]); seil(sys.argv[3]); print("done")
