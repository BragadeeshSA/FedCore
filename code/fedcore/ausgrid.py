"""Communities of measured homes with measured rooftop solar: Ausgrid Solar Home Electricity Data (300 Sydney homes, half-hourly, CC BY 3.0 AU).
Load = general consumption + controlled load. Batteries, EVs and shiftable loads are modelled. No weather input is used anywhere:
load forecasts see past load and the calendar, solar forecasts see past output of the same roof."""
import numpy as np, os
from . import sim as S, fed as F
N=96; T0=366                                                     # day 366 of the file = 2 July 2011; days 0-364 train, 365-729 test (1 July 2012 - 30 June 2013)
GAPS=[2,68,95,161,187,248,272,284,289,293,294]                    # customers with missing general or controlled-load records
def raw():
    z=np.load(os.environ.get("FEDCORE_HOME",".")+"/results/ausgrid.npz"); h=lambda k:np.nan_to_num(z[k][:,T0:T0+730]).reshape(300,730,24,2).sum(3).astype(float)
    return h("GC")+h("CL"),h("GG"),z["cap"].astype(float)
def groups(k):
    """draws 1-3, 4-6, ... are three disjoint communities of 96 homes"""
    keep=np.setdiff1d(np.arange(300),np.array(GAPS)-1); p=np.random.default_rng(900+(k-1)//3).permutation(keep); b=(k-1)%3; return p[b*N:(b+1)*N],np.setdiff1d(keep,p[b*N:(b+1)*N])
def pv_fc(G,lagged=True):
    """day-ahead solar forecast from the roof's own past: blend of the latest complete day (d-2) and the mean of days d-8..d-2, weight fitted on year 1"""
    cum=np.cumsum(G,1); y=np.zeros_like(G); m=np.zeros_like(G); y[:,9:]=G[:,7:-2]; m[:,9:]=(cum[:,7:-2]-cum[:,:-9])/7
    a=y[:,9:365]-m[:,9:365]; b=G[:,9:365]-m[:,9:365]; w=np.clip((a*b).sum()/max((a*a).sum(),1e-9),0,1); return m+w*(y-m),w
def feats(L):
    D=730; dow=(np.arange(D)+5)%7; c=dict(L=L,W=dict(temp_f=np.full((D,24),24.),irr_f=np.zeros((D,24)),doy=(np.arange(D)+182)%365),hist=np.full(len(L),365),dow=dow,we=dow>=5)
    return c,F.features(c)
REF=8.84                                                         # mean daily use (kWh) of the synthetic homes for which the limits were set
def build(k):
    """k 1-12: 40 % of homes keep their solar; 101-106: all do; 201-212: as 1-12, but each home's demand limit follows its own year-1 use"""
    if k>400: return measured(k-(500 if k>500 else 400),0. if k>500 else .2)
    allpv=100<k<200; own=k>200; j=k%100; seed=7000+(j if own else k); idx,oth=groups(j); L,G,cap=raw(); c=S.community(seed,N=N,pv_share=1. if allpv else .4); pv=c["cap"]>0
    f,(X,Y,tr,sc)=feats(L[idx]); c.update(L=L[idx],G=G[idx]*pv[:,None,None],cap=cap[idx]*pv,dow=f["dow"],we=f["we"],hist=f["hist"],home=idx+1); te=np.arange(365,730)
    cl=np.random.default_rng(seed).permutation(np.arange(N)%8); g,h,score=F.fedavg(X,Y,tr,seed,clusters=cl)
    P=dict(naive=(X[:,te,48:72]+1)*sc[:,None,None],local=F.predict(F.local(X,Y,tr,seed),X,sc,te),central=F.predict(F.central(X,Y,tr,seed),X,sc,te),fedavg=F.predict(g,X,sc,te),fed=F.predict(F.personalise(g,X,Y,tr,seed),X,sc,te))
    # contracted demand and third-party volume are set per member for homes using REF kWh/day; scale both to this community's year-1 use
    use=c["L"][:,:365].sum(2).mean(1); c["ipp"]=use.mean()/REF; c["kf"]=.8*(use/REF if own else use.mean()/REF)+.5*c["ev"]
    PV,w=pv_fc(c["G"]); c["pvw"]=w; t=c["G"][pv][:,365:]; c["pverr"]=np.abs(PV[pv][:,365:]-t).sum()/t.sum()
    # homes outside this community, treated as new members with only the previous week of records
    Lo=L[oth]; cum=np.cumsum(Lo.mean(2),1); s=np.ones((len(oth),730)); s[:,9:]=np.maximum((cum[:,7:-2]-cum[:,:-9])/7,.02); Z=np.zeros((len(oth),730,126),np.float32); c2=np.cumsum(Lo,1)
    Z[:,9:,:24]=Lo[:,7:-2]; Z[:,9:,24:48]=Lo[:,2:-7]; Z[:,9:,48:72]=(c2[:,7:-2]-c2[:,:-9])/7; Z[:,:,:72]=Z[:,:,:72]/s[:,:,None]-1; Z[:,:,72:]=X[0,:,72:][None]
    o,_=F.fwd(g,Z[:,365:]); ff=np.clip(o,.02,None)*s[:,365:,None]; nv=(Z[:,365:,48:72]+1)*s[:,365:,None]; A=Lo[:,365:]; e=lambda q:np.abs(q-A).mean((1,2))/np.maximum(A.mean((1,2)),1e-9)
    c["new"]=dict(home=oth+1,fed=e(ff),naive=e(nv),fed_all=np.abs(ff-A).mean()/A.mean(),naive_all=np.abs(nv-A).mean()/A.mean())
    return c,P,PV[:,te],h,score,cl
def subset(c,j):
    q=dict(c); q["N"]=len(j)
    for a in ("L","G","cap","bE","bP","evE","flE","ev","fl","kf"): q[a]=c[a][j]
    q.pop("flprof",None)
    return q

BAT=(10.,3.3)                                                    # kWh, kW: the battery installed in every StoreNet home
def hourly(k):
    z=np.load(os.environ.get("FEDCORE_HOME",".")+"/results/ausgrid.npz"); return np.nan_to_num(z[k][:,T0:T0+730]).reshape(300,730,24,2).sum(3).astype(float),z["cap"].astype(float)
def measured(k,share):
    """nothing discarded or added except batteries: general load, own rooftop solar and separately metered hot water (shiftable within the day, daily energy as metered)"""
    seed=7400+k if share else 7500+k; idx,oth=groups(k); GC,cap=hourly("GC"); CL,_=hourly("CL"); GG,_=hourly("GG"); f,(X,Y,tr,sc)=feats(GC[idx]); te=np.arange(365,730); no=np.zeros(N,bool)
    use=(GC+CL)[idx][:,:365].sum(2).mean(1); r=use.mean()/REF; bat=np.zeros(N,bool); bat[np.random.default_rng(seed).choice(N,int(round(share*N)),False)]=True
    hw=CL[idx]; hw[hw.sum(2)<.1]=0
    c=dict(seed=seed,N=N,L=GC[idx],G=GG[idx],cap=cap[idx],bE=np.where(bat,BAT[0],0.),bP=np.where(bat,BAT[1],0.),evE=np.zeros((N,730)),flE=hw.sum(2),flprof=hw,flW=np.arange(24),flP=5.6,ev=no,fl=hw.sum((1,2))>0,kf=np.full(N,.8*r),ipp=r,hist=f["hist"],dow=f["dow"],we=f["we"],home=idx+1)
    cl=np.random.default_rng(seed).permutation(np.arange(N)%8); g,h,score=F.fedavg(X,Y,tr,seed,clusters=cl)
    P=dict(naive=(X[:,te,48:72]+1)*sc[:,None,None],local=F.predict(F.local(X,Y,tr,seed),X,sc,te),central=F.predict(F.central(X,Y,tr,seed),X,sc,te),fedavg=F.predict(g,X,sc,te),fed=F.predict(F.personalise(g,X,Y,tr,seed),X,sc,te))
    PV,w=pv_fc(c["G"]); t=c["G"][:,365:]; c["pvw"]=w; c["pverr"]=np.abs(PV[:,365:]-t).sum()/t.sum(); c["new"]=newcomers(GC[oth],oth,g,X); return c,P,PV[:,te],h,score,cl
def newcomers(Lo,oth,g,X):
    cum=np.cumsum(Lo.mean(2),1); s=np.ones((len(oth),730)); s[:,9:]=np.maximum((cum[:,7:-2]-cum[:,:-9])/7,.02); Z=np.zeros((len(oth),730,126),np.float32); c2=np.cumsum(Lo,1)
    Z[:,9:,:24]=Lo[:,7:-2]; Z[:,9:,24:48]=Lo[:,2:-7]; Z[:,9:,48:72]=(c2[:,7:-2]-c2[:,:-9])/7; Z[:,:,:72]=Z[:,:,:72]/s[:,:,None]-1; Z[:,:,72:]=X[0,:,72:][None]
    o,_=F.fwd(g,Z[:,365:]); ff=np.clip(o,.02,None)*s[:,365:,None]; nv=(Z[:,365:,48:72]+1)*s[:,365:,None]; A=Lo[:,365:]; e=lambda q:np.abs(q-A).mean((1,2))/np.maximum(A.mean((1,2)),1e-9)
    return dict(home=oth+1,fed=e(ff),naive=e(nv),fed_all=np.abs(ff-A).mean()/A.mean(),naive_all=np.abs(nv-A).mean()/A.mean())
