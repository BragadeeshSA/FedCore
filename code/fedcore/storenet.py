"""The StoreNet community (Dingle, Ireland, 2020; Trivedi et al., Sci. Data 11:621, 2024): 20 homes, measured load, rooftop solar (10 homes) and battery size.
No device is modelled: there are no EVs or shiftable loads. Only one year exists, so four rolling folds are used: train on all earlier days, test on the next two months."""
import numpy as np, os
from . import fed as F, real, ausgrid
CUTS=["2020-05-01","2020-07-01","2020-09-01","2020-11-01"]; N=20
def build(k):
    z=np.load(os.environ.get("FEDCORE_HOME",".")+"/results/storenet.npz"); H=np.nan_to_num(z["H"]).astype(float); ok=z["ok"]; c0=int((np.datetime64(CUTS[k-1])-np.datetime64("2020-01-01"))/np.timedelta64(1,"D")); off=365-c0; seed=6000+k
    end=int((np.datetime64((CUTS+["2021-01-01"])[k])-np.datetime64("2020-01-01"))/np.timedelta64(1,"D"))+off
    L=np.zeros((N,730,24)); G=np.zeros((N,730,24)); V=np.zeros((N,730),bool); L[:,off:off+366]=H[...,3]; G[:,off:off+366]=H[...,2]; V[:,off:off+366]=ok; act=np.zeros((N,730,24,6)); act[:,off:off+366]=H
    d0=np.datetime64(CUTS[k-1])-365; dow=((d0.astype("datetime64[D]").astype(int)+3)%7+np.arange(730))%7
    pv=G.sum((1,2))>10; X,Y,good,SC=real.features(L,V,dow); tr=good.copy(); tr[:,365:]=False; te=np.arange(365,730); days=np.flatnonzero(good.all(0)&(np.arange(730)>=365)&(np.arange(730)<end)); sc=SC[:,0]
    cl=np.random.default_rng(seed).permutation(np.arange(N)%8); g,h,score=F.fedavg(X,Y,tr,seed,clusters=cl)
    P=dict(naive=(X[:,te,48:72]+1)*sc[:,None,None],local=F.predict(F.local(X,Y,tr,seed),X,sc,te),central=F.predict(F.central(X,Y,tr,seed),X,sc,te),fedavg=F.predict(g,X,sc,te),fed=F.predict(F.personalise(g,X,Y,tr,seed),X,sc,te))
    use=np.array([L[i,:365][V[i,:365]].sum(1).mean() for i in range(N)]); r=use.mean()/ausgrid.REF; no=np.zeros(N,bool)
    c=dict(seed=seed,N=N,L=L,G=G,cap=np.where(pv,2.1,0.),bE=np.full(N,10.),bP=np.full(N,3.3),evE=np.zeros((N,730)),flE=np.zeros((N,730)),ev=no,fl=no,kf=np.full(N,.8*r),ipp=r,hist=np.full(N,c0),dow=dow,we=dow>=5,days=days,act=act)
    PV,w=ausgrid.pv_fc(G); t=G[pv][:,days]; c["pverr"]=np.abs(PV[pv][:,days]-t).sum()/t.sum()
    return c,P,PV[:,te],h,score,cl
