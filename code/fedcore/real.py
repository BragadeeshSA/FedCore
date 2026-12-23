
"""Community of measured homes: SEIL residential dataset (IIT Bombay, CC BY 4.0). Solar, batteries, EVs and shiftable loads are modelled."""
import numpy as np, os
from . import sim as S, fed as F
LONG=[1,3,4,5,6,7,8,9,10,11,12,15,16,21,28,29,30,32,33,34,35,36,37,38]     # homes with about nine months of records
NEW=[14,17,18,19,20,22,23,24,25,26,27,39]                                    # homes recorded only from 26 Nov 2017
# excluded: 2 and 31 (mean load below 10 W, apparently unoccupied) and 13 (37 readings)
CUT=np.datetime64("2017-09-01")                                              # index 365: training before, testing from here
def faults(K,col,thr=.3):
    """hours in which the median home falls below 30 % of its own usual level for that hour (3-h running median): a logging fault shared by all meters"""
    j=[col.index(h) for h in LONG]; x=K[:,j]; hr=np.arange(len(x))%24; base=np.stack([np.nanmedian(x[hr==h],0) for h in range(24)])
    use=base.min(0)>.02; r=np.full(len(x),np.nan); q=x[:,use]/base[hr][:,use]; k=(~np.isnan(q)).sum(1)>=10; r[k]=np.nanmedian(q[k],1)
    f=r.copy(); 
    for i in range(1,len(r)-1):
        w=r[i-1:i+2]; w=w[~np.isnan(w)]
        if len(w): f[i]=np.median(w)
    return (f<thr)&~np.isnan(r)
def load(homes,maxgap=3):
    """days x 24 per home on the common index; a day is valid with at least 21 observed hours, gaps up to 3 h are interpolated"""
    z=np.load(os.environ.get("FEDCORE_HOME",".")+"/results/seil_hourly.npz"); col=list(z["home"]); K=z["kwh"]; t0=np.datetime64(str(z["start"])[:10]); off=int((t0-CUT)/np.timedelta64(1,"D"))+365
    bad=faults(K,col); K=K.copy(); K[bad]=np.nan
    nd=K.shape[0]//24; L=np.zeros((len(homes),730,24)); V=np.zeros((len(homes),730),bool)
    for a,h in enumerate(homes):
        x=K[:,col.index(h)].astype(float); ok=~np.isnan(x); y=np.interp(np.arange(len(x)),np.flatnonzero(ok),x[ok]); run=np.zeros(len(x),int); r=0
        for i in range(len(x)): r=0 if ok[i] else r+1; run[i]=r
        good=(ok.reshape(nd,24).sum(1)>=24-maxgap)&(run.reshape(nd,24).max(1)<=maxgap); e=min(nd,730-off); L[a,off:off+e]=y.reshape(nd,24)[:e]; V[a,off:off+e]=good[:e]
    return L,V
def features(L,V,dow,scale=None):
    """same inputs as the synthetic study without weather: no measured weather accompanies the dataset, so those inputs are zero"""
    N,D,_=L.shape; X=np.zeros((N,D,126),np.float32); ok=np.zeros((N,D),bool); doy=(np.arange(D)+243)%365; run=scale is None and "run"
    sc=np.array([L[i,:365][V[i,:365]].mean() if V[i,:365].any() else np.nan for i in range(N)]); SC=np.repeat(sc[:,None],D,1)
    for i in range(N):
        vd=np.flatnonzero(V[i])
        for d in range(D):
            p=vd[(vd<=d-2)&(vd>=d-23)]
            if len(p)<3: continue
            q=p[(dow[p]==dow[d])]; q=q[-1] if len(q) else p[-1]
            if np.isnan(sc[i]): SC[i,d]=max(L[i,p[-7:]].mean(),.02)
            X[i,d,:24]=L[i,p[-1]]/SC[i,d]-1; X[i,d,24:48]=L[i,q]/SC[i,d]-1; X[i,d,48:72]=L[i,p[-7:]].mean(0)/SC[i,d]-1; ok[i,d]=True
    X[:,:,120]=np.sin(2*np.pi*dow/7); X[:,:,121]=np.cos(2*np.pi*dow/7); X[:,:,122]=dow>=5; X[:,:,125]=1
    return X,(L/SC[:,:,None]).astype(np.float32),ok&V,SC
def build(seed):
    N=len(LONG); c=S.community(seed,N=N,lat=19.13,doy0=243); L,V=load(LONG); dow=(np.arange(730)+3)%7; c.update(L=L,dow=dow,we=dow>=5,hist=np.full(N,240))
    if seed>400:                        # measured load only: an apartment block without solar; batteries of the StoreNet type in 20 % of homes (401-420) or none (501)
        from . import ausgrid; use=np.array([L[i,:365][V[i,:365]].sum(1).mean() for i in range(N)]); r=use.mean()/ausgrid.REF; bat=np.zeros(N,bool); no=np.zeros(N,bool)
        if seed<500: bat[np.random.default_rng(seed).choice(N,5,False)]=True
        c.update(seed=5000+seed,G=np.zeros_like(L),cap=np.zeros(N),bE=np.where(bat,ausgrid.BAT[0],0.),bP=np.where(bat,ausgrid.BAT[1],0.),evE=np.zeros((N,730)),flE=np.zeros((N,730)),ev=no,fl=no,kf=np.full(N,.8*r),ipp=r)
    X,Y,ok,SC=features(L,V,dow); tr=ok.copy(); tr[:,365:]=False; days=np.flatnonzero(ok.all(0)&(np.arange(730)>=365)); c["days"]=days; te=np.arange(365,730)
    cl=np.random.default_rng(seed).permutation(np.arange(N)%8); g,h,score=F.fedavg(X,Y,tr,seed,clusters=cl); sc=SC[:,0]
    P=dict(naive=(X[:,te,48:72]+1)*sc[:,None,None],local=F.predict(F.local(X,Y,tr,seed),X,sc,te),central=F.predict(F.central(X,Y,tr,seed),X,sc,te),fedavg=F.predict(g,X,sc,te),fed=F.predict(F.personalise(g,X,Y,tr,seed),X,sc,te))
    # homes that joined in late November: never seen in training
    L2,V2=load(NEW); X2,Y2,ok2,SC2=features(L2,V2,dow); o,_=F.fwd(g,X2); f2=np.clip(o,.02,None)*SC2[:,:,None]; k=ok2&(np.arange(730)[None]>=365)
    c["new"]=dict(fed=np.abs(f2-L2)[k].mean()/L2[k].mean(),naive=np.abs((X2[:,:,48:72]+1)*SC2[:,:,None]-L2)[k].mean()/L2[k].mean(),n=int(k.sum()),homes=int(k.any(1).sum())); c["ntrain"]=tr.sum(1)
    return c,P,F.pv_forecast(c)[:,te],h,score,cl
