"""FedCore in the published case set-up of Uddin, Mo and Dong (arXiv:2612.25925, Section V): Ausgrid homes, test year 1 July 2012 - 30 June 2013,
20 homes in a 30/40/30 mix (6.6 kWp solar with a 13.5 kWh, 5 kW battery / solar only / neither), round-trip efficiency 0.9, import 60.20 c/kWh from 3 to 9 p.m. in
November-March and June-August and 24.04 c/kWh otherwise, export 4.95 c/kWh, supply charge 176.41 c/day. No external plant, no penalty, no demand limit, no battery wear.
Reference ("no trading"): every battery follows the surplus of its own home. Their homes are not listed, so 12 random draws are used, and hours in place of half-hours.
Their rule-based trading at the mid-market rate and their perfect-foresight bound are repeated first, to see whether the set-up is comparable.
Usage: python uddin_setup.py"""
import os,sys,pickle,time,json
os.environ.update(BAT_ETA=str(.9**.5),BAT_STANDBY="0",SUPPLY="cap"); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import fedcore.exp as X,fedcore.market as M
ETA=.9**.5; CAP,POW,PX,SUP=13.5,5.,.0495,1.7641; D0=np.datetime64("2012-07-01")       # test day 365 of the data
def tariff(d):
    t=M.Tariff(px=PX,sigma=0.,r=0.,deg=0.); m=int(str(D0+int(d)-365)[5:7]); g=np.full(24,.2404)
    if m in (11,12,1,2,3,6,7,8): g[15:21]=.6020
    t.pG=g; t.px=np.full(24,PX); return t
def own(net,b):
    """batteries that store the surplus of their own home and cover its later demand; the state of charge continues over the year"""
    N,D,_=net.shape; e=np.zeros(N); x=net.copy()
    for d in range(D):
        for h in range(24):
            n=net[:,d,h]; c=np.where(b,np.minimum(np.minimum(np.clip(-n,0,None),POW),(CAP-e)/ETA),0); u=np.where(b,np.minimum(np.minimum(np.clip(n,0,None),POW),e*ETA),0); e=e+ETA*c-u/ETA; x[:,d,h]=n+c-u
    return x
def one(a):
    seed,cl,N=a; c,P,PV,*_=X.forecasts(seed); rng=np.random.default_rng(seed+N+31); J=rng.permutation(c["N"])[:N]; nA,nB=round(.3*N),round(.4*N); typ=np.r_[np.zeros(nA),np.ones(nB),np.full(N-nA-nB,2)]; te=np.arange(365,730)
    s=np.where(typ<2,6.6/c["cap"][J],0)[:,None,None]; G=c["G"][J][:,te]*s; Gf=PV[J]*s; L=c["L"][J][:,te].copy(); Lf=P["fed"][J].copy()
    if cl:
        w=c["flprof"][J]; cum=np.cumsum(w,1); L+=w[:,te]; Lf+=(cum[:,363:728]-cum[:,356:721])/7
    n=L-G; nf=Lf-Gf; b=typ==0; dv=dict(bE=np.where(b,CAP,0),bP=np.where(b,POW,0),ev=np.zeros(N),fl=np.zeros(N),kf=np.full(N,1e3))
    x=own(n,b); B={k:np.zeros(N) for k in ("none","mmr","fed","best")}; cost=dict.fromkeys(B,0.)
    for j,d in enumerate(te):
        t=tariff(d); y=x[:,j]; p=np.clip(y,0,None); q=np.clip(-y,0,None); B["none"]+=p@t.pG-q@t.px
        S,E=p.sum(0),q.sum(0); m=np.minimum(S,E); mid=(t.pG+t.px)/2; fb=np.divide(m,S,out=np.zeros(24),where=S>0); fs=np.divide(m,E,out=np.zeros(24),where=E>0)
        B["mmr"]+=p@(fb*mid+(1-fb)*t.pG)-q@(fs*mid+(1-fs)*t.px)
        z=M.solve(nf[:,j],dv,t,ipp=False,refine=True); pay,_,ext=M.realtime(z,n[:,j]-nf[:,j],t,mode="prop"); B["fed"]+=z["phi"]+pay; cost["fed"]+=z["cost"]+ext
        z=M.solve(n[:,j],dv,t,ipp=False); B["best"]+=z["phi"]; cost["best"]+=z["cost"]
    for k in B: B[k]=B[k]+365*SUP
    assert abs(B["fed"].sum()-cost["fed"]-N*365*SUP)<1e-3
    return dict(seed=seed,cl=cl,N=N,bill={k:v for k,v in B.items()},typ=typ,use=L.sum((1,2)).mean())
if __name__=="__main__":
    from multiprocessing import Pool
    t=time.time(); J=[(s,cl,N) for cl,N in ((0,20),(1,20),(0,96)) for s in range(7401,7413)]
    with Pool(2) as p: R=p.map(one,J,chunksize=1)
    pickle.dump(R,open(X.CACHE+"/uddin_setup.pkl","wb")); out={}
    from scipy.stats import t as T
    for cl,N in ((0,20),(1,20),(0,96)):
        r=[q for q in R if q["cl"]==cl and q["N"]==N]; o=dict(bill_per_year=float(np.mean([q["bill"]["none"].mean() for q in r])))
        for k in ("mmr","fed","best"):
            v=np.array([100*(1-q["bill"][k].sum()/q["bill"]["none"].sum()) for q in r]); o[k]=[float(v.mean()),float(T.ppf(.975,len(v)-1)*v.std(ddof=1)/len(v)**.5),float(v.min()),float(v.max())]
            o[k+"_worse_percent"]=float(100*np.mean(np.concatenate([q["bill"][k]>q["bill"]["none"]+1e-6 for q in r]))); o[k+"_mean_of_home_savings"]=float(np.mean(np.concatenate([100*(1-q["bill"][k]/q["bill"]["none"]) for q in r])))
        out[f"N={N}, controlled load {'included' if cl else 'left out'}"]=o; print(N,cl,json.dumps(o,indent=0).replace("\n"," "))
    json.dump(out,open(X.CACHE+"/uddin_setup.json","w"),indent=1); print(round(time.time()-t),"s")
