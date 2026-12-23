"""Further tests on Ausgrid communities with the calibrated battery: robustness and privacy of training, community size, market terms, feeder, timing, accuracy incentives."""
import os,sys,pickle,time
os.environ.update(BAT_ETA="0.93",BAT_STANDBY="0.0325",RUN_TAG="_cal")
from multiprocessing import Pool
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, fedcore.exp as E, fedcore.market as M, fedcore.fed as F, fedcore.ausgrid as A, helpers_robustness as X0
def tar(c,**k): k.setdefault("ipp",c["ipp"]); return M.Tariff(**k)
def robust(s):
    idx,_=A.groups(s-7400); GC,_=A.hourly("GC"); f,(X,Y,tr,sc)=A.feats(GC[idx]); te=np.arange(365,730); L=GC[idx][:,te]; N=len(idx); rng=np.random.default_rng(s); nb=int(round(.2*N)); bad=rng.choice(N,nb,False); ok=np.ones(N,bool); ok[bad]=False; al=np.ones(N,bool); o={}
    nm=lambda g,m:np.abs(F.predict(g,X,sc,te)-L)[m].mean()/L[m].mean()
    o["clean_mean"]=nm(F.fedavg(X,Y,tr,s)[0],ok); o["clean_median"]=nm(F.fedavg(X,Y,tr,s,how="median")[0],ok)
    for mode in ("sign","labels"):
        for how in ("mean","median"): o[mode+"_"+how]=nm(F.fedavg(X,Y,tr,s,bad=bad,mode=mode,how=how)[0],ok)
    fit,_=F.split(tr); g0=F.init(np.random.default_rng(s)); p,_=F.train(F.tile(g0,N),X,Y,fit,10,1.5e-3,np.random.default_rng(s)); C=float(np.median(np.sqrt(sum(((a-b[None]).reshape(N,-1)**2).sum(1) for a,b in zip(p,g0)))))
    for z in (0,1,2,4): o["dp_%g"%z]=nm(F.fedavg(X,Y,tr,s,clip=C,noise=z)[0],al)
    cl=rng.permutation(np.arange(N)%8); g,h,sco=F.fedavg(X,Y,tr,s,clusters=cl,bad=np.flatnonzero(cl==1),mode="labels",freeride=np.flatnonzero(cl==0)); o["scores"]=sco
    o["naive"]=np.abs((X[:,te,48:72]+1)*sc[:,None,None]-L)[ok].mean()/L[ok].mean(); return o
def size(s):
    """both settlement rules in communities of 5 to 96 homes: penalty rate actually paid, forecast-error cost, share of homes that lose, spread of daily error charges"""
    c,P,PV,h,sc,cl=E.forecasts(s); rng=np.random.default_rng(s); per=rng.permutation(96); tf=tar(c); out=[]
    for N in (6,12,24,48,96):
        for b in range(min(96//N,2)):
            j=np.sort(per[b*N:(b+1)*N])
            for d in E.DAYS[::4]:
                n=(c["L"]-c["G"])[j,d]; dv=M.day(c,d,j); zp=M.solve(n,dv,tf); r_=[]
                for k in ("naive","local","fed","central"):
                    z=M.solve(P[k][j,d-365]-PV[j,d-365],dv,tf); r_.append(z["cost"]+M.realtime(z,n-(P[k][j,d-365]-PV[j,d-365]),tf)[2])
                nf=P["fed"][j,d-365]-PV[j,d-365]; dev=n-nf; D=dev.sum(0); ag=np.where(dev*np.sign(D)>0,abs(dev),0).sum(0); out.append((s,N,b,d,zp["cost"],*r_,abs(D).sum(),ag.sum(),abs(dev).sum()))
    return np.array(out)
def accuracy(s):
    """what a home earns by reporting its true net load instead of its forecast, under each rule, against what the community saves"""
    c,P,PV,h,sc,cl=E.forecasts(s); tf=tar(c); N=c["N"]; q=np.clip(sc,0,None); share=E.RHO*(q/q.sum())[cl]/np.bincount(cl)[cl]+(1-E.RHO)/N; D=c.get("days",E.DAYS); rng=np.random.default_rng(s+9); who=rng.choice(N,min(N,12),False); out=[]
    def bills(nf,n,dv):
        z=M.solve(nf,dv,tf); dev=n-nf; pay,pool,ext=M.realtime(z,dev,tf); return z["phi"]+pay-pool*share,z["phi"]+M.realtime(z,dev,tf,mode="prop")[0],z["phi"]+M.realtime(z,dev,tf,dual=False)[0],z["cost"]+ext
    for d in D[1::6]:
        n=c["L"][:,d]-c["G"][:,d]; dv=M.day(c,d); nf=P["fed"][:,d-365]-PV[:,d-365]; b0=bills(nf,n,dv)
        for i in who: x=nf.copy(); x[i]=n[i]; b=bills(x,n,dv); out.append((s,d,i,*(b0[k][i]-b[k][i] for k in range(3)),b0[3]-b[3],abs(n[i]-nf[i]).sum()))
    return np.array(out)
def sens(a):
    tag,s,mod,tk=a; c=dict(E.forecasts(s)[0]); N=c["N"]; rng=np.random.default_rng(s+31)
    if "pv" in mod:
        o=rng.permutation(N); keep=np.isin(np.arange(N),o[:int(round(mod["pv"]*N))]); c["G"]=c["G"]*keep[:,None,None]; c["cap"]=c["cap"]*keep
        st=E.STANDBY*(c["bE"]>0); c["L"]=c["L"]-st[:,None,None]; bt=np.isin(np.arange(N),rng.permutation(N)[:int(round(mod["bat"]*N))]); c["bE"]=10.*bt; c["bP"]=3.3*bt; c["L"]=c["L"]+(E.STANDBY*bt)[:,None,None]
    tk=dict(tk); tk["ipp"]=tk.get("ipp",1.)*c["ipp"]; tf=M.Tariff(**tk); o=[]
    for d in E.DAYS[::5]:
        n=c["L"][:,d]-c["G"][:,d]; dv=M.day(c,d); z=M.solve(n,dv,tf); ro=M.alone(n,dv,tf,ipp=False,surcharge=False); sv=ro["C"]-z["phi"]; pv=c["cap"]>0; o.append((z["cost"],ro["C"].sum(),sv[pv].sum(),sv[~pv].sum(),pv.sum()))
    return tag,s,np.array(o)
def penalty(a):
    r,s=a; c,P,PV,h,sc,cl=E.forecasts(s); tf=tar(c,r=r); N=c["N"]; fa=E.alone4(s)[0]; w=np.zeros((2,N)); t=0; T=0; DY=c.get("days",E.DAYS)
    for j,d in enumerate(DY):
        nf=P["fed"][:,d-365]-PV[:,d-365]; n=c["L"][:,d]-c["G"][:,d]; z=M.solve(nf,M.day(c,d),tf); pay,pool,ext=M.realtime(z,n-nf,tf); w[0]+=fa[j,:,0]-(z["phi"]+pay-pool/N); w[1]+=fa[j,:,0]-(z["phi"]+M.realtime(z,n-nf,tf,mode="prop")[0]); t+=z["cost"]+ext; T+=fa[j,:,0].sum()
    return r,s,100*(1-t/T),100*(w<0).mean(1),w.min(1)/len(DY)
def shapn(a):
    N,s,perms=a; c=E.forecasts(s)[0]; rng=np.random.default_rng(s*100+N); return E.shap((N,s,int(rng.choice(E.DAYS)),perms),A.subset(c,np.sort(rng.choice(96,N,False))))
def network(s):
    c,P,PV,*_=E.forecasts(s); tf=tar(c); order,par,W,sn=X0.feeder(); W={k:v for k,v in W.items() if k!="R1"}; bn=list(W); w=np.array([W[b] for b in bn]); rng=np.random.default_rng(s); where=rng.choice(len(bn),96,p=w/w.sum()); out=[]
    for d in E.DAYS[1::3]:
        n=c["L"][:,d]-c["G"][:,d]; dv=M.day(c,d); nf=P["fed"][:,d-365]-PV[:,d-365]; dev=n-nf
        for k,v in enumerate((M.bau(c,d,tf,n)[1],M.alone(n,dv,tf,ipp=False,surcharge=False)["q"],M.solve(nf,dv,tf,refine=True)["q"]+dev)):
            Pb={b:np.zeros(24) for b in order}; Qb={b:np.zeros(24) for b in order}
            for j,b in enumerate(bn): Pb[b]=v[where==j].sum(0); Qb[b]=v[where==j].clip(0).sum(0)*np.tan(np.arccos(.95))
            Vm,I,loss,res,e,S0=X0.sweep(Pb,Qb,order,par); out.append((s,d,k,Vm.min(),Vm.max(),S0.max()/sn/10,100*max(I[b].max()/par[b][3] for b in order if b!="R1"),loss.sum(),res,e))
    return np.array(out)
def scale(N):
    cs=[E.forecasts(s)[0] for s in (7401,7402,7403)]; p=np.random.default_rng(N).choice(288,N,replace=N>288); c={a:np.concatenate([x[a] for x in cs])[p] for a in ("L","G","cap","bE","bP","evE","flE","ev","fl","kf")}; c.update(N=N,flW=cs[0]["flW"],flP=cs[0]["flP"],ipp=cs[0]["ipp"]); tf=tar(c); r=[]
    for d in E.DAYS[[5,20,35,50]]:
        n=c["L"][:,d]-c["G"][:,d]; dv=M.day(c,d); t=time.perf_counter(); z=M.solve(n,dv,tf); t1=time.perf_counter(); M.solve(n,dv,tf,refine=True); r.append((N,t1-t,time.perf_counter()-t1,abs(z["phi"].sum()-z["cost"])/abs(z["cost"])))
    return np.array(r)
def job(a): t=time.time(); return a[0],a[1],globals()[a[0]](a[1]),time.time()-t
if __name__=="__main__":
    S=range(7401,7413); out={}; out["scale"]=[(N,scale(N)) for N in (48,96,192,384,768,1536)]; t0=time.time()
    J=[("accuracy",s) for s in list(range(6001,6005))+list(S)+[5401,5402,5403]]+[("size",s) for s in S]+[("shapn",(N,s,p)) for N,p in ((5,120),(10,200),(20,200),(40,120),(80,60)) for s in range(7401,7409)]
    J+=[("network",s) for s in range(7401,7407)]+[("penalty",(r,s)) for r in (0.,.5,1.,2.) for s in list(range(7401,7407))+list(range(6001,6005))+[5401,5402]]+[("robust",s) for s in range(7401,7407)]
    G=range(7401,7407); J+=[("sens",(("px",v),s,{},dict(px=v))) for v in (2.34,3.89) for s in G]
    J+=[("sens",(("pvbat",p,b),s,dict(pv=p,bat=b),{})) for p in (0,.25,.5,1.) for b in (0,.2,.5) for s in G]
    with Pool(2) as p:
        for i,(k,x,r,dt) in enumerate(p.imap(job,J)):
            out.setdefault(k,[]).append((x,r)); 
            if i%10==0: print(i,len(J),k,x,round(dt),round(time.time()-t0),flush=True)
            if i%20==19: pickle.dump(out,open(E.CACHE+"/ausgrid_tests.pkl","wb"))
    pickle.dump(out,open(E.CACHE+"/ausgrid_tests.pkl","wb")); print("done")
