
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ.setdefault(k,"1")
import numpy as np, pickle, time, copy
from . import sim as S, market as M, fed as F
DAYS=np.arange(365+3,725,6)        # 60 test days spread over year 2, all weekdays
RHO=0.2                             # part of the pool paid by federated-contribution score; the rest is an equal dividend
EF=0.727                            # kgCO2/kWh, CEA CO2 baseline database v20 (FY 2023-24)
CACHE=os.environ.get("FEDCORE_HOME",".")+"/results"; os.makedirs(CACHE,exist_ok=True)
STANDBY=float(os.environ.get("BAT_STANDBY","0"))     # kW drawn all day by each battery system (0.0325 measured in StoreNet)
def forecasts(seed,**kw):
    """standby use of a battery system is a known constant load, so it is added to the load and to every forecast"""
    o=_forecasts(seed,**kw)
    if STANDBY>0:
        c=o[0]; b=(STANDBY*(c["bE"]>0))[:,None,None]; c["L"]=c["L"]+b; o=(c,{k:v+b for k,v in o[1].items()})+tuple(o[2:])
    return o
def _forecasts(seed,**kw):
    fn=f"{CACHE}/fc_{seed}.pkl"
    if not kw and os.path.exists(fn): return pickle.load(open(fn,"rb"))
    if seed>=7000:                      # measured homes with measured solar (see ausgrid.py)
        from . import ausgrid; out=ausgrid.build(seed-7000); pickle.dump(out,open(fn,"wb")); return out
    if seed>=6000:                      # StoreNet folds (see storenet.py)
        from . import storenet; out=storenet.build(seed-6000); pickle.dump(out,open(fn,"wb")); return out
    if seed>=5000:                      # measured homes (see real.py)
        from . import real; out=real.build(seed-5000); pickle.dump(out,open(fn,"wb")); return out
    c=S.community(seed,**kw); X,Y,tr,sc=F.features(c); te=np.arange(365,730)
    cl=np.random.default_rng(seed).permutation(np.arange(c["N"])%8)
    g,h,score=F.fedavg(X,Y,tr,seed,clusters=cl)
    P=dict(naive=(X[:,te,48:72]+1)*sc[:,None,None],local=F.predict(F.local(X,Y,tr,seed),X,sc,te),central=F.predict(F.central(X,Y,tr,seed),X,sc,te),
           fedavg=F.predict(g,X,sc,te),fed=F.predict(F.personalise(g,X,Y,tr,seed),X,sc,te))
    out=(c,P,F.pv_forecast(c)[:,te],h,score,cl)
    if not kw: pickle.dump(out,open(fn,"wb"))
    return out
def balance(pay,total,q):
    """rebate or charge any deficit in proportion to energy exchanged, so that every rule recovers exactly the same cost"""
    w=np.abs(q).sum(1); return pay+(total-pay.sum())*w/w.sum()
def main(seed):
    c,P,PV,h,score,cl=forecasts(seed); tf=M.Tariff(ipp=c.get("ipp",1.)); L,G=c["L"],c["G"]; N=c["N"]; te=np.arange(365,730); DAYS=c.get("days",globals()["DAYS"]); R=dict(seed=seed,hist=h,score=score,cl=cl,cap=c["cap"],bE=c["bE"],ev=c["ev"],histd=c["hist"])
    cap=tf.kind=="cap"; FX=f"{CACHE}/fcx_{seed}.pkl"; st=(STANDBY*(c["bE"]>0))[:,None,None]
    if cap and os.path.exists(FX): P={**P,**{k:v+st for k,v in pickle.load(open(FX,"rb")).items()}}
    fcs=["perfect","naive","local","central","fed"]+[k for k in("cft","ridge","gbm","lstm","fedper") if k in P] if cap else ["perfect","fed"]
    fd=c.get("days",te); A=L[:,fd]; P0=P; P={k:p[:,fd-365] for k,p in P.items()}
    R["fc"]={k:(np.abs(p-A).mean()/(A-st).mean(),np.sqrt(((p-A)**2).mean())/(A-st).mean(),np.abs((p-A).sum(0)).mean()/(A-st).sum(0).mean(),np.abs(p-A).mean((1,2))/(A-st).mean((1,2))) for k,p in P.items()}
    s=np.clip(score,0,None); share=RHO*(s/s.sum())[cl]/np.bincount(cl)[cl]+(1-RHO)/N; R["share"]=share
    P=P0
    keys=["bau","retail","netting",*["coord_"+k for k in fcs],"noipp","nopeak"]; NET=np.zeros((len(DAYS),24)); RH=np.zeros((len(DAYS),24)); DD=np.zeros((len(DAYS),24))
    op={k:[] for k in keys}; bills={k:np.zeros((len(DAYS),N)) for k in ("bau","retail","core","single","prop","errpay","mmr","sdr","alone","pool")}; raw=[]; sell=[]; prof={k:np.zeros((len(DAYS),24)) for k in keys}; lamA=np.zeros((len(DAYS),24)); idx={}
    def rec(k,j,cost,g,hh,e,peak=None):
        imp=g+hh; op[k].append((cost,imp.max(),e.max(),g.sum(),hh.sum(),e.sum(),g.sum()*EF,(imp-e).mean()/max(imp.max(),1e-9))); prof[k][j]=imp-e
    for j,d in enumerate(DAYS):
        n=L[:,d]-G[:,d]; dv=M.day(c,d)
        b,q=M.bau(c,d,tf,n); net=q.sum(0); bills["bau"][j]=b; rec("bau",j,b.sum(),np.clip(net,0,None),0*net,np.clip(-net,0,None))
        ro=M.alone(n,dv,tf,ipp=False,surcharge=False); net=ro["q"].sum(0); bills["retail"][j]=ro["C"]; rec("retail",j,ro["C"].sum(),np.clip(net,0,None),0*net,np.clip(-net,0,None))
        # netting only: devices fixed at the members' own optimum, energy pooled
        dv0=dict(dv,bE=0*dv["bE"],bP=dv["bP"],ev=0*dv["ev"],fl=0*dv["fl"],kf=dv["kf"]); z=M.solve(ro["q"],dv0,tf); rec("netting",j,z["cost"]+tf.deg*ro["dis"].sum(),z["g"],z["h"],z["e"])
        for k in fcs:
            nf=n if k=="perfect" else P[k][:,d-365]-PV[:,d-365]
            z=M.solve(nf,dv,tf,refine=True); dev=n-nf; pay,pool,ext=M.realtime(z,dev,tf)
            D=dev.sum(0); imp=z["g"]+z["h"]-z["e"]+D; gg=np.clip(imp,0,None); hh=np.minimum(z["kA"] if tf.kind=="cap" else z["h"],gg); rec("coord_"+k,j,z["cost"]+ext,gg-hh,hh,np.clip(-imp,0,None))
            idx.setdefault(k,[]).append((z["cost"],ext,pool,np.abs(D).sum(),np.abs(dev).sum(),(pay-0).sum()))
            if k=="fed":
                NET[j]=imp; RH[j]=z["rh"]; DD[j]=D; tot=z["cost"]+ext; qr=z["q"]+dev; lamA[j]=z["lam"]
                bills["core"][j]=z["phi"]+pay-pool*share; bills["pool"][j]=pool*share; bills["prop"][j]=z["phi"]+M.realtime(z,dev,tf,mode="prop")[0]; bills["errpay"][j]=pay-pool*share-(z["lam"]*dev).sum(1); bills["single"][j]=z["phi"]+M.realtime(z,dev,tf,dual=False)[0]
                dg=tf.deg*z["dis"]; m1=M.mmr(qr,tf)+dg; m2=M.sdr(qr,tf)+dg; raw.append((m1.sum()-tot,m2.sum()-tot,tot,(z["phi"]+pay-pool*share).sum()-tot))
                bills["mmr"][j]=balance(m1,tot,qr); bills["sdr"][j]=balance(m2,tot,qr)
                s_=np.clip(-z["q"],0,None); B=np.clip(z["q"],0,None).sum(0); Sx=s_.sum(0); sell.append(((z["lam"]*Sx).sum(),Sx.sum(),(z["lam"]*G[:,d].sum(0)).sum(),G[:,d].sum(),(tf.px*Sx).sum()))
                bills["alone"][j]=M.alone(nf,dv,tf)["C"]
        for k,kw in (("noipp",dict(ipp=False,refine=True)),("nopeak",dict(refine=False))):
            nf=P["fed"][:,d-365]-PV[:,d-365]; z=M.solve(nf,dv,tf,**kw); ext=M.realtime(z,n-nf,tf)[2]; D=(n-nf).sum(0); imp=z["g"]+z["h"]-z["e"]+D; gg=np.clip(imp,0,None); hh=np.minimum(z["kA"] if tf.kind=="cap" else z["h"],gg)
            rec(k,j,z["cost"]+ext,gg-hh,hh,np.clip(-imp,0,None))
    R.update(net=NET,rh=RH,D=DD,A=N*tf.A,op={k:np.array(v) for k,v in op.items()},bills=bills,raw=np.array(raw),sell=np.array(sell),prof=prof,lam=lamA,settle={k:np.array(v) for k,v in idx.items()},load=(L[:,DAYS].sum((0,2))+c["evE"][:,DAYS].sum(0)+c["flE"][:,DAYS].sum(0)),gen=G[:,DAYS].sum((0,2)))
    pickle.dump(R,open(f"{CACHE}/main_{seed}_{tf.kind}_v2.pkl","wb")); return R
def excess(seed):
    """largest amount by which some tested coalition overpays relative to acting alone (day-ahead stage)"""
    c,P,PV,h,score,cl=forecasts(seed); tf=M.Tariff(ipp=c.get("ipp",1.)); N=c["N"]; rng=np.random.default_rng(seed); out=[]; DAYS=c.get("days",globals()["DAYS"]); n4=len(DAYS)
    for d in DAYS[[4*n4//60,19*n4//60,34*n4//60,49*n4//60]]:
        nf=P["fed"][:,d-365]-PV[:,d-365]; dv=M.day(c,d); z=M.solve(nf,dv,tf); a=M.alone(nf,dv,tf)["C"]; dg=tf.deg*z["dis"]
        x=dict(core=z["phi"],mmr=balance(M.mmr(z["q"],tf)+dg,z["cost"],z["q"]),sdr=balance(M.sdr(z["q"],tf)+dg,z["cost"],z["q"]))
        dev=c["L"][:,d]-c["G"][:,d]-nf; dl,pool,_=M.realtime(z,dev,tf); sc_=np.clip(score,0,None); sh=RHO*(sc_/sc_.sum())[cl]/np.bincount(cl)[cl]+(1-RHO)/N
        rt=dict(dual=dl-pool*sh,single=M.realtime(z,dev,tf,dual=False)[0],prop=M.realtime(z,dev,tf,mode="prop")[0])
        pv=c["cap"]>0; bt=c["bE"]>0; co=[pv,~pv,bt,~bt,pv&~bt,c["ev"],~c["ev"],pv|c["ev"],~pv&~c["ev"]]
        for k in x:                                       # members ranked by how badly each rule treats them
            o=np.argsort(-(x[k]-z["phi"])/np.abs(nf).sum(1)); 
            for m in [int(round(f*N)) for f in (.1,.2,.35,.5,.7)]: q=np.zeros(N,bool); q[o[:m]]=True; co.append(q)
        for m in [max(2,int(round(f*N))) for f in (.05,.1,.2,.4,.6,.8)]:
            for _ in range(8): q=np.zeros(N,bool); q[rng.choice(N,m,False)]=True; co.append(q)
        for gi,q in enumerate(co):
            if q.sum()<2: continue
            ty=0 if gi<9 else 1 if gi<24 else 2      # natural, targeted, random
            j=np.flatnonzero(q); zs=M.solve(nf[j],M.day(c,d,j),tf); C=zs["cost"]; own=C+M.realtime(zs,dev[j],tf)[2]      # the group's own schedule and its own errors at real tariffs
            e0=x["core"][j].sum()-C; b={k:x["core"][j].sum()+rt[k][j].sum()-own for k in rt}
            out.append((seed,d,len(j),C,e0,x["mmr"][j].sum()-C,x["sdr"][j].sum()-C,b["single"],0.,z["cost"],b["dual"],own,b["prop"]-e0,ty))
        for i in range(N):
            j=np.array([i]); zs=M.solve(nf[j],M.day(c,d,j),tf); own=zs["cost"]+M.realtime(zs,dev[j],tf)[2]; e0=x["core"][i]-a[i]; b={k:x["core"][i]+rt[k][i]-own for k in rt}
            out.append((seed,d,1,a[i],e0,x["mmr"][i]-a[i],x["sdr"][i]-a[i],b["single"],0.,z["cost"],b["dual"],own,b["prop"]-e0,3))
    return np.array(out)
def strategic(seed):
    """one member at a time scales its reported load or solar forecast; everyone else is honest"""
    c,P,PV,h,score,cl=forecasts(seed); N=c["N"]; tf=M.Tariff(ipp=c.get("ipp",1.)); rng=np.random.default_rng(seed+5); s=np.clip(score,0,None); share=RHO*(s/s.sum())[cl]/np.bincount(cl)[cl]+(1-RHO)/N
    pv=np.flatnonzero(c["cap"]>0); no=np.flatnonzero(c["cap"]==0); who=[(i,"load") for i in rng.choice(no,min(5,len(no)),False)]+[(i,"pv") for i in rng.choice(pv,min(5,len(pv)),False)]; out=[]
    def bill(nf,n,dv,i):
        z=M.solve(nf,dv,tf); dev=n-nf; pay,pool,ext=M.realtime(z,dev,tf); tot=z["cost"]+ext; qr=z["q"]+dev; dg=tf.deg*z["dis"]
        return (z["phi"][i]+pay[i]-pool*share[i],z["phi"][i]+M.realtime(z,dev,tf,dual=False)[0][i],balance(M.mmr(qr,tf)+dg,tot,qr)[i],balance(M.sdr(qr,tf)+dg,tot,qr)[i],tot,z["phi"][i]+M.realtime(z,dev,tf,mode="prop")[0][i])
    DAYS=c.get("days",globals()["DAYS"])
    for d in DAYS[2::7]:
        Lf=P["fed"][:,d-365]; Gf=PV[:,d-365]; n=c["L"][:,d]-c["G"][:,d]; dv=M.day(c,d)
        for i,kind in who:
            for a in (1.,.5,.7,.85,1.15,1.3,1.5):
                nf=Lf-Gf; nf[i]=(a*Lf[i]-Gf[i]) if kind=="load" else Lf[i]-a*Gf[i]
                out.append((seed,d,i,kind=="pv",a,*bill(nf,n,dv,i),z0(n,i)))
    return np.array(out,float)
def z0(n,i): return np.abs(n[i]).sum()
def shap(args,c=None):
    N,seed,d,perms=args; c=S.community(1000+seed,N=N) if c is None else c; tf=M.Tariff(ipp=c.get("ipp",1.)); rng=np.random.default_rng(seed*1000+N); n=c["L"][:,d]-c["G"][:,d]; dv=M.day(c,d); z=M.solve(n,dv,tf); a=M.alone(n,dv,tf)["C"]; dg=tf.deg*z["dis"]
    X=np.zeros((perms,N)); 
    for p in range(perms):
        if p%2==0: o=rng.permutation(N)
        else: o=o[::-1]
        prev=0.
        for k in range(1,N+1):
            j=np.sort(o[:k]); C=a[j[0]] if k==1 else (z["cost"] if k==N else M.solve(n[j],M.day(c,d,j),tf)["cost"]); X[p,o[k-1]]=C-prev; prev=C
    return dict(N=N,seed=seed,d=d,X=X,phi=z["phi"],a=a,cost=z["cost"],mmr=balance(M.mmr(z["q"],tf)+dg,z["cost"],z["q"]),sdr=balance(M.sdr(z["q"],tf)+dg,z["cost"],z["q"]),cap=c["cap"],bE=c["bE"],w=np.abs(n).sum(1))
def shap_real(args):
    seed,perms=args; c,P,PV,h,score,cl=forecasts(seed); D=c["days"]; d=int(D[(7*seed)%len(D)]); return shap((c["N"],seed,d,perms),c)
def shap_store(args):
    seed,d,perms=args; c=forecasts(seed)[0]; return shap((c["N"],seed,d,perms),c)
def shap_aus(args):
    """24 homes drawn from an Ausgrid community, so that the figure is comparable with the 24 SEIL homes"""
    from . import ausgrid; seed,perms=args; c=forecasts(seed)[0]; rng=np.random.default_rng(seed+77); return shap((24,seed,int(rng.choice(DAYS)),perms),ausgrid.subset(c,np.sort(rng.choice(c["N"],24,False))))
def sens(args):
    tag,seed,ckw,tkw=args; c=S.community(seed,**ckw); tf=M.Tariff(**tkw); o=[]
    for d in DAYS[::5]:
        n=c["L"][:,d]-c["G"][:,d]; dv=M.day(c,d); z=M.solve(n,dv,tf,refine=True); ro=M.alone(n,dv,tf,ipp=False,surcharge=False); net=ro["q"].sum(0); b,q=M.bau(c,d,tf,n); pv=c["cap"]>0
        o.append((z["cost"],ro["C"].sum(),b.sum(),(z["g"]+z["h"]).max(),net.max(),q.sum(0).max(),(ro["C"]-z["phi"])[pv].sum(),(ro["C"]-z["phi"])[~pv].sum(),pv.sum(),((ro["C"]-z["phi"])<-1e-6).mean(),z["g"].sum(),np.clip(net,0,None).sum()))
    return tag,seed,np.array(o)

def alone4(seed):
    """homes on their own under four sets of terms and for both supplier models. days x homes x (retail; retail+penalty; captive; captive+penalty; third party; third party+penalty), and the realised peak of the retail homes"""
    c,P,PV,h,sc,cl=forecasts(seed); D=c.get("days",DAYS); out=[]; pk=[]; T_={k:M.Tariff(kind=k,ipp=c.get("ipp",1.)) for k in ("cap","tp")}
    for d in D:
        n=c["L"][:,d]-c["G"][:,d]; nf=P["fed"][:,d-365]-PV[:,d-365]; dv=M.day(c,d); a=M.alone(nf,dv,T_["cap"],ipp=False,surcharge=False); r=[*M.alone_real(a,n-nf,T_["cap"],False)]; pk.append(np.clip((a["q"]+n-nf).sum(0),0,None).max())
        for k in ("cap","tp"): a=M.alone(nf,dv,T_[k],surcharge=False); r+=[*M.alone_real(a,n-nf,T_[k],True)]
        out.append(np.array(r).T)
    return np.array(out),np.array(pk)
def shade(seed):
    """a home shifts its report so that its own deviation should oppose the side the community was on in the same hour of the last five test days. Full re-solve; change in own bill (dividend, proportional, single price) and in community cost"""
    c,P,PV,h,score,cl=forecasts(seed); N=c["N"]; tf=M.Tariff(ipp=c.get("ipp",1.)); D=c.get("days",DAYS); rng=np.random.default_rng(seed+3); who=rng.choice(N,min(N,10),False); s=np.clip(score,0,None); share=RHO*(s/s.sum())[cl]/np.bincount(cl)[cl]+(1-RHO)/N; out=[]
    X={d:c["L"][:,d]-c["G"][:,d]-(P["fed"][:,d-365]-PV[:,d-365]) for d in D}
    def bill(nf,n,dv):
        z=M.solve(nf,dv,tf); dev=n-nf; pay,pool,ext=M.realtime(z,dev,tf); return z["phi"]+pay-pool*share,z["phi"]+M.realtime(z,dev,tf,mode="prop")[0],z["phi"]+M.realtime(z,dev,tf,dual=False)[0],z["cost"]+ext
    for k in range(5,len(D),max(1,len(D)//12)):
        d=D[k]; m=np.mean([np.sign(X[e].sum(0)) for e in D[k-5:k]],0); sd=np.mean([np.abs(X[e]) for e in D[k-5:k]],0); n=c["L"][:,d]-c["G"][:,d]; nf=P["fed"][:,d-365]-PV[:,d-365]; dv=M.day(c,d); b0=bill(nf,n,dv)
        for i in who:
            for f in (.5,1.,-.5): y=nf.copy(); y[i]+=f*m*sd[i]; b=bill(y,n,dv); out.append((seed,d,i,f,*(b[q][i]-b0[q][i] for q in range(3)),b[3]-b0[3],b0[0][i]))
    return np.array(out)
