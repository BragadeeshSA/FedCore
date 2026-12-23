
"""Cooperative-game checks: exact Shapley value and nucleolus on ten-home communities (all 1023 coalitions), and the worst-treated group among all 2^N groups of a full community by mixed-integer programming."""
import numpy as np, itertools, time, scipy.sparse as sp
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
from math import factorial
import fedcore.exp as E, fedcore.market as M, fedcore.ausgrid as A
T=24
def masks(N): return np.array([[k>>b&1 for b in range(N)] for k in range(1,2**N)],float)
def nucleolus(B,C):
    """B: coalition matrix (last row = everyone), C: costs. Lexicographically minimises the largest overpayments."""
    N=B.shape[1]; free=np.ones(len(B),bool); free[-1]=False; Eq=[B[-1]]; b=[C[-1]]; x=None
    for it in range(N+2):
        if np.linalg.matrix_rank(np.array(Eq))>=N or not free.any(): break
        r=linprog(np.r_[np.zeros(N),1.],np.c_[B[free],-np.ones(free.sum())],C[free],np.c_[np.array(Eq),np.zeros(len(Eq))],b,bounds=[(None,None)]*(N+1),method="highs")
        if r.status!=0: break
        x,t=r.x[:N],r.x[N]; ix=np.flatnonzero(free); tight=ix[r.ineqlin.marginals<-1e-7]
        if not len(tight): break
        for k in tight:
            if np.linalg.matrix_rank(np.array(Eq+[B[k]]))>len(Eq)-0 or np.linalg.matrix_rank(np.array(Eq+[B[k]]))>np.linalg.matrix_rank(np.array(Eq)): Eq.append(B[k]); b.append(C[k]+t)
            free[k]=False
        # coalitions in the span of fixed ones no longer matter
        Q=np.linalg.pinv(np.array(Eq)); rem=np.flatnonzero(free); res=np.abs(B[rem]-B[rem]@Q@np.array(Eq)).max(1); free[rem[res<1e-9]]=False
    return np.linalg.lstsq(np.array(Eq),np.array(b),rcond=None)[0] if np.linalg.matrix_rank(np.array(Eq))>=N else x
def shapley(B,C):
    N=B.shape[1]; v=np.r_[0,C]; x=np.zeros(N); w=[factorial(k)*factorial(N-k-1)/factorial(N) for k in range(N)]
    for k in range(2**N):
        s=bin(k).count("1")
        for i in range(N):
            if not k>>i&1: x[i]+=w[s]*(v[k|1<<i]-v[k])
    return x
def exact(a):
    """all coalitions of ten homes on two days: (rule: distance to Shapley, share of coalitions that gain by leaving, largest overpayment, smallest home saving) for the day-ahead stage; the same for both stages with the error rules"""
    s,rep=a; c,P,PV,h,sc,cl=E.forecasts(s); rng=np.random.default_rng(1000*s+rep); D=c.get("days",E.DAYS); tf=M.Tariff(ipp=c["ipp"]); N=10; j=np.sort(rng.choice(c["N"],N,False)); d=int(rng.choice(D)); B=masks(N); C=np.zeros(len(B)); R=np.zeros(len(B)); R0=np.zeros(len(B)); Cr=np.zeros(len(B))
    nf=(P["fed"][:,d-365]-PV[:,d-365])[j]; n=(c["L"]-c["G"])[j,d]; dev=n-nf
    for k,m in enumerate(B):
        q=np.flatnonzero(m); dv=M.day(c,d,j[q]); z=M.solve(nf[q],dv,tf); C[k]=z["cost"]; e=M.realtime(z,dev[q],tf)[2]; R[k]=C[k]+e; R0[k]=R[k]-tf.r*np.abs(dev[q].sum(0)).sum(); Cr[k]=M.solve(n[q],dv,tf)["cost"]
    z=M.solve(nf,M.day(c,d,j),tf); al=C[[2**i-1 for i in range(N)]]; dg=tf.deg*z["dis"]; tot=C[-1]; t0=time.perf_counter(); nu=nucleolus(B,C); tn=time.perf_counter()-t0; sh=shapley(B,C); raw={"mmr":M.mmr(z["q"],tf)+dg,"sdr":M.sdr(z["q"],tf)+dg}
    X=dict(fedcore=z["phi"],nucleolus=nu,shapley=sh,mmr=E.balance(raw["mmr"],tot,z["q"]),sdr=E.balance(raw["sdr"],tot,z["q"]),mmr_eq=raw["mmr"]+(tot-raw["mmr"].sum())/N,sdr_eq=raw["sdr"]+(tot-raw["sdr"].sum())/N,equal=al-(al.sum()-tot)/N); S=al.sum()-tot; day={}
    for k,x in X.items(): ex=(B@x-C)[:-1]; day[k]=(100*np.abs(x-sh).sum()/S,100*(ex>1e-4).mean(),100*(ex/np.maximum(np.abs(C[:-1]),5)).max(),(al-x).min(),abs(x.sum()-tot))
    # second stage
    pay,pool,ext=M.realtime(z,dev,tf); rh=z["rh"]; lam=z["lam"]; pr=M.realtime(z,dev,tf,mode="prop")[0]; si=M.realtime(z,dev,tf,dual=False)[0]; rn=np.zeros(N)
    for t in range(T): DS=B@dev[:,t]; rn+=nucleolus(B,lam[t]*DS+rh[t]*np.abs(DS))
    Y=dict(dividend=pay-pool/N,proportional=pr,single=si,rt_nucleolus=rn); two={}; pen={"dividend":None}
    for k,y in Y.items():
        ex=(B@(z["phi"]+y)-R)[:-1]; pc=y-(lam*dev).sum(1); K=np.array([ (lam*(m@dev)).sum()+(rh*np.abs(m@dev)).sum() for m in B]); ert=(B@y-K)[:-1]
        two[k]=(100*(ex>1e-4).mean(),100*(ex/np.maximum(np.abs(R[:-1]),5)).max(),100*(ert>1e-6).mean(),np.abs(y-rn).sum()/max(np.abs(rh*np.abs(dev)).sum(),1e-9),(B@(z["phi"]+y)-Cr-B@np.maximum(pc,0)).max())
    ub=(B@(z["phi"]+(lam*dev).sum(1))-Cr).max()         # Theorem 3: must not be positive
    return dict(day=day,two=two,thm3=ub,save=100*S/al.sum(),tn=tn,rh_min=(rh-tf.r).min(),pen=(rh*np.abs(dev.sum(0))).sum()/tot,bal=max(abs((z["phi"]+y).sum()-R[-1]) for y in Y.values()))
def worst(a):
    """max over all groups S of pay(S)-C(S): mixed-integer program. Returns per rule (best group found, proven upper bound, size, own cost)"""
    s,di,lim=a; c,P,PV,h,sc,cl=E.forecasts(s); D=c.get("days",E.DAYS); d=int(D[int(di*len(D))]); tf=M.Tariff(ipp=c["ipp"]); N=c["N"]; nf=P["fed"][:,d-365]-PV[:,d-365]; dv=M.day(c,d); z=M.solve(nf,dv,tf); dg=tf.deg*z["dis"]; tot=z["cost"]
    cc,Au,bu,Ae,be,ub,m=M._build(nf,dv,tf); nv=len(cc); Rm=np.zeros((N,len(be))); Rm[:,:T]=nf; row=T+T*m["nb"]; own=np.full(nv,-1); p=m["ng"]
    for i in m["B"]: own[p:p+3*T]=i; p+=3*T
    for (J,o,w,W),En in zip(m["devs"],(dv["ev"],dv["fl"])):
        for k,i in enumerate(J): own[o+w*k:o+w*(k+1)]=i; Rm[i,row]=En[i]; row+=1
    U=np.hstack([np.tile(tf.A,(N,1)),np.tile(dv["kf"][:,None],(1,T))]); f=np.flatnonzero(own>=0)
    K=[LinearConstraint(sp.hstack([Ae,sp.csr_matrix(-Rm.T)]).tocsr(),0,0),LinearConstraint(sp.hstack([Au,sp.csr_matrix(-U.T)]).tocsr(),-np.inf,0),LinearConstraint(sp.hstack([sp.csr_matrix((np.ones(len(f)),(np.arange(len(f)),f)),shape=(len(f),nv)),sp.csr_matrix((-ub[f],(np.arange(len(f)),own[f])),shape=(len(f),N))]).tocsr(),-np.inf,0),LinearConstraint(sp.csr_matrix(np.r_[np.zeros(nv),np.ones(N)][None]),1,N-1)]
    out={}
    for k,x in (("fedcore",z["phi"]),("mmr",E.balance(M.mmr(z["q"],tf)+dg,tot,z["q"])),("sdr",E.balance(M.sdr(z["q"],tf)+dg,tot,z["q"]))):
        r=milp(np.r_[cc,-(x-tf.fix)],constraints=K,integrality=np.r_[np.zeros(nv),np.ones(N)],bounds=Bounds(np.zeros(nv+N),np.r_[np.full(nv,np.inf),np.ones(N)]),options=dict(time_limit=lim,mip_rel_gap=1e-3))
        if r.x is None: out[k]=(np.nan,-r.mip_dual_bound if r.mip_dual_bound is not None else np.nan,0,0); continue
        S=np.flatnonzero(r.x[nv:]>.5); C=M.solve(nf[S],M.day(c,d,S),tf)["cost"]; out[k]=(x[S].sum()-C,-r.mip_dual_bound,len(S),C)
    return out,tot
