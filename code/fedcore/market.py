
"""Day-ahead dispatch LP, dual-price (core) allocation, real-time settlement and benchmark pricing rules."""
import os, numpy as np, scipy.sparse as sp
from scipy.optimize import linprog
T=24; H=np.arange(24)
class Tariff:
    """kind "cap": group-captive plant. Members pay pT for all generated energy; energy they do not use at once is banked at a
    loss of 8 % and valued at the lowest slot tariff, so the marginal value of a captive unit is 0.92 of the solar-hour tariff in every hour.
    kind "tp": third-party supplier. A day-ahead option: only scheduled energy is paid (at pT), and it is paid even if not used."""
    def __init__(s,peak=1.10,solar=0.80,base=5.80,px=3.89,pT=None,sigma=2.0,r=1.0,deg=0.40,ipp=1.0,kind=None,wind=1.,bank=.92):
        s.kind=kind or os.environ.get("SUPPLY","cap"); pT=(4.92 if s.kind=="cap" else 6.15) if pT is None else pT
        s.pG=np.where((H>=9)&(H<17),solar*base,np.where((H>=18)&(H<23),peak*base,base)).astype(float)
        s.px=np.full(24,px); s.pay=pT; s.pT=np.full(24,bank*s.pG.min()) if s.kind=="cap" else np.full(24,float(pT)); s.sigma=sigma; s.r=r; s.deg=deg
        wind_sh=wind; w_=.10+.10*((H>=17)|(H<2)); sol=.22*np.clip(np.sin(np.pi*(H+.5-6)/12.),0,None)*((H>=6)&(H<18))
        if wind_sh is not None: E=(w_+sol).sum(); w_,sol=w_/w_.sum()*E*wind_sh,sol/sol.sum()*E*(1-wind_sh)
        s.A=ipp*(w_+sol)                        # kW per member, contracted wind-solar profile
        s.fix=float((s.A*(pT-s.pT)).sum()) if s.kind=="cap" else 0.
import os
ETA=float(os.environ.get("BAT_ETA",".95")); EVW=np.r_[0:7,19:24]; FLW=np.arange(7,22); EVP=3.3; FLP=0.7
def day(c,d,idx=None):
    idx=np.arange(c["N"]) if idx is None else idx
    o=dict(bE=c["bE"][idx],bP=c["bP"][idx],ev=c["evE"][idx,d],fl=c["flE"][idx,d],kf=c["kf"][idx])
    if "flW" in c: o.update(flW=c["flW"],flP=c["flP"])       # measured shiftable load with its own window and power limit
    return o
def _build(n,dv,tf,block=False,ipp=True):
    """block=True gives every member its own balance and grid variables (stand-alone problems in one LP)."""
    N=len(n); K=N if block else 1; own=np.arange(N) if block else np.zeros(N,int)
    ng=4*T*K; c=[np.concatenate([np.tile(tf.pG,K),np.tile(tf.pT,K),np.full(T*K,tf.sigma),np.tile(-tf.px,K)])]
    ub=[np.full(ng,np.inf)]
    kap=np.bincount(own,minlength=K).astype(float); fs=np.bincount(own,weights=dv["kf"],minlength=K)
    if not ipp: kap=kap*0
    e=np.eye(T); I=sp.identity(T*K,format="csr"); Z=sp.csr_matrix((T*K,T*K))
    bal=[sp.hstack([I,I,Z,-I])]; r_u=[sp.hstack([Z,I,Z,Z]),sp.hstack([I,I,-I,Z])]
    B=np.flatnonzero(dv["bE"]>0); nb=len(B); off=ng; own_var=[np.repeat(np.tile(np.arange(K),4),T)] if block else [np.zeros(ng,int)]
    rows=[];cols=[];vals=[]; dyn_r=[];dyn_c=[];dyn_v=[];
    t=np.arange(T)
    for j,i in enumerate(B):
        ch=off+3*T*j; di=ch+T; so=di+T; rb=own[i]*T+t
        rows+=[rb,rb]; cols+=[ch+t,di+t]; vals+=[-np.ones(T),np.ones(T)]
        rr=j*T+t; dyn_r+=[rr]*4; dyn_c+=[so+t,so+(t-1)%T,ch+t,di+t]; dyn_v+=[np.ones(T),-np.ones(T),-ETA*np.ones(T),np.ones(T)/ETA]
    if nb:
        c.append(np.tile(np.r_[np.zeros(T),np.full(T,tf.deg),np.zeros(T)],nb))
        ub.append(np.concatenate([np.r_[np.full(2*T,dv["bP"][i]),np.full(T-1,dv["bE"][i]),0.] for i in B]))   # empty at midnight, so days are linked
    off+=3*T*nb; ne=nb*T; b_dev=[np.zeros(ne)]
    devs=[]
    for E,W,P in ((dv["ev"],EVW,EVP),(dv["fl"],dv.get("flW",FLW),dv.get("flP",FLP))):
        J=np.flatnonzero(E>0); w=len(W)
        for j,i in enumerate(J):
            v=off+w*j+np.arange(w); rows.append(own[i]*T+W); cols.append(v); vals.append(-np.ones(w))
            dyn_r.append(np.full(w,ne+j)); dyn_c.append(v); dyn_v.append(np.ones(w))
        c.append(np.zeros(w*len(J))); ub.append(np.full(w*len(J),P)); b_dev.append(E[J])
        devs.append((J,off,w,W)); off+=w*len(J); ne+=len(J)
    cat=lambda x:np.concatenate(x) if x else np.zeros(0)
    D=sp.csr_matrix((cat(vals),(cat(rows).astype(int),cat(cols).astype(int))),shape=(T*K,off))
    Abal=sp.hstack([bal[0],sp.csr_matrix((T*K,off-ng))])+D
    Adyn=sp.csr_matrix((cat(dyn_v),(cat(dyn_r).astype(int),cat(dyn_c).astype(int))),shape=(ne,off))
    Aeq=sp.vstack([Abal,Adyn]).tocsr(); nn=np.zeros((K,T)); np.add.at(nn,own,n)
    beq=np.r_[nn.ravel(),np.concatenate(b_dev)]
    Aub=sp.hstack([sp.vstack(r_u),sp.csr_matrix((2*T*K,off-ng))]).tocsr()
    bub=np.r_[(kap[:,None]*tf.A[None]).ravel(),(fs[:,None]*np.ones(T)).ravel()]
    return np.concatenate(c),Aub,bub,Aeq,beq,np.concatenate(ub),dict(K=K,B=B,ng=ng,devs=devs,own=own,nb=nb)
def _net(x,n,m):
    q=n.copy(); dis=np.zeros(len(n)); ng=m["ng"]
    if m["nb"]:
        z=x[ng:ng+3*T*m["nb"]].reshape(-1,3,T); q[m["B"]]+=z[:,0]-z[:,1]; dis[m["B"]]=z[:,1].sum(1)
    for J,o,w,W in m["devs"]:
        if len(J): q[np.ix_(J,W)]+=x[o:o+w*len(J)].reshape(-1,w)
    m["bat"]=np.zeros_like(n)
    if m["nb"]: m["bat"][m["B"]]=z[:,0]-z[:,1]
    return q,dis
def solve(n,dv,tf,ipp=True,refine=False):
    """n: N x 24 net inflexible load forecast. Returns dispatch, prices and the dual-price allocation phi."""
    c,Au,bu,Ae,be,ub,m=_build(n,dv,tf,ipp=ipp)
    r=linprog(c,Au,bu,Ae,be,bounds=np.c_[np.zeros(len(c)),ub],method="highs")
    assert r.status==0,r.message
    q,dis=_net(r.x,n,m); lam=r.eqlin.marginals[:T]; mu=r.ineqlin.marginals[:T]; nu=r.ineqlin.marginals[T:2*T]
    fx=tf.fix if ipp else 0.; phi=q@lam+tf.deg*dis+(mu@tf.A if ipp else 0)+dv["kf"]*nu.sum()+fx
    g,h,o,e=r.x[:4*T].reshape(4,T)
    out=dict(cost=r.fun+len(n)*fx,kA=len(n)*tf.A*(1. if ipp else 0.),F=dv["kf"].sum(),q=q,dis=dis,lam=lam,mu=mu,nu=nu,phi=phi,g=g,h=h,o=o,e=e,bat=m["bat"])
    if refine:     # lexicographic step: among cost-optimal dispatches take the one with the smallest import and export peak
        nv=len(c); I=np.eye(T); pad=np.zeros((T,nv-4*T)); Z=np.zeros((T,T)); one=np.ones((T,1)); zo=np.zeros((T,1))
        X=sp.vstack([sp.hstack([Au,sp.csr_matrix((Au.shape[0],2))]),sp.csr_matrix(np.r_[c,0,0][None]),
            sp.csr_matrix(np.hstack([I,I,Z,Z,pad,-one,zo])),sp.csr_matrix(np.hstack([Z,Z,Z,I,pad,zo,-one]))]).tocsr()
        r2=linprog(np.r_[np.zeros(nv),1,1],X,np.r_[bu,r.fun+1e-7*abs(r.fun)+1e-7,np.zeros(2*T)],sp.hstack([Ae,sp.csr_matrix((Ae.shape[0],2))]).tocsr(),be,
            bounds=np.c_[np.zeros(nv+2),np.r_[ub,np.inf,np.inf]],method="highs")
        if r2.status==0:
            out["q"],out["dis"]=_net(r2.x,n,m); out["bat"]=m["bat"]; out["g"],out["h"],out["o"],out["e"]=r2.x[:4*T].reshape(4,T)
    return out
def alone(n,dv,tf,ipp=True,surcharge=True):
    tf2=tf
    if not surcharge:
        import copy; tf2=copy.copy(tf); tf2.sigma=0.0
    c,Au,bu,Ae,be,ub,m=_build(n,dv,tf2,block=True,ipp=ipp)
    r=linprog(c,Au,bu,Ae,be,bounds=np.c_[np.zeros(len(c)),ub],method="highs"); assert r.status==0
    N=len(n); q,dis=_net(r.x,n,m); C=(c[:m["ng"]]*r.x[:m["ng"]]).reshape(4,N,T).sum((0,2))+tf.deg*dis+(tf.fix if ipp else 0.)
    G=r.x[:m["ng"]].reshape(4,N,T)
    return dict(C=C,q=q,dis=dis,hi=G[1],g=G[0].sum(0),h=G[1].sum(0),e=G[3].sum(0))
def egal(n,dv,tf,Calone,Cstar,w):
    """max-min selection inside the optimal dual face: max z s.t. dual feasible, dual value = C*, saving_i >= z w_i."""
    c,Au,bu,Ae,be,ub,m=_build(n,dv,tf); N=len(n); nv=len(c); fin=np.flatnonzero(np.isfinite(ub)); nf=len(fin)
    ne=len(be); nu=len(bu)
    # player-wise right-hand sides
    R=sp.lil_matrix((N,ne)); R[:,:T]=n; 
    row=T
    for i in m["B"]: row+=T
    for J,o,wd,W in m["devs"]:
        E=dv["ev"] if W is EVW else dv["fl"]
        for i in J: R[i,row]=E[i]; row+=1
    U=np.hstack([np.tile(tf.A,(N,1)),np.tile(dv["kf"][:,None],(1,T))])
    ovar=np.full(nv,-1); p=m["ng"]
    for i in m["B"]: ovar[p:p+3*T]=i; p+=3*T
    for J,o,wd,W in m["devs"]:
        for j,i in enumerate(J): ovar[o+wd*j:o+wd*(j+1)]=i
    V=sp.csr_matrix((ub[fin],(ovar[fin],np.arange(nf))),shape=(N,nf))
    # variables: y(ne, free), a>=0 (nu), v>=0 (nf), z ; phi = R y - U a - V v
    E_=sp.csr_matrix((np.ones(nf),(fin,np.arange(nf))),shape=(nv,nf))
    A1=sp.hstack([Ae.T,-Au.T,-E_,sp.csr_matrix((nv,1))])
    P=sp.hstack([R.tocsr(),sp.csr_matrix(-U),-V])
    A2=sp.hstack([P,sp.csr_matrix(w[:,None])])
    tot=sp.csr_matrix(-P.sum(0)); A3=sp.hstack([tot,sp.csr_matrix((1,1))])
    k=ne+nu+nf+1; obj=np.zeros(k); obj[-1]=-1
    r=linprog(obj,sp.vstack([A1,A2,A3]).tocsr(),np.r_[c,Calone,-Cstar+1e-6],bounds=np.c_[np.r_[np.full(ne,-np.inf),np.zeros(nu+nf),0],np.full(k,np.inf)],method="highs")
    if r.status!=0: return None
    phi=np.asarray(P@r.x[:-1]).ravel(); return dict(phi=phi,z=r.x[-1],lam=r.x[:T])
def hourcost(y,tf,kA,F,h=None):
    """what suppliers charge for a net position y at their real tariffs. h: scheduled third-party energy, paid whether used or not"""
    imp=np.clip(y,0,None); ov=tf.sigma*np.clip(imp-F,0,None)
    if tf.kind=="cap": x=np.minimum(kA,imp); return tf.pT*x+tf.pG*(imp-x)-tf.px*np.clip(-y,0,None)+ov
    return tf.pT*h+tf.pG*np.clip(y-h,0,None)-tf.px*np.clip(h-y,0,None)+ov
def realtime(sol,dev,tf,dual=True,mode=None):
    """dev: N x 24 realised minus scheduled net load. Suppliers charge the deviation at their real tariffs plus r per unit of net deviation.
    Members settle at lam; what this leaves uncovered, J, is recovered at the effective penalty rate rh=J/|D| >= r. Returns payments, pool, external cost."""
    lam=sol["lam"]; D=dev.sum(0); y=sol["q"].sum(0); h=sol["h"]; aD=np.abs(D)
    E=hourcost(y+D,tf,sol["kA"],sol["F"],h)-hourcost(y,tf,sol["kA"],sol["F"],h); J=E-lam*D+tf.r*aD; rh=np.where(aD>1e-7,J/np.maximum(aD,1e-7),tf.r); rh=np.maximum(rh,tf.r); ext=(lam*D+rh*aD).sum(); sol["rh"]=rh
    sg=np.where(D>=0,1.,-1.); price=lam+sg*rh
    if not dual: return (dev*price).sum(1),0.0,ext
    if mode=="prop":      # proportional rule: relieving deviations at the day-ahead price, the net penalty shared among aggravating ones
        ag=np.where(dev*sg[None]>0,np.abs(dev),0.); a=ag.sum(0); sh=np.divide(ag,a,out=np.zeros_like(ag),where=a>0)
        return (lam*dev+rh*aD*sh).sum(1),0.0,ext
    same=(dev*sg[None]>=0); pay=np.where(same,price*dev,lam*dev).sum(1)
    return pay,pay.sum()-ext,ext
def alone_real(a,dev,tf,access):
    """realised cost of homes on their own: (without any deviation penalty, with r per unit of own deviation)"""
    N=len(dev); kA=tf.A if access else 0*tf.A; h=a["hi"]; F=np.inf
    c=np.array([hourcost(a["q"][i]+dev[i],tf,kA,F,h[i]).sum() for i in range(N)])+tf.deg*a["dis"]+(tf.fix if access else 0.)
    return c,c+tf.r*np.abs(dev).sum(1)
def mmr(q,tf):
    s=np.clip(-q,0,None); b=np.clip(q,0,None); S=s.sum(0); B=b.sum(0); pm=(tf.pG+tf.px)/2
    ps=np.where(S>B,(B*pm+(S-B)*tf.px)/np.maximum(S,1e-9),pm); pb=np.where(B>S,(S*pm+(B-S)*tf.pG)/np.maximum(B,1e-9),pm)
    return (b*pb-s*ps).sum(1)
def sdr(q,tf):
    s=np.clip(-q,0,None); b=np.clip(q,0,None); R=s.sum(0)/np.maximum(b.sum(0),1e-9)
    ps=np.where(R<=1,tf.px*tf.pG/((tf.pG-tf.px)*np.minimum(R,1)+tf.px),tf.px); pb=np.where(R<=1,ps*R+tf.pG*(1-R),tf.px)
    return (b*pb-s*ps).sum(1)
def bau(c,d,tf,n):
    """today: no coordination, no third-party access, no contracted-demand surcharge, simple device rules."""
    q=n.copy(); N=len(n)
    for i in np.flatnonzero(c["evE"][:,d]>0):
        E=c["evE"][i,d]
        for h in [19,20,21,22,23]: x=min(EVP,E); q[i,h]+=x; E-=x
    if "flprof" in c: q+=c["flprof"][:,d]                    # hot water as it was actually metered
    else: fl=c["flE"][:,d]; q[:,19]+=np.minimum(fl,FLP); q[:,20]+=np.clip(fl-FLP,0,None)
    dis=np.zeros(N)
    for i in np.flatnonzero(c["bE"]>0):
        s=0.; E=c["bE"][i]; P=c["bP"][i]
        for h in list(range(6,24))+list(range(6)):
            if q[i,h]<0: x=min(-q[i,h],P,(E-s)/ETA); q[i,h]+=x; s+=ETA*x
            else: x=min(q[i,h],P,s*ETA); q[i,h]-=x; s-=x/ETA; dis[i]+=x
    return (np.clip(q,0,None)*tf.pG-np.clip(-q,0,None)*tf.px).sum(1)+tf.deg*dis,q
