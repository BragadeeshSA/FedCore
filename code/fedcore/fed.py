
"""Batched two-layer perceptron with manual gradients; local, centralised and federated (FedAvg) training in numpy."""
import numpy as np, itertools, math
def features(c):
    L=c["L"]; N,D,_=L.shape; W=c["W"]
    tr=np.zeros((N,D),bool)
    for i in range(N): tr[i,365-c["hist"][i]+8:365]=True
    scale=np.array([L[i,365-c["hist"][i]:365].mean() for i in range(N)]); Y=L/scale[:,None,None]
    X=np.zeros((N,D,126),np.float32); cum=np.cumsum(Y,1)
    X[:,8:,0:24]=Y[:,6:-2]; X[:,8:,24:48]=Y[:,1:-7]; X[:,9:,48:72]=(cum[:,7:-2]-cum[:,:-9])/7; X[:,8,48:72]=X[:,8,:24]
    X[:,:,72:96]=((W["temp_f"]-24)/5)[None]; X[:,:,96:120]=W["irr_f"][None]
    dw=c["dow"]; X[:,:,120]=np.sin(2*np.pi*dw/7); X[:,:,121]=np.cos(2*np.pi*dw/7); X[:,:,122]=c["we"]
    X[:,:,123]=np.sin(2*np.pi*W["doy"]/365); X[:,:,124]=np.cos(2*np.pi*W["doy"]/365); X[:,:,125]=1
    X[:,:,:72]-=1
    return X,Y.astype(np.float32),tr,scale
def init(rng,F=126,Hd=48):
    return [rng.normal(0,1/np.sqrt(F),(F,Hd)).astype(np.float32),np.zeros((1,Hd),np.float32),rng.normal(0,.1/np.sqrt(Hd),(Hd,24)).astype(np.float32),np.zeros((1,24),np.float32),
            np.zeros((126,24),np.float32)]
# prediction = 7-day mean profile + linear skip + MLP correction
def fwd(p,X):
    a=X@p[0]+p[1]; h=np.maximum(a,0); return X[...,48:72]+1+h@p[2]+p[3]+X@p[4],h
def grads(p,X,Y,wd):
    o,h=fwd(p,X); n=X.shape[-2]; e=(o-Y)/(n*24)*2; Xt=np.swapaxes(X,-1,-2)
    g2=np.swapaxes(h,-1,-2)@e; b2=e.sum(-2,keepdims=True); eh=(e@np.swapaxes(p[2],-1,-2))*(h>0)
    g=[Xt@eh,eh.sum(-2,keepdims=True),g2,b2,Xt@e]
    return [gi+wd*pi for gi,pi in zip(g,p)]
def train(p,X,Y,idx,steps,lr,rng,bs=32,wd=1e-3,st=None):
    """p has a leading client axis; idx: list of sample indices per client; Adam."""
    N=len(idx); m,v,k=st if st else ([np.zeros_like(q) for q in p],[np.zeros_like(q) for q in p],0); p=[q.copy() for q in p]
    for s in range(steps):
        J=np.stack([rng.choice(ix,bs) for ix in idx]); xb=X[np.arange(N)[:,None],J]; yb=Y[np.arange(N)[:,None],J]
        g=grads(p,xb,yb,wd); k+=1
        for j in range(5):
            m[j]=.9*m[j]+.1*g[j]; v[j]=.999*v[j]+.001*g[j]**2
            p[j]-=(lr*(m[j]/(1-.9**k))/(np.sqrt(v[j]/(1-.999**k))+1e-8)).astype(np.float32)
    return p,(m,v,k)
def split(tr):
    fit=[];val=[]
    for i in range(len(tr)):
        ix=np.flatnonzero(tr[i]); fit.append(ix[ix%5!=0]); val.append(ix[ix%5==0])   # interleaved validation days
    return fit,val
def vloss(p,X,Y,val):
    o,_=fwd(p,X); e=((o-Y)**2).mean(-1); return np.array([e[i,v].mean() for i,v in enumerate(val)])
def tile(p,N): return [np.repeat(q[None],N,0) for q in p]
def local(X,Y,tr,seed,iters=30,steps=10,lr=1e-3):
    rng=np.random.default_rng(seed); N=len(X); fit,val=split(tr); p=tile(init(rng),N); best=vloss(p,X,Y,val); bp=[q.copy() for q in p]; st=None
    for r in range(iters):
        p,st=train(p,X,Y,fit,steps,lr,rng,st=st); l=vloss(p,X,Y,val); im=l<best; best=np.where(im,l,best)
        for a,b in zip(bp,p): a[im]=b[im]
    return bp
def central(X,Y,tr,seed,steps=1500,lr=1e-3,bs=256):
    rng=np.random.default_rng(seed); fit,val=split(tr); N=len(X)
    ii=np.concatenate([np.full(len(f),i) for i,f in enumerate(fit)]); dd=np.concatenate(fit); XX=X[ii,dd][None]; YY=Y[ii,dd][None]
    p=[q[None] for q in init(rng)]; best=np.inf; st=None
    for r in range(steps//50):
        p,st=train(p,XX,YY,[np.arange(len(ii))],50,lr,rng,bs=bs,st=st); l=vloss([q for q in p],X,Y,val).mean()
        if l<best: best=l; bp=[q.copy() for q in p]
    return [q[0] for q in bp]
def agg(ps,w,how="mean"):
    if how=="median": return [np.median(q,0) for q in ps]
    w=w/w.sum(); return [np.tensordot(w,q,1).astype(np.float32) for q in ps]
def fedavg(X,Y,tr,seed,rounds=40,steps=10,lr=1.5e-3,frac=1.0,bad=None,mode=None,how="mean",clip=None,noise=0.0,clusters=None,freeride=None):
    """bad: clients with corrupted labels; clusters: assignment used for the multi-round cluster Shapley score."""
    rng=np.random.default_rng(seed); N=len(X); fit,val=split(tr); w=np.sqrt([len(f) for f in fit]); g=init(rng); hist=[]; best=np.inf
    Yt=Y
    if bad is not None and mode=="labels": Yt=Y.copy(); Yt[bad]=np.roll(Y[bad],12,-1)*2
    K=0 if clusters is None else clusters.max()+1; score=np.zeros(K)
    for r in range(rounds):
        lr_=lr*(.5*(1+np.cos(np.pi*r/rounds))+.05)
        p,_=train(tile(g,N),X,Yt,fit,steps,lr_,rng); d=[a-b[None] for a,b in zip(p,g)]
        if bad is not None and mode=="sign":
            for q in d: q[bad]*=-4
        if freeride is not None:
            for q in d: q[freeride]=0
        if clip:
            nm=np.sqrt(sum((q.reshape(N,-1)**2).sum(1) for q in d)); f=np.minimum(1,clip/nm).astype(np.float32); d=[q*f.reshape(-1,*[1]*(q.ndim-1)) for q in d]
        if K:
            cd=[np.stack([np.tensordot(w[clusters==k]/w[clusters==k].sum(),q[clusters==k],1) for k in range(K)]) for q in d]; cw=np.array([w[clusters==k].sum() for k in range(K)])
            if r%5==0: score+=shapley_round(g,cd,cw,X,Y,val)
        gn=agg(d,np.ones(N) if clip else w,how)
        if noise: gn=[q+rng.normal(0,noise*clip/N,q.shape).astype(np.float32) for q in gn]
        g=[(a+b).astype(np.float32) for a,b in zip(g,gn)]
        good=np.ones(N,bool)
        if bad is not None: good[bad]=False
        l=vloss([q[None] for q in g],X,Y,val)[good].mean(); hist.append(l)
        if l<best: best=l; bg=[q.copy() for q in g]
    return bg,np.array(hist),score
def shapley_round(g,cd,cw,X,Y,val,ns=6):
    """exact Shapley value over K clusters of the drop in validation loss in this round (2^K aggregates)."""
    K=len(cw); xs=np.concatenate([X[i,v[:ns]] for i,v in enumerate(val)]); ys=np.concatenate([Y[i,v[:ns]] for i,v in enumerate(val)]); U=np.zeros(2**K)
    for S in range(2**K):
        k=[j for j in range(K) if S>>j&1]
        q=g if not k else [(a+np.tensordot(cw[k]/cw[k].sum(),b[k],1)).astype(np.float32) for a,b in zip(g,cd)]
        U[S]=-((fwd(q,xs)[0]-ys)**2).mean()
    out=np.zeros(K); f=[math.factorial(s)*math.factorial(K-s-1)/math.factorial(K) for s in range(K)]
    for S in range(2**K):
        s=bin(S).count("1")
        for j in range(K):
            if not S>>j&1: out[j]+=f[s]*(U[S|1<<j]-U[S])
    return out
def personalise(g,X,Y,tr,seed,iters=6,steps=10,lr=3e-4):
    rng=np.random.default_rng(seed+99); N=len(X); fit,val=split(tr); p=tile(g,N); best=vloss(p,X,Y,val); bp=[q.copy() for q in p]; st=None
    for r in range(iters):
        p,st=train(p,X,Y,fit,steps,lr,rng,st=st); l=vloss(p,X,Y,val); im=l<best; best=np.where(im,l,best)
        for a,b in zip(bp,p): a[im]=b[im]
    return bp
def pv_forecast(c):
    N,D,_=c["G"].shape; H=np.arange(24); s=np.sin(2*np.pi*(H-12)/24); F=c["W"]["irr_f"]; out=np.zeros_like(c["G"])
    for i in np.flatnonzero(c["cap"]>0):
        a=365-c["hist"][i]; x=F[a:365].ravel(); z=(F[a:365]*s).ravel(); y=c["G"][i,a:365].ravel()/c["cap"][i]; k=(x+z)>=0
        A=np.stack([x,z],1); co=np.linalg.solve(A.T@A+1e-3*np.eye(2),A.T@y); out[i]=np.clip(co[0]*F+co[1]*F*s,0,1)*c["cap"][i]
    return out
def predict(p,X,scale,days):
    o,_=fwd(p,X[:,days]); return np.clip(o,0.02,None)*scale[:,None,None]
