
"""Extra forecasting baselines on the same inputs, days and homes as the federated model: centralised network with the same fine-tuning, pooled ridge regression,
pooled gradient boosting, pooled LSTM over the last seven available days, and FedPer (shared first layer, private output layer)."""
import os,sys,pickle,time
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, fedcore.exp as E, fedcore.fed as F, fedcore.ausgrid as A, fedcore.storenet as ST, fedcore.real as R
from sklearn.ensemble import HistGradientBoostingRegressor
torch.set_num_threads(2)
class Got(Exception): pass
def grab(s):
    cap={}; f0,f1=F.fedavg,R.features
    def a(X,Y,tr,seed,**k): raise Got(X,Y,tr,seed)
    def b(L,V,dow,scale=None):
        if "V" not in cap: cap["V"]=V.copy()
        return f1(L,V,dow,scale)
    F.fedavg=a; R.features=b; ST.real.features=b
    try: (A.build(s-7000) if s>=7000 else ST.build(s-6000) if s>=6000 else R.build(s-5000))
    except Got as g: out=g.args
    F.fedavg=f0; R.features=f1; ST.real.features=f1; return (*out,cap.get("V"))
def seqs(Y,V):
    """last seven available days up to two days before the target, scaled"""
    N,D,_=Y.shape; S=np.zeros((N,D,7,24),np.float32)
    for i in range(N):
        av=np.arange(D) if V is None else np.flatnonzero(V[i])
        for d in range(9,D):
            k=np.searchsorted(av,d-2,side="right"); p=av[max(0,k-7):k]
            if len(p): S[i,d,-len(p):]=np.nan_to_num(Y[i,p])
    return S
def run(s):
    t=time.time(); X,Y,tr,seed,V=grab(s); raw=pickle.load(open(f"{E.CACHE}/fc_{s}.pkl","rb")); c,P=raw[0],raw[1]; te=np.arange(365,730); D=c.get("days",E.DAYS); L=c["L"][:,D]; N=len(X)
    sc=np.array([np.median(P["naive"][i][np.abs(X[i,te,48:72]+1)>1e-3]/(X[i,te,48:72]+1)[np.abs(X[i,te,48:72]+1)>1e-3]) for i in range(N)]); out={}; up=lambda o:(np.clip(o,.02,None)*sc[:,None,None]).astype(np.float32)
    fit,val=F.split(tr); I=np.concatenate([np.full(len(f),i) for i,f in enumerate(fit)]); J=np.concatenate(fit); Iv=np.concatenate([np.full(len(f),i) for i,f in enumerate(val)]); Jv=np.concatenate(val)
    out["cft"]=F.predict(F.personalise(F.central(X,Y,tr,seed),X,Y,tr,seed),X,sc,te)
    H=X.astype(float); G=H[I,J].T@H[I,J]; b=H[I,J].T@Y[I,J].astype(float); best=(9e9,)
    for a in (1,10,100,1e3,1e4,1e5):
        w=np.linalg.solve(G+a*np.eye(126),b); e=((H[Iv,Jv]@w-Y[Iv,Jv])**2).mean()
        if e<best[0]: best=(e,w)
    out["ridge"]=up(H[:,te]@best[1])
    def tab(i,j):
        x=X[i,j]; d2,d7,m=x[:,:24],x[:,24:48],x[:,48:72]; h=np.tile(np.arange(24),(len(x),1)); wk=x[:,120:123]; f=[d2,d7,m,np.roll(m,1,1),np.roll(m,-1,1),np.roll(d2,1,1),h,np.repeat(m.mean(1)[:,None],24,1),np.repeat(d2.mean(1)[:,None],24,1),np.repeat(d2.max(1)[:,None],24,1)]+[np.repeat(wk[:,[k]],24,1) for k in range(3)]
        return np.stack(f,-1).reshape(-1,13)
    g=HistGradientBoostingRegressor(max_iter=300,learning_rate=.06,max_leaf_nodes=31,min_samples_leaf=100,l2_regularization=1.,early_stopping=True,validation_fraction=.15,random_state=0).fit(tab(I,J),(Y[I,J]-1-X[I,J,48:72]).ravel())
    ii,jj=np.repeat(np.arange(N),len(te)),np.tile(te,N); out["gbm"]=up((g.predict(tab(ii,jj)).reshape(-1,24)+X[ii,jj,48:72]+1).reshape(N,len(te),24))
    # LSTM
    S=seqs(Y,V); torch.manual_seed(seed); rng=np.random.default_rng(seed); wk=X[:,:,120:123]
    class Net(torch.nn.Module):
        def __init__(q): super().__init__(); q.l=torch.nn.LSTM(24,64,batch_first=True); q.d=torch.nn.Dropout(.2); q.o=torch.nn.Linear(67,24); torch.nn.init.zeros_(q.o.weight); torch.nn.init.zeros_(q.o.bias)
        def forward(q,z,k): h=q.l(z-1)[0][:,-1]; return z.mean(1)+q.o(torch.cat([q.d(h),k],1))
    T=lambda i,j:(torch.from_numpy(S[i,j]),torch.from_numpy(wk[i,j])); net=Net(); op=torch.optim.Adam(net.parameters(),2e-3,weight_decay=1e-4); bl,bw,bad=9e9,None,0
    for ep in range(60):
        net.train(); o=rng.permutation(len(I))
        for q in range(0,len(o),256):
            u=o[q:q+256]; loss=((net(*T(I[u],J[u]))-torch.from_numpy(Y[I[u],J[u]]))**2).mean(); op.zero_grad(); loss.backward(); op.step()
        net.eval()
        with torch.no_grad(): l=float(((net(*T(Iv,Jv))-torch.from_numpy(Y[Iv,Jv]))**2).mean())
        if l<bl-1e-5: bl,bad,bw=l,0,{k:v.clone() for k,v in net.state_dict().items()}
        else: bad+=1
        if bad>=6: break
    net.load_state_dict(bw); net.eval()
    with torch.no_grad(): out["lstm"]=up(net(*T(ii,jj)).numpy().reshape(N,len(te),24))
    # FedPer: first layer and linear skip shared, output layer private; 40 rounds of 10 local steps as for the federated model
    p0=F.init(np.random.default_rng(seed)); PZ=[torch.nn.Parameter(torch.from_numpy(np.repeat(np.asarray(a,np.float32)[None],N,0).copy())) for a in p0]; XT,YT=torch.from_numpy(X),torch.from_numpy(Y); w=torch.tensor(np.sqrt([len(f) for f in fit]),dtype=torch.float32); w=w/w.sum(); shapes=[tuple(a.shape) for a in p0]
    priv=[2,3]                                             # output layer and its bias
    op=torch.optim.Adam(PZ,1.5e-3,weight_decay=0.); bl=np.full(N,9e9); bw=None
    def vl():
        with torch.no_grad(): return np.array([float(((FW([q[[i]] for q in PZ],XT[i,v][None])-YT[i,v][None])**2).mean()) for i,v in enumerate(val)])
    for rd in range(40):
        for st in range(10):
            idx=np.stack([rng.choice(f,32) for f in fit]); a=np.arange(N)[:,None]; loss=((FW(PZ,XT[a,idx])-YT[a,idx])**2).mean((1,2)).sum(); op.zero_grad(); loss.backward(); op.step()
        with torch.no_grad():
            for k,q in enumerate(PZ):
                if k not in priv: q.copy_((q*w.view(-1,*[1]*(q.ndim-1))).sum(0,keepdim=True).expand_as(q))
        l=vl(); im=l<bl; bl=np.where(im,l,bl); cur=[q.detach().clone() for q in PZ]
        if bw is None: bw=cur
        else:
            for x_,y_ in zip(bw,cur): x_[im]=y_[im]
    with torch.no_grad(): out["fedper"]=up(FW(bw,XT[:,te]).numpy())
    pickle.dump(out,open(f"{E.CACHE}/fcx_{s}.pkl","wb")); m={**{k:P[k] for k in("naive","local","central","fed")},**out}; er={k:(100*np.abs(q[:,D-365]-L).mean()/L.mean(),100*np.abs((q[:,D-365]-L).sum(0)).mean()/L.sum(0).mean()) for k,q in m.items()}
    print(s,round(time.time()-t),"s",{k:tuple(round(float(z),1) for z in v) for k,v in er.items()},"private",[shapes[k] for k in priv],flush=True)
def FW(p,x):
    """same network as fedcore.fed.fwd, batched over homes"""
    h=torch.relu(x@p[0]+p[1]); return x[...,48:72]+1+h@p[2]+p[3]+x@p[4]
if __name__=="__main__":
    for s in [int(a) for a in sys.argv[1:]]: run(s)
