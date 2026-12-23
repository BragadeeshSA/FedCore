
import os,sys,pickle,time
from multiprocessing import Pool
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import fedcore.exp as E, numpy as np, fedcore.market as M, fedcore.fed as F, fedcore.sim as S
def robust(s):
    c=S.community(s); X,Y,tr,sc=F.features(c); te=np.arange(365,730); A=c["L"][:,te]; N=100; rng=np.random.default_rng(s); bad=rng.choice(N,20,False); ok=np.ones(N,bool); ok[bad]=False; o={}
    nm=lambda g,m: (np.abs(F.predict(g,X,sc,te)-A)[m].mean()/A[m].mean())
    o["clean_mean"]=nm(F.fedavg(X,Y,tr,s)[0],ok); o["clean_median"]=nm(F.fedavg(X,Y,tr,s,how="median")[0],ok)
    for mode in ("sign","labels"):
        for how in ("mean","median"): o[mode+"_"+how]=nm(F.fedavg(X,Y,tr,s,bad=bad,mode=mode,how=how)[0],ok)
    al=np.ones(N,bool); fit,_=F.split(tr); g0=F.init(np.random.default_rng(s)); p,_=F.train(F.tile(g0,N),X,Y,fit,10,1.5e-3,np.random.default_rng(s)); C=float(np.median(np.sqrt(sum(((a-b[None]).reshape(N,-1)**2).sum(1) for a,b in zip(p,g0)))))
    for z in (0,.5,1,2,4,8): o["dp_%g"%z]=nm(F.fedavg(X,Y,tr,s,clip=C,noise=z)[0],al)
    cl=rng.permutation(np.arange(N)%8); fr=np.flatnonzero(cl==0); co=np.flatnonzero(cl==1)
    g,h,sco=F.fedavg(X,Y,tr,s,clusters=cl,bad=co,mode="labels",freeride=fr); o["scores"]=sco; o["naive"]=np.abs((X[:,te,48:72]+1)*sc[:,None,None]-A)[ok].mean()/A[ok].mean()
    return o
def feeder():
    """residential feeder of the CIGRE European LV benchmark (line data from pandapower), as arrays for a radial sweep"""
    import pandapower.networks as pn, warnings; warnings.filterwarnings("ignore"); net=pn.create_cigre_network_lv(); nm={b:str(net.bus.name[b]).split()[-1] for b in net.bus.index}
    L=[(nm[r.from_bus],nm[r.to_bus],r.length_km*r.r_ohm_per_km,r.length_km*r.x_ohm_per_km,r.max_i_ka) for r in net.line.itertuples() if nm[r.from_bus].startswith("R")]
    t=[r for r in net.trafo.itertuples() if nm[r.lv_bus]=="R1"][0]; W={nm[r.bus]:r.p_mw for r in net.load.itertuples() if nm[r.bus].startswith("R")}
    zb=.4**2/t.sn_mva; r=t.vkr_percent/100*zb; x=np.sqrt((t.vk_percent/100)**2-(t.vkr_percent/100)**2)*zb
    order=["R1"]; par={"R1":("SRC",r,x,t.sn_mva/np.sqrt(3)/.4)}
    while len(par)<len(L)+1:
        for f,to,rr,xx,im in L:
            if f in par and to not in par: par[to]=(f,rr,xx,im); order.append(to)
    return order,par,W,t.sn_mva
def sweep(P,Q,order,par):
    """backward-forward sweep; P,Q: bus -> per-phase-equivalent three-phase kW, kvar arrays over hours. Returns voltages (pu), branch currents (kA), loss (kW), residual"""
    n=len(next(iter(P.values()))); V={b:np.full(n,400+0j) for b in order}; src=np.full(n,400+0j)
    for it in range(60):
        I={b:np.conj((P[b]+1j*Q[b])*1000/V[b])/np.sqrt(3)*1.0 for b in order}      # line current, with V line-to-line
        J={b:I[b].copy() for b in order}
        for b in reversed(order):
            if par[b][0]!="SRC": J[par[b][0]]=J[par[b][0]]+J[b]
        old=V.copy(); V={}
        for b in order:
            f,r,x,_=par[b]; V[b]=(src if f=="SRC" else V[f])-np.sqrt(3)*(r+1j*x)*J[b]
        e=max(np.abs(V[b]-old[b]).max() for b in order)
        if e<1e-9: break
    loss=sum(3*par[b][1]*np.abs(J[b])**2/1000 for b in order); S0=np.sqrt(3)*src*np.conj(J["R1"])/1000
    return np.array([np.abs(V[b])/400 for b in order]),{b:np.abs(J[b])/1000 for b in order},loss,np.abs(S0.real-sum(P.values())-loss).max(),e,np.abs(S0)
def network(s):
    c,P,PV,_,_,_=E.forecasts(s); tf=M.Tariff(); order,par,W,sn=feeder(); W={k:v for k,v in W.items() if k!="R1"}; bn=list(W); w=np.array([W[b] for b in bn]); rng=np.random.default_rng(s); where=rng.choice(len(bn),100,p=w/w.sum()); out=[]
    for d in E.DAYS[1::3]:
        n=c["L"][:,d]-c["G"][:,d]; dv=M.day(c,d); nf=P["fed"][:,d-365]-PV[:,d-365]; dev=n-nf
        q=[M.bau(c,d,tf,n)[1],M.alone(n,dv,tf,ipp=False,surcharge=False)["q"],M.solve(nf,dv,tf)["q"]+dev,M.solve(nf,dv,tf,refine=True)["q"]+dev]
        for k,v in enumerate(q):
            Pb={b:np.zeros(24) for b in order}; Qb={b:np.zeros(24) for b in order}
            for j,b in enumerate(bn): Pb[b]=v[where==j].sum(0); Qb[b]=v[where==j].clip(0).sum(0)*np.tan(np.arccos(.95))
            Vm,I,loss,res,e,S0=sweep(Pb,Qb,order,par); ln=max(I[b].max()/par[b][3] for b in order if b!="R1")
            out.append((s,d,k,Vm.min(),Vm.max(),S0.max()/sn/10,100*ln,loss.sum(),res,e))
    return np.array(out)
def scale(N):
    c=S.community(77,N=N,D=520); tf=M.Tariff(); r=[]
    for d in (420,450,480,510):
        n=c["L"][:,d]-c["G"][:,d]; dv=M.day(c,d); t=time.perf_counter(); z=M.solve(n,dv,tf); t1=time.perf_counter(); M.solve(n,dv,tf,refine=True); t2=time.perf_counter(); r.append((N,t1-t,t2-t1,abs(z["phi"].sum()-z["cost"])/abs(z["cost"])))
    return np.array(r)
def dualrange(s):
    c=S.community(s); tf=M.Tariff(); r=[]
    for d in E.DAYS[::12]:
        n=c["L"][:,d]-c["G"][:,d]; dv=M.day(c,d); z=M.solve(n,dv,tf); a=M.alone(n,dv,tf)["C"]; e=M.egal(n,dv,tf,a,z["cost"],np.abs(n).sum(1)); r.append((np.abs(e["phi"]-z["phi"]).max() if e else np.nan,np.abs(z["phi"]).mean()))
    return np.array(r)
def sizeval(s):
    c,P,PV,_,_,_=E.forecasts(s); rng=np.random.default_rng(s); o=[]; per=rng.permutation(100)
    for N in (5,10,25,50,100):
        for b in range(min(100//N,4)):
            j=np.sort(per[b*N:(b+1)*N])
            for r in (1.,2.):
                tf=M.Tariff(r=r)
                for d in E.DAYS[::4]:
                    n=(c["L"]-c["G"])[j,d]; dv=M.day(c,d,j); row=[]
                    for k in ("perfect","naive","local","fed","central"):
                        nf=n if k=="perfect" else P[k][j,d-365]-PV[j,d-365]; z=M.solve(nf,dv,tf); row.append(z["cost"]+M.realtime(z,n-nf,tf)[2])
                    o.append((s,N,b,r,d,*row))
    return np.array(o)
def job(a): t=time.time(); r=globals()[a[0]](a[1]); return a[0],a[1],r,time.time()-t
if __name__=="__main__":
    out={}
    fn=E.CACHE+"/extra.pkl"
    if os.path.exists(fn): out={k:v for k,v in pickle.load(open(fn,"rb")).items() if k in ("scale","robust")}
    if "scale" not in out:
        for N in (50,100,200,400,800,1600): out.setdefault("scale",[]).append((N,scale(N)))
    J=[("robust",s) for s in range(1,6) if s not in [x for x,_ in out.get("robust",[])]]+[("network",s) for s in range(1,6)]+[("dualrange",s) for s in range(1,6)]+[("sizeval",s) for s in range(1,11)]
    with Pool(2) as p:
        for k,x,r,dt in p.imap_unordered(job,J): out.setdefault(k,[]).append((x,r)); print(k,x,round(dt),flush=True); pickle.dump(out,open(E.CACHE+"/extra.pkl","wb"))
