
"""All corrected experiments. SUPPLY=cap (group captive) or tp (third party) selects the supplier. Usage: run_experiments.py cap|tp|supplier|game"""
import os,sys,pickle,time
mode=sys.argv[1]; os.environ.update(BAT_ETA="0.93",BAT_STANDBY="0.0325",SUPPLY="tp" if mode=="tp" else "cap")
from multiprocessing import Pool
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, fedcore.exp as E, fedcore.market as M, game
ST,AU,IB,NB=list(range(6001,6005)),list(range(7401,7413)),list(range(5401,5421)),list(range(7501,7507))+[5501]
OPT=[("cap",p,1.,1.,5.8) for p in(4.42,4.92,5.19,5.42,5.92)]+[("tp",p,1.,1.,5.8) for p in(5.32,5.75,6.15,6.5)]+[("cap",4.92,v,1.,5.8) for v in(0.,.25,.5,.75,1.5)]+[("cap",4.92,1.,w,5.8) for w in(0.,.5)]+[("cap",4.92,1.,1.,6.45),("tp",6.15,1.,1.,6.45)]
def strict(net,A,D,tf):
    """Monthly settlement of unused captive energy under KERC Open Access Regulations 2025, reg. 12.e: energy is netted per day and slot (6-9, 9-18, 18-22, 22-6 h); a daily
    slot surplus is banked at 8 % in kind; energy banked in slots 1 and 3 may be drawn in any slot, energy banked in slots 2 and 4 only in slots 2 and 4; the rest lapses at month end.
    Returns the extra cost against the value 0.92 x solar-hour tariff used in dispatch, the energy that lapses, the unused energy and the plant output."""
    sl=[np.r_[6:9],np.r_[9:18],np.r_[18:22],np.r_[22,23,0:6]]; W=np.clip(net,0,None); m=np.asarray(D)//30; val=lap=0.; S0,R0=np.clip(A-W,0,None),np.clip(W-A,0,None)
    for k in np.unique(m):
        bank=np.zeros(4); need=np.zeros(4); worth=np.zeros(4)
        for d in np.where(m==k)[0]:
            for q,h in enumerate(sl):
                b,r=S0[d,h].sum(),R0[d,h].sum(); p=(R0[d,h]*tf.pG[h]).sum()/r if r>0 else 0.; u=min(b,r); val+=u*p; bank[q]+=b-u; need[q]+=r-u; worth[q]+=(r-u)*p
        price=np.divide(worth,need,out=np.zeros(4),where=need>0)
        for src,dst in(((1,3),(1,3)),((0,2),(0,1,2,3))):
            e=.92*sum(bank[q] for q in src)
            for q in sorted(dst,key=lambda q:-price[q]): u=min(e,need[q]); val+=u*price[q]; need[q]-=u; e-=u
            lap+=e/.92
    B=S0.sum(); return tf.pT[0]*B-val,lap,B,A.sum()*len(D)
def supplier(s):
    c,P,PV,h,sc,cl=E.forecasts(s); D=c.get("days",E.DAYS); D=D[::2] if s<7000 else D; out={}
    for kind,p,v,w,base in OPT:
        tf=M.Tariff(kind=kind,pT=p,ipp=c["ipp"]*v,wind=w,base=base); t=np.zeros(7); net=[]
        for d in D:
            n=c["L"][:,d]-c["G"][:,d]; nf=P["fed"][:,d-365]-PV[:,d-365]; dv=M.day(c,d); z=M.solve(nf,dv,tf); Dl=(n-nf).sum(0); ext=M.realtime(z,n-nf,tf)[2]; a=M.alone(nf,dv,tf,ipp=False,surcharge=False); b=M.alone(nf,dv,tf,surcharge=False); x=M.alone_real(a,n-nf,tf,False); y=M.alone_real(b,n-nf,tf,True)
            t+=[z["cost"]+ext,tf.r*np.abs(Dl).sum(),x[0].sum(),x[1].sum(),y[0].sum(),y[1].sum(),z["h"].sum()]; net.append(z["q"].sum(0)+Dl)
        out[(kind,p,v,w,base)]=(*t,*(strict(np.array(net),c["N"]*tf.A,D,tf) if kind=="cap" and v>0 else (0.,0.,0.,1.)))
    return out
def job(a):
    k,x=a; t=time.time(); f=supplier if k=="supplier" else getattr(game,k) if k in("exact","worst") else getattr(E,k); return k,x,f(x),time.time()-t
if __name__=="__main__":
    if mode=="cap": J=[(k,s) for S in(ST,IB,AU) for k in("main","alone4") for s in S]+[(k,s) for S in(ST,AU,IB[:8]) for k in("excess","strategic","shade") for s in S]+[(k,s) for s in NB for k in("main","alone4")]+[("shap_store",(s,int(d),200)) for s in ST for d in E.forecasts(s)[0]["days"][[8,30]]]+[("shap_aus",(s,200)) for s in AU[:8]]+[("shap_real",(s,200)) for s in IB[:8]]
    elif mode=="cap2": J=[(k,s) for S in(ST,AU,IB[:8]) for k in("excess","strategic","shade") for s in S]+[(k,s) for s in NB for k in("main","alone4")]+[("shap_store",(s,int(d),200)) for s in ST for d in E.forecasts(s)[0]["days"][[8,30]]]+[("shap_aus",(s,200)) for s in AU[:8]]+[("shap_real",(s,200)) for s in IB[:8]]
    elif mode=="tp": J=[(k,s) for S in(ST,IB,AU) for k in("main",) for s in S]+[("excess",s) for S in(ST,AU,IB[:8]) for s in S]
    elif mode=="supplier": J=[("supplier",s) for s in ST+AU[:6]+IB[:4]]
    else: J=[("exact",(s,r)) for S,R in((ST,6),(AU,2),(IB[:12],2)) for s in S for r in range(R)]+[("worst",(s,x,120)) for S,R in((ST,10),(AU,5),(IB[:8],5)) for s in S for x in (np.arange(R)+.5)/R]
    out={}; t=time.time()
    with Pool(2) as p:
        for i,(k,x,r,dt) in enumerate(p.imap(job,J)):
            out.setdefault(k,[]).append((x,r))
            if i%8==0: print(i,len(J),k,x,round(dt),round(time.time()-t),flush=True); pickle.dump(out,open(E.CACHE+f"/{mode}.pkl","wb"))
    pickle.dump(out,open(E.CACHE+f"/{mode}.pkl","wb")); print("done",mode,round(time.time()-t))
