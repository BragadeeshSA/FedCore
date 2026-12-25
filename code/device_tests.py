"""Checks of the step from simulation to field use.
battery : battery model fitted on January-June 2020 and tested on July-December 2020 of the 20 metered StoreNet batteries
faults  : saving that remains if a share of homes is offline (seven-day mean as forecast, devices do not follow the schedule) and if batteries are weaker than planned
summary : needs the stored output of "faults"; also runs node_test.py on all four folds and writes results/device_tests.json, which make_tables.py reads
Usage: python device_tests.py battery | faults | summary"""
import os,sys,pickle,time
os.environ.update(BAT_ETA="0.93",BAT_STANDBY="0.0325",SUPPLY="cap")
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, copy
def battery():
    import fedcore.exp as E
    z=np.load(E.CACHE+"/storenet.npz"); H=np.nan_to_num(z["H"].astype(float)); ok=z["ok"]; soc=np.nan_to_num(z["soc"].astype(float)); ch,di=H[...,1].sum(2),H[...,0].sum(2)
    use=ok[:,:-1]&ok[:,1:]; ds=np.diff(soc[:,:,0],axis=1)/10; c,d=ch[:,:-1],di[:,:-1]; first=np.zeros_like(use); first[:,:182]=True      # stored energy at the start of each day, 10 kWh batteries
    def fit(m): return np.linalg.lstsq(np.c_[np.ones(m.sum()),c[m]],(c-d-ds)[m],rcond=None)[0]
    a,b=fit(use&first); t=use&~first; p=c*(1-b)-a-ds; e=(p-d)[t]; tot=np.array([(p[i][t[i]].sum(),d[i][t[i]].sum()) for i in range(20)])
    g=dict(fit=(a,b),fit_all=tuple(fit(use)),days=int(t.sum()),mean_discharge=d[t].mean(),mae=np.abs(e).mean(),bias=e.mean(),r2=1-(e**2).sum()/((d[t]-d[t].mean())**2).sum(),total=tot.sum(0),home=tot[:,0]/tot[:,1]-1)
    # values used in the paper (one-way efficiency 0.93, standby 32.5 W), without any fit to the second half
    p2=(c-ds)*.93**2-.78+ds*0; q=c*(1-.1351)-.78-ds; e2=(q-d)[t]; g["paper"]=dict(mae=np.abs(e2).mean(),total=q[t].sum()/d[t].sum()-1)
    g["idle"]=float((di[ok]<.1).mean()); hd=H[...,0].max((1,2)); hc=H[...,1].max((1,2)); g["max_hourly"]=(hd.min(),hd.max(),hc.min(),hc.max()); return g
SC=dict(plan=(0,1,1,1),off5=(.05,1,1,1),off10=(.10,1,1,1),off20=(.20,1,1,1),off30=(.30,1,1,1),off50=(.50,1,1,1),aged=(0,.8,.9,.968),low=(.10,.8,.9,.968))   # share offline, capacity, power, one-way efficiency factor (0.93 -> 0.90)
def replay(plan,E,P,eta):
    """a battery follows the planned net charge as far as its own limits allow; what it cannot do becomes a deviation. Returns realised net charge and discharge"""
    s=0.; o=np.zeros(24); dis=0.
    for t in range(24):
        if plan[t]>0: x=min(plan[t],P,(E-s)/eta); s+=eta*x; o[t]=x
        else: x=min(-plan[t],P,s*eta); s-=x/eta; o[t]=-x; dis+=x
    return o,dis
def faults(seed):
    import fedcore.exp as X, fedcore.market as M
    c,P,PV,h,sc,cl=X.forecasts(seed); tf=M.Tariff(ipp=c.get("ipp",1.)); N=c["N"]; D=c.get("days",X.DAYS); rng=np.random.default_rng(seed+11); U=rng.random((len(D),N)); R=np.zeros((len(D),len(SC)+1)); W=[]
    prev=M.solve
    for j,d in enumerate(D):
        n=c["L"][:,d]-c["G"][:,d]; dv=M.day(c,d); full=P["fed"][:,d-365]-PV[:,d-365]; nv=P["naive"][:,d-365]-PV[:,d-365]; ref=M.alone(full,dv,tf,ipp=False,surcharge=False); R[j,-1]=M.alone_real(ref,n-full,tf,False)[0].sum()
        for k,(off,fe,fp,fy) in enumerate(SC.values()):
            o=U[j]<off; nf=np.where(o[:,None],nv,full); z=M.solve(nf,dv,tf,refine=True)
            plan=z["q"]-nf; act=np.zeros((N,24)); dis=z["dis"].copy()            # plan: battery and hot water together
            fl="flE" in c and c["flE"][:,d]>0
            for i in range(N):
                if dv["bE"][i]>0:
                    b=z["bat"][i]; w=plan[i]-b
                    if o[i]: act[i]=-b; dis[i]=0.
                    elif fe<1: r,dis[i]=replay(b,fe*dv["bE"][i],fp*dv["bP"][i],fy*M.ETA); act[i]=r-b
                else: w=plan[i]
                if o[i] and "flprof" in c: act[i]+=c["flprof"][i,d]-w          # hot water runs as it was metered
            dev=n-nf+act; ext=M.realtime(z,dev,tf)[2]; R[j,k]=z["cost"]-tf.deg*(z["dis"]-dis).sum()+ext
    return seed,R
def summary(res):
    S={"StoreNet":(6001,6005),"Ausgrid":(7401,7413),"IIT Bombay":(5401,5421)}; out={}
    for n,(a,b) in S.items():
        r=[x for s,x in res if a<=s<b]; T=np.array([x.sum(0) for x in r]); T=T.sum(0) if n=="StoreNet" else T.sum(0); out[n]={k:100*(1-T[i]/T[-1]) for i,k in enumerate(SC)}
    return out
if __name__=="__main__":
    if sys.argv[1]=="battery":
        for k,v in battery().items(): print(k,v)
    elif sys.argv[1]=="summary":
        import json,node_test,fedcore.exp as X
        j=lambda o:o.tolist() if hasattr(o,"tolist") else ([j(x) for x in o] if isinstance(o,(list,tuple)) else ({k:j(v) for k,v in o.items()} if isinstance(o,dict) else o))
        S=summary(pickle.load(open(X.CACHE+"/faults.pkl","rb"))["res"]); json.dump(j(dict(battery=battery(),saving_percent=S,cases=SC,cases_columns=["share offline","capacity","power","one-way efficiency factor"],nodes=[node_test.operator(k) for k in (1,2,3,4)])),open(X.CACHE+"/device_tests.json","w"),indent=1)
        for n,v in S.items(): print(n,{k:round(x,1) for k,x in v.items()})
    else:
        from multiprocessing import Pool
        import fedcore.exp as X
        t=time.time(); J=list(range(6001,6005))+list(range(7401,7413))+list(range(5401,5421))
        with Pool(2) as p: res=p.map(faults,J,chunksize=1)
        pickle.dump(dict(cases=SC,res=res),open(X.CACHE+"/faults.pkl","wb")); print(round(time.time()-t),"s")
        for n,v in summary(res).items(): print(n,{k:round(x,2) for k,x in v.items()})
