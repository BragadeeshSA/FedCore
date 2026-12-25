"""One operating system process for each StoreNet home and one for the operator, joined by TCP sockets on one computer.
A home process reads only its own meter data. It sends model updates, a validation loss, a forecast and meter readings; it receives the global model, a schedule and a charge.
The same homes are also run in one program (the simulator's functions, same random draws), and the forecasts, schedules and charges are compared.
This is a test of the software, not of devices. Usage: python node_test.py [fold 1-4]"""
import os,sys,time,socket,struct,subprocess,pickle,resource
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
os.environ.update(BAT_ETA="0.93",BAT_STANDBY="0.0325",SUPPLY="cap"); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from fedcore import fed as F
ROUNDS,STEPS,LR,SB=40,10,1.5e-3,.0325; SH=[(126,48),(1,48),(48,24),(1,24),(126,24)]; NP=sum(a*b for a,b in SH)
flat=lambda p:np.concatenate([q.ravel() for q in p]).astype(np.float32)
def unflat(v):
    o=[];k=0
    for a,b in SH: o.append(v[k:k+a*b].reshape(a,b).copy()); k+=a*b
    return o
def send(s,a,t):                       # 4-byte length, then raw numbers
    b=np.ascontiguousarray(a,t).tobytes(); s.sendall(struct.pack("<I",len(b))+b); return len(b)+4
def recv(s,t):
    def get(n):
        b=b""
        while len(b)<n:
            x=s.recv(n-len(b)); assert x; b+=x
        return b
    return np.frombuffer(get(struct.unpack("<I",get(4))[0]),t)
def rate(r): return LR*(.5*(1+np.cos(np.pi*r/ROUNDS))+.05)
def setup(fold,i):
    """data of one home only"""
    from fedcore import storenet as S,real
    z=np.load(os.environ.get("FEDCORE_HOME",".")+"/results/storenet.npz"); H=np.nan_to_num(z["H"][i:i+1]).astype(float); ok=z["ok"][i:i+1]; c0=int((np.datetime64(S.CUTS[fold-1])-np.datetime64("2020-01-01"))/np.timedelta64(1,"D")); off=365-c0
    L=np.zeros((1,730,24)); V=np.zeros((1,730),bool); L[:,off:off+366]=H[...,3]; V[:,off:off+366]=ok; d0=np.datetime64(S.CUTS[fold-1])-365; dow=((d0.astype("datetime64[D]").astype(int)+3)%7+np.arange(730))%7
    X,Y,good,SC=real.features(L,V,dow); tr=good.copy(); tr[:,365:]=False; return X,Y,tr,SC[:,0]
def home(i,port,fold):
    s=socket.create_connection(("127.0.0.1",port)); s.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1); send(s,[i],"i4")
    X,Y,tr,sc=setup(fold,i); fit,val=F.split(tr); send(s,[len(fit[0])],"i4"); rng=np.random.default_rng([fold,i]); cpu=0.
    for r in range(ROUNDS):
        g=unflat(recv(s,"f4")); t=time.process_time(); p,_=F.train(F.tile(g,1),X,Y,fit,STEPS,rate(r),rng); u=flat([a[0]-b for a,b in zip(p,g)]); cpu+=time.process_time()-t; send(s,u,"f4")
        send(s,F.vloss([q[None] for q in unflat(recv(s,"f4"))],X,Y,val),"f8")
    g=unflat(recv(s,"f4")); t=time.process_time(); p=F.personalise(g,X,Y,tr,1000*fold+i); tp=time.process_time()-t
    days=recv(s,"i4"); own=recv(s,"f8").reshape(3,-1,24)       # own meter readings and solar forecast for the test days
    t=time.process_time(); f=F.predict(p,X,sc,days)[0]+SB-own[2]; tf=(time.process_time()-t)/len(days)
    for j in range(len(days)):
        send(s,f[j],"f4"); q=recv(s,"f4").astype(float)        # schedule: planned net draw from the grid
        send(s,own[0,j]+SB-own[1,j]+(q-f[j].astype(np.float32)),"f4"); recv(s,"f8")    # reading at the meter if the battery follows the schedule; then the charge
    send(s,[cpu,tp,tf,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024],"f8")
def bill(f,meter,z,tf,M):
    pay,_,ext=M.realtime(z,meter-z["q"],tf,mode="prop"); return z["phi"]+pay
def operator(fold):
    import fedcore.exp as E,fedcore.market as M
    c,P,PV,*_=E.forecasts(6000+fold); N=20; days=np.asarray(c["days"]); tar=M.Tariff(ipp=c["ipp"])
    srv=socket.create_server(("127.0.0.1",0)); port=srv.getsockname()[1]; pr=[subprocess.Popen([sys.executable,"-W","ignore",os.path.abspath(__file__),"home",str(i),str(port),str(fold)]) for i in range(N)]
    S=[None]*N
    for _ in range(N): s,_a=srv.accept(); s.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1); S[int(recv(s,"i4")[0])]=s
    n=np.array([recv(s,"i4")[0] for s in S]); w=np.sqrt(n); w=w/w.sum(); g=flat(F.init(np.random.default_rng(fold))); best=np.inf; up=dn=0; t0=time.time()
    for r in range(ROUNDS):
        for s in S: b=send(s,g,"f4")
        U=np.stack([recv(s,"f4") for s in S]); g=(g+np.tensordot(w,U,1).astype(np.float32)).astype(np.float32); v=[]
        for s in S: send(s,g,"f4")
        l=np.mean([recv(s,"f8")[0] for s in S]); up+=U[0].nbytes+4+12; dn+=2*b
        if l<best: best=l; bg=g.copy()
    ttrain=time.time()-t0; L0=c["L"]-SB                         # E.forecasts has already added the standby use
    for i,s in enumerate(S): dn+=send(s,bg,"f4"); send(s,days,"i4"); send(s,np.stack([L0[i,days],c["G"][i,days],PV[i,days-365]]),"f8")
    Fc=[];Q=[];Bi=[];ts=[];tb=[]
    for d in days:
        f=np.stack([recv(s,"f4") for s in S]).astype(float); t=time.time(); z=M.solve(f,M.day(c,d),tar,refine=True); ts.append(time.time()-t)
        for i,s in enumerate(S): send(s,z["q"][i],"f4")
        m=np.stack([recv(s,"f4") for s in S]).astype(float); t=time.time(); b=bill(f,m,z,tar,M); tb.append(time.time()-t)
        for i,s in enumerate(S): send(s,[b[i]],"f8")
        Fc.append(f);Q.append(z["q"]);Bi.append(b)
    st=np.stack([recv(s,"f8") for s in S]); [p.wait() for p in pr]
    # the same homes in one program
    class Gens:
        def __init__(s): s.g=[np.random.default_rng([fold,i]) for i in range(N)]; s.k=0
        def choice(s,ix,bs): s.k+=1; return s.g[(s.k-1)%N].choice(ix,bs)
    D=[setup(fold,i) for i in range(N)]; X,Y,tr=[np.concatenate([q[k] for q in D]) for k in range(3)]; sc=np.concatenate([q[3] for q in D]); fit,val=F.split(tr); rg=Gens(); g2=F.init(np.random.default_rng(fold)); be=np.inf
    for r in range(ROUNDS):
        p,_=F.train(F.tile(g2,N),X,Y,fit,STEPS,rate(r),rg); g2=[(a+np.tensordot(w,q-a[None],1).astype(np.float32)).astype(np.float32) for a,q in zip(g2,p)]; l=F.vloss([q[None] for q in g2],X,Y,val).mean()
        if l<be: be=l; bg2=[q.copy() for q in g2]
    f2=np.concatenate([F.predict(F.personalise(bg2,X[i:i+1],Y[i:i+1],tr[i:i+1],1000*fold+i),X[i:i+1],sc[i:i+1],days) for i in range(N)])+SB-PV[:,days-365]
    Fc=np.stack(Fc,1); Q=np.stack(Q,1); Bi=np.stack(Bi,1); B2=[]; Q2=[]; cost=[0,0,0]
    real_=c["L"][:,days]-c["G"][:,days]
    for j,d in enumerate(days):
        z=M.solve(f2[:,j],M.day(c,d),tar,refine=True); Q2.append(z["q"]); B2.append(bill(f2[:,j],real_[:,j]+z["q"]-f2[:,j],z,tar,M))
        z0=M.solve(P["fed"][:,d-365]-PV[:,d-365],M.day(c,d),tar,refine=True); cost[2]+=z0["cost"]+M.realtime(z0,real_[:,j]-P["fed"][:,d-365]+PV[:,d-365],tar)[2]
    Q2=np.stack(Q2,1); B2=np.stack(B2,1); act=c["L"][:,days]; w_=lambda f:np.abs(f+PV[:,days-365]-act).sum()/act.sum()
    return dict(fold=fold,days=len(days),params=NP,update_bytes=4*NP+4,up_MB=up/1e6,down_MB=dn/1e6,daily_bytes=dict(forecast=100,schedule=100,meter=100,charge=12),train_wall_s=ttrain,
        home_cpu_train_s=(st[:,0].mean(),st[:,0].max()),home_cpu_personalise_s=(st[:,1].mean(),st[:,1].max()),home_forecast_ms=1e3*st[:,2].max(),home_memory_MB=st[:,3].max(),dispatch_s=(np.mean(ts),np.max(ts)),bill_ms=1e3*np.max(tb),
        max_forecast_gap_kWh=np.abs(Fc-f2).max(),max_schedule_gap_kWh=np.abs(Q-Q2).max(),max_charge_gap_INR=np.abs(Bi-B2).max(),max_total_gap_INR=np.abs(Bi.sum(0)-B2.sum(0)).max(),charges=(Bi.sum(),B2.sum(),cost[2]),wape=(w_(Fc),w_(f2),w_(P["fed"][:,days-365]+SB*0-PV[:,days-365])))
if __name__=="__main__":
    if sys.argv[1]=="home": home(int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
    else:
        for k,v in operator(int(sys.argv[1])).items(): print(k,v)
