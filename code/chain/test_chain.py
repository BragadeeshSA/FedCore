
import json,sys,time,os,numpy as np,pickle
os.environ.setdefault("FEDCORE_HOME","."); os.environ.update(BAT_ETA="0.93",BAT_STANDBY="0.0325",SUPPLY="cap")
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.dirname(HERE))
import fedcore.exp as E, fedcore.market as M, fedcore.ausgrid as AG
RULE=sys.argv[1] if len(sys.argv)>1 else "dividend"
from eth_tester import EthereumTester, PyEVMBackend
from web3 import Web3, EthereumTesterProvider
from eth_abi import encode
from eth_account import Account
from eth_keys import keys
B=json.load(open(HERE+"/build.json"))
be=PyEVMBackend(genesis_parameters=PyEVMBackend.generate_genesis_params({"gas_limit":60_000_000})); w3=Web3(EthereumTesterProvider(EthereumTester(be))); op,disc,ipp=w3.eth.accounts[:3]; k=Web3.keccak
def send(f,frm=op):
    tx=f.transact({"from":frm,"gas":55_000_000}); r=w3.eth.get_transaction_receipt(tx); assert r.status==1; return r
def fails(f,frm=op):
    try: f.call({"from":frm,"gas":55_000_000}); return "ACCEPTED"
    except Exception as e:
        a=e.args[0]; h=a if isinstance(a,bytes) else __import__("ast").literal_eval(str(a)[str(a).index("b'"):]) if "b'" in str(a) else b""; return SEL.get(h[:4].hex(),"other: "+str(a)[:80])
def deploy(n,*a):
    r=w3.eth.get_transaction_receipt(w3.eth.contract(abi=B[n]["abi"],bytecode=B[n]["bin"]).constructor(*a).transact({"from":op,"gas":55_000_000})); return w3.eth.contract(address=r.contractAddress,abi=B[n]["abi"]),r.gasUsed
def tree(bills):
    n=1
    while n<len(bills): n*=2
    b=list(bills)+[0]*(n-len(bills)); lv=[[(k(encode(["uint256","uint256","uint256"],[i,max(x,0),max(-x,0)])),max(x,0),max(-x,0)) for i,x in enumerate(b)]]
    while len(lv[-1])>1:
        a=lv[-1]; lv.append([(k(encode(["bytes32","uint256","uint256"]*2,[*a[j],*a[j+1]])),a[j][1]+a[j+1][1],a[j][2]+a[j+1][2]) for j in range(0,len(a),2)])
    return lv
def proof(lv,i):
    s=[];q=[]
    for L in lv[:-1]: x=L[i^1]; s.append(x[0]); q.append([x[1],x[2]]); i>>=1
    return s,q
tf=M.Tariff(); mic=lambda p:[int(round(x*1000)) for x in p]; pG=mic(tf.pG); W=1000
def stree(q):
    n=1
    while n<len(q): n*=2
    lv=[[k(encode(["uint256","int64[24]"],[i,[int(x) for x in q[i]]])) if i<len(q) else b"\0"*32 for i in range(n)]]
    while len(lv[-1])>1: a=lv[-1]; lv.append([k(encode(["bytes32","bytes32"],[a[j],a[j+1]])) for j in range(0,len(a),2)])
    return lv
def sproof(lv,i):
    s=[]
    for L in lv[:-1]: s.append(L[i^1]); i>>=1
    return s
def bill_int(lam,pen,mask,K,F,pool,q,dev,firm,share):
    b=0
    for t in range(24):
        l=lam[t]; b+=l*q[t]; v=dev[t]; lg=mask>>t&1
        if v: b+=v*((l-pen[t]) if lg else (l+pen[t])) if (v<0)==bool(lg) else v*l
    tr=lambda a,c:int(abs(a)//c)*(1 if a>=0 else -1)
    return b+K+tr(F*firm,1000)-pool*share//1000000
rows=[]; att=None; SEL={k(text=x["name"]+"("+",".join(i["type"] for i in x["inputs"])+")").hex().replace("0x","")[:8]:x["name"] for x in B["FedCore"]["abi"] if x["type"]=="error"}
for N in (10,25,50,100,250,500):
    rng=np.random.default_rng(N); d=430; cs=[E.forecasts(s) for s in (7401,7402,7403)]; pick=rng.choice(288,N,replace=N>288); keys_=("L","G","cap","bE","bP","evE","flE","ev","fl","kf")
    c={a:np.concatenate([x[0][a] for x in cs])[pick] for a in keys_}; c.update(N=N,flW=cs[0][0]["flW"],flP=cs[0][0]["flP"]); tf=M.Tariff(ipp=float(np.mean([x[0]["ipp"] for x in cs])))   # real homes, real forecast errors
    n=c["L"][:,d]-c["G"][:,d]; nf=np.concatenate([x[1]["fed"][:,d-365]-x[2][:,d-365] for x in cs])[pick]; dv=M.day(c,d); z=M.solve(nf,dv,tf,refine=True)
    q=np.round(z["q"]*W).astype(int); dev=np.round((n-nf)*W).astype(int); lam=mic(z["lam"]); D=dev.sum(0); mask=int(sum(1<<t for t in range(24) if D[t]<0)); M.realtime(z,n-nf,tf); rhm=[int(round(x*1000)) for x in z["rh"]]
    firm=np.round(c["kf"]*1000).astype(int); K=int(round((z["mu"]@tf.A+tf.fix)*1e6)); F=int(round(z["nu"].sum()*1e6)); share=[1_000_000//N]*N
    pen=[]
    for t in range(24):
        h=dev[:,t]; a_=int(np.abs(h[(h<0)==(D[t]<0)]).sum()); pen.append(rhm[t] if RULE=="dividend" or D[t]==0 else rhm[t]*abs(int(D[t]))//a_)
    pool=0
    for t in range(24):
        h=dev[:,t]; a_=int(np.abs(h[(h<0)==(D[t]<0)]).sum()); pool+=max(0,pen[t]*a_-rhm[t]*abs(int(D[t]))) if D[t]!=0 else 0
    acc=[Account.from_key(k(text=f"m{N}-{i}")) for i in range(N)]; mt=[keys.PrivateKey(k(text=f"meter{N}-{i}")) for i in range(N)]
    bills=[bill_int(lam,pen,mask,K,F,pool,[int(x) for x in q[i]],[int(x) for x in dev[i]],int(firm[i]),share[i]) for i in range(N)]
    SL=stree(q); SR=SL[-1][0]; t0=time.perf_counter(); lv=tree(bills); tt=time.perf_counter()-t0; root,deb,cre=lv[-1][0]
    C,gd=deploy("FedCore",disc,ipp,3600,pG,3890,2000,1000); wal=w3.eth.accounts
    gr=[send(C.functions.register(Web3.to_checksum_address(acc[i].address),mt[i].public_key.to_checksum_address(),int(firm[i]),share[i])).gasUsed for i in range(N)]
    gm=send(C.functions.commitModel(1,k(text="model"))).gasUsed; T=(lam,pen,mask,K,F,pool)
    gc=send(C.functions.commitDay(1,lam,pG,SR)).gasUsed
    fromD=0; toI=int(round((N*tf.pay*tf.A.sum())*1e6)); toD=deb-cre-toI
    if toD<0: fromD=-toD; toD=0
    f=C.functions.settle(1,T,pG,root,deb,cre,toD,toI,fromD); t0=time.perf_counter(); rs=send(f); ts=time.perf_counter()-t0
    dirc,_=deploy("Direct"); gdir=send(dirc.functions.settle(1,[Web3.to_checksum_address(a.address) for a in acc],bills)).gasUsed
    dir2=send(dirc.functions.settle(2,[Web3.to_checksum_address(a.address) for a in acc],bills)).gasUsed
    ch=C.functions
    def chal(i,bl,Lv,qq=None,dd=None,key=None,cc=ch):
        qi=[int(x) for x in (q[i] if qq is None else qq)]; di=[int(x) for x in (dev[i] if dd is None else dd)]
        ei=[a+b for a,b in zip(qi,di)]; h=k(encode(["address","uint256","uint256","uint256","int64[24]"],[C.address,w3.eth.chain_id,1,i,ei])); sg=(key or mt[i]).sign_msg_hash(h); s,qq2=proof(Lv,i)
        return cc.challenge(1,i,bl,s,qq2,T,(qi,ei,sproof(SL,i),sg.v+27,sg.r.to_bytes(32,"big"),sg.s.to_bytes(32,"big")))
    err=max(abs(C.functions.billOf(T,[int(x) for x in q[i]],[int(x) for x in dev[i]],int(firm[i]),share[i]).call()-bills[i]) for i in range(min(N,25)))
    A={}
    if N==100:
        s0,q0=proof(lv,3)
        A["Claim before the challenge window closes"]=fails(ch.claim(1,3,bills[3],s0,q0))
        A["Challenge of a correct bill"]=fails(chal(3,bills[3],lv))
        A["Challenge with an altered meter record"]=fails(chal(3,bills[3],lv,dd=dev[3]*2,key=mt[4]))
        q9=q[3].copy(); q9[4]+=50; A["Challenge with an altered schedule"]=fails(chal(3,bills[3],lv,qq=q9,dd=dev[3]-(q9-q[3])))
        A["Settlement posted by a non-operator"]=fails(f,frm=disc)
        A["Second settlement for the same day"]=fails(f)
        bad=list(lam); bad[12]=9000; A["Price above the tariff cap"]=fails(ch.commitDay(2,bad,pG,SR))
        send(ch.commitDay(3,lam,pG,SR)); A["Bills that do not match supplier payments"]=fails(ch.settle(3,T,pG,root,deb+10**6,cre,toD,toI,fromD))
        l2=list(lam); l2[0]-=100; A["Prices changed after delivery"]=fails(ch.settle(3,(l2,pen,mask,K,F,pool),pG,root,deb,cre,toD,toI,fromD))
        p2=list(pen); p2[5]=9000; A["Penalty rate above the agreed maximum"]=fails(ch.settle(3,(lam,p2,mask,K,F,pool),pG,root,deb,cre,toD,toI,fromD))
        A["Overwriting a registered model hash"]=fails(ch.commitModel(1,k(text="other")))
    # overcharge one member and undercharge another by the same amount: books balance, but a challenge voids the day
    C2=C; b2=list(bills); b2[1]+=5*10**6; b2[2]-=5*10**6; lv2=tree(b2); r2=lv2[-1][0]
    snap=w3.provider.ethereum_tester.take_snapshot()
    C3,_=deploy("FedCore",disc,ipp,3600,pG,3890,2000,1000)
    for i in range(3): send(C3.functions.register(Web3.to_checksum_address(acc[i].address),mt[i].public_key.to_checksum_address(),int(firm[i]),share[i]))
    send(C3.functions.commitDay(1,lam,pG,SR)); dd=r2[1]-r2[2]-toI; send(C3.functions.settle(1,T,pG,r2[0],r2[1],r2[2],max(dd,0),toI,max(-dd,0)))
    qi=[int(x) for x in q[1]]; di=[int(x) for x in dev[1]]; ei=[a+b for a,b in zip(qi,di)]; h=k(encode(["address","uint256","uint256","uint256","int64[24]"],[C3.address,w3.eth.chain_id,1,1,ei])); sg=mt[1].sign_msg_hash(h); s,q2=proof(lv2,1)
    rc=send(C3.functions.challenge(1,1,b2[1],s,q2,T,(qi,ei,sproof(SL,1),sg.v+27,sg.r.to_bytes(32,"big"),sg.s.to_bytes(32,"big")))); 
    if N==100: A["Hidden transfer between two members (books balance)"]=C3.functions.dayOf(1).call()[8]; 
    w3.provider.ethereum_tester.time_travel(w3.eth.get_block("latest").timestamp+4000)
    if N==100: A["Claim on a voided day"]=fails(C3.functions.claim(1,1,b2[1],s,q2))
    if N==100: A["Paying suppliers on a voided day"]=fails(C3.functions.paySuppliers(1,max(dd,0),toI,max(-dd,0)))
    if N==100:                                              # the voided day is settled again, correctly, and closes after the window; three wrong settlements lead to the fallback
        A["Closing a day before three failed settlements"]=fails(C3.functions.closeDay(1)); g2=send(C3.functions.settle(1,T,pG,root,deb,cre,toD,toI,fromD)).gasUsed
        w3.provider.ethereum_tester.time_travel(w3.eth.get_block("latest").timestamp+4000); sx,qx=proof(lv,1); send(C3.functions.claim(1,1,bills[1],sx,qx)); A["Corrected settlement after a voided day"]="claimed, gas %d"%g2
    gps=send(ch.paySuppliers(1,toD,toI,fromD)).gasUsed
    if N==100: A["Paying suppliers twice"]=fails(ch.paySuppliers(1,toD,toI,fromD))
    if N==100:                                              # three wrong settlements of one day, each challenged: a fourth is refused and anyone can close the day
        C4,_=deploy("FedCore",disc,ipp,3600,pG,3890,2000,1000)
        for i in range(3): send(C4.functions.register(Web3.to_checksum_address(acc[i].address),mt[i].public_key.to_checksum_address(),int(firm[i]),share[i]))
        send(C4.functions.commitDay(1,lam,pG,SR)); wrong=C4.functions.settle(1,T,pG,r2[0],r2[1],r2[2],max(dd,0),toI,max(-dd,0)); h=k(encode(["address","uint256","uint256","uint256","int64[24]"],[C4.address,w3.eth.chain_id,1,1,ei])); sg=mt[1].sign_msg_hash(h)
        for _ in range(3): send(wrong); send(C4.functions.challenge(1,1,b2[1],s,q2,T,(qi,ei,sproof(SL,1),sg.v+27,sg.r.to_bytes(32,"big"),sg.s.to_bytes(32,"big"))))
        A["Fourth settlement after three voided ones"]=fails(wrong); send(C4.functions.closeDay(1)); A["Day closed after three voided settlements"]="closed"
    gcl=[]
    for i in range(min(N,20)): s,q3=proof(lv,i); gcl.append(send(ch.claim(1,i,bills[i],s,q3)).gasUsed)
    if N<=20: assert sum(C.functions.balance(Web3.to_checksum_address(a.address)).call() for a in acc)+C.functions.balance(disc).call()+C.functions.balance(ipp).call()==0
    if N==100:
        s,q3=proof(lv,0); A["Claiming the same bill twice"]=fails(ch.claim(1,0,bills[0],s,q3)); s,q3=proof(lv,30); A["Claim with a forged amount"]=fails(ch.claim(1,30,bills[30]-10**7,s,q3)); att=A
    rows.append(dict(N=N,rule=RULE,deploy=gd,register=float(np.mean(gr)),model=gm,commit=gc,settle=rs.gasUsed,pay=gps,claim=float(np.mean(gcl[1:])),challenge=rc.gasUsed,direct_first=gdir,direct_next=dir2,tree_s=tt,settle_s=ts,int_err=err,net=(deb-cre)/1e6,pool=pool/1e6,extcheck=z["cost"]-tf.deg*z["dis"].sum()+M.realtime(z,n-nf,tf)[2]))
    print(rows[-1],flush=True)
print(json.dumps(att,indent=1)); json.dump(dict(rows=rows,attacks=att),open(HERE+f"/chain_{RULE}.json","w"),indent=1)
