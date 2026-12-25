"""Writes ../paper/numbers.tex and all result tables from the saved experiment files, so that no result is typed by hand."""
import os,pickle,json,numpy as np
from scipy import stats
import rule_outcomes as AR
C=AR.C; o=AR.o; mm=AR.mm; fr=AR.fr; x_=pickle.load(open(C+"/ausgrid_tests.pkl","rb")); RT=AR.table(); V={}; rg=np.random.default_rng(1)
ch={k:{r["N"]:r for r in json.load(open(f"chain/chain_{k}.json"))["rows"]} for k in("dividend","proportional")}
SS=dict(S=("StoreNet",range(6001,6005),20,7),A=("Ausgrid",range(7401,7413),96,1),I=("IITB",range(5401,5421),24,7)); a4=AR.a4; XB=range(5401,5409); GM=pickle.load(open(C+"/game.pkl","rb")); SP=dict(pickle.load(open(C+"/supplier.pkl","rb"))["supplier"]); TP=pickle.load(open(C+"/tp.pkl","rb"))
neg=lambda s:s.replace("-","$-$") if s.startswith("-") else s
def f(v,d=1): return neg(f"{round(float(v),d)+0.:.{d}f}")
def h(x): return stats.t.ppf(.975,len(x)-1)*np.std(x,ddof=1)/len(x)**.5
def pm(x,d=1): return f"{f(np.mean(x),d)} $\\pm$ {h(x):.{d}f}"
def boot(num,den,b,fun=lambda a,b:100*(1-a/b),n=4000):
    k=int(np.ceil(len(num)/b)); I=(rg.integers(0,len(num)-b+1,(n,k))[:,:,None]+np.arange(b)).reshape(n,-1)[:,:len(num)]; return fun(num.sum(),den.sum()),*np.percentile(fun(num[I].sum(1),den[I].sum(1)),[2.5,97.5])
br=lambda t,d=1:f"{f(t[0],d)} [{f(t[1],d)}, {f(t[2],d)}]"
def ser(K,k,j):
    n,S,N,b=SS[K]; g=lambda s:(fr[s][:,0].sum(1) if j==0 else fr[s][:,1,0]) if k=="alone" else mm[s]["op"][k][:,j]
    return np.concatenate([g(s) for s in S]) if K=="S" else np.mean([g(s) for s in S],0)
V["Homes"]=str(20+289+24); FN=["naive","local","central","cft","fed","fedper","ridge","gbm","lstm"]
for K,(n,S,N,b) in SS.items():
    for nm,k in(("save","coord_fed"),): t=boot(ser(K,k,0),ser(K,"alone",0),b); V[nm+K]=br(t); V[nm+K+"short"]=f(t[0],0 if nm=="save" else 1)
    t=boot(ser(K,"coord_fed",1),ser(K,"alone",1),b); V["pk"+K]=br((-t[0],-t[2],-t[1]),0); V["pk"+K+"short"]=f(t[0],0); V["sc"+K]=f(100*(ser(K,"bau",0).sum()/ser(K,"coord_fed",0).sum()-1),0)
    for nm,k in(("Fed","coord_fed"),("Alone","alone"),("Self","bau"),("NoPk","nopeak")): V["kw"+nm+K]=f(ser(K,k,1).mean(),0)
    V["co"+K]=f(100*(1-ser(K,"coord_fed",6).sum()/ser(K,"retail",6).sum()),0); V["coN"+K]=f(100*(1-ser(K,"noipp",6).sum()/ser(K,"retail",6).sum()),0)
    for nm,k in(("yN","naive"),):
        d=(ser(K,"coord_"+k,0)-ser(K,"coord_fed",0))/N*365; V[nm+K]=br(boot(d,np.ones(len(d)),b,lambda a,b:a/b),0)
    d=(ser(K,"coord_fed",0)-ser(K,"coord_perfect",0))/N*365; V["yP"+K]=f(d.mean(),0)
    X=np.concatenate([a for s,a in o["excess"] if s in S]); m=X[:,2]>1; S_=[s for s in S if s in set(X[:,0])]; vv=lambda j:np.mean([100*(X[m&(X[:,0]==s),j]>1e-4).mean() for s in S_]);
    for q,ty in(("n",0),("t",1),("r",2)): V[q+"m"+K]=f(100*(X[m&(X[:,13]==ty),5]>1e-4).mean(),0); V[q+"d"+K]=f(100*(X[m&(X[:,13]==ty),6]>1e-4).mean(),0)
    V["vF"+K]=f(vv(4),0); V["vM"+K]=f(vv(5),0); V["vD"+K]=f(vv(6),0)
    ref=np.maximum(abs(X[:,3]),50*N/100); V["xM"+K]=f((100*X[m,5]/ref[m]).max(),0); V["xD"+K]=f((100*X[m,6]/ref[m]).max(),0)
    R=[r for a,r in o[{"S":"shap_store","A":"shap_aus","I":"shap_real"}[K]]]
    for q,k in(("F","phi"),("M","mmr"),("D","sdr")): V["sh"+q+K]=f(np.mean([100*np.abs(r[k]-r["X"].mean(0)).sum()/(r["a"].sum()-r["cost"]) for r in R]),0)
    r=RT[n]; T0,T1,TB=0,1.,.75
    for q,t in(("d",0),("b",.75),("p",1.)): V["lose"+q+K]=f(r["worse"][t]); V["minv"+q+K]=f(r["min"][t],2); V["grp"+q+K]=f(r["viol"][t]); V["gmx"+q+K]=f(r["vmax"][t])
    V["pool"+K]=f(r["pool%"]); V["net"+K]=f(r["net%"]); V["grps"+K]=f(r["grpS"]); V["tr"+K]=f(r["transfer%"]); V["sdd"+K]=f(r["sd"][0]); V["sdp"+K]=f(r["sd"][1])
    V["lied"+K]=f(r["mean_div"],2); V["liep"+K]=f(r["mean_prop"],2); V["lies"+K]=f(r["mean_single_price"],2); V["ratio"+K]=f(r["ratio"])
    for q,k in(("d","div"),("p","prop"),("s","single_price"),("m","mmr"),("r","sdr")): V["best"+q+K]=f(r["best_"+k],2); V["hn"+q+K]=str(r["helps_"+k][0]); V["hs"+q+K]=f(100*r["helps_"+k][1],0)
    V["nlie"+K]=str(r["n"])
    q=np.concatenate([a for s,a in x_["accuracy"] if s in S]); G={}
    for z in q: G.setdefault((z[0],z[2]),[]).append(z[3:])
    g=np.array([np.mean(v,0) for v in G.values()]).mean(0); V["acd"+K]=f(g[0]); V["acp"+K]=f(g[1]); V["acc"+K]=f(g[3]); V["acrd"+K]=f(g[0]/g[3]); V["acrp"+K]=f(g[1]/g[3])
    fc={k:np.mean([mm[s]["fc"][k][0] for s in S])*100 for k in mm[S[0]]["fc"]}; cc={k:np.mean([mm[s]["fc"][k][2] for s in S])*100 for k in fc}
    FC=globals().setdefault("FC",{}); FC[K]=(fc,cc,{k:100*(1-ser(K,"coord_"+k,0).sum()/ser(K,"alone",0).sum()) for k in FN}); V["rg"+K]=f(max(fc[k] for k in FN)-min(fc[k] for k in FN)); V["rs"+K]=f(max(FC[K][2].values())-min(FC[K][2].values()))
    V["ncoal"+K]=f"{int(m.sum()):,}".replace(",","\\,")
S=SS["A"][1]; V["overcol"]=pm([100*mm[s]["raw"][:,0].sum()/mm[s]["raw"][:,2].sum() for s in S])
# solar homes with and without battery, Ausgrid
for q,k in(("F","core"),("P","prop"),("M","mmr"),("D","sdr")):
    sv=[(fr[s][:,0]-mm[s]["bills"][k]).mean(0) for s in S]; V["bat"+q]=f(np.mean([v[mm[s]["bE"]>0].mean() for v,s in zip(sv,S)])); V["nob"+q]=f(np.mean([v[mm[s]["bE"]==0].mean() for v,s in zip(sv,S)]))
v=np.concatenate([r for _,r in x_["size"]]); 
for N,q in((6,"six"),(12,"twelve"),(96,"big")): u=v[v[:,1]==N]; V["q"+q]=f(u[:,9].sum()/u[:,10].sum(),2)
for N,q in((5,"A"),(80,"B")):
    R=[r for (n,s,p),r in x_["shapn"] if n==N]
    for w,k in(("F","phi"),("M","mmr"),("D","sdr")): V["sz"+w+q]=pm([100*np.abs(r[k]-r["X"].mean(0)).sum()/(r["a"].sum()-r["cost"]) for r in R],0)
nw=np.concatenate([r for _,r in x_["network"]])
for k,q in enumerate(("Self","Alone","Fed")): u=nw[nw[:,2]==k]; V["vlo"+q]=f(u[:,3].min(),3); V["vhi"+q]=f(u[:,4].max(),3); V["tr"+q]=f(u[:,5].max(),0); V["loss"+q]=f(u[:,7].mean())
sc={n:r.mean(0) for n,r in x_["scale"]}; V["tH"]=f(1000*sc[96][1],0); V["tK"]=f(sc[1536][1],2); V["tKr"]=f(sc[1536][2])
H={k:np.mean([[r2 for r2 in [0]]]) for k in()}
import collections
def homes(k,S):
    a=collections.defaultdict(list)
    for s in S:
        c=pickle.load(open(f"{C}/fc_{s}.pkl","rb"))[0]; ids=c.get("home",np.arange(c["N"]))
        for i,e in zip(ids,mm[s]["fc"][k][3]): a[int(i)].append(e)
    return np.array([np.mean(a[i]) for i in sorted(a)])
for K,(n,S,N,b) in SS.items():
    F_=homes("fed",S)
    for k,q in(("naive","N"),("local","L")): g=homes(k,S); V["win"+q+K]=f"{(F_<g).sum()} of {len(g)}"; p=stats.wilcoxon(F_,g).pvalue; V["pv"+q+K]="<0.001" if p<.001 else f"={p:.3f}" if p<.01 else f"={p:.2f}"
a=collections.defaultdict(list)
for s in SS["A"][1]:
    c=pickle.load(open(f"{C}/fc_{s}.pkl","rb"))[0]["new"]
    for i,p,q in zip(c["home"],c["fed"],c["naive"]): a[int(i)].append((p,q))
u=np.array([np.mean(z,0) for z in a.values()]); V["newwin"]=f"{(u[:,0]<u[:,1]).sum()} of {len(u)}"; c_=[pickle.load(open(f"{C}/fc_{s}.pkl","rb"))[0]["new"] for s in SS["A"][1]]; V["newF"]=f(100*np.mean([c["fed_all"] for c in c_])); V["newN"]=f(100*np.mean([c["naive_all"] for c in c_]))
if "robust" in x_:
    rb=[r for _,r in x_["robust"]]; g=lambda k:pm([100*r[k] for r in rb])
    for k,q in(("clean_mean","clA"),("clean_median","clB"),("sign_mean","sgmA"),("sign_median","sgmB"),("labels_mean","lbA"),("labels_median","lbB"),("naive","rbN"),("dp_1","dpA"),("dp_2","dpB"),("dp_4","dpC")): V[q]=g(k)
    p=np.array([np.clip(r["scores"],0,None)/np.clip(r["scores"],0,None).sum() for r in rb]); V["payFree"]=f(100*p[:,0].mean(),0); V["payBad"]=f(100*p[:,1].max(),0); V["payOth"]=f(100*p[:,2:].mean(),0)
    eps=lambda z:40/(2*z*z)+np.sqrt(2*40*np.log(1000))/z
    for z,q in((1,"A"),(2,"B"),(4,"C")): V["eps"+q]=f(eps(z),0)
SN=collections.defaultdict(list)
for a_,r in x_.get("sens",[]): SN[a_[0]].append(r[2])
sv=lambda k:np.mean([100*(1-z[:,0].sum()/z[:,1].sum()) for z in SN[k]])
V["pxA"]=f(sv(("px",2.34))); V["pxB"]=f(sv(("px",3.89)))
P=collections.defaultdict(list)
for a_,r in x_.get("penalty",[]): P[a_[0]].append(r)
PN={}
for a_,r in x_["penalty"]: PN.setdefault((a_[0],"S" if a_[1]<7000 and a_[1]>6000 else "A" if a_[1]>7000 else "I"),[]).append(r[2])
for r,q in((0.,"Z"),(.5,"H"),(1.,"B"),(2.,"C")):
    V["rs"+q]=f(np.mean(PN[(r,"A")]))
    for K in "SI": V["rs"+q+K]=f(np.mean(PN[(r,K)]))
k_=lambda v:f"{v/1000:.0f}"; c=ch["dividend"][100]; V.update(gC=k_(c["commit"]),gS=k_(c["settle"]),gP=k_(c["pay"]),gD=k_(c["commit"]+c["settle"]+c["pay"]),gSp=k_(ch["proportional"][100]["settle"]),gDir=f(c["direct_next"]/1e6,2),gDirB=f(ch["dividend"][500]["direct_next"]/1e6),gClA=k_(ch["dividend"][10]["claim"]),gClB=k_(ch["dividend"][500]["claim"]),gCh=k_(c["challenge"]),gap=f(max(abs(r["net"]-r["extcheck"]) for q in ch.values() for n,r in q.items() if n<=100),2),gapB=f(max(abs(r["net"]-r["extcheck"]) for q in ch.values() for r in q.values()),1))
w=lambda n:"".join(z for z in n if z.isalpha())
# ---- corrected comparisons
import strict_banking as RS
row={}
for K,(n,S,N,b) in SS.items():
    A=np.sum([a4[s][0].sum((0,1)) for s in S],0); fd=ser(K,"coord_fed",0); mult=len(S) if K!="S" else 1; tot=sum(mm[s]["op"]["coord_fed"][:,0].sum() for s in S); aD=sum(mm[s]["settle"]["fed"][:,3].sum() for s in S); R=A[0]; p=lambda x:100*(1-x/R)
    row[K]=dict(ret=(0.,p(A[1])),own=(p(A[2]),p(A[3])),fed=(p(tot-aD),p(tot))); V["own"+K]=f(p(A[2])); V["fz"+K]=f(p(tot-aD)); V["coo"+K]=f(p(tot-aD)-p(A[2])); V["cop"+K]=f(p(tot)-p(A[3])); V["wor"+K]=f(p(tot)-p(A[2]))
    ex=[RS.strict(mm[s]["net"],mm[s]["A"],s) for s in S]; V["str"+K]=f(p(tot+sum(e[0] for e in ex))); V["lap"+K]=f(100*sum(e[1] for e in ex)/sum(e[3] for e in ex)); V["usd"+K]=f(100*(1-sum(e[2] for e in ex)/sum(e[3] for e in ex)),0)
    V["rh"+K]=f(sum((mm[s]["rh"]*abs(mm[s]["D"])).sum() for s in S)/aD,2)
    nb=[s for s in ([7501,7502,7503,7504,7505,7506] if K=="A" else [5501] if K=="I" else [])]
    if nb: V["nob"+K]=f(100*(1-sum(mm[s]["op"]["coord_fed"][:,0].sum() for s in nb)/sum(a4[s][0][:,:,0].sum() for s in nb)))
    z=[p(sum(dict(TP["main"])[s]["op"]["coord_fed"][:,0].sum() for s in S))]; V["tp"+K]=f(z[0]); row[K]["tp"]=z[0]
    Y=np.concatenate([r for s,r in o["shade"] if s in S]); q=Y[Y[:,3]==1]; V["shd"+K]=f(q[:,4].mean(),2); V["shp"+K]=f(q[:,5].mean(),2); V["shs"+K]=f(q[:,6].mean(),2)
    hit=[]
    for s in S:
        g_=np.sign(mm[s]["D"]); hit+=[(np.sign(g_[k-5:k].sum(0))==g_[k]).mean() for k in range(5,len(g_))]
    V["sg"+K]=f(100*np.mean(hit),0)
    use={"S":13.3,"A":17.6,"I":10.1}[K]; V["eq"+K]=f"{round(1.96*.564*use*365,-2):,.0f}".replace(",","\\,"); V["kwf"+K]=f(2.2*use/24*N,0)
    # worst group
    Wd=[r for (s,x,l),(r,t) in GM["worst"] if s in S]
    for q,k in(("m","mmr"),("d","sdr")): V["w"+q+K]=f(np.median([100*r[k][0]/max(r[k][3],1) for r in Wd]))
    assert max(r["fedcore"][0] for r in Wd)<1e-6 and min(min(r["mmr"][0],r["sdr"][0]) for r in Wd)>.01
for a,b in(("cooMin","coo"),("copMin","cop")): V[a]=f(min(float(V[b+K]) for K in"SAI"),0); V[a.replace("Min","Max")]=f(max(float(V[b+K]) for K in"SAI"),0)
V["nw"]=str(len(GM["worst"])); EX=[r for _,r in GM["exact"]]; V["nex"]=str(len(EX))
assert max(r["thm3"] for r in EX)<1e-9 and max(r["bal"] for r in EX)<1e-9; V["nuS"]=f(100*np.mean([r["two"]["single"][3] for r in EX])); de=lambda k,j:np.array([r["day"][k][j] for r in EX])
V["exShG"]=f(de("shapley",1).mean(),0); V["exEqG"]=f(de("equal",1).mean(),0); V["exNuD"]=f(de("nucleolus",0).mean(),0); V["exFcD"]=f(de("fedcore",0).mean(),0)
V["sinc"]={0:"none",1:"one",2:"two",3:"all three"}[sum(float(V["grps"+K])>=float(V["grpp"+K]) for K in"SAI")]
xt=[a for s,a in TP["excess"]]; xt=np.concatenate(xt); assert (xt[:,4]<1e-4).all(); V["ntp"]=f"{int((xt[:,2]>1).sum()):,}".replace(",","\\,")
sup={}
for K,S in(("S",[6001,6002,6003,6004]),("A",range(7401,7407)),("I",range(5401,5405))):
    for k in SP[6001]: t=np.sum([SP[s][k] for s in S],0); sup[(K,k)]=(100*(1-t[0]/t[2]),100*(1-(t[0]-t[1])/t[2]),100*(1-(t[0]+t[7])/t[2]),100*t[8]/t[10],100*t[9]/t[10])
c_=lambda p,v=1.,w=1.,b=5.8:("cap",p,v,w,b); t_=lambda p,b=5.8:("tp",p,1.,1.,b)
for K in"SAI":
    V["supc"+K]=f(sup[(K,c_(4.92))][0]); V["supl"+K]=f(sup[(K,t_(5.32))][0]); V["sups"+K]=f(sup[(K,c_(4.92,b=6.45))][0]); x=[4.42,4.92,5.42,5.92]; y=[sup[(K,c_(p))][0] for p in x]; V["be"+K]=f(np.interp(0,y[::-1],x[::-1]),2)
V.update({"nod"+K:f(sup[(K,c_(5.19))][0]) for K in"SAI"}); V.update({"nof"+K:f(sup[(K,c_(5.19))][1]) for K in"SAI"}); V.update({"tpf"+K:f(sup[(K,t_(6.15))][1]) for K in"SAI"}); V["suptMax"]=f(max(-sup[(K,t_(6.15))][0] for K in"SAI")); V["supmMax"]=f(max(sup[(K,t_(5.75))][0] for K in"SAI")); V["solMax"]=f(-sup[("A",c_(4.92,w=0.))][2],0); V["lapBig"]=f(sup[("A",c_(4.92,1.5))][3],0)
assert all(sup[(K,c_(4.92,w=0.))][0]<0 for K in"SAI"); assert all(sup[(K,c_(4.92))][0]>sup[(K,t_(6.15))][0]+3 and sup[(K,c_(4.92))][1]>sup[(K,t_(6.15))][1]+3 for K in"SAI")
pickle.dump((sup,row,FC,FN,PN),open(C+"/tab.pkl","wb"))
f1=lambda v:f(v)
L=[("Homes alone, retail supply",lambda K,j:"ret"),("Homes alone, own plant share",lambda K,j:"own"),("\\textbf{FedCore}",lambda K,j:"fed")]
T=[l+" & "+" & ".join(("reference" if (k(0,0)=="ret" and j==0) else f1(row[K][k(0,0)][j])) for j in(0,1) for K in"SAI")+r" \\" for l,k in L]; T.append("\\quad gain over acting alone (points) & "+" & ".join(V["coo"+K] for K in"SAI")+" & "+" & ".join(V["cop"+K] for K in"SAI")+r" \\")
open("../paper/tab_two.tex","w").write("\n".join(T))
T=[f"{l} & "+" & ".join(f1(sup[(K,k)][j]) for j in(0,1) for K in"SAI")+r" \\" for l,k in(("No external plant",c_(4.92,0.)),("\\textbf{Group captive, wind} (4.92)",c_(4.92)),("\\quad low price (4.42)",c_(4.42)),("\\quad without a return on equity (5.19)",c_(5.19)),("\\quad half wind, half solar (4.92)",c_(4.92,w=.5)),("\\quad solar only (4.92)",c_(4.92,w=0.)),("\\textbf{Third party, wind} (6.15)",t_(6.15)),("\\quad low price (5.75)",t_(5.75)),("\\quad without cross-subsidy surcharge (5.32)",t_(5.32)))]
open("../paper/tab_sup.tex","w").write("\n".join(T))
nm_={"fedcore":"\\textbf{FedCore} (one linear program)","nucleolus":"Nucleolus","shapley":"Shapley value","equal":"Equal split of the saving","mmr":"Mid-market rate","mmr_eq":"\\quad surplus returned equally","sdr":"Supply--demand ratio","sdr_eq":"\\quad surplus returned equally"}
T=[f"{l} & {f(max(de(k,1).mean(),0),0)} & {f(max(de(k,2).max(),0),1)} & {f(de(k,0).mean(),0)} & {f(de(k,3).min(),2)}"+r" \\" for k,l in nm_.items()]; open("../paper/tab_exact.tex","w").write("\n".join(T))
fl={"naive":"Seven-day mean","local":"Local network","central":"Centralised network","cft":"\\quad with fine-tuning","fed":"\\textbf{Federated, with fine-tuning}","fedper":"FedPer, private output layer","ridge":"Pooled ridge regression","gbm":"Pooled gradient boosting","lstm":"Pooled LSTM"}
T=[f"{l} & "+" & ".join(f(FC[K][q][k]) for K in"SAI" for q in(0,1))+r" \\" for k,l in fl.items()]; open("../paper/tab_fc.tex","w").write("\n".join(T))
assert len({w(k) for k in V})==len(V),[k for k in V if sum(w(k)==w(j) for j in V)>1]
open("../paper/numbers.tex","w").write("".join(f"\\newcommand{{\\n{w(k)}}}{{{v}}}\n" for k,v in V.items())); print(len(V),"numbers")
# tables
T=[]; nm=[("bau","Self-consumption"),("alone","Self-optimising homes"),("coord_fed","\\textbf{FedCore}, group captive"),("nopeak","\\quad without peak step"),("coord_perfect","\\quad with perfect forecasts"),("tp","FedCore, third party"),("noipp","FedCore, no external plant")]
tpm=dict(TP["main"]); _ser=ser
def ser(K,k,j):
    if k!="tp": return _ser(K,k,j)
    n,S,N,b=SS[K]; g=lambda s:tpm[s]["op"]["coord_fed"][:,j]; return np.concatenate([g(s) for s in S]) if K=="S" else np.mean([g(s) for s in S],0)
for k,l in nm: T.append(l+" & "+" & ".join(f"{f(ser(K,k,0).mean()/SS[K][2])} & {'--' if k=='alone' else f(100*(1-ser(K,k,0).sum()/ser(K,'alone',0).sum()))} & {f(ser(K,k,1).mean(),0)}" for K in "SAI")+r" \\")
open("../paper/tab_op.tex","w").write("\n".join(T))
lo={}
for K,(n,S,N,b) in SS.items():
    for q,bn in(("d","core"),("p","prop"),("s","single")):
        for rf,c in(("ret",0),("own",3)):
            z=[(a4[s][0][:,:,c]-mm[s]["bills"][bn]).mean(0) for s in S]; lo[(K,q,rf)]=(100*np.mean([(x<-1e-6).mean() for x in z]),min(x.min() for x in z))
D=lambda fn:" & ".join(fn(K,q) for K in "SAI" for q in "dps")
rows=[("Homes worse off than alone on equal terms$^{b}$ (\\%)",lambda K,q:f(lo[(K,q,"own")][0])),("Homes worse off than retail customers$^{c}$ (\\%)",lambda K,q:f(lo[(K,q,"ret")][0])),("\\quad smallest mean saving (\\rupee/day)",lambda K,q:f(lo[(K,q,"ret")][1],2)),("Groups better off leaving, both stages (\\%)",lambda K,q:V["grp"+q+K])]
assert max(lo[k][0] for k in lo if k[2]=="own")==0
open("../paper/tab_rules.tex","w").write("\n".join(l+" & "+D(a)+r" \\" for l,a in rows))
import json
DV=json.load(open("results/device_tests.json"))["saving_percent"]
RW=dict(plan="All devices work as planned",off10=r"10\,\% of homes offline",off20=r"20\,\% of homes offline",off30=r"30\,\% of homes offline",aged="Weaker batteries",low=r"10\,\% offline and weaker batteries")
open("../paper/tab_dev.tex","w").write("\n".join(l+" & "+" & ".join("%.1f"%DV[d][k] for d in("StoreNet","Ausgrid","IIT Bombay"))+r" \\" for k,l in RW.items()))
