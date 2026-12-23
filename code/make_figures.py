import os,sys,pickle,json,collections,numpy as np,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
from plotstyle import apply_figure_style, panel_letter
os.environ.setdefault("SUPPLY","cap"); sys.path.insert(0,os.getcwd()); import fedcore.market as M, rule_outcomes as AR
o,mm,fr=AR.o,AR.mm,AR.fr; x_=pickle.load(open(AR.C+"/ausgrid_tests.pkl","rb")); RT=AR.table(); D_="../paper/figures"; os.makedirs(D_,exist_ok=True)
apply_figure_style(sizes=(9,8.5,8)); plt.rcParams["font.family"]="DejaVu Sans"
CB=dict(fed="#1F5FA8",prop="#D55E00",mmr="#8A5FB0",sdr="#2A8C74",single="#6B6B6B",self="#8C8C8C",alone="#4D4D4D"); H=np.arange(24)
tci=lambda x,ax=0: stats.t.ppf(.975,np.shape(x)[ax]-1)*np.std(x,axis=ax,ddof=1)/np.sqrt(np.shape(x)[ax])
GM=pickle.load(open(AR.C+"/game.pkl","rb")); sup,row,FC,FN,PN=pickle.load(open(AR.C+"/tab.pkl","rb"))
S3=(("StoreNet",range(6001,6005),20),("Ausgrid",range(7401,7413),96),("IIT Bombay",range(5401,5421),24))
def save(fig,n,w=6.5): fig.savefig(f"{D_}/{n}.pdf"); fig.savefig(f"{D_}/{n}.png",dpi=200); plt.close(fig)
# 1. profiles
fig,ax=plt.subplots(2,3,figsize=(6.4,4.2),layout="constrained",height_ratios=[1.3,1],sharex=True); tf=M.Tariff()
for j,(n,S,N) in enumerate(S3):
    for k,l,c,ls in(("bau","Self-consumption",CB["self"],"--"),("retail","Self-optimising homes",CB["alone"],"-."),("coord_fed","FedCore",CB["fed"],"-")): ax[0,j].plot(H,np.concatenate([mm[s]["prof"][k] for s in S]).mean(0)/N,ls,color=c,lw=2 if k=="coord_fed" else 1.4,label=l)
    L=np.concatenate([mm[s]["lam"] for s in S]); ax[1,j].fill_between(H,np.quantile(L,.1,0),np.quantile(L,.9,0),step="mid",color=CB["fed"],alpha=.2,lw=0,label="FedCore price, 10–90%"); ax[1,j].step(H,L.mean(0),where="mid",color=CB["fed"],lw=1.9,label="FedCore price, mean"); ax[1,j].step(H,tf.pG,where="mid",color=CB["alone"],lw=1.2,ls="-.",label="Utility tariff"); ax[1,j].step(H,tf.px,where="mid",color=CB["prop"],lw=1.2,ls=":",label="Export rate")
    ax[0,j].set_title(n); ax[0,j].axhline(0,color="k",lw=.6); ax[1,j].set_ylim(3.4,7); ax[1,j].set_xticks([0,6,12,18]); ax[1,j].set_xlabel("Hour of day"); ax[0,j].margins(y=.08)
ax[0,0].set_ylabel("Net import (kW per home)"); ax[1,0].set_ylabel("Price (INR/kWh)")
a,b=ax[0,0].get_legend_handles_labels(); c,d=ax[1,0].get_legend_handles_labels(); fig.legend(a+c,b+d,loc="outside lower center",ncol=4,fontsize=8)
# Shows: Average day on three datasets: net import per home and community price by hour, for self-consumption, self-optimising homes and FedCore.
# Methods:
# 1. Averaged hourly net import over all test days and communities of each dataset and divided it by the number of homes.
# 2. The self-optimising profile assumes perfect knowledge of demand; FedCore uses forecasts and shows realised import.
# 3. The lower row shows the day-ahead community price, with its 10-90% range over days.
save(fig,"fig_profile")
# 2. fairness
fig,ax=plt.subplots(1,3,figsize=(6.4,2.75),layout="constrained")
rs=(("fedcore","FedCore",CB["fed"],"o"),("mmr","Mid-market rate",CB["mmr"],"s"),("sdr","Supply–demand ratio",CB["sdr"],"^"))
for q,(n,S,N) in enumerate(S3):
    for i,(k,l,c,m) in enumerate(rs):
        y=np.array([100*r[k][0]/max(r[k][3],1) for (s,x,li),(r,t) in GM["worst"] if s in S]); y=np.maximum(y,0); xs=q+(i-1)*.27+np.linspace(-.09,.09,len(y)); ax[0].plot(xs,y,m,color=c,ms=2.3,mew=0,alpha=.55,label=l if q==0 else None); ax[0].plot([q+(i-1)*.27-.11,q+(i-1)*.27+.11],[np.median(y)]*2,color="k",lw=1.6)
ax[0].set_xticks(range(3),["Store-\nNet","Aus-\ngrid","IIT\nBombay"]); ax[0].set_ylabel("Overpayment of worst group\n(% of its own cost)"); ax[0].set_ylim(-.6,None)
w=.38; ty=((0,"natural"),(2,"random"),(1,"targeted")); xx=0; tk=[]
for q,(n,S,N) in enumerate(S3):
    X=np.concatenate([z for s,z in o["excess"] if s in S]); X=X[X[:,2]>1]
    for t,l in ty:
        z=X[X[:,13]==t]
        for i,(j_,k) in enumerate(((5,rs[1]),(6,rs[2]))): ax[1].bar(xx+(i-.5)*w,100*(z[:,j_]>1e-4).mean(),w*.94,color=k[2],hatch="//" if i==0 else "..",edgecolor="w",lw=0)
        ax[1].plot([xx-w,xx+w],[100*(z[:,4]>1e-4).mean()]*2,color=CB["fed"],lw=2.4,solid_capstyle="butt"); tk.append((xx,l[0].upper())); xx+=1
    ax[1].text(xx-2,-21,n.replace("IIT Bombay","IITB"),ha="center",va="top",fontsize=8); xx+=.6
ax[1].set_xticks([t for t,_ in tk],[l for _,l in tk]); ax[1].set_ylabel("Better off leaving (%)"); ax[1].set_ylim(-1.5,97); ax[1].set_yticks([0,20,40,60]); ax[1].text(.98,.98,"N natural, R random,\nT targeted",transform=ax[1].transAxes,ha="right",va="top",fontsize=7.5)
NN=(5,10,20,40,80)
for k,c,m,ls in(("mmr",CB["mmr"],"s","--"),("sdr",CB["sdr"],"^","-."),("phi",CB["fed"],"o","-")):
    y=np.array([[100*np.abs(r[k]-r["X"].mean(0)).sum()/(r["a"].sum()-r["cost"]) for (n,s,p),r in x_["shapn"] if n==N] for N in NN]); ax[2].errorbar(np.array(NN)*{"mmr":.96,"sdr":1.04,"phi":1}[k],y.mean(1),tci(y,1),fmt=m+ls,color=c,ms=4,lw=1.6,capsize=2)
ax[2].set_xscale("log"); ax[2].set_xticks(NN,[str(n) for n in NN]); ax[2].minorticks_off(); ax[2].set_ylim(0,115); ax[2].set_xlabel("Community size (homes)"); ax[2].set_ylabel("Distance to Shapley value\n(% of total saving)")
h_,l_=ax[0].get_legend_handles_labels(); lg=fig.legend(h_,l_,loc="outside lower center",ncol=3,fontsize=8,markerscale=2)
for h in lg.legend_handles: h.set_alpha(1)
for a,l in zip(ax,"abc"): panel_letter(a,l,dx=-.3)
# Shows: Day-ahead stability: overpayment of the worst group on each community-day, share of groups better off leaving by type of group, and distance to the Shapley value by size, for three pricing rules.
# Methods:
# 1. Panel a: for each community-day a mixed-integer program found the group with the largest bill minus own optimal cost; bars mark medians.
# 1b. Panel b: groups of two or more homes on four days per community, by how they were chosen; the solid line is FedCore.
# 2. Estimated the Shapley value from sampled joining orders in eight Ausgrid sub-communities per size.
# 3. Error bars are 95% t intervals over those sub-communities.
save(fig,"fig_fair")
# 3. rules
fig,ax=plt.subplots(2,2,figsize=(6.4,5.2),layout="constrained"); F_=(.5,.7,.85,1,1.15,1.3,1.5)
w=.27
for q,(n,S,N) in enumerate(S3):
    Y=np.concatenate([r for s,r in o["shade"] if s in S]); Y=Y[Y[:,3]==1]
    for i,(j_,l,c,h) in enumerate(((4,"Dividend rule",CB["fed"],""),(5,"Proportional rule",CB["prop"],"//"),(6,"Single price",CB["single"],".."))):
        G=collections.defaultdict(list)
        for z in Y: G[(z[0],z[2])].append(z[j_])
        v=np.array([np.mean(a) for a in G.values()]); ax[0,0].bar(q+(i-1)*w,v.mean(),w*.92,yerr=tci(v),color=c,hatch=h,edgecolor="w",lw=0,capsize=2,error_kw=dict(lw=.9),label=l if q==0 else None)
ax[0,0].axhline(0,color="k",lw=.6); ax[0,0].set_xticks(range(3),[n for n,_,_ in S3]); ax[0,0].set_ylabel("Change in own bill from\nshifting the report (INR/day)"); ax[0,0].legend(fontsize=8,loc="upper right"); lo_,hi_=ax[0,0].get_ylim(); ax[0,0].set_ylim(lo_,hi_*1.45)
i=np.arange(3); A={}
for n,S,N in S3:
    G=collections.defaultdict(list)
    for z in np.concatenate([a for s,a in x_["accuracy"] if s in S]): G[(z[0],z[2])].append(z[3:])
    A[n]=np.array([np.mean(v,0) for v in G.values()])
for q,(j,l,c,h) in enumerate(((3,"Saved by the community","#BFBFBF",""),(1,"Paid, proportional",CB["prop"],"//"),(0,"Paid, dividend",CB["fed"],""))):
    y=[A[n][:,j].mean() for n,_,_ in S3]; e=[tci(A[n][:,j]) for n,_,_ in S3]; ax[0,1].bar(i+(q-1)*w,y,w*.92,yerr=e,color=c,hatch=h,edgecolor="w",lw=0,capsize=2,label=l,error_kw=dict(lw=.9))
ax[0,1].set_xticks(i,[n for n,_,_ in S3]); ax[0,1].set_ylabel("Value of one home's perfect\nforecast (INR/day)"); ax[0,1].set_ylim(0,ax[0,1].get_ylim()[1]*1.35); ax[0,1].legend(fontsize=8,loc="upper right")
v=np.concatenate([r for _,r in x_["size"]]); Ns=(6,12,24,48,96); g=np.array([[v[(v[:,0]==s)&(v[:,1]==N),9].sum()/v[(v[:,0]==s)&(v[:,1]==N),10].sum() for N in Ns] for s in S3[1][1]])
ax[1,0].plot(Ns,np.ones(5),"o-",color=CB["fed"],ms=4,lw=1.6,label="Dividend rule"); ax[1,0].errorbar(Ns,g.mean(0),tci(g),fmt="s--",color=CB["prop"],ms=4,lw=1.6,capsize=2,label="Proportional rule"); ax[1,0].plot(Ns,g.mean(0)[0]*np.sqrt(6/np.array(Ns)),":",color="k",lw=1.2,label="Independent errors ($N^{-1/2}$)")
ax[1,0].set_xscale("log"); ax[1,0].set_xticks(Ns,[str(n) for n in Ns]); ax[1,0].minorticks_off(); ax[1,0].set_ylim(0,1.45); ax[1,0].set_xlabel("Community size (homes)"); ax[1,0].set_ylabel("Charge per aggravating kWh\n(share of effective rate)"); ax[1,0].legend(fontsize=8,loc="upper right")
for (n,S,N),k,m,c in zip(S3,("StoreNet","Ausgrid","IITB"),"o^s",("#000000",CB["sdr"],CB["mmr"])):
    r=RT[k]; T=list(r["viol"]); ax[1,1].plot(T,[r["viol"][t] for t in T],m+"-",color=c,ms=4.5,lw=1.6,label=n.replace("IIT Bombay","IITB")+", groups"); ax[1,1].plot(T,[r["worse"][t] for t in T],m+":",color=c,ms=4.5,lw=1.3,mfc="w",label=n.replace("IIT Bombay","IITB")+", homes")
ax[1,1].set_xlabel("Weight on the proportional rule, α"); ax[1,1].set_ylabel("Worse off than on\ntheir own (%)"); ax[1,1].set_ylim(-.7,30); ax[1,1].set_yticks([0,5,10,15]); ax[1,1].set_xticks([0,.25,.5,.75,1]); ax[1,1].legend(ncol=2,loc="upper center",columnspacing=.7,handlelength=1.5,fontsize=7.5)
for a,l in zip(ax.ravel(),"abcd"): panel_letter(a,l,dx=-.24)
# Shows: Error-settlement rules: change in own bill from a shifted report, reward for a perfect forecast against community saving, penalty rate by community size, and homes and groups worse off along the blend.
# Methods:
# 1. Panel a: one home at a time shifted its report by its typical error towards the side of the community's recent errors; dispatch and prices were recomputed; bars are 95% t intervals over homes.
# 2. Panel b: one home's forecast was replaced by its true net load on sampled days; bars are 95% t intervals over home averages.
# 3. Panel c: community deviation divided by the sum of aggravating deviations, in Ausgrid sub-communities.
# 4. Panel d: bills for each weight are weighted means of the two rules; groups counts tested groups over both stages, homes compares each home with self-optimising.
save(fig,"fig_rules")
# 4. sensitivity
SN=collections.defaultdict(list)
for a_,r in x_["sens"]: SN[a_[0]].append(r[2])
sv=lambda k:np.array([100*(1-z[:,0].sum()/z[:,1].sum()) for z in SN[k]])
fig,ax=plt.subplots(1,2,figsize=(5.4,2.6),layout="constrained"); PV=(0,.25,.5,1.); BT=(0,.2,.5); Z=np.array([[sv(("pvbat",p,b)).mean() for p in PV] for b in BT]); print(Z.round(1))
ax[0].imshow(Z,origin="lower",cmap="Blues",vmin=Z.min()-4,vmax=Z.max()+3,aspect="auto")
for i_ in range(3):
    for j in range(4): ax[0].text(j,i_,"%.0f"%Z[i_,j],ha="center",va="center",fontsize=8.5,color="w" if Z[i_,j]>(Z.min()-4+Z.max()+3)/2+1.5 else "k")
ax[0].set_xticks(range(4),["%d"%(100*p) for p in PV]); ax[0].set_yticks(range(3),["%d"%(100*b) for b in BT]); ax[0].set_xlabel("Homes with solar (%)"); ax[0].set_ylabel("Homes with battery (%)"); ax[0].set_title("Community saving (%)")
rr=(0.,.5,1.,2.)
for K,n,c,m in(("S","StoreNet","#000000","o"),("A","Ausgrid",CB["sdr"],"^"),("I","IIT Bombay",CB["mmr"],"s")):
    ax[1].plot(rr,[np.mean(PN[(r,K)]) for r in rr],m+"-",color=c,ms=4.5,lw=1.6,label=n); a,b=row[K]["own"]; ax[1].plot(rr,[a+(b-a)*r for r in rr],"--",color=c,lw=1.2)
ax[1].axhline(0,color="k",lw=.6); ax[1].set_xticks([0,.5,1,2]); ax[1].set_xlabel("Nominal penalty $r$ (INR/kWh)"); ax[1].set_ylabel("Saving against self-optimising\nhomes without penalty (%)"); ax[1].legend(fontsize=7.5,loc="lower left")
for a,l in zip(ax,"ab"): panel_letter(a,l,dx=-.24)
# Shows: Sensitivity: community saving on Ausgrid by share of homes with solar and battery, and saving by nominal penalty for FedCore and for homes acting alone with their own plant share.
# Methods:
# 1. Panel a: perfect forecasts, six Ausgrid communities, twelve days per setting; solar shares below 100% remove the metered solar of randomly chosen homes.
# 2. Panel b: real forecasts; the cost of homes acting alone is linear in the penalty and drawn from its values at 0 and 1.
save(fig,"fig_sens",5.4)
# supplier
fig,ax=plt.subplots(1,3,figsize=(6.4,2.75),layout="constrained"); KS=(("S","StoreNet","#000000","o"),("A","Ausgrid",CB["sdr"],"^"),("I","IIT Bombay",CB["mmr"],"s"))
for kd,ps,c,m,l in(("cap",(4.42,4.92,5.42,5.92),CB["fed"],"o","Group captive"),("tp",(5.32,5.75,6.15,6.5),CB["prop"],"s","Third party")):
    y=np.array([[sup[(K,(kd,p,1.,1.,5.8))][0] for p in ps] for K in"SAI"]); ax[0].fill_between(ps,y.min(0),y.max(0),color=c,alpha=.18,lw=0); ax[0].plot(ps,y.mean(0),m+"-",color=c,ms=4.5,lw=1.7,label=l); u=1; print(l,y.round(1))
ax[0].axvline(4.92,color=CB["fed"],lw=.8,ls=":"); ax[0].axvline(6.15,color=CB["prop"],lw=.8,ls=":"); ax[0].axhline(0,color="k",lw=.6); ax[0].set_xlabel("Landed price (INR/kWh)"); ax[0].set_ylabel("Saving (%)"); ax[0].legend(fontsize=8,loc="upper right",frameon=True,facecolor="w",edgecolor="none",framealpha=1); ax[0].set_ylim(-9,24)
vs=(0.,.25,.5,.75,1.,1.5)
for K,n,c,m in KS: ax[1].plot([100*v for v in vs],[sup[(K,("cap",4.92,v,1.,5.8))][2] for v in vs],m+"-",color=c,ms=4,lw=1.6,label=n)
ax[1].axhline(0,color="k",lw=.6); ax[1].set_xlabel("Plant size (% of base case)"); ax[1].set_ylabel("Saving (%)"); ax[1].set_xticks([0,50,100,150])
for q,(K,n,c,m) in enumerate(KS):
    for i,wd in enumerate((1.,.5,0.)): ax[2].bar(i+(q-1)*.27,sup[(K,("cap",4.92,1.,wd,5.8))][2],.25,color=c,hatch=("","..","//")[q],edgecolor="w",lw=0)
ax[2].axhline(0,color="k",lw=.6); ax[2].set_xticks(range(3),["wind","half\nand half","solar"]); ax[2].set_ylabel("Saving (%)")
h_,l_=ax[1].get_legend_handles_labels(); fig.legend(h_,l_,loc="outside lower center",ncol=3,fontsize=8)
for a,l in zip(ax,"abc"): panel_letter(a,l,dx=-.28)
# Shows: Choice of external supply: FedCore saving by landed price for two contracts, by size of the captive wind plant, and by type of captive plant, on three datasets.
# Methods:
# 1. Real forecasts and penalty; savings are against self-optimising homes with retail supply and no penalty.
# 2. Panel a: line is the mean of three datasets, band their range; dotted lines mark the prices used in the paper.
# 3. Panels b and c: banked energy settled monthly by the slot rule of the KERC Open Access Regulations 2025 at 8% loss; what is left at the end of the month lapses.
save(fig,"fig_supplier")
# 5. scaling
ch=json.load(open("chain/chain_dividend.json"))["rows"]; cp=json.load(open("chain/chain_proportional.json"))["rows"]
fig,ax=plt.subplots(1,2,figsize=(5.6,2.5),layout="constrained"); N=[r["N"] for r in ch]; dy=lambda r:(r["commit"]+r["settle"]+r["pay"])/1e6
ax[0].plot(N,[dy(r) for r in ch],"o-",color=CB["fed"],ms=5,label="FedCore, dividend"); ax[0].plot(N,[dy(r) for r in cp],"s--",color=CB["prop"],ms=3,label="FedCore, proportional"); ax[0].plot(N,[r["direct_next"]/1e6 for r in ch],"^-.",color=CB["alone"],ms=4,label="Every bill stored"); ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_ylim(.15,150); ax[0].set_yticks([1,10],["1","10"]); ax[0].set_xticks([10,100,500],["10","100","500"]); ax[0].minorticks_off(); ax[0].set_xlabel("Homes"); ax[0].set_ylabel("Gas per day (million)"); ax[0].legend(fontsize=8,loc="upper left")
sc=[(n,r.mean(0)) for n,r in x_["scale"]]; ax[1].plot([n for n,_ in sc],[r[1] for _,r in sc],"o-",color=CB["fed"],ms=4,label="Dispatch and bills"); ax[1].plot([n for n,_ in sc],[r[2] for _,r in sc],"D--",color=CB["mmr"],ms=4,label="Peak step"); ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_ylim(.006,60); ax[1].set_yticks([.01,.1,1,10],["0.01","0.1","1","10"]); ax[1].set_xticks([48,192,768],["48","192","768"]); ax[1].minorticks_off(); ax[1].set_xlabel("Homes"); ax[1].set_ylabel("Solve time (s)"); ax[1].legend(fontsize=8,loc="upper left")
for a,l in zip(ax,"ab"): panel_letter(a,l,dx=-.22)
# Shows: Scaling: daily gas for both settlement rules and for storing every bill, and solve time for dispatch and peak step, by number of homes.
# Methods:
# 1. Gas was read from receipts on a local Ethereum virtual machine, using real homes and forecast errors of one Ausgrid day.
# 2. Solve time is the mean of four days on one processor core; above 288 homes, homes were resampled.
save(fig,"fig_scale",5.6)
