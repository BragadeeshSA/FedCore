"""Dividend rule against proportional rule on the three datasets, from the saved runs. The blend with weight th on the proportional rule is linear in the bills."""
import pickle,os,numpy as np
from scipy import stats
C=os.environ.get('FEDCORE_HOME','.')+'/results'; o=pickle.load(open(C+'/cap.pkl','rb')); o2=pickle.load(open(C+'/cap2.pkl','rb'))
for k,v in o2.items(): o[k]=(o.get(k,[]) if k in('main','alone4') else [])+v
mm=dict(o['main']); a4=dict(o['alone4']); fr={s:np.stack([a[:,:,0],np.repeat(p[:,None],a.shape[1],1)],1) for s,(a,p) in a4.items()}
SETS=dict(StoreNet=range(6001,6005),Ausgrid=range(7401,7413),IITB=range(5401,5421)); TH=(0,.25,.5,.75,1.)
def table():
    res={}
    for nm,S in SETS.items():
        R=[mm[s] for s in S]; r={}
        # penalties net of energy at the day-ahead price
        pd_=[x['bills']['errpay'] for x in R]; pp=[x['bills']['prop']-x['bills']['core']+x['bills']['errpay'] for x in R]; cost=sum(x['op']['coord_fed'][:,0].sum() for x in R)
        r['pool%']=100*sum(x['settle']['fed'][:,2].sum() for x in R)/cost; r['net%']=100*sum(a.sum() for a in pp)/cost; r['bal']=max(abs(a.sum(1)-b.sum(1)).max() for a,b in zip(pd_,pp))
        r['transfer%']=100*sum(np.abs(a-b).sum()/2 for a,b in zip(pd_,pp))/cost
        r['sd']=[np.mean([a.std(0,ddof=1).mean() for a in q]) for q in (pd_,pp)]; r['maxday']=[np.mean([np.quantile(a,.99) for a in q]) for q in (pd_,pp)]
        r['worse']={}; r['min']={}
        for t in TH:
            w=[]; mn=[]
            for s,x in zip(S,R): g=(fr[s][:,0]-(1-t)*x['bills']['core']-t*x['bills']['prop']).mean(0); w.append(100*(g<-1e-6).mean()); mn.append(g.min())
            r['worse'][t]=np.mean(w); r['min'][t]=min(mn)
        X=np.concatenate([a for s,a in o['excess'] if s in S]); m=X[:,2]>1; r['grpS']=np.mean([100*(X[m&(X[:,0]==s),7]>1e-4).mean() for s in np.unique(X[:,0])]); N=len(R[0]['cap']); f1=X[:,10]; f2=X[:,4]+X[:,12]; ref=np.maximum(abs(X[:,11]),50*N/100)
        r['viol']={t:np.mean([100*(((1-t)*f1+t*f2)[m&(X[:,0]==s)]>1e-4).mean() for s in np.unique(X[:,0])]) for t in TH}; r['vmax']={t:max(0,(100*((1-t)*f1+t*f2)[m]/ref[m]).max()) for t in TH}; r['single']=[(q[~m]>1e-4).sum() for q in(f1,f2)]; r['ncoal']=int(m.sum())
        Y=np.concatenate([a for s,a in o['strategic'] if s in S]); key={(a[0],a[1],a[2],a[4]):a for a in Y}; G={}
        for (s,d,i,a_),y in key.items():
            if a_!=1: b=key[(s,d,i,1.)]; G.setdefault((s,i),{}).setdefault(a_,[]).append((b[5]-y[5],b[10]-y[10],b[9]-y[9],b[6]-y[6],b[7]-y[7],b[8]-y[8]))
        A={k:{a:np.mean(v,0) for a,v in g.items()} for k,g in G.items()}; r['n']=len(A)
        for j,k in((0,'div'),(1,'prop'),(3,'single_price'),(4,'mmr'),(5,'sdr')):
            b=[max(g.values(),key=lambda v:v[j]) for g in A.values()]; r['best_'+k]=np.mean([v[j] for v in b]); r['mean_'+k]=-np.mean([v[j] for g in A.values() for v in g.values()]); big=[v for v in b if v[j]>.05]; r['helps_'+k]=(len(big),np.mean([v[2]>0 for v in big]) if big else np.nan,np.mean([v[2] for v in big]) if big else np.nan)
            r['big30_'+k]=-np.mean([np.mean([g[a][j] for a in(.5,1.5)]) for g in A.values()])
        d=np.array([[np.mean([v[j] for v in g.values()]) for j in(0,1)] for g in A.values()]); r['ratio']=d[:,0].mean()/d[:,1].mean(); r['p_ratio']=stats.wilcoxon(d[:,0],d[:,1]).pvalue
        res[nm]=r
    return res
if __name__=="__main__":
    for k,r in table().items():
        print('==',k)
        for a,b in r.items(): print('  ',a,{x:round(float(y),2) for x,y in b.items()} if isinstance(b,dict) else (np.round(np.asarray(b,float),3) if not isinstance(b,(int,)) else b))
