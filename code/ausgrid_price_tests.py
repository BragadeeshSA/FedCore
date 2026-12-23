"""Repeats the parts of ausgrid_tests.py that contain the plant price (penalty and sens) and stores them beside its other results."""
import pickle,time
from multiprocessing import Pool
import ausgrid_tests as X, fedcore.exp as E
if __name__=="__main__":
    G=range(7401,7407); J=[("penalty",(r,s)) for r in (0.,.5,1.,2.) for s in list(G)+list(range(6001,6005))+[5401,5402]]
    J+=[("sens",(("px",v),s,{},dict(px=v))) for v in (2.34,3.89) for s in G]+[("sens",(("pvbat",p,b),s,dict(pv=p,bat=b),{})) for p in (0,.25,.5,1.) for b in (0,.2,.5) for s in G]
    out={"penalty":[],"sens":[]}
    with Pool(2) as p:
        for i,(k,x,r,dt) in enumerate(p.imap(X.job,J)):
            out[k].append((x,r))
            if i%10==0: print(i,len(J),k,round(dt),flush=True)
    a=pickle.load(open(E.CACHE+"/ausgrid_tests.pkl","rb")); assert [x for x,_ in a["penalty"]]==[x for x,_ in out["penalty"]] and [x[:2] for x,_ in a["sens"]]==[x[:2] for x,_ in out["sens"]]
    a.update(out); pickle.dump(a,open(E.CACHE+"/ausgrid_tests.pkl","wb")); print("done")
