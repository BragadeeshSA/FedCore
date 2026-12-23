"""Quick check without any download (about 10 seconds): recomputes the regulator's tariffs, then tests the theorems of the paper on small random communities by enumerating every group."""
import os; os.environ.update(BAT_ETA="0.93",BAT_STANDBY="0.0325")
import numpy as np, fedcore.market as M, wind_tariff
for n,t,v in wind_tariff.check(): assert abs(v-t)<.01; print(f"tariff  {n:26s} order {t:.2f}  recomputed {v:.3f}")
rng=np.random.default_rng(0); N=6; h=np.arange(24); worst=balance=both=0.
for kind in("cap","tp"):
    tf=M.Tariff(kind=kind)
    for _ in range(4):
        load=.3+.5*rng.random((N,24))+.6*np.exp(-(h-19)**2/8.)*rng.random((N,1)); sun=np.clip(np.sin(np.pi*(h-6)/12),0,None)*(h<18)*(h>6); pv=sun*rng.choice([0.,1.5,3.],(N,1))
        real=load-pv; fc=real+.15*rng.standard_normal((N,24)); dv=dict(bE=rng.choice([0.,10.],N),bP=np.full(N,3.3),ev=np.zeros(N),fl=np.zeros(N),kf=np.full(N,1.5))
        sub=lambda i:{k:v[i] for k,v in dv.items()}
        z=M.solve(fc,dv,tf); dev=real-fc; pay,_,ext=M.realtime(z,dev,tf,mode="prop"); charge=pay-dev@z["lam"]
        balance=max(balance,abs(z["phi"].sum()-z["cost"]),abs((z["phi"]+pay).sum()-z["cost"]-ext))
        for b in range(1,2**N):
            i=np.flatnonzero([b>>k&1 for k in range(N)])
            worst=max(worst,z["phi"][i].sum()-M.solve(fc[i],sub(i),tf)["cost"]); both=max(both,(z["phi"]+pay-charge)[i].sum()-M.solve(real[i],sub(i),tf)["cost"])
print(f"Theorem 1  largest gain of any group from leaving: {worst:.1e} INR/day"); print(f"Theorem 2  largest imbalance between bills and supplier charges: {balance:.1e} INR/day"); print(f"Theorem 3  largest excess over the perfect-foresight cost plus own error charges: {both:.1e} INR/day")
assert max(worst,balance,both)<1e-6; print("all checks passed")
