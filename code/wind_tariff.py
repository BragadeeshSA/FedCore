"""Recomputes the generic tariffs of the Karnataka regulator that the study uses: solar (order of 25 Aug 2026) and wind (order of 30 Apr 2026, Annex 2).
Method of both orders: 25 years, 70:30 debt to equity, interest on the average loan, depreciation equal to repayment and then the balance, working capital in months of receivables,
levelised at the weighted cost of capital with the first year undiscounted."""
import numpy as np
def tariff(cap,cuf,om,esc,i,n,rest,wc,months,aux=0.,roe=.14,D=.7,life=25):
    """cap: Rs/kW; om: Rs/kW in year 1; n: loan years; rest: depreciation after the loan, as a share of cap; returns Rs/kWh"""
    disc=D*i+(1-D)*roe; E=8760*cuf*(1-aux); L=D*cap; y=np.arange(1,life+1)
    dep=np.where(y<=n,L/n,rest*cap/(life-n)); loan=np.clip(L-L/n*(y-.5),0,None)*(y<=n)
    cost=(om*(1+esc)**(y-1)+dep+i*loan+roe*(1-D)*cap)/(1-wc*months/12); w=(1+disc)**-(y-1.); return float((cost*w).sum()/(E*w.sum()))
def check():
    rows=[(f"solar, Rs {c} per kW",t,tariff(c,.19,.01*c,.0572,.108,13,.2,.112,1)) for c,t in((45000,3.89),(36015,3.11),(27090,2.34))]
    rows.append(("wind, approved norms",3.60,tariff(72500,.33,1125,.045,.095,15,.9*.85-.7,.11,2,aux=.005))); return rows
if __name__=="__main__":
    for n,t,v in check(): print(f"{n:26s} order {t:.2f}  recomputed {v:.3f}"); assert abs(v-t)<.01
