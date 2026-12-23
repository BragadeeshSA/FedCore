
"""Synthetic Bengaluru-type residential community, hourly, two years (year 1 train, year 2 test)."""
import numpy as np
H=np.arange(24)
def bump(c,w): 
    d=np.minimum(np.abs(H-c),24-np.abs(H-c)); return np.exp(-0.5*(d/w)**2)
def weather(D,rng,lat=12.97,doy0=0):
    doy=(np.arange(D)+doy0)%365
    dec=np.deg2rad(23.45)*np.sin(2*np.pi*(284+doy+1)/365); phi=np.deg2rad(lat)
    ha=np.deg2rad(15*(H+0.5-12.3))[None]
    cosz=np.clip(np.sin(phi)*np.sin(dec)[:,None]+np.cos(phi)*np.cos(dec)[:,None]*np.cos(ha),0,None)
    clear=1.05*cosz*np.where(cosz>0,0.75**(1/np.maximum(cosz,0.05))**0.678,0)*1.12   # kW/m2, clear sky
    mons=np.exp(-0.5*((doy-215)/45)**2)                      # south-west monsoon, centred early August
    mean_k=0.95-0.30*mons
    z=np.zeros(D); e=rng.normal(size=D)
    for d in range(1,D): z[d]=0.55*z[d-1]+np.sqrt(1-0.55**2)*e[d]
    kd=np.clip(mean_k+0.12*z-0.03,0.15,1.06)
    hn=np.zeros((D,24)); 
    for h in range(1,24): hn[:,h]=0.6*hn[:,h-1]+0.8*rng.normal(size=D)
    k=np.clip(kd[:,None]*(1+0.13*hn),0.05,1.05)
    irr=clear*k
    tday=23.6+3.6*np.exp(-0.5*((doy-105)/45)**2)-1.8*np.exp(-0.5*(((doy+183)%365-183+10)/40)**2)+0.9*rng.normal(size=D)
    temp=tday[:,None]+(4.8*(0.6+0.5*kd))[:,None]*np.cos(2*np.pi*(H-15)/24)[None]
    # day-ahead numerical weather forecast with daily and hourly error
    kf=np.clip(k*(1+0.12*rng.normal(size=D))[:,None]*(1+0.08*rng.normal(size=(D,24))),0.03,1.1)
    return dict(irr=irr,irr_f=clear*kf,temp=temp,temp_f=temp+0.8*rng.normal(size=D)[:,None]+0.5*rng.normal(size=(D,24)),clear=clear,doy=doy)
ARCH=['working couple','family','retired','home worker']
def community(seed,N=100,D=730,pv_share=.4,bat_given_pv=.4,bat_no_pv=.05,ev_share=.2,flex_share=.6,lat=12.97,doy0=0):
    rng=np.random.default_rng(seed); W=weather(D,rng,lat,doy0); dow=np.arange(D)%7; we=(dow>=5)
    arch=rng.choice(4,N,p=[.3,.4,.15,.15]); size=np.exp(rng.normal(0,.28,N))
    occ_wd=np.array([1-0.85*((H>=9)&(H<18)),1-0.45*((H>=9)&(H<15)),np.ones(24),np.ones(24)],float)
    occ_we=np.ones((4,24))*0.95
    L=np.zeros((N,D,24))
    dark=np.clip(1-W['irr']/0.12,0,1)
    has_ac=rng.random(N)<.25; has_gey=rng.random(N)<.7
    common=np.zeros(D); u=rng.normal(size=D)
    for d in range(1,D): common[d]=.6*common[d-1]+.8*u[d]          # shared calendar/social factor
    for i in range(N):
        sh=int(rng.integers(-1,2)); a=arch[i]
        occ=np.where(we[:,None],occ_we[a],np.roll(occ_wd[a],sh))
        life=np.zeros(D); v=rng.normal(size=D)
        for d in range(1,D): life[d]=.7*life[d-1]+.714*v[d]
        act=np.exp(.10*life+.05*common)[:,None]
        aw=np.zeros(D,bool); 
        for s in np.flatnonzero(rng.random(D)<.006): aw[s:s+rng.integers(2,7)]=True   # away from home
        present=(~aw)[:,None]
        base=.05+.04*size[i]
        sleep=1-.85*((H<5)|(H==23)); 
        x=.16*size[i]*dark*occ*sleep
        x=x+size[i]*act*occ*( rng.uniform(.25,.5)*bump(7.5+sh,1.0)+rng.uniform(.05,.2)*bump(12.5,1)+rng.uniform(.3,.6)*bump(20+.5*sh,1.4))
        x=x+rng.uniform(.06,.16)*size[i]*occ*np.clip((W['temp']-22)/6,0,1.6)       # fans
        if a==3: x=x+.15*((H>=9)&(H<18))*(~we)[:,None]
        if has_gey[i]:
            hr=np.clip(np.round(rng.normal(6.6+sh*.5,.7,D)).astype(int),4,10); e=rng.uniform(.8,1.8)*np.clip(1.6-(W['temp'][:,6]-16)/12,.4,1.8)*rng.uniform(.7,1.2,D)
            g=np.zeros((D,24)); g[np.arange(D),hr]=e*.7; g[np.arange(D),np.minimum(hr+1,23)]+=e*.3; x=x+g
        if has_ac[i]:
            night=((H>=21)|(H<4)); on=1/(1+np.exp(-(W['temp'].mean(1)-26.0-rng.normal(0,.6))/.5))
            x=x+(rng.uniform(.6,1.0)*night)[None]*(rng.random(D)<on)[:,None]*np.clip((W['temp']-21)/5,.3,1.3)
        spikes=(rng.random((D,24))<.05*occ)*rng.gamma(2,.22,(D,24))
        x=(x*rng.lognormal(-.02,.2,(D,24))+spikes)*present+base*rng.normal(1,.06,(D,24)).clip(.7,1.3)
        L[i]=x
    pv=rng.random(N)<pv_share; cap=np.where(pv,rng.choice([2,3,4,5],N,p=[.25,.4,.2,.15]),0.).astype(float)
    tilt=rng.normal(0,.12,N); pr=rng.uniform(.72,.82,N)
    G=cap[:,None,None]*pr[:,None,None]*W['irr'][None]*(1+tilt[:,None]*np.sin(2*np.pi*(H-12)/24))[:,None,:]
    G=np.minimum(G*rng.lognormal(-.001,.04,(N,D,24)),cap[:,None,None])
    r=rng.random(N); bat=np.where(pv,r<bat_given_pv,r<bat_no_pv)
    bE=np.where(bat,rng.choice([3.,5.,7.],N),0.); bP=.4*bE
    ev=rng.random(N)<ev_share; evE=np.where(ev[:,None],(rng.random((N,D))<.75)*rng.gamma(9,.55,(N,D)).clip(1.5,12),0.)
    fl=rng.random(N)<flex_share; flE=np.where(fl[:,None],(rng.random((N,D))<.65)*rng.uniform(.5,1.4,(N,D)),0.)
    hist=np.where(rng.random(N)<.35,rng.integers(45,120,N),rng.integers(200,365,N))   # days of usable history
    return dict(seed=seed,N=N,D=D,W=W,we=we,dow=dow,L=L,G=G,cap=cap,arch=arch,bE=bE,bP=bP,evE=evE,flE=flE,ev=ev,fl=fl,hist=hist,
                kf=0.8+0.5*ev)
