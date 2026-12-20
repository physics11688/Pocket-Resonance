"""Static headroom only. Closed branches have zero mean through-flow.
Reference functions from resistance_check, acoustics and opt_v02_bore."""
import json
from pathlib import Path
import numpy as np
root=Path(__file__).parent
RHO,ETA=1.18,1.85e-5
MP_GENERIC = dict(cup_r=8.2e-3, cup_L=3.3e-3, cone_L=6e-3, throat_r=1.825e-3,
                  throat_L=7e-3, bb_exit_r=4.4e-3, bb_L=60e-3)

def _darcy(Re, rough_rel=0.0):
    """Churchill (1977) all-regime Darcy factor; same as sim/review/physics_review.py
    (copied, not imported: importing that audit switches acoustics.RADIATION to legacy)."""
    a = (2.457 * np.log(1 / ((7 / Re) ** .9 + .27 * rough_rel))) ** 16
    b = (37530 / Re) ** 16
    return 8 * ((8 / Re) ** 12 + (a + b) ** (-1.5)) ** (1 / 12)



def friction(q,r,dl,rough=0.,hyd=1.,factor=1.):
    r,dl=np.asarray(r),np.asarray(dl)
    if q==0:return 0.
    v=q/(np.pi*r*r)
    d=2*r*hyd
    re=RHO*abs(v)*d/ETA
    f=_darcy(re,rough/d)
    return float(np.sum(f*dl/d*RHO*v*v/2)*factor)
def kinetic(q,area):return .5*RHO*(q/area)**2
def taper(r0,r1,length,n=200):
    return np.linspace(r0,r1,n,endpoint=False)+(r1-r0)/2/n,np.full(n,length/n)

def trumpet(q):
    # Same approximate open-valve trumpet geometry as acoustics.trumpet,
    # smooth, no measured valve/bend/minor losses. Exit kinetic energy.
    r,dl=taper(.0046,.00585,.24)
    lead=friction(q,r,dl)
    slide=friction(q,.00585,.62)
    lb,r0,r1,eps=.47,.00585,.061,.75
    x0=lb/((r1/r0)**(1/eps)-1)
    x=(np.arange(300)+.5)/300*lb
    bell=friction(q,r1*x0**eps/(x0+lb-x)**eps,lb/300)
    return lead+slide+bell+kinetic(q,np.pi*r1*r1)
def mp(q):
    # Common MP: same nominal geometry; estimated friction only (no
    # contraction/expansion losses, no lips). Report receiver separately.
    s=MP_GENERIC
    r1,dl1=taper(s['cup_r'],s['throat_r'],s['cone_L'])
    r2,dl2=taper(s['throat_r'],s['bb_exit_r'],s['bb_L'])
    return (friction(q,s['cup_r'],s['cup_L'])+friction(q,r1,dl1)+
            friction(q,s['throat_r'],s['throat_L'])+friction(q,r2,dl2))

def run(model,delta,seed):
    rng=np.random.default_rng(seed)
    pp=[];tt=[]
    for i in range(501):
        p=np.array(model['main'])
        t=model['termination'].copy()
        t['bleed_d_mm']+=delta
        if i:
            off=rng.uniform(-.1,.1)
            p[:-1]+=(off+rng.normal(0,.05,len(p)-1))/2
            for k in t:
                if k.endswith('_d_mm'):t[k]+=off+rng.normal(0,.05)
                elif k.endswith('_L_mm'):t[k]+=rng.normal(0,.5)
                elif k.endswith('_cc'):t[k]*=1+rng.normal(0,.01)
        pp.append(np.interp((np.arange(240)+.5)/240,np.linspace(0,1,len(p)-1),p[:-1])*.001)
        tt.append(list(t.values()))
    r=np.array(pp);t=np.array(tt).T
    ratios=[];limits=[]
    for q in np.arange(1,6)*1e-4:
        v=q/(np.pi*r*r)
        main=(_darcy(RHO*v*2*r/ETA)*p[-1]/240/(2*r)*RHO*v*v/2).sum(axis=1)
        other=mp(q)
        for j in (0,3,6):
            d=t[j]*.001
            u=4*q/(np.pi*d*d)
            other=other+(_darcy(RHO*u*d/ETA)*(t[j+1]/t[j]+.75)+.05+1/1.6**4+.2*(1-1/1.6**4))*RHO*u*u/2
        ref=mp(q)+trumpet(q)
        ratios.append((main+other)/ref)
        limits.append((1.05*ref-other)/main-1)
    z=np.max(ratios,axis=0);h=np.min(limits,axis=0)
    return dict(nominal=z[0],max_ratio=max(z[1:]),over=int(sum(z[1:]>1.05)),min_margin=min(h[1:]),nominal_margin=h[0],over_at_10pct=int(sum(h[1:]<.10)))
if __name__=='__main__':
    res={}
    for name,model in [('R11B',json.loads((root/'r11b_fit.json').read_text())['model']),('C19',json.loads((root.parent/'results/c19.json').read_text()))]:
        for delta in (0,.25,.5,.75,1):
            v=run(model,delta,1043)
            check=run(model,delta,8551)
            print(name,delta,round(v['nominal'],5),v['over'],check['over'],round(check['min_margin'],3),check['over_at_10pct'])
            res[name+str(delta)]=[v,check]
    (root/'r13_margin.json').write_text(json.dumps(res,indent=2))
