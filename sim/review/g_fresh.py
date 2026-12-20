"""Additional low G and C controls, independent of the 22-case gate."""
from g_gate import designs,shapes
from low_attack import *
if __name__=='__main__':
    d=shapes()
    ds={'S0':designs()['S0'],'G00':d['G00'],'G10':d['G10']}
    run(ds,[(i,p,r) for i in (0,1) for p in (1500,2000,2500,3500) for r in (.69,.73,.77,.81,.85,.89)])
