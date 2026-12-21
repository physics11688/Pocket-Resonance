import r44 as r
import numpy as np
original=r.p
try:
    r.p=[7.]*16+[original[-1]]
    exact=343000*(2*np.arange(9)+1)/(4*r.length)
    errors=[]
    for k,n in [(2,300),(3,450),(4,600)]:
        hz=r.solve(k,n,0)['hz']
        errors.append(max(abs(1200*np.log2(hz/exact))))
    print('closed-open cylinder worst cents',errors)
    assert errors[0]>errors[1]>errors[2] and errors[-1]<1
finally:
    r.p=original
