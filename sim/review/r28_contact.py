"""Diagnostic only. Extra spring in compression, no fitted tissue properties."""
from r28 import *
def contact(gain,name, fl, pm, T=0.45, ramp=0.02, record=False):
    FS,RHO,LIP=L.FS,L.RHO,L.LIP
    z = L.impulse(name)
    K = len(z)
    z0 = z[0]
    zr = z[1:][::-1].copy()                      # for dot with U history
    n = int(T * FS)
    U = np.zeros(n + K)                          # K leading zeros
    p = np.zeros(n)
    wl = 2 * np.pi * fl
    mu = LIP["mu300"] * 300.0 / fl
    Ql, h0, b = LIP["Ql"], LIP["h0"], LIP["b"]
    dt = 1.0 / FS
    h, v = h0, 0.0
    hs = np.zeros(n) if record else None
    nr = int(ramp * FS)
    sq = np.sqrt(2 / RHO)
    for i in range(n):
        pmi = pm * min(1.0, i / nr)
        hist = zr[-(K - 1):] @ U[i + 1:i + K]    # sum_{k>=1} z[k] U[i-k]
        k = b * max(h, 0.0) * sq
        D = pmi - hist
        if k == 0.0:
            Ui = 0.0
        elif D >= 0:
            x = (-z0 * k + np.sqrt((z0 * k) ** 2 + 4 * D)) / 2
            Ui = k * x
        else:
            y = (-z0 * k + np.sqrt((z0 * k) ** 2 - 4 * D)) / 2
            Ui = -k * y
        U[i + K] = Ui
        pi = z0 * Ui + hist
        p[i] = pi
        # lip: symplectic Euler
        a = (pmi - pi) / mu - wl / Ql * v - wl * wl * (h - h0)
        a -= gain * wl**2 * min(h,0.)
        v += a * dt
        h += v * dt
        if record:
            hs[i] = h
    return p, hs
def trial(k):
    n,i,p,r,g=k
    y,h=contact(g,n,116.5*i*r,p,T=1.6,record=True)
    if not g:
        original=L.simulate(n,116.5*i*r,p,T=1.6)[0]
        np.testing.assert_array_equal(y,original)
    f,rms,_=L.analyse(y,p)
    return [round(float(1200*np.log2(f/(116.5*i))),2) if f and rms>=50 else None,
            round(float(min(h[-6615:])*1000),3)]
if __name__=='__main__':
    init('F',modelsF['F'])
    L.impulse('trumpet')
    jobs=[(n,*q,g) for n in ('trumpet','F') for q in keys[:2] for g in (0,.25,1,4)]
    with get_context('fork').Pool(6) as pool:rows=list(zip(jobs,pool.map(trial,jobs)))
    print(rows)
    (root/'r28_contact.json').write_text(json.dumps(rows))
