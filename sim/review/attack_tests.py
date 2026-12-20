from low_attack import measure,np
t=np.arange(44100)/44100
for hz,duration in [(231.5,.07),(231.5,.9),(353.5,.8),(0,1)]:
    values=measure(1000*np.sin(2*np.pi*hz*t)*(t<duration),231.5,2250)
    assert values==([50]*3 if hz==231.5 and duration>.1 else [None]*3)
assert measure(200*np.sin(2*np.pi*240*t),231.5,2250)==[50,None,None]
