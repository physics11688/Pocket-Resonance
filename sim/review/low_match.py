"""Classify response separately from intonation. Report every reference hit."""
from low_pair import *
d=json.loads(Path(sys.argv[1]).read_text())
ref=d['results']['trumpet']
for name,rows in d['results'].items():
    print(name)
    for i in (0,1):
        for weak in (True,False):
            js=[j for j,(n,p,r) in enumerate(d['keys']) if i==n and (p<3000)==weak]
            # Continuous response near the intended register (within 100 cents).
            def near(v):
                return v[0]>0 and abs(1200*np.log2(v[0]/F.LA.TARGETS[i]))<=100
            matched=[j for j in js if near(ref[j])]
            both=[j for j in matched if near(rows[j])]
            close=[j for j in both if abs(1200*np.log2(rows[j][0]/ref[j][0]))<=10]
            delays=[rows[j][2]-ref[j][2] for j in both if rows[j][2]!=None and ref[j][2]!=None]
            print(i,'weak' if weak else 'standard',len(matched),len(both),len(close),
                  sum(rows[j][0]==0 for j in matched),np.median(delays) if delays else None)
