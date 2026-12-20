"""Print matched counts and pressure ratios. Failures remain in denominator."""
import json,statistics,sys
d=json.load(open(sys.argv[1]))
keys=d.pop('keys')
def ok(v):return v is not None and v['settle_ms'] is not None
for pm in sorted(set(k[1] for k in keys)):
    ix=[i for i,k in enumerate(keys) if k[1]==pm and ok(d['trumpet'][i])]
    for name,rows in d.items():
        valid=[i for i in ix if ok(rows[i])]
        ratios=[rows[i]['return_Pa']/d['trumpet'][i]['return_Pa'] for i in valid]
        print(pm,name,len(valid),len(ix),sum(rows[i] is None for i in ix),
              sum(bool(rows[i] and rows[i]['weak_frames']) for i in ix),
              round(statistics.median(ratios),3) if ratios else None,
              [rows[i]['settle_ms'] if rows[i] else None for i in ix])
