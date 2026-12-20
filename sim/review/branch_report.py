"""Scores include 2 s penalties. First two and last two transitions involve G4."""
from pathlib import Path
import json,statistics
root=Path(__file__).resolve().parent
def data(name):
    return json.loads((root/('branch_'+name+'.json')).read_text())
nom=data('slur')
shift=data('shift')
for n in ('BR0','BR4','BR7'):
    for pm in ('2000','4000'):
        rows=[shift[n+'_'+str(w)][pm] for w in (-2,2.5,4)]
        print(n,pm,'nominal',round(sum(nom[n][pm])),'shifted',[round(sum(v)) for v in rows],
              'mean',round(statistics.mean(sum(v) for v in rows)),
              'low mean',round(statistics.mean(sum(v[:2]+v[-2:]) for v in rows)))
