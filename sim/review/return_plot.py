import json, math
from pathlib import Path
root = Path(__file__).parent
data = json.loads((root/'register_return.json').read_text())
keys = data.pop('keys')
assert len(keys)==len(set(map(tuple,keys)))==36
def state(i,f):
    if f is None: return 3
    if abs(1200*math.log2(f/(116.5*i)))<=30: return 0
    return 1 if i*(i-1)<(f/116.5)**2<i*(i+1) else 2

svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="915" font-family="sans-serif" fill="#162b45"><rect width="100%" height="100%" fill="white"/>']
def label(x,y,s,size=13):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}">{s}</text>')
label(22,32,'Pocket Resonance   /   Pitch through a continuous lip sweep',23)
label(22,58,'Written C4 and G4   •   Row direction applies to lip frequency   •   Columns in 100 cents   •   210 ms per step')
colors=['#00866c','#eda943','#4c62bd','#d6dce4']
for j,s in enumerate(['Within ±30 cents','Shifted in same band','Outside harmonic band','Below detection']):
    x=22+j*250
    svg.append(f'<rect x="{x}" y="77" width="15" height="15" fill="{colors[j]}"/>')
    label(x+23,90,s)
label(20,144,'Note    Pa      Ratio    Sweep')
for k,(i,p,r,d) in enumerate(keys):
    y=166+20*k+10*(i-2)
    for x,s in zip((21,69,123,183),('CG'[i-2]+'4',p,r,'↓' if d<0 else '↑')): label(x,y,s)
print('model note direction | consecutive through steps 0..6 | outside band, undetected, end OK, recovered after deviation (initial OK only)')
for col,(name,rows) in enumerate(data.items()):
    assert len(rows)==36 and all(len(row)==13 for row in rows)
    x=220+col*272
    label(x,122,name,19)
    for j in range(13): label(x+5+20*j,144,6-abs(j-6))
    paths=['']*4
    groups={}
    for k,((i,p,r,d),row) in enumerate(zip(keys,rows)):
        a=[state(i,f) for f in row]
        groups.setdefault((i,d),[]).append(a)
        for j,c in enumerate(a):
            paths[c]+=f'M{x+j*20} {153+k*20+10*(i-2)}h18v17h-18Z'
    for c,path in zip(colors,paths): svg.append(f'<path fill="{c}" d="{path}"/>')
    for key,g in groups.items():
        ok=[a for a in g if not a[0]]
        print(name,key,[sum(not any(a[:j+1]) for a in ok) for j in range(7)],
              sum(2 in a for a in ok),sum(3 in a for a in ok),
              sum(not a[-1] for a in ok),sum(bool(any(a)) and not a[-1] for a in ok))
svg.append('</svg>')
(root/'register_return.svg').write_text('\n'.join(svg))

print('Relative to initial pitch: through steps 0..6, final within 30 cents, final after excursion')
for name,rows in data.items():
    for i,d in groups:
        trials=[row for key,row in zip(keys,rows) if (key[0],key[-1])==(i,d) and row[0]]
        good=[[bool(f and abs(1200*math.log2(f/row[0]))<=30) for f in row] for row in trials]
        print(name,i,d,[sum(all(a[:j+1]) for a in good) for j in range(7)],
              sum(a[-1] for a in good),sum(a[-1] and not all(a) for a in good))
