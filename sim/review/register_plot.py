"""Draw SVG with per-cell tooltips from register_map.json."""
from pathlib import Path
import json,math
root=Path(__file__).resolve().parent
d=json.loads((root/'register_map.json').read_text())
s=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 800" width="1080" height="800"><rect width="100%" height="100%" fill="#fafbfd"/><g font-family="sans-serif" fill="#162943">']
def label(x,y,t,size=16,bold=400,align='start'):
    s.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" text-anchor="{align}">{t}</text>')
colors=['#e1e7ef','#00786a','#e3a137','#c64558','#5179c6']
label(32,49,'低いドとソ ｜ 同じ設定で鳴る範囲',29,700)
label(32,82,'縦軸  口腔圧（kPa）　　横軸  唇の固有振動数 ÷ 目標周波数　　各マスは独立した発音試験')
for x,c,t in zip([32,254,466,647,821],colors[1:]+colors[:1],['両方・差±10 cent以内','両方・差10 cent超','基準管のみ','器具のみ','両方とも対象音外']):
    s.append(f'<rect x="{x}" y="106" width="17" height="17" rx="3" fill="{c}"/>')
    label(x+23,120,t,15)
for i,note in enumerate(('低いド  C4','低いソ  G4')):
    for j,n in enumerate(('DA23','C16')):
        x=77+524*j;y=188+286*i
        counts=[0]*5;errs=[]
        for (idx,p,r),a,b in zip(d['keys'],d['trumpet'],d[n]):
            if i!=idx:continue
            def hit(v):return v and abs(1200*math.log2(v/((2+i)*116.5)))<=100
            if hit(a) and hit(b):
                diff=1200*math.log2(b/a);errs.append(diff)
                c=1 if abs(diff)<=10 else 2
            else:c=3 if hit(a) else 4 if hit(b) else 0
            counts[c]+=1
            xx=x+34*round((r-.64)/.02); yy=y+27*(8-p//500)
            title=f'{p} Pa / {r:.2f}  基準 {a or 0:.1f} Hz  {n} {b or 0:.1f} Hz'
            s.append(f'<rect x="{xx}" y="{yy}" width="31" height="24" rx="3" fill="{colors[c]}"><title>{title}</title></rect>')
        assert sum(counts)==91
        print(note,n,counts,round(sum(map(abs,errs))/len(errs),2))
        label(x,y-18,n+'   '+note,20,700)
        label(x+440,y-18,f'音程一致  {counts[1]} / {sum(counts[1:4])}',16,600,'end')
        for t in range(7):
            label(x-12,y+18+27*t,f'{4-t*.5:.1f}',14,400,'end')
        for t in range(0,13,2):
            label(x+15+34*t,y+210,f'{.64+t*.02:.2f}',14,400,'middle')
label(32,734,'基準管はトランペットの計算モデル。対象音は C4＝233 Hz、G4＝349.5 Hz を中心に±100 cent。',16)
label(32,765,'音程一致の分母は基準管で対象音が出た条件数。開始から0.8秒のうち末尾150 msを解析。実測・保持試験は未実施。',15)
(root/'register_map.svg').write_text('\n'.join(s+['</g></svg>']))
