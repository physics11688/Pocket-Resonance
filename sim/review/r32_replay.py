import r31_test as t
import json
from statistics import mean
if __name__=='__main__':
    t.params={20:t.settings(20)}
    t.init('F',t.modelsF['F'])
    inputs=[]
    for f in ['r31_test','r31_transfer']:
        inputs.extend((tuple(k),v) for k,v in json.loads((t.root/(f+'.json')).read_text()) if k[2]!=30)
    t.run31([k for k,v in inputs],'r32_replay.json')
    rows=json.loads((t.root/'r32_replay.json').read_text())
    assert [v for k,v in rows]==[v for k,v in inputs]
    for c in (0,20):
        for th in (0,1):
            print(c,th,mean(abs(v[th]-t.minimum[k[1]-2]) for k,v in rows if k[2]==c and k[3]==6))
