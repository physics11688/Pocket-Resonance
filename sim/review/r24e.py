from r24_check import *
modelsE={'E':json.loads((root/'r23d.json').read_text())['D']}
modelsE['E']['main'][-1]*=1.008
if __name__=='__main__':
    keys=[k for k in json.loads((root/'r23d_hold.json').read_text())['keys'] if k[0] in PRIMARY]
    evaluate(modelsE,keys,'r24e_check.json')
