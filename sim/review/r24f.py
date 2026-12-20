from r24_check import *
modelsF={'F':json.loads((root/'r23d.json').read_text())['D']}
modelsF['F']['main'][-1]*=1.004
if __name__=='__main__':
    keys=[k for k in json.loads((root/'r23d_hold.json').read_text())['keys'] if k[0] in PRIMARY]
    evaluate(modelsF,keys,'r24f_check.json')
