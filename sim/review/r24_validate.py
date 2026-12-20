from r24_check import *
if __name__=='__main__':
    keys=[(i,p,r) for i in PRIMARY for p in (2125,3325) for r in (.792,.817,.849)]
    keys.extend((8,p,r) for p in (2975,3525) for r in (.859,.866))
    evaluate(dict(D=json.loads((root/'r23d.json').read_text())['D'],**models24),keys,'r24_validate.json')
