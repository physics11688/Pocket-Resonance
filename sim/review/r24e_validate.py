from r24e import *
if __name__=='__main__':
    keys=[(i,p,r) for i in PRIMARY for p in (2125,3325) for r in (.792,.817,.849)]
    keys.extend((8,p,r) for p in (2975,3525) for r in (.859,.866))
    evaluate(modelsE,keys,'r24e_validate.json')
