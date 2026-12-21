from r25_check import *
if __name__=='__main__':
    keys=[(i,p,r) for i in PRIMARY for p in (2275,3375) for r in (.781,.811,.851)]
    keys.extend((8,p,r) for p in (3125,3625) for r in (.863,.869))
    evaluate(dict(modelsF,**models25),keys,'r25_validate.json')
