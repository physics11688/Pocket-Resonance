from r32 import run
if __name__=='__main__':
    run([('F',i,1.,w,10) for i in range(2,7) for w in (False,True)]
        +[('trumpet',6,1.,w,10) for w in (False,True)],'r32_long.json')
