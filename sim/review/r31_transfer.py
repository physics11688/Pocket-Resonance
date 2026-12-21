import r31_test as t
if __name__=='__main__':
    t.params={20:t.settings(20)}
    t.init('F',t.modelsF['F'])
    t.run31([(n,i,20,12) for n in ('trumpet','F') for i in range(2,7)],'r31_transfer.json')
