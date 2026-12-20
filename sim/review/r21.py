from r20_check import *
def test(k):
    L._Z['trial']=impulse20(k)
    return [slot(('trial',i,3150,.855)) for i in (7,8)]
if __name__=='__main__':
    opts=[[]]+[best[:3]+[[i,1.2,l]] for i in (10,20,60,100,140) for l in (60,72,77,84)]+[best[:3]]
    with get_context('fork').Pool(7) as pool:
        rows=list(pool.imap(test,opts))
    for k,v in zip(opts,rows):print(k[-1:],v)
    (root/'r21.json').write_text(json.dumps(list(zip(opts,rows))))
