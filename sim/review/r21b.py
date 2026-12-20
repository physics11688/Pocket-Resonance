from r20_check import *
def test(k):
    L._Z['trial']=impulse20(k)
    return [slot(('trial',i,3150,.855)) for i in (7,8)]
if __name__=='__main__':
    opts=[[best[j] for j in range(4) if mask&(1<<j)] for mask in range(1,16)]
    with get_context('fork').Pool(7) as pool:
        rows=list(pool.imap(test,opts))
    for k,v in zip(opts,rows):print(k,v)
    (root/'r21b.json').write_text(json.dumps(list(zip(opts,rows))))
