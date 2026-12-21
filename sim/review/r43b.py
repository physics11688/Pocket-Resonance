from r43 import *
if __name__=='__main__':
    b=fit(True)
    (root/'r43b.json').write_text(json.dumps(b,indent=2))
    print(metrics(b))
