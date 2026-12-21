from r25 import *
models25={'R25A':design(3.2,100),'R25B':design(3.6,104)}
if __name__=='__main__':
    keys=json.loads((root/'r24f_validate.json').read_text())['keys']
    evaluate(models25,keys,'r25_check.json')
