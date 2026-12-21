from r25 import *
modelsC={'R25C':design(3.2,92)}
if __name__=='__main__':
    keys=json.loads((root/'r25_validate.json').read_text())['keys']
    evaluate(modelsC,keys,'r25c.json')
