import json,base64,torch
from .experiment import getmodel,fit,ROOT,OUT
from .data import LANG,SOURCES,VOCAB,COUNTS,pairs,prompt,answer,split
@torch.inference_mode()
def export():
    torch.set_num_threads(1)
    m=getmodel();bank=fit(m)
    weights={key:base64.b64encode(w.numpy().astype('<f4').tobytes()).decode()
             for key,w in m.state_dict().items()}
    data=dict(weights=weights,vocab=VOCAB,lang=LANG,src=SOURCES,counts=COUNTS,
        directions={k:torch.stack(v).tolist() for k,v in bank.items()},
        stats=json.loads((OUT/'scores.json').read_text()),
        inputs={l:prompt(l,0) for l in SOURCES},
        folds={l:[split(l,i) for i in range(36)] for l in SOURCES})
    return json.dumps(data,ensure_ascii=False,separators=(',',':'))
def build():
    web=ROOT/'web'
    html=(web/'index.html').read_text(encoding='utf8')
    for key in ['style.css','engine.js','app.js','DATA']:
        html=html.replace('/*'+key+'*/',export() if key=='DATA' else (web/key).read_text(encoding='utf8'))
    (ROOT/'KotoShift.html').write_text(html,encoding='utf8')
if __name__=='__main__':build()
