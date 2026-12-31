"""Tune on held-out development pairs, then evaluate disjoint pairs once."""
import json, csv, torch
from safetensors.torch import load_file
from .train import small, ROOT
from .data import SOURCES,LANG,BINS,COUNTS,VOCAB,question,prompt,answer,split,pairs,decode
from steer.core import capture,direction,intervention,METHODS
from contextlib import nullcontext
OUT=ROOT/'results'
def getmodel():
    m=small()
    m.load_state_dict(load_file(str(ROOT/'lab/model.safetensors')))
    return m.eval()
def fit(m):
    x=torch.tensor([prompt(l,i) for l in LANG for i in range(9)])
    obs=capture(m,x,torch.ones_like(x),range(4))
    return {name:[torch.stack([direction(h[k*9:k*9+9],h[-9:],name) for k in range(19)])
                  for h in obs.values()] for name in METHODS}
def generate(m,X,params=None,name='native',layer=0,gain=0):
    ctx=intervention(m,layer,params,name,gain) if name!='native' else nullcontext()
    with ctx:
        return m.generate(input_ids=X,attention_mask=torch.ones_like(X),do_sample=False,
                          use_cache=True,max_new_tokens=8)[:,5:].tolist()
def trial(m,bank,fold,name='native',layer=0,gain=0):
    pts=pairs(fold)
    x=torch.tensor([prompt(l,i) for l,i in pts])
    par=None if name=='native' else bank[name][layer][[SOURCES.index(l) for l,i in pts]]
    raw=generate(m,x,par,name,layer,gain)
    rows=[]
    for (l,i),ids in zip(pts,raw):
        out=ids[:ids.index(3)+1] if 3 in ids else ids
        goal=answer('ja',i)
        ja=len(out)==4 and out[0]==goal[0] and out[2:]==goal[2:] and 40<=out[1]<76
        num=[v for v in out if 40<=v<76]==[goal[1]]
        rows.append(dict(source=l,bin=BINS[i],input=question(l,i),expected=COUNTS[i],
                         output=decode(out),ids=out,ja=ja,num=num,joint=out==goal))
    return dict(method=name,layer=layer+1,gain=gain,n=len(rows),
                **{k:sum(r[k] for r in rows) for k in ('ja','num','joint')}),rows
def preference(d):
    return d['joint'],d['num'],d['ja'],-d['gain'],-d['layer']
def dump(p,x):
    (OUT/p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    m=getmodel();bank=fit(m)
    grid=[]; best={}
    for name in METHODS:
        for layer in range(4):
            for gain in [.5,.75,1.,1.25,1.5,2.]:
                score,_=trial(m,bank,'dev',name,layer,gain)
                grid.append(score)
        best[name]=max([r for r in grid if r['method']==name],key=preference)
    winner=max(best.values(),key=preference)
    print('dev',best,'selected',winner,flush=True)
    dump('dev_selection.json',winner)
    with (OUT/'grid.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(grid[0]));w.writeheader();w.writerows(grid)
    metrics=[];raw={}
    for name in ('native',*METHODS):
        opt=best.get(name,{'layer':1,'gain':0})
        s,r=trial(m,bank,'test',name,opt['layer']-1,opt['gain'])
        print('test',s,flush=True);metrics.append(s);raw[name]=r
    dump('scores.json',dict(dev=best,test=metrics,dev_winner=winner['method']))
    dump('predictions.json',raw)
if __name__=='__main__':main()
