"""Evaluate frozen development choices across seeds, keeping the original checkpoint."""
import contextlib,csv,io,json,torch
from .train import train
from .experiment import fit,trial,getmodel,OUT
from steer.core import METHODS
def repeat(start=1927):
    torch.set_num_threads(1)
    settings=json.loads((OUT/'scores.json').read_text())['dev']
    rows=[]
    for seed in range(start,start+5):
        with contextlib.redirect_stdout(io.StringIO()):
            m=getmodel() if seed==1927 else train(seed=seed,save=False)
        with torch.inference_mode():
            bank=fit(m)
            for name in ['native',*METHODS]:
                c=settings.get(name,dict(layer=1,gain=0))
                s,_=trial(m,bank,'test',name,c['layer']-1,c['gain'])
                rows.append(dict(seed=seed,**s))
                print(rows[-1],flush=True)
    with open(OUT/('seeds.csv' if start==1927 else 'confirmation.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':
    repeat()
    repeat(1932)
