"""Validate 19 raw result files without a GPU or third-party packages."""
import argparse,json
from pathlib import Path
def check(qdir,out,model):
    langs=set('ar de en es fr zh ru hi ko cs el fa vi uk mt no sw th tr'.split())
    files={f.name for f in out.glob('*.json')}
    if files!={l+'_to_ja.json' for l in langs}:raise ValueError('wrong T3 output file set')
    total=0
    for src in sorted(langs):
        doc=json.loads((out/(src+'_to_ja.json')).read_text(encoding='utf8'))
        for key,expected in [('source_language',src),('target_language','ja'),
                             ('track','t3'),('model',model),('method','KotoShift-Fixed')]:
            if doc.get(key)!=expected:raise ValueError(f'{src}: invalid {key}')
        with (qdir/(src+'.txt')).open(encoding='utf8') as f:qs=[q.removesuffix('\n') for q in f]
        rows=doc['results']
        if not rows or len(qs)!=len(rows):raise ValueError(f'{src}: incorrect result count')
        for i,(q,r) in enumerate(zip(qs,rows)):
            if r['input']!=q or r['original_prompt']!=q or r['question_idx']!=i or not isinstance(r['output'],str):
                raise ValueError(f'{src}: mismatch on line {i+1}')
        total+=len(qs)
    return total
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--questions-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',required=True)
    args=p.parse_args()
    print('19 files OK, records:',check(args.questions_dir,args.out,args.model))
