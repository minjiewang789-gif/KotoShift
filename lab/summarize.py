"""Aggregate fixed configurations; count matches, not independent new questions."""
import csv,json
from .experiment import OUT, METHODS
def summarize():
    report={}
    for f,start in [('seeds',1927),('confirmation',1932)]:
        with (OUT/(f+'.csv')).open() as file: rows=list(csv.DictReader(file))
        assert len(rows)==20
        scores={}
        for m in ('native',*METHODS):
            v=[r for r in rows if r['method']==m]
            assert [int(r['seed']) for r in v]==list(range(start,start+5))
            scores[m]={k:sum(int(r[k]) for r in v) for k in ['n','ja','num','joint']}
        report[f]=scores
    choice=max(METHODS,key=lambda m:(report['seeds'][m]['joint'],report['seeds'][m]['num']))
    report['selection_by_first_five']=choice
    report['confirmation_leader']=max(METHODS,key=lambda m:report['confirmation'][m]['joint'])
    (OUT/'selection.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
if __name__=='__main__':print(summarize())
