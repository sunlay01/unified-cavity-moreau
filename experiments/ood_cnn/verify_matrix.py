import sys,json,hashlib,math
from pathlib import Path
def scrub(v):
    if isinstance(v,dict):return {k:scrub(val) for k,val in v.items() if k!='elapsed_sec'}
    if isinstance(v,list):return [scrub(i) for i in v]
    if isinstance(v,float):assert math.isfinite(v)
    return v
def read(p):return scrub(json.loads(p.read_text()))
def verify(p):
    a,b=p/'1',p/'2'
    flags={}
    for name in ['meta','states','projections','results']:
        flags[name]=read(a/(name+'.json'))==read(b/(name+'.json'))
    x,y=[next(iter(next(iter(read(root/'results.json')['experiments'].values())).values()))['methods'] for root in (a,b)]
    assert set(x)==set(y) and len(x)==(25 if p.name.startswith('18') else 23)
    total=diff=0
    for k in x:
        for s in ['final_ckpt_heads','best_val_ckpt_heads']:
            assert len(x[k][s])==len(y[k][s])==11
            for h in x[k][s]:
                total+=1
                diff+=int(x[k][s][h]['wga']!=y[k][s][h]['wga'])
    import itertools
    first=None;steps=0
    with (a/'trace.jsonl').open() as f,(b/'trace.jsonl').open() as g:
        for i,(r,t) in enumerate(itertools.zip_longest(f,g),1):
            steps=i
            if first is None and r!=t:first=i
    flags['trajectory']=first is None and steps>0
    summary=dict(cell=p.name,passed=all(flags.values()),checks=flags,methods=len(x),wga_total=total,wga_diff=diff,updates=steps,first_diff=first)
    (p/'summary.json').write_text(json.dumps(summary))
    print(summary)
    return summary
if __name__=='__main__':
    sys.exit(0 if verify(Path(sys.argv[1]))['passed'] else 2)
