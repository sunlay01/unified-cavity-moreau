from arm_analysis import *
from verify_matrix import read
root=Path('records')
cells=[];pairs=[]
for s in sorted(root.glob('*/summary.json')):
    d=read(s)
    p=s.parent;name=p.name
    a,b=[p/i for i in ['1','2']]
    for k in ('meta','states','projections','results'):
        assert d['checks'][k]==(read(a/(k+'.json'))==read(b/(k+'.json')))
    x,y=[next(iter(next(iter(read(r/'results.json')['experiments'].values())).values()))['methods'] for r in (a,b)]
    rows=[]
    for method in x:
        for ck in ('final_ckpt_heads','best_val_ckpt_heads'):
            for head,record in x[method][ck].items():
                u,v=record['wga'],y[method][ck][head]['wga']
                rows.append(dict(cell=name,method=method,checkpoint=ck,head=head,first=u,second=v,diff=round(v-u,6)))
    assert len(rows)==d['wga_total'] and sum(r['diff']!=0 for r in rows)==d['wga_diff']
    pairs+=rows
    cells.append({**d,**d['checks']})
if cells:
    import arm_analysis
    arm_analysis.root=root
    emit('cells',cells);emit('wga',pairs)
print('finished',len(cells),'passed',sum(c['passed'] for c in cells),'wga',len(pairs),'different',sum(r['diff']!=0 for r in pairs))
