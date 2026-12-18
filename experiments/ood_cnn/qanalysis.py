from pathlib import Path
import csv,json,statistics
root=Path('qrecords')
def read(p):return json.loads(p.read_text())
rows=[]
for path in sorted(root.glob('qresults/*/done.json')):
    cell=path.parent.name
    d=path.parent
    h,t=[read(d/(k+'.json')) for k in ('held','train')]
    assert read(d/'held-init.json')==read(d/'train-init.json')
    assert len(h['audit'])==len(t['audit'])==22
    for a,b in zip(h['audit'],t['audit']):
        assert a['stream']==b['stream']
        if a['step']==1:assert a['h']==b['h'] and a['t']==b['t']
    r=root/cell/'1/states.json'
    g=root/cell/'shared/groups.json'
    check='pending'
    if r.exists() and g.exists():
        states=read(r)
        if all(read(g)[k]==read(d/'groups.json')[k] for k in ('train','val')):
            pairs=[(f'XRM_TwinSplit_lam0_{m}-{ck}',f'{m.lower()}_{ck}') for m in ('SF','Soup') for ck in ('final','best')]
            if all(name in states for name,k in pairs):
                check='match' if all(states[name]==h[k]['weights'] for name,k in pairs) else 'mismatch'
        else:check='different_groups'
    for k,delta in read(path).items():
        x,y=h[k]['wga'],t[k]['wga']
        assert round(x-y,2)==delta
        rows.append(dict(cell=cell,head=k,held=x,train=y,delta_pp=delta,original=check))
        if k=='sf_final':print(rows[-1])
for k in ('sf_final','sf_best','soup_final','soup_best'):
    ds=[r['delta_pp'] for r in rows if r['head']==k]
    if ds:print(k,len(ds),round(statistics.mean(ds),3),statistics.median(ds),sum(x>0 for x in ds),ds.count(0),sum(x<0 for x in ds))
if rows:
    with open(root/'paired.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
else:print('0 complete pairs')
