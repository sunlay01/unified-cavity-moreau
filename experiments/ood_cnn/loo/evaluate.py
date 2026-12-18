from pathlib import Path
import json,csv,statistics as st
def read(p):return json.loads(p.read_text())
def assess(p):
    a=read(p/'anchors.json');fr=read(p/'frozen.json')
    data=[];times=sorted(map(int,fr))
    for j,i in enumerate(a['ids']):
        f=p/f'drop-{i}.json'
        if not f.exists():continue
        truth=read(f)
        for t in times:
            z=fr[str(t)]
            r=z['raw'][j];e=z['estimate'][j];y=truth[str(t)]
            data.append(dict(id=i,group=a['group'][j],step=t,raw=r,estimate=e,truth=y,actual_response=r-y,estimated_response=r-e,raw_error=abs(r-y),error=abs(e-y),true_flip=(r>0)!=(y>0),estimated_flip=(r>0)!=(e>0)))
    if not data:return
    def metric(rows):
        d=[r['raw_error']-r['error'] for r in rows]
        x=[r['actual_response'] for r in rows];y=[r['estimated_response'] for r in rows]
        u=[r for r in rows if r['true_flip']]
        try:c=st.correlation(x,y)
        except st.StatisticsError:c=None
        return dict(n=len(d),mae_raw=st.mean(abs(t) for t in x),mae_est=st.mean(r['error'] for r in rows),gain=st.mean(d),median_gain=st.median(d),wins=sum(t>0 for t in d),ties=d.count(0),losses=sum(t<0 for t in d),correlation=c,flips=len(u),detected=sum(r['estimated_flip'] for r in u),false_positive=sum(r['estimated_flip'] and not r['true_flip'] for r in rows))
    final=[r for r in data if r['step']==times[-1]]
    result={'final':metric(final),'per_step':{t:metric([r for r in data if r['step']==t]) for t in times},'per_group':{g:metric([r for r in final if r['group']==g]) for g in sorted({r['group'] for r in final})}}
    print(result['final'])
    (p/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    with (p/'pairs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
if __name__=='__main__':
    p=Path('records/singleloo/cm-rho95')
    if (p/'frozen.json').exists():assess(p)
