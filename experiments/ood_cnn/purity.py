import numpy as np,torch,hashlib,json,csv
from pathlib import Path
rows=[]
for d in sorted(Path('qrecords/qresults').glob('[15]*')):
 if not (d/'held.json').exists():continue
 rng=np.random.default_rng(922)
 for n in (6903,7877,5000,5000):rng.shuffle(np.arange(n))
 y=(rng.permutation(8000)>=4000).astype(np.int64)
 if d.name[2]=='n':y^=(rng.random(8000)<.1)
 a=y^(rng.random(8000)>=float('0.'+d.name.split('rho')[1]))
 assert [hashlib.sha256(z.tobytes()).hexdigest() for z in (y,a)]==json.load(open(d/'meta.json'))['data']['tr'][1:]
 p=torch.load(d/'groups.pt',map_location='cpu',weights_only=True)[0].numpy()
 assert hashlib.sha256(p.tobytes()).hexdigest()==json.load(open(d/'groups.json'))['train']
 z=json.load(open(d/'held.json'))
 for i in (1,2):
  pred=2*y+p==i;real=2*y+a==i
  rows.append(dict(cell=d.name,g=i,true=int(real.sum()),pred=int(pred.sum()),tp=int((pred&real).sum()),precision=round((pred&real).sum()/pred.sum(),4),q=round(z['audit'][-2]['q'][i],4),accuracy=z['sf_final']['per_group'][str(i)]))
with open('qrecords/group_purity.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
