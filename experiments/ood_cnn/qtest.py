import torch,hashlib
from pathlib import Path
import run_from_scratch_our_methods_matrix_4090 as m
torch.use_deterministic_algorithms(True)
torch.manual_seed(21)
def make(n):
    return torch.rand(n,2,14,14),torch.arange(n)%2,(torch.arange(n)//2)%2
pack=dict(tr=make(256),va=make(64),te=make(64))
args=('ConvNet4',pack,pack['tr'][2],pack['va'][2],4,2,21,False,0.,'batch_mean')
orig=m.train_cavity_dro_from_scratch(*args)
def audit_init(nets,folds):
    assert torch.equal(folds,orig['folds'])
    global prev,stream
    prev=[torch.ones(4)/4 for k in range(2)]
    stream=[]
def audit_step(step,k,b,x,opt,h,t,q):
    stream.append(hashlib.sha256(torch.cat(x).numpy().tobytes()+torch.cat(b).numpy().tobytes()).hexdigest())
    p,l=h if held else t
    v=prev[k]*torch.where(p,(.01*l).clamp(max=10).exp(),1.)
    prev[k]=v/v.sum()
    assert torch.equal(q,prev[k])
    if step==1: print(held,k,q.tolist())
ctx=dict(vars(m),audit_init=audit_init,audit_step=audit_step)
exec(Path('qfunc.py').read_text(),ctx)
for held in (True,False):
    r=ctx['train_cavity_dro_from_scratch'](*args,held=held)
    same={key:all(torch.equal(v,r[key].state_dict()[k]) for k,v in orig[key].state_dict().items()) for key in ('sf_final','sf_best','soup_final','soup_best')}
    print(same)
    if held:
        assert all(same.values()) and orig['info']==r['info']
        base=stream
    else:assert base==stream and not same['sf_final']
print('PASS')
