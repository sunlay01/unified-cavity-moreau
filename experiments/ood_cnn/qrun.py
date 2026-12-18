import os,sys,json,time,hashlib,ctypes,inspect,functools,gc
from pathlib import Path
import torch,numpy as np
import run_from_scratch_our_methods_matrix_4090 as m
import run_from_scratch_erm_head_probe_4090 as e
import run_from_scratch_external_baselines_matrix_4090 as b
from torch.optim.optimizer import register_optimizer_step_post_hook
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
assert torch.cuda.device_count()==1
dev=torch.device('cuda')
torch.cuda.init()
uuid=ctypes.create_string_buffer(16)
assert ctypes.CDLL('libcuda.so.1').cuDeviceGetUuid(uuid,0)==0
cell,rep=sys.argv[1:3]
tag,reg=cell.split('-')
cm=tag=='cm'
arch='ConvNet4' if cm else 'ResNet'+tag[:2]
noise=.1 if tag.endswith('n') else 0.
dataset='CMNIST_25Noise' if cm else 'Dominoes_10Noise' if noise else 'Dominoes_0Noise'
n,ev,p1=(1200,120,400) if cm else (2500,250,600)
root=Path(cell); dest=Path('qresults')/cell;dest.mkdir(parents=True)
def save(file,data):
    file.write_text(json.dumps(data,allow_nan=False,sort_keys=True))
def sha(x):return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
def weights(x):return {k:sha(t) for k,t in x.state_dict().items()}
def record_model(name,x):
    states[name]=weights(x)
    if rep in ('1','shared'):torch.save(x.state_dict(),dest/(name+'.pt'))
    elif states[name]!=reference.get(name):torch.save(x.state_dict(),dest/(name+'-different.pt'))
    save(dest/'states.json',states)
states={}
reference=json.loads((root/'1/states.json').read_text()) if rep=='2' else {}
metadata=dict(uuid=uuid.raw.hex(),gpu=torch.cuda.get_device_name(),torch=torch.__version__,cudnn=torch.backends.cudnn.version(),numpy=np.__version__,seed=21,tag=tag,reg=reg,modules={})
for module in [m,e,b,sys.modules['symmetric_readout_lib'],sys.modules['resnet18_pure'],sys.modules['resnet50_cifarmnist_pure']]:
    file=Path(module.__file__)
    h=hashlib.sha256(file.read_bytes()).hexdigest()
    assert h in Path('source.sha').read_text()
    metadata['modules'][file.name]=h
pack=m.build_cmnist_regime(m.MNIST_NPZ,reg,arch,21,dev) if cm else m.build_dominoes_regime(m.MNIST_NPZ,m.CIFAR_CT_NPZ,reg,noise,21,dev)
metadata['data']={k:[sha(t) for t in pack[k]] for k in ('tr','va','te')}
save(dest/'meta.json',metadata)
shared=root/'shared'
if (shared/'groups.json').exists():
    assert json.loads((shared/'meta.json').read_text())['data']==metadata['data']
    tr,va,info=torch.load(shared/'groups.pt',map_location=dev,weights_only=True)
    g=json.loads((shared/'groups.json').read_text())
    assert (sha(tr),sha(va))==(g['train'],g['val'])
    origin='matrix'
else:
    tr,va,info=b.run_official_xrm_phase1_twin_flips(arch,pack,p1,21,not cm)
    origin='fresh'
torch.save((tr.cpu(),va.cpu(),info),dest/'groups.pt')
save(dest/'groups.json',dict(origin=origin,train=sha(tr),val=sha(va),info=info))
def audit_init(nets,folds):
    h=weights(nets[0])
    assert h==weights(nets[1])
    init=dict(folds=sha(folds),weights=h)
    save(dest/(arm+'-init.json'),init)
    if not held: assert init==json.loads((dest/'held-init.json').read_text())
def audit_step(step,k,b_idx,xb_aug,opt,h,t,q):
    if k==0:
        inputs=[sha(v) for v in b_idx+xb_aug]
        stream.update(json.dumps(inputs).encode())
    stream.update((sha(torch.cuda.get_rng_state())+str(opt.param_groups[0]['lr'])).encode())
    if step==1 or step%ev==0:
        audit.append(dict(step=step,k=k,stream=stream.hexdigest(),h=h[1].tolist(),t=t[1].tolist(),q=q.tolist()))
        if k==1:print(cell,arm,step,time.strftime('%T'),flush=True)
ctx=dict(vars(m),audit_init=audit_init,audit_step=audit_step)
exec(compile(Path('qfunc.py').read_text(),'qfunc.py','exec'),ctx)
res={}
for held in [True,False]:
    arm='held' if held else 'train'
    stream=hashlib.sha256();audit=[]
    r=ctx['train_cavity_dro_from_scratch'](arch,pack,tr.clone(),va.clone(),n,ev,21,not cm,lambda_cav=0.,penalty_mode='batch_mean',held=held)
    out=dict(info=r['info'],audit=audit)
    for key in ('sf_final','sf_best','soup_final','soup_best'):
        x,y,a=pack['te']
        _,logits=e.extract_features_and_logits(r[key],x)
        out[key]=e.eval_4group(logits,y,a)
        out[key]['weights']=weights(r[key])
    save(dest/(arm+'.json'),out)
    res[arm]=out
    print(arm,out['sf_final']['wga'])
    del r
    gc.collect();torch.cuda.empty_cache()
ha,ta=[v['audit'] for v in res.values()]
assert len(ha)==len(ta)==22
assert all(h['stream']==t['stream'] for h,t in zip(ha,ta))
assert all(h['h']==t['h'] and h['t']==t['t'] for h,t in zip(ha[:2],ta[:2]))
delta={k:round(res['held'][k]['wga']-res['train'][k]['wga'],2) for k in ('sf_final','sf_best','soup_final','soup_best')}
save(dest/'done.json',delta)
print('DONE',cell,delta)
