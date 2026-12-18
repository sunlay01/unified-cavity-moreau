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
root=Path(cell); dest=Path('singleloo')/cell;dest.mkdir(parents=True)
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
from response import replay
assert cm and reg=='rho95' and origin=='matrix'
ref=json.loads((root/'1/states.json').read_text())['XRM_E2E-final']
X,Y,_=pack['tr']; G=2*Y+tr
N=len(Y)
assert N==30000
# Fixed before inspecting any leave-one-out results.
gen=torch.Generator().manual_seed(21)
anchor=torch.cat([torch.where(G.cpu()==g)[0][torch.randperm(int((G==g).sum()),generator=gen)[:6]] for g in range(4)]).to(dev)
assert len(anchor)==24
save(dest/'anchors.json',dict(ids=anchor.tolist(),group=G[anchor].tolist()))
trace=[];probes={};truth={};exposures=[]
def bias(h):return torch.cat([h,torch.ones_like(h[:,:1])],1)
def capture(module,inp,output):
    if module.training: features[0]=bias(inp[0].detach())
features=[None]
def init(model):
    global w0
    if omit<0:
        w0=torch.cat([model.fc.weight.detach(),model.fc.bias.detach()[:,None]],1).clone()
        model.fc.register_forward_hook(capture)
@torch.no_grad()
def observe(step,model,opt,q,idx,yb,g):
    if omit<0:
        trace.append((idx.clone(),features[0],yb.clone(),torch.nn.functional.one_hot(g,4).float()))
    if step%ev:return
    if omit<0:
        h,z=e.extract_features_and_logits(model,X,bs=128)
        probes[step]=(bias(h),z[:,1]-z[:,0])
        torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),q=q,step=step),dest/f'full-{step}.pt')
    else:
        # Match batch shape and index used by the full-field measurement.
        j=(omit//128)*128
        _,z=e.extract_features_and_logits(model,X[j:j+128],bs=128)
        truth[omit][step]=float(z[omit-j,1]-z[omit-j,0])
src=inspect.getsource(b.train_groupdro_e2e_from_scratch)
def patch(old,new):
    global src
    assert src.count(old)==1,old
    src=src.replace(old,new)
patch('    for step in range(1, n_steps + 1):','    init(model)\n    for step in range(1, n_steps + 1):')
patch('        for gi in torch.unique(g):','        keep = (idx != omit)\n        for gi in torch.unique(g if omit < 0 else g[keep]):')
patch('losses[g == gi].mean()', 'losses[g == gi].mean() if omit < 0 else losses[(g == gi) & keep].mean()')
patch('        if step % eval_every == 0 or step == n_steps:', '        observe(step,model,opt,q,idx,yb,g)\n        if step % eval_every == 0 or step == n_steps:')
(dest/'instrumented.py').write_text(src)
def run(k):
    global omit
    omit=k
    ctx=dict(vars(b),init=init,observe=observe,omit=k)
    exec(compile(src,'instrumented.py','exec'),ctx)
    model,_,_=ctx['train_groupdro_e2e_from_scratch'](arch,pack,tr,va,n,ev,21,False)
    if k<0:assert weights(model)==ref,'original model hash mismatch'
run(-1)
print('matched original full model',time.ctime())
torch.save(dict(trace=trace,probes=probes,w0=w0),dest/'history.pt')
counts=torch.bincount(torch.cat([t[0] for t in trace]),minlength=N)
assert int(counts.min())>0
pred={t:[] for t in probes}
for ids in torch.arange(N,device=dev).split(4096):
    res=replay(w0,trace,probes,ids)
    for t in probes:pred[t].append(res[t][0])
    print('estimated through',int(ids[-1]),time.ctime())
pred={t:torch.cat(parts) for t,parts in pred.items()}
full={t:f for t,(h,f) in probes.items()}
assert all(torch.isfinite(p).all() for p in pred.values())
drift={t:float((res[t][1]-full[t]).abs().mean()) for t in probes}
save(dest/'control.json',dict(no_mask_mae=drift,minimum_exposure=int(counts.min()),maximum_exposure=int(counts.max()),matched=True))
np.savez_compressed(dest/'fields.npz',ids=np.arange(N),steps=list(full),labels=Y.cpu().numpy(),pseudo_group=G.cpu().numpy(),full=torch.stack(list(full.values())).cpu().numpy(),estimate=torch.stack(list(pred.values())).cpu().numpy())
save(dest/'frozen.json',{t:dict(raw=full[t][anchor].tolist(),estimate=pred[t][anchor].tolist()) for t in probes})
for k in anchor.tolist():
    truth[k]={}
    run(k)
    save(dest/f'drop-{k}.json',truth[k])
    print('reference',len(truth),time.ctime())
save(dest/'done.json',dict(n=N,anchors=len(truth)))
