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
root=Path(cell); dest=root/rep;dest.mkdir()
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
trace=(dest/'trace.jsonl').open('w',buffering=65536)
xx=ctypes.CDLL('libxxhash.so.0').XXH64
xx.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_uint64];xx.restype=ctypes.c_uint64
buf=None
def digest(xs):
    global buf
    t=torch.cat([v.detach().reshape(-1) for v in xs])
    if buf is None or buf.numel()<t.numel():buf=torch.empty(t.numel(),dtype=t.dtype,pin_memory=True)
    assert t.dtype==buf.dtype
    buf[:t.numel()].copy_(t)
    return '%016x'%xx(buf.data_ptr(),t.numel()*t.element_size(),0)
calls=0
@torch.no_grad()
def post(opt,args,kwargs):
    global calls
    f=sys._getframe(1)
    while f and f.f_globals.get('__name__') not in (m.__name__,e.__name__,b.__name__):f=f.f_back
    assert f
    loc=f.f_locals;calls+=1
    ps=[t for g in opt.param_groups for t in g['params']]
    z=dict(function=f.f_code.co_name,call=calls,line=f.f_lineno,lr=opt.param_groups[0]['lr'],rng=sha(torch.cuda.get_rng_state()),parameters=digest(ps))
    for k in ('q','q_dros','loss','loss_mb','aux_loss','main_loss','forget_loss','proj_loss','idx','b_idx','xb','xb_aug','m_idx','ub'):
        if k not in loc:continue
        a=loc[k]
        if isinstance(a,list) and a and all(isinstance(t,torch.Tensor) for t in a):a=torch.cat(a)
        if isinstance(a,torch.Tensor):z[k]=a.detach().tolist() if a.numel()<=8 else sha(a)
    if 'folds5' in loc and loc.get('step')==1:
        torch.save(loc['folds5'],dest/('folds-%s.pt'%calls))
    if f.f_code.co_name=='run_official_xrm_phase1_twin_flips' and loc['_']==p1:
        record_model('twinA',loc['net_a']);record_model('twinB',loc['net_b'])
    trace.write(json.dumps(z,allow_nan=False)+'\n')
    if calls%500==0:trace.flush();print(time.strftime('%T'),cell,rep,calls,z['function'],flush=True)
hook=register_optimizer_step_post_hook(post)
if rep=='shared':
    tr,va,info=b.run_official_xrm_phase1_twin_flips(arch,pack,p1,21,not cm)
    torch.save((tr.cpu(),va.cpu(),info),dest/'groups.pt')
    save(dest/'groups.json',dict(train=sha(tr),val=sha(va),info=info))
    trace.close();print('SHARED',cell,info);sys.exit()
assert metadata==json.loads((root/'shared/meta.json').read_text())
tr,va,info=torch.load(root/'shared/groups.pt',map_location=dev,weights_only=True)
def cached(*args,**kwargs):
    assert args[0]==arch and args[1] is pack and kwargs['seed']==21 and kwargs['n_steps_p1']==p1
    return tr.clone(),va.clone(),info
m.run_official_xrm_phase1_twin_flips=b.run_official_xrm_phase1_twin_flips=cached
orig=m.make_dense_channel_projector
projections=[]
def project(*args,**kw):
    mat,on=orig(*args,**kw);projections.append(mat.tolist());return mat,on
m.make_dense_channel_projector=project
evaluator=b.evaluate_single_backbone_all_heads
names=iter(v+'-'+t for v in ['LfF','BiasEnsemble','SelecMix','SIFER','XRM_E2E','Oracle_GroupDRO_E2E'] for t in ('final','best'))
def evaluate(model,pack_,t,v):
    assert torch.equal(t,tr) and torch.equal(v,va)
    caller=sys._getframe(1).f_locals
    if 'mname' in caller:
        name=caller['mname']+('-final' if model is caller['m_fin'] else '-best')
    else:name=next(names)
    record_model(name,model)
    return evaluator(model,pack_,t,v)
m.evaluate_single_backbone_all_heads=b.evaluate_single_backbone_all_heads=evaluate
orig_features=b.evaluate_feature_pack_all_heads
dual_count=0
def capture(*args,**kw):
    global dual_count
    f=sys._getframe(1)
    if f.f_code.co_name=='_eval_dual':
        if dual_count in (0,2):record_model('DisEnt-'+('final' if dual_count==0 else 'best'),f.f_locals['m_dual'])
        dual_count+=1
    return orig_features(*args,**kw)
b.evaluate_feature_pack_all_heads=capture
out=dest/'results.json'
result={'seed':21,'experiments':{dataset+'__'+arch:{reg:{'methods':{}}}}}
methods=result['experiments'][dataset+'__'+arch][reg]['methods']
def add(name,fn):
    fin,best,metrics=fn()
    entry={'train_info':metrics}
    for key,x in [('final',fin),('best',best)]:
        record_model(name+'-'+key,x)
        entry['final_ckpt_heads' if key=='final' else 'best_val_ckpt_heads']=evaluator(x,pack,tr,va)
    methods[name]=entry
    m.save_json_atomic(out,result)
    print('SAVED',name,flush=True)
add('ERM',lambda:e.train_erm_from_scratch(arch,*pack['tr'][:2],*pack['va'][:2],n,100 if cm else ev,21,not cm))
args=(dataset,arch,reg,pack,n,ev,p1,21,not cm,out,result)
m.run_our_methods_for_regime(*args)
save(dest/'projections.json',projections)
gc.collect();torch.cuda.empty_cache()
b.run_all_baselines_for_regime(*args)
if arch=='ResNet18':
    add('SelecMix_Vanilla_vours',lambda:b.train_selecmix_vanilla(arch,pack,n,ev,21,True,lr_main=1e-3))
    add('LfF_BFFHQ_lr1e4_wd0',lambda:b.train_lff_bffhq_recipe(arch,pack,n,ev,21,True))
trace.close()
assert len(methods)==(25 if arch=='ResNet18' else 23)
assert len(states)==2*(len(methods)-1),(len(states),list(states))
assert len(projections)==12
print('COMPLETE',cell,rep,calls)
