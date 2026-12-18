from pathlib import Path
import tempfile
src=Path('single.py').read_text()
exec(src[:src.index('assert torch.cuda')])
torch.set_num_threads(2)
exec(src[src.index('def save'):src.index('def record_model')])
torch.manual_seed(21)
dev=torch.device('cpu')
arch='ConvNet4';n=4;ev=2
tr=torch.arange(256)//2%2;va=tr[:32]
pack={'tr':(torch.randn(256,2,14,14),torch.arange(256)%2,tr),'va':(torch.randn(32,2,14,14),torch.arange(32)%2,va)}
ref=weights(b.train_groupdro_e2e_from_scratch(arch,pack,tr,va,n,ev,21,False)[0])
from response import replay
with tempfile.TemporaryDirectory(dir='.') as tmp:
    dest=Path(tmp)
    exec(src[src.index('X,Y,_='):].replace('N==30000','N==256').replace('[:6]','[:1]').replace('len(anchor)==24','len(anchor)==4'))
    print((dest/'control.json').read_text())
    from evaluate import assess
    assess(dest)
