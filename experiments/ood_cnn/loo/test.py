from response import replay
import torch
torch.manual_seed(21);torch.set_num_threads(1)
N=30;D=8
X=torch.randn(N,D,dtype=torch.float64);X[:,-1]=1
Y=torch.arange(N)%2;G=2*Y+torch.arange(N)//2%2
w0=torch.randn(2,D,dtype=X.dtype)*.1
trace=[]
for _ in range(5):
    for i in torch.randperm(N).split(6):
        trace.append((i,X[i],Y[i],torch.nn.functional.one_hot(G[i],4).double()))
def direct(k):
    w=w0.clone().requires_grad_()
    opt=torch.optim.Adam([w],lr=.001,weight_decay=.0001)
    q=torch.ones(4,dtype=X.dtype)/4
    for i,x,y,g in trace:
        ce=torch.nn.functional.cross_entropy(x@w.T,y,reduction='none')
        g=g*(i!=k)[:,None]
        l=ce@g/g.sum(0).clamp_min(1)
        q=q*torch.exp(.01*l.detach());q=q/q.sum()
        opt.zero_grad();(q@l).backward();opt.step()
    return w.detach()
w=direct(-1)
est,ctrl,ws=replay(w0,trace,{len(trace):(X,X@(w[1]-w[0]))},torch.arange(N))[len(trace)]
exact=torch.stack([direct(i) for i in range(N)])
true=((exact[:,1]-exact[:,0])*X).sum(1)
print('n',N,'max_weight_error',float((ws[1:]-exact).abs().max()),'max_field_error',float((est-true).abs().max()))
assert torch.allclose(est,true,atol=1e-10,rtol=0)
