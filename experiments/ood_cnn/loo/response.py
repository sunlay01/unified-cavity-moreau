import torch
@torch.no_grad()
def replay(w0,trace,probes,targets):
    # First row is a matched no-deletion control. Binary Adam, linear head with bias.
    ids=torch.cat([targets.new_tensor([-1]),targets])
    w=w0.unsqueeze(0).repeat(len(ids),1,1)
    m=torch.zeros_like(w);v=torch.zeros_like(w)
    q=w.new_full((len(ids),4),.25)
    output={}
    for t,(idx,x,y,g) in enumerate(trace,1):
        margin=(w[:,1]-w[:,0])@x.T
        ysign=y*2.-1.
        ce=torch.nn.functional.softplus(-margin*ysign)
        mask=(ids[:,None]!=idx[None,:]).to(x.dtype)
        cnt=mask@g
        mean=((ce*mask)@g)/cnt.clamp_min(1)
        q=q*(.01*mean).clamp_max(10).exp()
        q=q/q.sum(1,keepdim=True)
        coeff=((q/cnt.clamp_min(1))@g.T)*mask
        grad=((margin.sigmoid()-y)*coeff)@x
        grad=torch.stack([-grad,grad],1)+1e-4*w
        m.lerp_(grad,.1);v.mul_(.999).addcmul_(grad,grad,value=.001)
        w.addcdiv_(m,(v.sqrt()/(1-.999**t)**.5+1e-8),value=-.001/(1-.9**t))
        if t in probes:
            h,full=probes[t]
            c=w[:,1]-w[:,0]
            change=((c[1:]-c[0])*h[targets]).sum(1)
            output[t]=(full[targets]+change,h@c[0],w.clone() if len(ids)<100 else None)
    return output
