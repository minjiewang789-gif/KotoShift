"""Inference-time residual interventions. No output-token or prompt editing."""
from contextlib import contextmanager
import torch
METHODS=('fixed','gate','guard')
def hidden(out):
    return out[0] if isinstance(out,tuple) else out

@torch.inference_mode()
def capture(model, ids, mask, layers):
    """Capture the residual after specified transformer blocks, on the last
    prompt token of each left-padded example. Do not retain full activations."""
    if not mask[:,-1].all(): raise ValueError("left padding required")
    buffers={}; hooks=[]
    def tap(i):
        def read(module, args, out):
            buffers[i]=hidden(out)[:,-1,:].detach().float().clone()
        return read
    try:
        for i in layers:
            hooks.append(model.model.layers[i].register_forward_hook(tap(i)))
        pos=(mask.cumsum(-1)-1).clamp_min(0)
        model.model(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False)
    finally:
        for hook in hooks:hook.remove()
    return buffers

def direction(src,tgt,method):
    """Fit paired language direction and the upper projection for the gate."""
    if src.ndim!=2 or src.shape!=tgt.shape or len(src)<2:
        raise ValueError("expected aligned calibration matrices")
    if method not in METHODS:raise ValueError(method)
    src=src.float();tgt=tgt.float()
    d=(tgt-src).mean(0)
    if method=='guard':
        # Paired midpoints suppress language identity. Remove their centered
        # row space, a proxy for content that should be left untouched.
        centers=(src+tgt)*.5
        X=centers-centers.mean(0)
        _,s,v=torch.linalg.svd(X,full_matrices=False)
        basis=v[s>s.max()*1e-4]
        d=d-(basis@d)@basis
    gap=d.norm()
    if gap.item()<1e-6:raise ValueError("degenerate direction")
    u=d/gap
    target=tgt.mean(0)@u
    return torch.cat([u,gap.view(1),target.view(1)])

def shift(h,params,method,gain,step):
    """params may broadcast across a batch, or have a row per example."""
    u=params[...,:-2]; gap=params[...,-2:-1]; target=params[...,-1:]
    amount=gap
    if method!='fixed':
        left=target-(h.float()*u).sum(-1,keepdim=True)
        amount=torch.minimum(left.clamp_min(0),gap*1.25)
        if step>0:amount=amount*.25
    return (h.float()+u*amount*gain).to(h.dtype)

@contextmanager
def intervention(model,layer,params,method,gain):
    """One hook for one generate call. With the KV cache, the first
    invocation is prefill and all subsequent calls decode one token."""
    tick=0
    def edit(module,args,out):
        nonlocal tick
        h=hidden(out)
        z=h.clone()
        z[:,-1,:]=shift(h[:,-1,:],params,method,gain,tick)
        tick+=1
        return (z,*out[1:]) if isinstance(out,tuple) else z
    hook=model.model.layers[layer].register_forward_hook(edit)
    try:yield
    finally:hook.remove()
