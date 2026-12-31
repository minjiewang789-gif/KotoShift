"""Train only a local miniature Llama on native-language answer completion."""
import torch, json
from pathlib import Path
from safetensors.torch import save_file
from transformers import LlamaConfig,LlamaForCausalLM
from .data import LANG,VOCAB,answer,prompt,split
ROOT=Path(__file__).resolve().parents[1]
def small():
    c=LlamaConfig(vocab_size=len(VOCAB),hidden_size=48,intermediate_size=96,
        num_hidden_layers=4,num_attention_heads=3,num_key_value_heads=3,
        max_position_embeddings=64,attention_bias=False,attention_dropout=0.0,
        bos_token_id=1,eos_token_id=3,pad_token_id=0,rope_theta=10000.,rms_norm_eps=1e-5)
    c._attn_implementation="eager"
    return LlamaForCausalLM(c)
def train(steps=360,seed=1927,save=True):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    model=small().train()
    x=torch.tensor([prompt(l,i)+answer(l,i) for l in LANG for i in range(36)
                    if split(l,i) in ('train','calibration')])
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.01)
    print('examples',len(x),'parameters',sum(p.numel() for p in model.parameters()),flush=True)
    for k in range(steps):
        if k==280:opt.param_groups[0]['lr']=.001
        z=x[torch.randint(len(x),(96,))]
        opt.zero_grad()
        out=model(z[:,:-1],use_cache=False).logits[:,4:]
        loss=torch.nn.functional.cross_entropy(out.flatten(0,1),z[:,5:].flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if (k+1)%60==0:print(k+1,round(loss.item(),6),flush=True)
    model.eval()
    if save:save_file(model.state_dict(),str(ROOT/'lab/model.safetensors'))
    return model
if __name__=='__main__': train()
