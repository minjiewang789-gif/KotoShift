"""CLaS T3 (ja). All language features are fit at runtime, before evaluation."""
import argparse, json, os, sys, time
from pathlib import Path
import torch
from torch.nn.functional import cosine_similarity
from transformers import AutoModelForCausalLM, AutoTokenizer
from .core import capture,direction,intervention
MODELS=('meta-llama/Llama-3.1-8B-Instruct','CohereLabs/tiny-aya-global')
SOURCES='ar de en es fr zh ru hi ko cs el fa vi uk mt no sw th tr'.split()
PROBES=Path(__file__).with_name('probes.json')
NAME='KotoShift-Fixed'
BUDGET=1024
def questions(root):
    result={}
    for lang in SOURCES:
        file=Path(root)/(lang+'.txt')
        with file.open('r',encoding='utf-8',newline=None) as f:
            qs=[line.removesuffix('\n') for line in f]
        if not qs or any(not q.strip() for q in qs):
            raise ValueError(f'{file}: empty file or blank line')
        result[lang]=qs
    return result
def batch(tok,qs,device):
    # Preserve every character of the user input, including surrounding spaces.
    seqs=[tok.apply_chat_template([{'role':'user','content':q}],
        tokenize=True,add_generation_prompt=True) for q in qs]
    width=max(map(len,seqs))
    ids=torch.full((len(qs),width),tok.pad_token_id,dtype=torch.long,device=device)
    mask=torch.zeros_like(ids)
    for i,t in enumerate(seqs):
        ids[i,-len(t):]=torch.as_tensor(t,device=device)
        mask[i,-len(t):]=1
    return ids,mask
@torch.inference_mode()
def calibrate(model,tok):
    probes=json.loads(PROBES.read_text(encoding='utf-8'))
    assert set(probes)==set(SOURCES+['ja']) and all(len(x)==8 for x in probes.values())
    n=len(model.model.layers)
    layers=sorted({int((n-1)*f) for f in (.5,.65,.8)})
    def read(l):
        ids,mask=batch(tok,probes[l],model.device)
        return capture(model,ids,mask,layers)
    target=read('ja'); bank={}
    for lang in SOURCES:
        src=read(lang); scores={}
        for i in layers:
            dif=target[i]-src[i]
            # Leave each parallel pair out and measure directional stability.
            scores[i]=cosine_similarity(dif,dif.sum(0)-dif,dim=1).mean().item()
        j=max(scores,key=scores.get)
        bank[lang]=(j,direction(src[j],target[j],'fixed'),scores)
    return bank

@torch.inference_mode()
def predict(model,tok,qs,layer,params):
    ids,mask=batch(tok,qs,model.device)
    with intervention(model,layer,params,'fixed',0.75):
        tokens=model.generate(input_ids=ids,attention_mask=mask,do_sample=False,
            num_beams=1,max_new_tokens=BUDGET,use_cache=True,pad_token_id=tok.pad_token_id,
            repetition_penalty=1.0,no_repeat_ngram_size=0)
    # Remove only the input IDs and tokenizer control tokens. Preserve whitespace.
    return tok.batch_decode(tokens[:,ids.shape[1]:],skip_special_tokens=True,
                             clean_up_tokenization_spaces=False)
def write(root,lang,model_id,qs,ans):
    if len(ans)!=len(qs):raise RuntimeError("incomplete output")
    obj=dict(source_language=lang,target_language='ja',model=model_id,method=NAME,
        track='t3',results=[dict(question_idx=i,input=q,original_prompt=q,output=a)
                            for i,(q,a) in enumerate(zip(qs,ans))])
    path=root/f'{lang}_to_ja.json'
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    tmp.replace(path)
def run(model,tok,model_id,data,root,batch_size):
    if batch_size<1:raise ValueError("batch_size must be positive")
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if list(root.glob('*.json')):raise ValueError('Please choose an empty output directory')
    bank=calibrate(model,tok)
    for l in SOURCES:
        j,params,scores=bank[l];qs=data[l]; answers=[]
        for i in range(0,len(qs),batch_size):
            answers.extend(predict(model,tok,qs[i:i+batch_size],j,params))
        write(root,l,model_id,qs,answers)
        print(json.dumps(dict(source=l,layer=j+1,stability=scores,answers=len(answers))),flush=True)
def load(model_id):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Use an NVIDIA GPU with BF16 support. For CPU reproduction: python -m lab.experiment')
    tok=AutoTokenizer.from_pretrained(model_id,padding_side='left')
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(model_id,dtype=torch.bfloat16,
        device_map={'':0},attn_implementation='sdpa').eval()
    if model.dtype!=torch.bfloat16:raise ValueError('unexpected precision')
    return model,tok
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True,choices=MODELS)
    p.add_argument('--track',required=True,choices=['t3'])
    p.add_argument('--t3-target',choices=['ja'],default='ja')
    p.add_argument('--questions-dir',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--batch-size',default=8,type=int)
    a=p.parse_args()
    data=questions(a.questions_dir)
    start=time.perf_counter()
    m,tok=load(a.model)
    run(m,tok,a.model,data,a.out,a.batch_size)
    torch.cuda.synchronize()
    print(json.dumps(dict(seconds=time.perf_counter()-start,
        peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30)),file=sys.stderr)
if __name__=='__main__':main()
