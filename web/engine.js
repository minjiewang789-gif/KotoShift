// KotoShift | CPU Llama inference for the bundled educational checkpoint.
// One token at a time, with cached RoPE keys and values. No remote requests.
function buildEngine(data) {
  const F=Float32Array,D=48,H=16,weights={};
  for(const [key,s] of Object.entries(data.weights)){
    const bytes=Uint8Array.from(atob(s),c=>c.charCodeAt(0));
    weights[key]=new F(bytes.buffer);
  }
  function dot(a,b) {let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s}
  function linear(a,w) {
    const n=a.length, b=new F(w.length/n);
    for(let i=0,k=0;i<b.length;i++){
      let v=0; for(let j=0;j<n;j++)v+=a[j]*w[k++];
      b[i]=v;
    }return b
  }
  function norm(a,w) {
    const k=1/Math.sqrt(dot(a,a)/D+1e-5),b=new F(D);
    for(let i=0;i<D;i++)b[i]=a[i]*k*w[i];return b;
  }
  function rotate(a,pos){
    for(let j=0;j<H/2;j++){
      const angle=pos*Math.pow(10000,-2*j/H),c=Math.cos(angle),s=Math.sin(angle);
      for(let k=j;k<D;k+=H){
        const x=a[k],y=a[k+H/2];a[k]=x*c-y*s;a[k+H/2]=y*c+x*s;
      }
    }return a
  }
  const layers=Array.from({length:4},(_,i)=>{
    const p='model.layers.'+i+'.',w=t=>weights[p+t+'.weight'];
    return {input:w('input_layernorm'),post:w('post_attention_layernorm'),
      q:w('self_attn.q_proj'),k:w('self_attn.k_proj'),v:w('self_attn.v_proj'),o:w('self_attn.o_proj'),
      gate:w('mlp.gate_proj'),up:w('mlp.up_proj'),down:w('mlp.down_proj')};
  });
  function block(x,w,cache,pos) {
    let a=norm(x,w.input),q=rotate(linear(a,w.q),pos);
    cache.push([rotate(linear(a,w.k),pos),linear(a,w.v)]);
    const att=new F(D);
    for(let base=0;base<D;base+=H){
      const score=cache.map(([k])=>{
        let z=0;for(let j=base;j<base+H;j++)z+=q[j]*k[j];
        return z/Math.sqrt(H)
      });
      const m=Math.max(...score),e=score.map(s=>Math.exp(s-m)),sum=e.reduce((u,v)=>u+v,0);
      for(let t=0;t<e.length;t++)for(let j=base;j<base+H;j++)att[j]+=e[t]/sum*cache[t][1][j];
    }
    const v=linear(att,w.o);for(let j=0;j<D;j++)x[j]+=v[j];
    a=norm(x,w.post);
    const g=linear(a,w.gate),y=linear(a,w.up);
    for(let i=0;i<y.length;i++)y[i]*=g[i]/(1+Math.exp(-g[i]));
    const z=linear(y,w.down);for(let j=0;j<D;j++)x[j]+=z[j];
    return x;
  }
  function run(lang,idx,name='gate',layer=1,gain=1.5) {
    const code=[...data.inputs[lang]],src=data.src.indexOf(lang);
    code[2]=idx+4;
    const cache=[[],[],[],[]],ids=[],trace=[];
    const par=name==='native'?null:data.directions[name][layer-1][src];
    let token=0;
    for(let pos=0;pos<12;pos++){
      const step=pos-4; if(step<=0)token=code[pos];
      const x=weights['model.embed_tokens.weight'].slice(D*token,D*(token+1));
      let amount=0,proj=0,goal=0;
      for(let l=0;l<4;l++){
        block(x,layers[l],cache[l],pos);
        if(step>=0 && l===layer-1 && par){
          const gap=par[D];goal=par[D+1];proj=dot(x,par);
          amount=name==='fixed'?gap:Math.min(Math.max(goal-proj,0),1.25*gap)*(step===0?1:.25);
          amount*=gain;
          for(let j=0;j<D;j++)x[j]+=amount*par[j];
        }
      }
      if(step<0)continue;
      const logits=linear(norm(x,weights['model.norm.weight']),weights['lm_head.weight']);
      let max=-Infinity;
      for(let i=0;i<logits.length;i++)if(logits[i]>max){max=logits[i];token=i}
      const denom=logits.reduce((s,v)=>s+Math.exp(v-max),0);
      const top=Array.from(logits.keys()).sort((a,b)=>logits[b]-logits[a]).slice(0,3)
        .map(i=>({id:i,p:Math.exp(logits[i]-max)/denom}));
      ids.push(token);trace.push({token,amount,proj,goal,top});
      if(token===3)break;
    }
    const nums=ids.filter(v=>v>=40&&v<76);
    const ja=ids.length===4&&data.vocab[ids[0]]===data.lang.ja[3]&&ids[1]>=40&&ids[1]<76&&data.vocab[ids[2]]===data.lang.ja[4]&&ids[3]===3;
    const num=nums.length===1&&nums[0]===40+idx;
    return {ids,trace,num,ja,joint:num&&ja,text:ids.filter(i=>i!==3).map(i=>data.vocab[i]).join('')};
  }
  return run;
}
if(typeof module!=='undefined')module.exports=buildEngine;
