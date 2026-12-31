'use strict';
const el=id=>document.getElementById(id),run=buildEngine(DATA);
const text=(id,s)=>el(id).textContent=s;
const item=(type,t,cls)=>{const d=document.createElement(type);d.textContent=t;if(cls)d.className=cls;return d};
const labels={gate:'动态门控',guard:'内容保护',fixed:'固定偏移',native:'无干预'};
const foldTitles={calibration:'校准样本',train:'训练样本',test:'独立测试',dev:'开发样本'};
const stories={gate:'优先在开头切换语言，随后只小幅补足与日语目标的差距。',fixed:'每一步都施加同样的偏移。强度过高时，模型可能开始重复。',guard:'避开校准数据中随货箱变化的方向，再按当前状态施加偏移。'};
const binId=i=>'K'+String(i+1).padStart(2,'0');
function putOptions(id,a){for(const [v,t] of a)el(id).add(new Option(t,v))}
putOptions('lang',DATA.src.map(l=>[l,DATA.lang[l][0]]));
putOptions('bin',DATA.counts.map((_,i)=>[i,binId(i)]));
const conf=()=>({method:el('method').value,layer:+el('layer').value,gain:+el('gain').value});
const preset=m=>DATA.stats.test.find(s=>s.method===m);
const promptFor=(l,i)=>DATA.lang[l][1]+binId(i)+DATA.lang[l][2];
function probe(step){
  Array.from(el('trace').children).forEach((b,i)=>b.setAttribute('aria-pressed',String(i===step)));
  const part=current.trace[step];
  el('prob').replaceChildren();
  for(const c of part.top){
    const node=item('div','','cand'), line=item('div',''),bar=item('div','','bar'),b=item('b','');
    line.append(item('span',c.id===3?'结束符':DATA.vocab[c.id]),item('span',c.p<.001?'<0.1%':(100*c.p).toFixed(1)+'%'));
    b.style.width=c.p*100+'%';bar.append(b);node.append(line,bar);el('prob').append(node)
  }
}
let current;
function refresh(){
  const l=el('lang').value,i=+el('bin').value,c=conf();
  const base=run(l,i,'native');
  current=run(l,i,c.method,c.layer,c.gain);
  text('mag',c.gain.toFixed(2));text('explain',stories[c.method]);
  text('source',DATA.lang[l][0]+'　→　日语');text('fold',foldTitles[DATA.folds[l][i]]+'　/　'+binId(i));
  text('question',promptFor(l,i));
  text('baseline',base.text||'（空输出）');text('pred',current.text||'（空输出）');
  text('judgement',(current.ja?'✓ 日语句式':'× 句式不符')+'　 '+(current.num?'✓ 数量正确':'× 数字异常'));
  text('truth','库存记录　'+DATA.counts[i]+' 件');
  el('judgement').parentElement.classList.toggle('bad',!current.joint);
  const max=Math.max(...current.trace.map(r=>r.amount),.00001);
  el('trace').replaceChildren();
  current.trace.forEach((s,k)=>{
    const b=item('button',''),bar=item('i','');bar.style.width=s.amount/max*100+'%';
    b.append(item('small',String(k+1).padStart(2,'0')+' · Δ '+s.amount.toFixed(2)),item('span',s.token===3?'结束符':DATA.vocab[s.token]),bar);
    b.onclick=()=>probe(k);el('trace').append(b)
  });probe(0);
  const p=current.trace[0].top[0].p;
  el('mini').replaceChildren();
  for(let j=0;j<36;j++){
    const b=item('b','');b.style.height=(2+Math.abs(Math.sin(j*.44+p)*Math.cos(j*.14+c.gain)*45))+'px';el('mini').append(b)
  }
}
function setValues(l,i,c){
  el('lang').value=l;el('bin').value=i;
  el('method').value=c.method==='native'?'gate':c.method;
  el('layer').value=c.layer;el('gain').value=c.gain;
  refresh()
}
function apply(){setValues(el('lang').value,+el('bin').value,preset(el('method').value))}
const samples=[['zh',18,'fixed'],['no',21,'gate'],['no',30,'fixed']];
function showCase(idx){
  const [l,i,m]=samples[idx];setValues(l,i,preset(m));
}
for(const b of document.querySelectorAll('[data-case]'))b.onclick=()=>{showCase(+b.dataset.case);el('question').scrollIntoView({block:'center'})};
for(const k of ['lang','bin','layer'])el(k).onchange=refresh;
el('gain').oninput=refresh;el('method').onchange=el('best').onclick=apply;
el('reset').onclick=()=>showCase(0);
el('help').onclick=()=>el('guide').showModal();
el('close').onclick=()=>el('guide').close();
let round=0,records=[];
function switchTab(many){
  round++;el('single').hidden=many;el('batch').hidden=!many;
  el('one').setAttribute('aria-selected',String(!many));el('many').setAttribute('aria-selected',String(many));
  text('heading',many?'逐题验证 19 种输入语言':'让模型换一种语言回答');
  text('sub',many?'用当前设备重新计算 114 道题，分别检查日语句式与货箱数量。':'用同一个货箱问题，观察模型能否切换到日语并保留正确数量。');
  el('mini').parentElement.style.visibility=many?'hidden':'visible';
  if(many)batch();
}
function batch(){
  const key=++round, m=el('bm').value,c=m==='custom'?conf():preset(m);
  let a=0,b=0,v=0,index=0;
  records=[];el('export').disabled=true;
  el('matrix').replaceChildren();text('ratio','…');text('counter','准备计算');text('stats','');
  text('summary',labels[c.method]+'　/　第 '+c.layer+' 层　/　强度 '+c.gain.toFixed(2));
  function next(){
    if(key!==round)return;
    const l=DATA.src[index++],row=item('div','','row');
    row.append(item('span',DATA.lang[l][0]));
    for(let i=0;i<36;i++){
      if(DATA.folds[l][i]!=='test')continue;
      const r=run(l,i,c.method,c.layer,c.gain);
      a+=+r.ja;b+=+r.num;v+=+r.joint;
      const btn=item('button',binId(i),r.joint?'':r.num?'mix':'miss');
      btn.title=DATA.lang[l][0]+' / '+binId(i)+'　'+r.text;
      btn.setAttribute('aria-label',btn.title);
      btn.onclick=()=>{switchTab(false);setValues(l,i,c);el('question').scrollIntoView({block:'center'})};
      row.append(btn);
      records.push([l,binId(i),promptFor(l,i),c.method,c.layer,c.gain,r.text,DATA.counts[i],r.ja,r.num,r.joint]);
    }
    el('matrix').append(row);text('counter',records.length+' / 114');
    if(index<19){requestAnimationFrame(next);return}
    text('ratio',v+' ');el('ratio').append(item('small','/ 114 完整匹配'));
    text('stats','日语句式 '+a+' 题　·　数量正确 '+b+' 题');
    text('summary',el('summary').textContent+'。'+(114-v?'另有 '+(114-v)+' 题未完整匹配。':'全部匹配。')+(m==='custom'?'当前为探索性配置。':''));
    el('export').disabled=false
  }
  requestAnimationFrame(next)
}
el('one').onclick=()=>switchTab(false);el('many').onclick=()=>switchTab(true);el('bm').onchange=batch;
el('export').onclick=()=>{
  const fmt=v=>'"'+String(v).replaceAll('"','""')+'"';
  const csv=[['source','bin','question','method','layer','gain','output','expected','ja','num','joint'],...records]
    .map(row=>row.map(fmt).join(',')).join('\r\n');
  const link=item('a',''),url=URL.createObjectURL(new Blob(['\ufeff'+csv],{type:'text/csv;charset=utf-8'}));
  link.href=url;link.download='KotoShift-'+el('bm').value+'.csv';document.body.append(link);link.click();link.remove();
  setTimeout(()=>URL.revokeObjectURL(url),3000)
};
showCase(0);
