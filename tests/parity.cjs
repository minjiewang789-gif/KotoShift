// Test the public single-file build, including its exact embedded weights.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve(__dirname,'..');
const html=fs.readFileSync(path.join(root,'KotoShift.html'),'utf8');
const data=JSON.parse(html.split('const DATA=')[1].split(';</script>')[0]);
const engine=fs.readFileSync(path.join(root,'web/engine.js'),'utf8');
assert(html.includes(engine.trim()));
const run=require('../web/engine.js')(data);
const predictions=JSON.parse(fs.readFileSync(path.join(root,'results/predictions.json'),'utf8'));
let total=0;
for(const s of data.stats.test){
  const rows=predictions[s.method];assert.equal(rows.length,114);
  for(const r of rows){
    const i=Number(r.bin.slice(1))-1;
    assert.equal(data.folds[r.source][i],'test');
    const actual=run(r.source,i,s.method,s.layer,s.gain);
    assert.deepEqual(actual.ids,r.ids,[r.source,r.bin,s.method].join('/'));
    assert.equal(actual.text,r.output);
    for(const k of ['ja','num','joint'])assert.equal(actual[k],r[k]);
    total++;
  }
}
console.log(total,'browser-engine generations match PyTorch, including all tokens and failures');
