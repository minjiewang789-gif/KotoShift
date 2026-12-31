import contextlib,io,unittest,tempfile,json
from pathlib import Path
from unittest.mock import patch
import torch
from tokenizers import Tokenizer,models,pre_tokenizers
from transformers import (Cohere2Config,Cohere2ForCausalLM,LlamaConfig,LlamaForCausalLM,
    PreTrainedTokenizerFast)
from steer import runner as R
from steer.check import check
from steer.core import direction,shift,intervention
from lab.data import LANG,pairs,split
torch.set_num_threads(1)
def fixture(cohere):
    torch.manual_seed(594)
    probes=json.loads(R.PROBES.read_text(encoding='utf8'))
    voc={'<pad>':0,'<unk>':1,'<eos>':2,'<assistant>':3}
    for q in sum(probes.values(),[]):
        for t in q.split(): voc.setdefault(t,len(voc))
    t=Tokenizer(models.WordLevel(voc,unk_token='<unk>'))
    t.pre_tokenizer=pre_tokenizers.WhitespaceSplit()
    tok=PreTrainedTokenizerFast(tokenizer_object=t,unk_token='<unk>',pad_token='<pad>',eos_token='<eos>')
    tok.chat_template="{{ messages[0]['content'] }}{% if add_generation_prompt %} <assistant>{% endif %}"
    cfg,Model=(Cohere2Config,Cohere2ForCausalLM) if cohere else (LlamaConfig,LlamaForCausalLM)
    c=cfg(vocab_size=len(voc),num_hidden_layers=4,hidden_size=32,num_attention_heads=4,
          num_key_value_heads=4,head_dim=8,intermediate_size=64,max_position_embeddings=128,
          pad_token_id=0,eos_token_id=2,bos_token_id=1,sliding_window=64)
    c._attn_implementation='eager'
    return Model(c).eval(),tok
class Checks(unittest.TestCase):
    def test_split(self):
        a,b=map(lambda k:set(pairs(k)),('dev','test'))
        self.assertEqual((len(a),len(b),len(a&b)),(57,114,0))
        self.assertTrue(all(i>=18 for l,i in b))
        self.assertEqual(set(R.SOURCES),set(LANG)-{'ja'})
    def test_gate(self):
        p=torch.tensor([1.,0.,1.,2.])
        h=torch.tensor([[3.,4.],[1.,4.],[-10.,4.]])
        y=shift(h,p,'gate',1.,0)
        self.assertEqual(y.tolist(),[[3.,4.],[2.,4.],[-8.75,4.]])
        self.assertEqual(shift(h,p,'gate',1.,1)[1,0].item(),1.25)
        self.assertTrue(torch.equal(shift(h,p,'gate',0,0),h))
    def test_protection(self):
        a=torch.tensor([[0.,0.],[0.,1.],[0.,3.]])
        d=direction(a,a+1,'guard')
        self.assertLess(abs(d[1]),1e-5)
        with self.assertRaises(ValueError):direction(a,a,'fixed')
    def test_cleanup(self):
        m,_=fixture(False)
        with self.assertRaises(LookupError):
            with intervention(m,1,None,'gate',1.5):raise LookupError
        self.assertFalse(m.model.layers[1]._forward_hooks)
    def test_raw(self):
        probes=json.loads(R.PROBES.read_text(encoding='utf8'))
        for k,v in probes.items():self.assertEqual(len(set(v)),8)
        class T:
            pad_token_id=0
            def apply_chat_template(_,msg,**kw):
                self.assertEqual(msg,[dict(role='user',content='  文本   ')])
                self.assertEqual(kw,dict(tokenize=True,add_generation_prompt=True))
                return [1,4]
            def batch_decode(_,tokens,**kw):
                self.assertFalse(kw['clean_up_tokenization_spaces'])
                self.assertEqual(tokens.tolist(),[[5,6]])
                return ['  答案 \n']
        m,_=fixture(False)
        with patch.object(m,'generate',return_value=torch.tensor([[1,4,5,6]])) as g:
            self.assertEqual(R.predict(m,T(),['  文本   '],0,None),['  答案 \n'])
            k=g.call_args.kwargs
            self.assertEqual((k['max_new_tokens'],k['do_sample'],k['num_beams']),(1024,False,1))
    def arch(self,cohere):
        model,tok=fixture(cohere)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'out'
            for l in R.SOURCES:(root/(l+'.txt')).write_bytes('  你好  \r\nWhy is the sky blue? \n'.encode())
            data=R.questions(root);self.assertEqual(data['zh'][0],'  你好  ')
            # Limit random-network decoding for this interface test only.
            with patch.object(R,'BUDGET',4),contextlib.redirect_stdout(io.StringIO()):
                R.run(model,tok,'fixture',data,out,2)
            self.assertEqual(check(root,out,'fixture'),38)
            self.assertTrue(all(not b._forward_hooks for b in model.model.layers))
            with self.assertRaises(ValueError):R.run(model,tok,'fixture',data,out,2)
            (root/'zh.txt').write_text('changed\nother')
            with self.assertRaises(ValueError):check(root,out,'fixture')
            (root/'zh.txt').write_text('a\n\nb')
            with self.assertRaises(ValueError):R.questions(root)
    def test_llama(self):self.arch(False)
    def test_cohere2(self):self.arch(True)
if __name__=='__main__':unittest.main()
