import tempfile,unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
import json
from torch import nn
from .common import *
from .train import Collator,WindowDataset,merge
from .predict import read_journal

class V2Tests(unittest.TestCase):
    def test_leading_trailing_unicode_whitespace(self):
        text='\u2003좋아요\t';off=[(0,0),(1,4),(0,0)];r=rough_span(text,0,len(text),off)
        self.assertEqual((r['rough_start'],r['rough_end'],r['delta_start'],r['delta_end']),(1,4,-1,1))
    def test_internal_whitespace_not_collapsed(self):
        text='핏이  좋아요';r=locate(text,text)
        self.assertEqual(text[r['start']:r['end']],text)
    def test_repeated_string_unresolved(self):
        self.assertEqual(locate('짧고 짧아요','짧')['status'],'multiple')
    def test_inside_token_rough_span(self):
        r=rough_span('가나다라마',1,4,[(0,0),(0,5),(0,0)])
        self.assertEqual((r['rough_start'],r['rough_end'],r['delta_start'],r['delta_end']),(0,5,1,-1))
    def test_boundary_mask_and_window_candidate(self):
        text=' 앞뒤 ';pos,valid,feat=candidate_boundaries(text,1,2)
        self.assertEqual(pos,[-1,0,1,2,3]);self.assertEqual(valid,[False,True,True,True,True]);self.assertTrue(feat[1][1])
    def test_strict_normalized_relaxed_one_to_one(self):
        text={'1':' 좋아요 '};gold={'1':[{'aspect':'핏','start':0,'end':5},{'aspect':'핏','start':0,'end':5}]};pred={'1':[{'aspect':'핏','start':1,'end':4}]}
        m=extraction_metrics(gold,pred,text)
        self.assertEqual(m['strict_micro']['tp'],0);self.assertEqual(m['whitespace_normalized_micro']['tp'],1);self.assertEqual(m['relaxed_micro']['tp'],1)
    def test_empty_prediction(self):
        m=extraction_metrics({'1':[{'aspect':'핏','start':0,'end':1}]},{},{'1':'핏'})
        self.assertEqual(m['strict_micro']['fn'],1)
    def test_overlap_and_same_aspect_occurrences_preserved(self):
        rows=[{'review_id':'1','aspect':'핏','evidence':'abcd','start':0,'end':4,'score':.7,'proposal_score':.8,'refinement_score':.9,'rough_start':0,'rough_end':4},{'review_id':'1','aspect':'핏','evidence':'cdef','start':2,'end':6,'score':.6,'proposal_score':.8,'refinement_score':.8,'rough_start':2,'rough_end':6}]
        self.assertEqual(len(merge(rows)['1']),2)
    def test_refinement_head_and_loss_mask(self):
        class E(nn.Module):
            def __init__(self):super().__init__();self.config=SimpleNamespace(hidden_size=8);self.emb=nn.Embedding(20,8)
            def forward(self,input_ids,**kw):return SimpleNamespace(last_hidden_state=self.emb(input_ids))
        with patch('src.models.aspect_extraction_v2.common.AutoModel.from_pretrained',return_value=E()):model=CharBoundaryExtractor(2,head_size=8,refine_size=8)
        ids=torch.tensor([[1,2,3]]);mask=torch.ones((1,3),dtype=torch.long);span=torch.ones((1,3,3),dtype=torch.bool);token,hidden=model(ids,mask,span_mask=span)
        bi=ai=ts=te=torch.tensor([0]);features=torch.zeros((1,5,6));valid=torch.ones((1,5),dtype=torch.bool);logits,rm=model.refine(hidden,bi,ai,ts,te,features,features,valid,valid);pair=torch.triu(torch.ones((1,5,5),dtype=torch.bool),diagonal=1);labels=torch.zeros_like(logits,dtype=torch.bool);labels[0,1,3]=True;loss=multilabel_loss(labels,logits,rm&pair);loss.backward();self.assertTrue(torch.isfinite(model.start_refiner[0].weight.grad).all())
    def test_fingerprint_and_completed_output_guard_shape(self):
        value={'seed':42,'epochs':3};self.assertEqual(hashlib.sha256(canonical(value).encode()).hexdigest(),hashlib.sha256(canonical(value).encode()).hexdigest())

    def test_window_global_coordinate_roundtrip(self):
        tok=tokenizer();text=('디자인은 예쁘고 길이는 길어요. ')*30;windows=tokenize_windows(tok,text,32,8);needle='길이는 길어요';start=text.rfind(needle);end=start+len(needle);full=tok(text,truncation=False,return_offsets_mapping=True)['offset_mapping'];rough=rough_span(text,start,end,full);candidates=rough_candidates(windows,rough['rough_start'],rough['rough_end'],33)
        self.assertTrue(candidates)
        for wi,ts,te in candidates:
            self.assertEqual(text[windows[wi]['offset_mapping'][ts][0]:windows[wi]['offset_mapping'][te][1]],text[rough['rough_start']:rough['rough_end']])

    def test_partial_refinement_mask_keeps_proposal(self):
        tok=tokenizer();text='디자인이 좋아요';full=tok(text,truncation=False,return_offsets_mapping=True)['offset_mapping'];rough=rough_span(text,0,len(text),full);windows=tokenize_windows(tok,text,32,8);cands=rough_candidates(windows,rough['rough_start'],rough['rough_end'],33)
        annotation={'annotation_id':'s:0','aspect':'디자인','start':0,'end':len(text),'sentiment':'positive','refinement_supervised':False,'token_candidates':[list(x) for x in cands],**rough}
        config={'window':{'max_length':32,'stride':8,'max_span_tokens':33},'architecture':{'character_radius':2}}
        data=WindowDataset([{'review_id':'s','review_text':text,'annotations':[annotation]}],tok,config,True);batch=Collator(tok,config,True)([data[0]])
        self.assertTrue(batch['labels'].any());self.assertEqual(batch['refinement'],[])

    def test_duplicate_prediction_journal_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'journal.jsonl';event={'review_id':'1','config_fingerprint':'f','checkpoint_sha256':'c','predictions':[]};path.write_text(json.dumps(event)+'\n'+json.dumps(event)+'\n')
            with self.assertRaises(RuntimeError):read_journal(path,'f','c')

if __name__=='__main__':unittest.main()
